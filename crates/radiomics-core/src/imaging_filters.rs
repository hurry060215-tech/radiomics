//! Header-rounding audit and pointwise transforms shared by the 3D extraction profiles.
use super::{error, invalid, position, resample_mask_like};
use crate::contracts::{Geometry, MaskVolume};
use crate::errors::{ErrorCode, RadResult};
use serde::{Deserialize, Serialize};

/// Compare outer voxel corners in millimeters, including singleton-axis spacing.
/// A positive tolerance is an explicit opt-in for verified NIfTI header rounding.
pub fn header_alignment(
    image: &Geometry,
    mask: &Geometry,
    max_header_drift_mm: f64,
) -> RadResult<(f64, bool)> {
    if !max_header_drift_mm.is_finite() || max_header_drift_mm < 0. {
        return Err(invalid(
            "Header drift limit must be nonnegative and finite.",
        ));
    }
    image.validate()?;
    mask.validate()?;
    if image.shape != mask.shape || image.ndim != mask.ndim || image.unit != mask.unit {
        return Err(error(
            ErrorCode::Alignment,
            "Image and mask must have identical dimensions and spatial units.",
        ));
    }
    let scale = image.unit.millimeter_factor()?;
    let mut max_drift = 0_f64;
    for corner in 0..8 {
        let index = std::array::from_fn(|j| {
            if corner & (1 << j) == 0 {
                -0.5
            } else {
                image.shape[j] as f64 - 0.5
            }
        });
        let a = image.world(index);
        let b = mask.world(index);
        let distance = (0..3)
            .map(|i| ((a[i] - b[i]) * scale).powi(2))
            .sum::<f64>()
            .sqrt();
        if !distance.is_finite() {
            return Err(invalid("Non-finite physical corner displacement."));
        }
        max_drift = max_drift.max(distance);
    }
    if image.aligned_with(mask).is_ok() {
        return Ok((max_drift, false));
    }
    let min_spacing = image
        .spacing_mm()?
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    if max_drift > max_header_drift_mm || max_drift >= 0.5 * min_spacing {
        return Err(error(
            ErrorCode::Alignment,
            format!("Image and mask world-coordinate grids differ by {max_drift} mm. Verify the original headers and alignment before extraction."),
        ));
    }
    Ok((max_drift, true))
}

/// Align a rounded mask header only if nearest-neighbor sampling preserves every label.
pub fn align_mask_header(
    image: &Geometry,
    mask: MaskVolume,
    max_header_drift_mm: f64,
) -> RadResult<(MaskVolume, f64, bool)> {
    mask.validate()?;
    let (drift, resample) = header_alignment(image, &mask.geometry, max_header_drift_mm)?;
    if !resample {
        return Ok((mask, drift, false));
    }
    let corrected = resample_mask_like(&mask, image, 0)?;
    if corrected.labels != mask.labels {
        return Err(error(
            ErrorCode::Alignment,
            "Header correction would change ROI labels. Review registration.",
        ));
    }
    Ok((corrected, drift, true))
}

/// Pointwise intensity transforms scaled by the maximum absolute full-field intensity.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum PointwiseFilter {
    Square,
    SquareRoot,
    Logarithm,
    Exponential,
}

/// Transform an owned full-field buffer in place before cropping to a selected ROI.
/// All-zero input has an explicit finite extension (0, or exp(0) = 1).
pub fn transform_intensity(
    mut values: Vec<f64>,
    transform: PointwiseFilter,
) -> RadResult<Vec<f64>> {
    if values.is_empty() {
        return Err(invalid("Intensity transforms need a nonempty image."));
    }
    let mut peak = 0_f64;
    for &v in &values {
        if !v.is_finite() {
            return Err(invalid("Intensity transforms require finite input."));
        }
        peak = peak.max(v.abs());
    }
    if peak == 0. {
        if transform == PointwiseFilter::Exponential {
            values.fill(1.);
        }
        return Ok(values);
    }
    match transform {
        PointwiseFilter::Square => {
            let scale = peak.sqrt().recip();
            for v in &mut values {
                *v = (*v * scale).powi(2);
            }
        }
        PointwiseFilter::SquareRoot => {
            for v in &mut values {
                *v = (v.abs() * peak).sqrt().copysign(*v);
            }
        }
        PointwiseFilter::Logarithm => {
            let scale = peak / peak.ln_1p();
            for v in &mut values {
                *v = v.abs().ln_1p().copysign(*v) * scale;
            }
        }
        PointwiseFilter::Exponential => {
            let scale = peak.ln() / peak;
            for v in &mut values {
                *v = (*v * scale).exp();
            }
        }
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(invalid("Intensity transform produced non-finite values."));
    }
    Ok(values)
}

/// Physical gradient magnitude on an orthogonal, x-fastest 3D grid.
/// Central differences use zero-flux edge extension and a single-precision
/// output rounded once to match the SimpleITK gradient image convention.
pub fn gradient_magnitude(
    values: &[f64],
    shape_xyz: [usize; 3],
    spacing_mm: [f64; 3],
) -> RadResult<Vec<f64>> {
    let count = shape_xyz.into_iter().try_fold(1usize, usize::checked_mul);
    if values.is_empty() || count != Some(values.len()) {
        return Err(invalid(
            "Gradient buffer and nonempty xyz shape must agree.",
        ));
    }
    if spacing_mm.iter().any(|s| !s.is_finite() || *s <= 0.) {
        return Err(invalid("Gradient requires positive finite spacing in mm."));
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(invalid("Gradient requires finite input intensities."));
    }
    let strides = [1, shape_xyz[0], shape_xyz[0] * shape_xyz[1]];
    let factors = spacing_mm.map(|s| 0.5 / s);
    let mut output = Vec::with_capacity(values.len());
    for i in 0..values.len() {
        let xyz = position(shape_xyz, i);
        let mut squared = 0.;
        for d in 0..3 {
            let prev = if xyz[d] == 0 { i } else { i - strides[d] };
            let next = if xyz[d] + 1 == shape_xyz[d] {
                i
            } else {
                i + strides[d]
            };
            squared += ((values[next] - values[prev]) * factors[d]).powi(2);
        }
        let magnitude = squared.sqrt() as f32;
        if !magnitude.is_finite() {
            return Err(invalid("Gradient exceeds the finite float32 output range."));
        }
        output.push(f64::from(magnitude));
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contracts::SpatialUnit;

    #[test]
    fn physical_gradient_checks_axes_edges_and_spacing() {
        let values = [0., 4., 8., 0., 4., 8.];
        let spacing = [2., 1., 3.];
        let g = gradient_magnitude(&values, [3, 2, 1], spacing).unwrap();
        assert_eq!(g, [1., 2., 1., 1., 2., 1.]);
        assert!(gradient_magnitude(&values, [3, 1, 1], spacing).is_err());
        assert!(gradient_magnitude(&values, [3, 2, 1], [1., 0., 1.]).is_err());
        assert!(gradient_magnitude(&[f64::NAN], [1, 1, 1], spacing).is_err());
    }

    #[test]
    fn physical_header_limits_are_bounded_and_preserve_every_label() {
        let grid = Geometry {
            shape: [2, 2, 2],
            ndim: 3,
            affine: [
                [0.001, 0., 0., 0.],
                [0., 0.001, 0., 0.],
                [0., 0., 0.002, 0.],
                [0., 0., 0., 1.],
            ],
            unit: SpatialUnit::Meter,
            diagnostics: vec![],
        };
        let mut mask = MaskVolume {
            geometry: grid.clone(),
            labels: vec![1, 2, 1, 0, 0, 1, 0, 0],
        };
        mask.geometry.affine[0][3] = 1e-7;
        assert!(header_alignment(&grid, &mask.geometry, 0.).is_err());
        let (corrected, drift, changed) = align_mask_header(&grid, mask.clone(), 0.001).unwrap();
        assert!(changed && (drift - 1e-4).abs() < 1e-12);
        assert_eq!(corrected.labels, mask.labels);
        assert_eq!(corrected.geometry, grid);
        mask.geometry.affine[0][3] = 0.0006;
        assert!(align_mask_header(&grid, mask, 5.).is_err());
    }

    #[test]
    fn intensity_extrema_signs_and_zero_extension_are_explicit() {
        use PointwiseFilter::*;
        for (kind, expected) in [
            (Square, [4., 0., 0.25, 4.]),
            (SquareRoot, [-4., 0., 2., 4.]),
            (Logarithm, [-4., 0., 4. * 2_f64.ln() / 5_f64.ln(), 4.]),
            (Exponential, [0.25, 1., 2_f64.sqrt(), 4.]),
        ] {
            let values = transform_intensity(vec![-4., 0., 1., 4.], kind).unwrap();
            for (value, reference) in values.into_iter().zip(expected) {
                assert!((value - reference).abs() < 1e-12);
            }
            let zero = if kind == Exponential { 1. } else { 0. };
            assert_eq!(transform_intensity(vec![0.; 2], kind).unwrap(), [zero; 2]);
            assert!(transform_intensity(vec![f64::INFINITY], kind).is_err());
            assert!(transform_intensity(vec![], kind).is_err());
        }
    }
}
