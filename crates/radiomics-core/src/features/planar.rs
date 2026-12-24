//! Single-plane contour measurements and slice-restricted texture aggregation.
use super::{
    extract_families_view_impl, insert_family, invalid, mesh, ExtractionConfig, ImageVolume,
    MaskVolume, RadResult, STATISTICS_FAMILIES,
};
use nalgebra::Vector3;
use std::collections::BTreeMap;

/// On a 2D input, return 93 statistical/texture values plus the nine
/// non-deprecated 2D shape values. On a 3D input, pool in-plane texture
/// matrices across z and return the 93 values without any planar shape.
pub fn extract_planar(
    image: &ImageVolume,
    mask: &MaskVolume,
    label: u32,
    config: &ExtractionConfig,
) -> RadResult<BTreeMap<String, f64>> {
    if config.profile != "python_original93_v1" {
        return Err(invalid(
            "Planar extraction requires the python_original93_v1 measurement set.",
        ));
    }
    image.geometry.require_orthogonal()?;
    let mut values = extract_families_view_impl(
        image.into(),
        mask,
        None,
        label,
        config,
        &STATISTICS_FAMILIES,
        false,
        super::MeasurementGrid::Planar,
    )?;
    if image.geometry.ndim == 2 {
        insert_family(&mut values, "shape2D", shape_2d(mask, label)?);
    }
    Ok(values)
}

fn shape_2d(mask: &MaskVolume, label: u32) -> RadResult<Vec<(&'static str, f64)>> {
    let [width, height, _] = mask.geometry.shape;
    let [dx, dy, dz] = mask.geometry.spacing_mm()?;
    let pixel = dx * dy;
    let half_diagonal = dx.hypot(dy) / 2.;
    let mut area = 0.;
    let mut perimeter = 0.;
    let mut vertices = Vec::new();
    let mut count = 0.;
    let (mut mx, mut my) = (0., 0.);
    let (mut xx, mut xy, mut yy) = (0., 0., 0.);
    // One virtual background layer closes contours touching the image edge.
    // Midpoints use doubled pixel coordinates so hull orientation is exact.
    let foreground = |x: usize, y: usize| {
        x > 0 && x <= width && y > 0 && y <= height && mask.labels[x - 1 + width * (y - 1)] == label
    };
    for y in 0..=height {
        for x in 0..=width {
            let tl = foreground(x, y);
            let tr = foreground(x + 1, y);
            let bl = foreground(x, y + 1);
            let br = foreground(x + 1, y + 1);
            let n = u8::from(tl) + u8::from(tr) + u8::from(bl) + u8::from(br);
            if n == 0 {
                continue;
            }
            let ix = (x as i64) * 2;
            let iy = (y as i64) * 2;
            if tl {
                count += 1.;
                let (px, py) = (x as f64 * dx, y as f64 * dy);
                let (sx, sy) = (px - mx, py - my);
                mx += sx / count;
                my += sy / count;
                xx += sx * (px - mx);
                xy += sx * (py - my);
                yy += sy * (py - my);
            }
            if tl != tr {
                vertices.push([ix + 1, iy, 0]);
            }
            if tl != bl {
                vertices.push([ix, iy + 1, 0]);
            }
            let (fraction, length) = match n {
                1 => (0.125, half_diagonal),
                2 if tl == br => (0.25, 2. * half_diagonal),
                2 if tl == tr => (0.5, dx),
                2 => (0.5, dy),
                3 => (0.875, half_diagonal),
                4 => (1., 0.),
                _ => unreachable!(),
            };
            area += fraction * pixel;
            perimeter += length;
        }
    }
    let hull = mesh::planar_hull(&mut vertices, 2);
    let diameter = mesh::diameter(&hull, Vector3::new(dx, dy, dz));
    let difference = (xx - yy).hypot(2. * xy);
    let major = ((xx + yy + difference) / (2. * count)).sqrt();
    let minor = ((xx + yy - difference).max(0.) / (2. * count)).sqrt();
    if !area.is_finite() || !perimeter.is_finite() || area <= 0. || perimeter <= 0. {
        return Err(invalid(
            "Invalid contour area or length; check physical spacing.",
        ));
    }
    Ok(vec![
        ("MeshSurface", area),
        ("PixelSurface", count * pixel),
        ("Perimeter", perimeter),
        ("PerimeterSurfaceRatio", perimeter / area),
        (
            "Sphericity",
            2. * (std::f64::consts::PI * area).sqrt() / perimeter,
        ),
        ("MaximumDiameter", diameter),
        ("MajorAxisLength", 4. * major),
        ("MinorAxisLength", 4. * minor),
        ("Elongation", minor / major),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contracts::{Discretization, Geometry, SpatialUnit, TextureAggregation};

    fn sample(
        dims: [usize; 3],
        ndim: u8,
        values: Vec<f64>,
        labels: Vec<u32>,
    ) -> (ImageVolume, MaskVolume, ExtractionConfig) {
        let geometry = Geometry {
            shape: dims,
            ndim,
            affine: [
                [1., 0., 0., 0.],
                [0., 2., 0., 0.],
                [0., 0., 5., 0.],
                [0., 0., 0., 1.],
            ],
            unit: SpatialUnit::Millimeter,
            diagnostics: vec![],
        };
        let config = ExtractionConfig {
            profile: "python_original93_v1".into(),
            discretization: Discretization::FixedWidth { width: 1. },
            aggregation: TextureAggregation::DirectionMean,
            gldm_alpha: 0,
            voxel_array_shift: 0.,
        };
        (
            ImageVolume {
                geometry: geometry.clone(),
                values,
            },
            MaskVolume { geometry, labels },
            config,
        )
    }

    #[test]
    fn rectangle_contour_lies_on_half_pixel_edges() {
        let (image, mask, config) = sample([4, 3, 1], 2, vec![1.; 12], vec![1; 12]);
        let table = extract_planar(&image, &mask, 1, &config).unwrap();
        assert_eq!(table.len(), 102);
        assert_eq!(table["original_shape2D_PixelSurface"], 24.);
        assert_eq!(table["original_shape2D_MeshSurface"], 23.);
        assert!((table["original_shape2D_Perimeter"] - (14. + 2. * 5f64.sqrt())).abs() < 1e-12);
        assert!((table["original_shape2D_MaximumDiameter"] - 45f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn in_plane_pairs_never_cross_slice_boundaries() {
        let (image, mask, mut config) = sample(
            [3, 3, 2],
            3,
            [vec![0.; 9], vec![2.; 9]].concat(),
            vec![1; 18],
        );
        for mode in [
            TextureAggregation::DirectionMean,
            TextureAggregation::MergeMatrices,
        ] {
            config.aggregation = mode;
            let table = extract_planar(&image, &mask, 1, &config).unwrap();
            assert_eq!(table.len(), 93);
            assert_eq!(table["original_glcm_Contrast"], 0.);
            assert_eq!(table["original_firstorder_Mean"], 1.);
            assert_eq!(table["original_glszm_LargeAreaEmphasis"], 81.);
            assert!(
                super::super::extract(&image, &mask, None, 1, &config).unwrap()
                    ["original_glcm_Contrast"]
                    > 0.
            );
        }
    }
}
