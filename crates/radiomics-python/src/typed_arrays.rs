//! Typed, explicitly owned array boundary. The feature formulas remain in core.
use crate::{
    image_arrays::{optional_mask, Snapshot},
    native_error,
};
use core::contracts::{ExtractionConfig, Geometry, MaskVolume, SampleMetadata};
use core::errors::{ErrorCode, RadResult, RadiomicsError};
use core::features::{default_families, FeatureFamily, ImageView};
use numpy::{
    ndarray::{Array3, ArrayView3},
    IntoPyArray, PyArray3, PyReadonlyArray3, PyUntypedArrayMethods,
};
use ov_radiomics_core as core;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

fn error(value: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(value.to_string())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    metadata: SampleMetadata,
    image_geometry: Geometry,
    mask_geometry: Geometry,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    config: ExtractionConfig,
    roi_label: u32,
    families: Option<Vec<FeatureFamily>>,
    #[serde(default)]
    intensity_mask: Option<MaskVolume>,
    #[serde(default = "one_thread")]
    threads: usize,
}

fn one_thread() -> usize {
    1
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TypedRequest {
    image_geometry: Geometry,
    mask_geometry: Geometry,
    #[serde(flatten)]
    parameters: Parameters,
}

#[derive(Serialize)]
struct ImageSnapshot<'a> {
    geometry: &'a Geometry,
    #[serde(with = "core::statistics::float_vec_state")]
    values: &'a [f64],
}

fn check_shape(shape: &[usize], geometry: &Geometry) -> PyResult<()> {
    geometry.validate().map_err(native_error)?;
    if shape != [geometry.shape[2], geometry.shape[1], geometry.shape[0]] {
        return Err(error(
            "Typed array shape differs from the declared geometry.",
        ));
    }
    Ok(())
}

/// Validate the small header for a detached NumPy volume. Scalar dtype/range
/// is checked at the array boundary; the core has no per-value image checks.
#[pyfunction]
pub fn validate_array_geometry(geometry: &str, shape: Vec<usize>) -> PyResult<String> {
    let geometry: Geometry = serde_json::from_str(geometry).map_err(error)?;
    geometry.validate().map_err(native_error)?;
    if shape.len() != usize::from(geometry.ndim)
        || !shape.iter().rev().eq(geometry.shape[..shape.len()].iter())
    {
        return Err(error(
            "Array shape differs from the declared image geometry.",
        ));
    }
    serde_json::to_string(&geometry).map_err(error)
}

#[pyfunction]
pub fn header_alignment(
    image_geometry: &str,
    mask_geometry: &str,
    max_header_drift_mm: f64,
) -> PyResult<(f64, bool)> {
    let image = serde_json::from_str(image_geometry).map_err(error)?;
    let mask = serde_json::from_str(mask_geometry).map_err(error)?;
    core::imaging::header_alignment(&image, &mask, max_header_drift_mm).map_err(native_error)
}

#[pyfunction]
#[pyo3(signature = (image_buffer, kind, spacing_mm=None))]
pub fn intensity_transform<'py>(
    py: Python<'py>,
    image_buffer: PyReadonlyArray3<'_, f64>,
    kind: &str,
    spacing_mm: Option<[f64; 3]>,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    if !image_buffer.is_c_contiguous() || !image_buffer.is_aligned() {
        return Err(error("Typed arrays require aligned C-contiguous layout."));
    }
    let dims = image_buffer.shape();
    let shape = [dims[0], dims[1], dims[2]];
    // Detach from caller-owned storage before releasing the GIL. Pointwise
    // filters can reuse this allocation for the output ndarray.
    let values = image_buffer.as_slice().map_err(error)?.to_vec();
    drop(image_buffer);
    let result = if kind == "gradient" {
        let spacing = spacing_mm.ok_or_else(|| error("Gradient requires spacing_mm."))?;
        let xyz = [shape[2], shape[1], shape[0]];
        py.detach(|| core::imaging::gradient_magnitude(&values, xyz, spacing))
    } else {
        let transform = serde_json::from_value(serde_json::json!(kind)).map_err(error)?;
        py.detach(|| core::imaging::transform_intensity(values, transform))
    }
    .map_err(native_error)?;
    let output = Array3::from_shape_vec(shape, result).map_err(error)?;
    Ok(output.into_pyarray(py))
}

fn encoded_features(
    image: ImageView<'_>,
    mask: &MaskVolume,
    parameters: Parameters,
) -> RadResult<String> {
    let result = core::features::extract_families_view_with_threads(
        image,
        mask,
        parameters.intensity_mask.as_ref(),
        parameters.roi_label,
        &parameters.config,
        parameters
            .families
            .as_deref()
            .unwrap_or_else(|| default_families(&parameters.config)),
        parameters.threads,
    )?;
    let result: BTreeMap<_, _> = result
        .into_iter()
        .map(|(name, value)| {
            let value = if value.is_nan() {
                serde_json::Value::String("NaN".into())
            } else if value == f64::INFINITY {
                serde_json::Value::String("Inf".into())
            } else if value == f64::NEG_INFINITY {
                serde_json::Value::String("-Inf".into())
            } else {
                serde_json::json!(value)
            };
            (name, value)
        })
        .collect();
    Ok(serde_json::to_string(&result)?)
}

/// Private standalone typed entry: incompatible dtype is rejected by PyO3 and
/// non-C layout by Rust. The Python caller can then choose the original JSON path.
#[pyfunction]
pub fn array_features_typed(
    py: Python<'_>,
    image_buffer: PyReadonlyArray3<'_, f64>,
    mask_buffer: PyReadonlyArray3<'_, u32>,
    config_json: String,
) -> PyResult<String> {
    if !image_buffer.is_c_contiguous() || !mask_buffer.is_c_contiguous() {
        return Err(error("Typed arrays require C-contiguous layout."));
    }
    // Snapshot before detaching, including both mask and intensity buffers.
    let image = Snapshot::capture(image_buffer)?;
    let mask = Snapshot::capture(mask_buffer)?;
    py.detach(move || -> RadResult<String> {
        let request: TypedRequest = serde_json::from_str(&config_json)?;
        let volume = image.image(request.image_geometry)?;
        let labels = mask.mask(request.mask_geometry)?;
        encoded_features((&volume).into(), &labels, request.parameters)
    })
    .map_err(native_error)
}

/// One owned immutable normalization at ImageSample construction. Cloned Python
/// views retain this object, so the Arc storage is valid through every extraction.
#[pyclass(frozen, module = "ov_radiomics._native")]
pub struct OwnedArraySample {
    metadata: SampleMetadata,
    geometry: Geometry,
    values: Arc<[f64]>,
    mask: Arc<MaskVolume>,
}

#[pymethods]
impl OwnedArraySample {
    /// Decode directly to the immutable sample, avoiding full-volume JSON and
    /// Python scalar lists for both input voxels and any mask resampling.
    #[staticmethod]
    fn from_nifti(
        py: Python<'_>,
        metadata_json: &str,
        image_path: String,
        mask_path: String,
        max_header_drift_mm: f64,
    ) -> PyResult<(Self, f64, bool)> {
        let metadata: SampleMetadata = serde_json::from_str(metadata_json).map_err(error)?;
        metadata.validate().map_err(native_error)?;
        py.detach(|| -> RadResult<(Self, f64, bool)> {
            let image = core::imaging::read_nifti(image_path)?;
            let mask = core::imaging::read_mask(mask_path)?;
            let (mask, drift, corrected) =
                core::imaging::align_mask_header(&image.geometry, mask, max_header_drift_mm)?;
            let sample = Self {
                metadata,
                geometry: image.geometry,
                values: Arc::from(image.values),
                mask: Arc::new(mask),
            };
            Ok((sample, drift, corrected))
        })
        .map_err(native_error)
    }

    #[new]
    fn new(
        image_buffer: PyReadonlyArray3<'_, f64>,
        mask_buffer: PyReadonlyArray3<'_, u32>,
        header_json: String,
    ) -> PyResult<Self> {
        if !image_buffer.is_c_contiguous() || !mask_buffer.is_c_contiguous() {
            return Err(error("Typed arrays require C-contiguous layout."));
        }
        let header: Header = serde_json::from_str(&header_json).map_err(error)?;
        header.metadata.validate().map_err(native_error)?;
        check_shape(image_buffer.shape(), &header.image_geometry)?;
        check_shape(mask_buffer.shape(), &header.mask_geometry)?;
        header
            .image_geometry
            .aligned_with(&header.mask_geometry)
            .map_err(native_error)?;
        Ok(Self {
            metadata: header.metadata,
            geometry: header.image_geometry,
            values: Arc::from(image_buffer.as_slice().map_err(error)?),
            mask: Arc::new(MaskVolume {
                geometry: header.mask_geometry,
                labels: mask_buffer.as_slice().map_err(error)?.to_vec(),
            }),
        })
    }

    #[pyo3(signature = (config_json, intensity_buffer=None, intensity_geometry_json=None))]
    fn extract(
        &self,
        py: Python<'_>,
        config_json: String,
        intensity_buffer: Option<PyReadonlyArray3<'_, u32>>,
        intensity_geometry_json: Option<String>,
    ) -> PyResult<String> {
        let extra = intensity_buffer.map(Snapshot::capture).transpose()?;
        py.detach(move || -> RadResult<String> {
            // Legacy serialized masks remain valid. Only small metadata is
            // serialized on the typed path. All parsing runs without the GIL.
            let mut parameters: Parameters = serde_json::from_str(&config_json)?;
            if extra.is_some() || intensity_geometry_json.is_some() {
                if parameters.intensity_mask.is_some() {
                    return Err(RadiomicsError::new(
                        ErrorCode::InvalidInput,
                        "Provide only one intensity mask.",
                    ));
                }
                let geometry = intensity_geometry_json
                    .as_deref()
                    .map(serde_json::from_str)
                    .transpose()?;
                parameters.intensity_mask = optional_mask(extra, geometry)?;
            }
            encoded_features(
                ImageView {
                    geometry: &self.geometry,
                    values: &self.values,
                },
                &self.mask,
                parameters,
            )
        })
        .map_err(native_error)
    }

    fn metadata_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.metadata).map_err(error)
    }

    fn image_geometry_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.geometry).map_err(error)
    }

    fn mask_geometry_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.mask.geometry).map_err(error)
    }

    fn image_json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            serde_json::to_string(&ImageSnapshot {
                geometry: &self.geometry,
                values: &self.values,
            })
        })
        .map_err(error)
    }

    fn mask_json(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| serde_json::to_string(&*self.mask))
            .map_err(error)
    }

    fn image_array<'py>(this: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let owned = this.borrow();
        let shape = owned.geometry.shape;
        let view =
            ArrayView3::from_shape((shape[2], shape[1], shape[0]), &owned.values).map_err(error)?;
        // SAFETY: the immutable Arc cannot reallocate or mutate, and NumPy keeps
        // `this` alive as its base. The returned array is made read-only before
        // it is exposed to Python; it does not own this Rust allocation.
        let array = unsafe { PyArray3::borrow_from_array(&view, this.clone().into_any()) };
        array.call_method1("setflags", (false,))?;
        Ok(array)
    }

    fn mask_array<'py>(this: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray3<u32>>> {
        let owned = this.borrow();
        let shape = owned.mask.geometry.shape;
        let view = ArrayView3::from_shape((shape[2], shape[1], shape[0]), &owned.mask.labels[..])
            .map_err(error)?;
        // SAFETY: as above; the mask Vec lives behind an immutable retained Arc.
        let array = unsafe { PyArray3::borrow_from_array(&view, this.clone().into_any()) };
        array.call_method1("setflags", (false,))?;
        Ok(array)
    }
}
