//! Typed buffers for dense scans and ROI-indexed measurements.
use numpy::{ndarray::Array2, IntoPyArray, PyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use ov_radiomics_core::{
    contracts::{ExtractionConfig, Geometry, ImageVolume, MaskVolume},
    features,
    habitat::local,
};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::collections::BTreeMap;

fn invalid(err: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn volumes(
    image: PyReadonlyArray3<'_, f64>,
    mask: PyReadonlyArray3<'_, u32>,
    geometry: &str,
) -> PyResult<(ImageVolume, MaskVolume)> {
    let geometry: Geometry = serde_json::from_str(geometry).map_err(invalid)?;
    geometry.validate().map_err(crate::native_error)?;
    let [x, y, z] = geometry.shape;
    if image.shape() != [z, y, x]
        || mask.shape() != image.shape()
        || !image.is_c_contiguous()
        || !mask.is_c_contiguous()
    {
        return Err(invalid(
            "Local extraction needs aligned contiguous z,y,x arrays.",
        ));
    }
    Ok((
        ImageVolume {
            geometry: geometry.clone(),
            values: image.as_slice().map_err(invalid)?.to_vec(),
        },
        MaskVolume {
            geometry,
            labels: mask.as_slice().map_err(invalid)?.to_vec(),
        },
    ))
}

#[pyfunction]
pub fn local_maps<'py>(
    py: Python<'py>,
    image: PyReadonlyArray3<'_, f64>,
    mask: PyReadonlyArray3<'_, u32>,
    geometry: &str,
    config: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (image, mask) = volumes(image, mask, geometry)?;
    let cfg: local::LocalConfig = serde_json::from_str(config).map_err(invalid)?;
    let values = py
        .detach(|| local::maps(&image, &mask, &cfg))
        .map_err(crate::native_error)?;
    let width = cfg.features.len() * cfg.radii.len();
    let array = Array2::from_shape_vec((values.len() / width, width), values).map_err(invalid)?;
    Ok(array.into_pyarray(py))
}

#[pyfunction]
pub fn planar_features(
    py: Python<'_>,
    image: PyReadonlyArray3<'_, f64>,
    mask: PyReadonlyArray3<'_, u32>,
    geometry: &str,
    label: u32,
    config: &str,
) -> PyResult<BTreeMap<String, f64>> {
    let (image, mask) = volumes(image, mask, geometry)?;
    let cfg: ExtractionConfig = serde_json::from_str(config).map_err(invalid)?;
    py.detach(|| features::extract_planar(&image, &mask, label, &cfg))
        .map_err(crate::native_error)
}

#[pyfunction]
pub fn habitat_components(
    py: Python<'_>,
    mask: PyReadonlyArray3<'_, u32>,
    connectivity: u8,
) -> PyResult<String> {
    if !mask.is_c_contiguous() {
        return Err(invalid("Use C-contiguous label maps."));
    }
    let xyz = [mask.shape()[2], mask.shape()[1], mask.shape()[0]];
    let labels = mask.as_slice().map_err(invalid)?.to_vec();
    drop(mask);
    let table = py
        .detach(|| local::components(&labels, xyz, connectivity))
        .map_err(crate::native_error)?;
    serde_json::to_string(&table).map_err(invalid)
}
