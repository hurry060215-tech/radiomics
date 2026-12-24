//! Owned WSI buffers. Only identifiers, configuration and record metadata use JSON.
//! A NumPy borrow is always copied while attached; no Python-backed slice survives
//! detachment, even for non-writeable views of externally mutable arrays.
use crate::native_error;
use numpy::{
    ndarray::{Array2, Dimension},
    Element, IntoPyArray, PyArray2, PyReadonlyArray, PyReadonlyArray2, PyUntypedArrayMethods,
};
use ov_radiomics_core::{
    contracts::{NumericBuffer, TileRecord, TileTable},
    errors::{ErrorCode, RadResult, RadiomicsError},
    pathology_aggregate, wsidata_contract,
};
use pyo3::{exceptions::PyValueError, prelude::*};
use serde::Serialize;
use std::collections::BTreeMap;

mod aggregate;
mod overlay;
mod raster;
pub use aggregate::pathology_aggregate_typed;
pub use overlay::pathology_overlay_typed;
pub use raster::{
    pathology_masks_typed, pathology_patch_typed, pathology_raster_typed, pathology_tiles_typed,
};

fn invalid(message: &str) -> RadiomicsError {
    RadiomicsError::new(ErrorCode::InvalidInput, message)
}

fn snapshot<T: Element + Copy, D: Dimension>(input: PyReadonlyArray<'_, T, D>) -> PyResult<Vec<T>> {
    if !input.is_c_contiguous() || !input.is_aligned() {
        return Err(PyValueError::new_err(
            "WSI input must be aligned and C-contiguous.",
        ));
    }
    Ok(input
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .to_vec())
}

fn array2<T: Element>(
    py: Python<'_>,
    shape: (usize, usize),
    data: Vec<T>,
) -> PyResult<Bound<'_, PyArray2<T>>> {
    Array2::from_shape_vec(shape, data)
        .map(|array| array.into_pyarray(py))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

struct Matrix {
    rows: usize,
    cols: usize,
    values: Vec<f64>,
}

impl Matrix {
    fn capture(array: PyReadonlyArray2<'_, f64>) -> PyResult<Self> {
        Ok(Self {
            rows: array.shape()[0],
            cols: array.shape()[1],
            values: snapshot(array)?,
        })
    }

    fn embedding(mut self) -> RadResult<NumericBuffer> {
        let mut missing = Vec::with_capacity(self.values.len());
        for x in &mut self.values {
            if x.is_infinite() {
                return Err(invalid("Embedding values contain infinity."));
            }
            missing.push(x.is_nan());
            if x.is_nan() {
                *x = 0.0;
            }
        }
        Ok(NumericBuffer {
            rows: self.rows,
            cols: self.cols,
            values: self.values,
            missing,
        })
    }
}

/// Shared immutable snapshot of validated geometry, hierarchy and aligned matrix.
#[pyclass(frozen, module = "ov_radiomics._native")]
pub struct NativeTiles(TileTable);

#[derive(Serialize)]
struct Header<'a> {
    tiles: &'a [TileRecord],
    feature_names: &'a [String],
    slide_status: &'a BTreeMap<String, String>,
    slide_patients: &'a BTreeMap<String, String>,
}
impl NativeTiles {
    fn header(&self) -> Header<'_> {
        Header {
            tiles: &self.0.tiles,
            feature_names: &self.0.feature_names,
            slide_status: &self.0.slide_status,
            slide_patients: &self.0.slide_patients,
        }
    }
}

type TableArrays<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<bool>>);
#[pymethods]
impl NativeTiles {
    fn __len__(&self) -> usize {
        self.0.tiles.len()
    }

    fn metadata(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| serde_json::to_string(&self.header()))
            .map_err(|e| native_error(e.into()))
    }

    fn arrays<'py>(&self, py: Python<'py>) -> PyResult<Option<TableArrays<'py>>> {
        let Some(data) = py.detach(|| self.0.features.clone()) else {
            return Ok(None);
        };
        let shape = (data.rows, data.cols);
        Ok(Some((
            array2(py, shape, data.values)?,
            array2(py, shape, data.missing)?,
        )))
    }
}

#[pyfunction]
#[pyo3(signature=(metadata, values=None, missing=None))]
pub fn validate_tile_table_typed(
    py: Python<'_>,
    metadata: String,
    values: Option<PyReadonlyArray2<'_, f64>>,
    missing: Option<PyReadonlyArray2<'_, bool>>,
) -> PyResult<NativeTiles> {
    let buffer = match (values, missing) {
        (None, None) => None,
        (Some(values), Some(missing)) if values.shape() == missing.shape() => Some(NumericBuffer {
            rows: values.shape()[0],
            cols: values.shape()[1],
            values: snapshot(values)?,
            missing: snapshot(missing)?,
        }),
        _ => {
            return Err(PyValueError::new_err(
                "Tile values and missing flags require the same shape.",
            ))
        }
    };
    py.detach(move || {
        let mut table: TileTable = serde_json::from_str(&metadata)?;
        if let Some(buffer) = buffer {
            if table.features.is_some() {
                return Err(invalid("A tile feature buffer was supplied twice."));
            }
            table.features = Some(buffer);
        }
        table.validate()?;
        Ok(NativeTiles(table))
    })
    .map_err(native_error)
}

#[pyfunction]
pub fn align_tile_embeddings_typed(
    py: Python<'_>,
    tiles: &NativeTiles,
    ids: Vec<String>,
    values: PyReadonlyArray2<'_, f64>,
    names: Vec<String>,
) -> PyResult<NativeTiles> {
    let matrix = Matrix::capture(values)?;
    py.detach(move || {
        let buffer = matrix.embedding()?;
        pathology_aggregate::align_embeddings(&tiles.0, &ids, &buffer, &names).map(NativeTiles)
    })
    .map_err(native_error)
}

#[pyfunction]
pub fn from_wsidata_typed(
    py: Python<'_>,
    payload: String,
    values: PyReadonlyArray2<'_, f64>,
) -> PyResult<(NativeTiles, String)> {
    let matrix = Matrix::capture(values)?;
    py.detach(move || {
        let input = serde_json::from_str(&payload)?;
        let adapted = wsidata_contract::adapt(&input, &matrix.embedding()?)?;
        Ok((
            NativeTiles(adapted.table),
            serde_json::to_string(&adapted.provenance)?,
        ))
    })
    .map_err(native_error)
}
