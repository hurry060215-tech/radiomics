//! Matrix-bearing calls share the versioned JSON gateway's parser and core kernels.
//! JSON carries the schema, column names, row identities and fit configuration.
//! Array coordinates are explicit. In multi-view calls we bind by view name,
//! never by iteration order, even when two studies have identical dimensions.
use crate::gateway::{decode, dispatch, encoded, selector_transform, Request};
use crate::native_error;
use numpy::{
    ndarray::Array2, Element, IntoPyArray, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods,
};
use ov_radiomics_core::{
    contracts::NumericBuffer,
    errors::{ErrorCode, RadResult, RadiomicsError},
    learning::{fit_fusion, train, FusionConfig, FusionInput, TrainingResult},
};
use pyo3::prelude::*;
use std::{collections::BTreeMap, sync::Arc};

type Input<'py> = (
    String,
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray2<'py, bool>,
);
type Arrays<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<bool>>);
type Output<'py> = (String, Option<Arrays<'py>>, Option<TrainingSnapshot>);
type Buffers = BTreeMap<String, NumericBuffer>;

fn invalid(message: &str) -> RadiomicsError {
    RadiomicsError::new(ErrorCode::InvalidInput, message)
}

fn snapshot<T: Element + Copy>(array: PyReadonlyArray2<'_, T>) -> PyResult<Vec<T>> {
    if !array.is_c_contiguous() || !array.is_aligned() {
        return Err(native_error(invalid(
            "Matrix buffers require aligned C-contiguous storage.",
        )));
    }
    array
        .as_slice()
        .map(<[T]>::to_vec)
        .map_err(|e| native_error(invalid(&e.to_string())))
}

fn capture(inputs: Vec<Input<'_>>) -> PyResult<Buffers> {
    let mut buffers = Buffers::new();
    for (name, values, missing) in inputs {
        if values.shape() != missing.shape() {
            return Err(native_error(invalid(
                "Matrix and missing flag shapes differ.",
            )));
        }
        let data = NumericBuffer {
            rows: values.shape()[0],
            cols: values.shape()[1],
            values: snapshot(values)?,
            missing: snapshot(missing)?,
        };
        if buffers.insert(name, data).is_some() {
            return Err(native_error(invalid("Duplicate matrix name.")));
        }
    }
    Ok(buffers)
}

fn bind(request: &mut Request, mut buffers: Buffers) -> RadResult<()> {
    let mut attach = |name: &str, slot: &mut NumericBuffer| -> RadResult<()> {
        let buffer = buffers
            .remove(name)
            .ok_or_else(|| invalid("Missing named matrix."))?;
        if !slot.values.is_empty() || !slot.missing.is_empty() {
            return Err(invalid(
                "A matrix must not be supplied through both transports.",
            ));
        }
        if (slot.rows, slot.cols) != (buffer.rows, buffer.cols) {
            return Err(RadiomicsError::new(
                ErrorCode::Alignment,
                "Matrix shape differs from the declared dimensions.",
            ));
        }
        buffer.validate()?;
        *slot = buffer;
        Ok(())
    };
    match request {
        Request::Train { study, .. } | Request::PredictPipeline { study, .. } => {
            attach("study", &mut study.features.numeric)?;
        }
        Request::PredictFusion { studies, .. } | Request::PredictInference { studies, .. } => {
            for (name, study) in studies {
                attach(name, &mut study.features.numeric)?;
            }
        }
        Request::PredictMatrix { features, .. } => attach("features", &mut features.numeric)?,
        Request::PreprocessFit { data, .. }
        | Request::PreprocessTransform { data, .. }
        | Request::SelectorFit { data, .. }
        | Request::SelectorTransform { data, .. }
        | Request::Baseline { data, .. }
        | Request::ClinicalLogistic { data, .. } => attach("data", &mut data.numeric)?,
        Request::FitPredict {
            data, evaluation, ..
        } => {
            attach("data", data)?;
            attach("evaluation", evaluation)?;
        }
        Request::CombatFit { data, design, .. }
        | Request::CombatTransform { data, design, .. }
        | Request::CombatExtend { data, design, .. } => {
            attach("data", data)?;
            attach("design", design)?;
        }
        Request::PredictFitted { data, .. }
        | Request::LassoPath { data, .. }
        | Request::RankFeatures { data, .. }
        | Request::HabitatFit { data, .. }
        | Request::HabitatPredict { data, .. }
        | Request::Icc { data, .. } => attach("data", data)?,
        _ => return Err(invalid("This operation has no typed matrix input.")),
    }
    if !buffers.is_empty() {
        return Err(invalid("Unexpected named matrix."));
    }
    Ok(())
}

/// Only kept in memory for direct, immutable handoff to the fusion solver.
/// Loading an audit file is a separate entry point with its ordinary validation.
#[pyclass(frozen, module = "ov_radiomics._native")]
pub struct TrainingSnapshot(Arc<TrainingResult>);

enum Response {
    Record(String, Option<TrainingSnapshot>),
    Matrix(NumericBuffer),
}

fn execute(payload: String, buffers: Buffers) -> RadResult<Response> {
    let mut request = decode(&payload)?;
    bind(&mut request, buffers)?;
    match request {
        Request::Train {
            study,
            plan,
            config,
            n_jobs,
        } => {
            let fit = train(&study, &plan, &config, n_jobs)?;
            Ok(Response::Record(
                encoded(&fit)?,
                Some(TrainingSnapshot(Arc::new(fit))),
            ))
        }
        Request::PreprocessTransform { state, data } => {
            Ok(Response::Matrix(state.transform(&data)?))
        }
        Request::SelectorTransform { state, data } => {
            Ok(Response::Matrix(selector_transform(state, data)?))
        }
        Request::CombatTransform {
            data,
            design,
            batch,
            state,
        } => Ok(Response::Matrix(state.transform(&data, &design, &batch)?)),
        request => Ok(Response::Record(dispatch(request)?, None)),
    }
}

fn array<T: Element>(
    py: Python<'_>,
    rows: usize,
    cols: usize,
    values: Vec<T>,
) -> PyResult<Bound<'_, PyArray2<T>>> {
    Array2::from_shape_vec((rows, cols), values)
        .map(|v| v.into_pyarray(py))
        .map_err(|e| native_error(invalid(&e.to_string())))
}

#[pyfunction]
pub fn matrix_request<'py>(
    py: Python<'py>,
    payload: String,
    inputs: Vec<Input<'py>>,
) -> PyResult<Output<'py>> {
    // Copy all borrowed NumPy memory before leaving Python. This is the only
    // point at which the caller's buffers are read.
    let buffers = capture(inputs)?;
    match py
        .detach(move || execute(payload, buffers))
        .map_err(native_error)?
    {
        Response::Record(json, fit) => Ok((json, None, fit)),
        Response::Matrix(m) => {
            let a = array(py, m.rows, m.cols, m.values)?;
            let b = array(py, m.rows, m.cols, m.missing)?;
            Ok((String::new(), Some((a, b)), None))
        }
    }
}

#[pyfunction]
pub fn fit_fusion_typed(
    py: Python<'_>,
    inputs: Vec<(String, PyRef<'_, TrainingSnapshot>, String)>,
    config: String,
) -> PyResult<String> {
    let owned: Vec<_> = inputs
        .into_iter()
        .map(|(name, handle, model)| (name, Arc::clone(&handle.0), model))
        .collect();
    py.detach(move || {
        let config: FusionConfig = serde_json::from_str(&config)?;
        let components: Vec<_> = owned
            .iter()
            .map(|(name, training, model)| FusionInput {
                name,
                training,
                model_name: model,
            })
            .collect();
        encoded(&fit_fusion(&components, &config)?)
    })
    .map_err(native_error)
}
