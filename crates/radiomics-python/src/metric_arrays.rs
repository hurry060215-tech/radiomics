//! Typed probability vectors and curves. The same core kernels service the
//! sequence-compatible scalar functions and the JSON gateway.
use crate::{input_error, native_error};
use numpy::{
    ndarray::{Array2, Dimension},
    Element, IntoPyArray, PyReadonlyArray, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use ov_radiomics_core::{self as core, evaluation as eval};
use pyo3::{conversion::FromPyObjectOwned, exceptions::PyValueError, prelude::*, types::PyDict};

/// Take exactly one snapshot in logical C order. A NumPy view may have negative,
/// zero or non-unit strides. Nothing referencing its backing buffer is detached.
fn snapshot<T: Element + Copy, D: Dimension>(data: PyReadonlyArray<'_, T, D>) -> PyResult<Vec<T>> {
    if !data.is_aligned() {
        return Err(PyValueError::new_err(
            "Metric arrays require aligned storage.",
        ));
    }
    if data.is_c_contiguous() {
        return data
            .as_slice()
            .map(<[T]>::to_vec)
            .map_err(|e| PyValueError::new_err(e.to_string()));
    }
    Ok(data.as_array().iter().copied().collect())
}

/// Keep the six original call signatures, including Python lists, tuples,
/// and other previously accepted sequences. A matching ndarray bypasses
/// scalar Python iteration.
fn sequence<'py, T: Element + Copy + FromPyObjectOwned<'py>>(
    arg: &Bound<'py, PyAny>,
) -> PyResult<Vec<T>> {
    if let Ok(array) = arg.extract::<PyReadonlyArray1<'py, T>>() {
        if array.is_aligned() {
            return snapshot(array);
        }
    }
    arg.extract::<Vec<T>>()
}

#[pyfunction]
pub fn auc(py: Python<'_>, y: &Bound<'_, PyAny>, scores: &Bound<'_, PyAny>) -> PyResult<f64> {
    let (y, p) = (sequence(y)?, sequence(scores)?);
    py.detach(|| core::auc(&y, &p)).map_err(input_error)
}

#[pyfunction]
pub fn binary_summary(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    scores: &Bound<'_, PyAny>,
    threshold: f64,
) -> PyResult<(f64, u64, u64, u64, u64, f64)> {
    let (y, p) = (sequence(y)?, sequence(scores)?);
    let s = py
        .detach(|| core::binary_summary(&y, &p, threshold))
        .map_err(input_error)?;
    Ok((s.auc, s.tn, s.fp, s.fn_count, s.tp, s.brier))
}

#[pyfunction]
pub fn delong_summary(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    scores: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64)> {
    let (y, p) = (sequence(y)?, sequence(scores)?);
    py.detach(|| core::delong_summary(&y, &p))
        .map_err(input_error)
}

#[pyfunction]
pub fn paired_delong_summary(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64, f64)> {
    let (y, a, b) = (sequence(y)?, sequence(a)?, sequence(b)?);
    py.detach(|| core::paired_delong_summary(&y, &a, &b))
        .map_err(input_error)
}

#[pyfunction]
pub fn net_benefit(
    py: Python<'_>,
    y: &Bound<'_, PyAny>,
    scores: &Bound<'_, PyAny>,
    thresholds: &Bound<'_, PyAny>,
) -> PyResult<Vec<f64>> {
    let (y, p, thresholds) = (sequence(y)?, sequence(scores)?, sequence(thresholds)?);
    py.detach(|| core::net_benefit(&y, &p, &thresholds))
        .map_err(input_error)
}

#[pyfunction]
pub fn hl_statistic(
    py: Python<'_>,
    counts: &Bound<'_, PyAny>,
    observed: &Bound<'_, PyAny>,
    expected: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let (counts, observed, expected) =
        (sequence(counts)?, sequence(observed)?, sequence(expected)?);
    py.detach(|| core::hl_statistic(&counts, &observed, &expected))
        .map_err(input_error)
}

macro_rules! fields {
    ($py:expr, $source:ident, $($name:ident),+ $(,)?) => {{
        let result = PyDict::new($py);
        $(result.set_item(stringify!($name), $source.$name)?;)+
        result
    }};
}

/// Optional confidence alone selects DeLong. A (replicates, seed) pair instead
/// selects the core's existing stratified legacy bootstrap.
#[pyfunction]
#[pyo3(signature = (y, scores, threshold=0.5, confidence=None, bootstrap=None))]
pub fn binary_report_typed<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'_, u8>,
    scores: PyReadonlyArray1<'_, f64>,
    threshold: f64,
    confidence: Option<f64>,
    bootstrap: Option<(usize, u32)>,
) -> PyResult<Bound<'py, PyDict>> {
    let (y, p) = (snapshot(y)?, snapshot(scores)?);
    let (report, low, high) = py
        .detach(|| -> core::errors::RadResult<_> {
            let result = eval::binary_metrics(&y, &p, threshold)?;
            let (low, high) = match (confidence, bootstrap) {
                (None, None) => (f64::NAN, f64::NAN),
                (Some(level), None) => {
                    let ci = eval::delong_interval(&y, &p, level)?;
                    (ci.low, ci.high)
                }
                (Some(level), Some((draws, seed))) => {
                    let ci = eval::bootstrap_binary_seeded(&y, &p, draws, seed, level)?;
                    (ci.low, ci.high)
                }
                (None, Some(_)) => {
                    return Err(core::errors::RadiomicsError::new(
                        core::errors::ErrorCode::InvalidInput,
                        "Bootstrap requires a confidence level.",
                    ))
                }
            };
            Ok((result, low, high))
        })
        .map_err(native_error)?;
    let result = fields!(
        py,
        report,
        n,
        positive_n,
        threshold,
        accuracy,
        auc,
        sensitivity,
        specificity,
        precision,
        recall,
        f1,
        brier,
        log_loss_eps1e15,
        average_precision,
        pr_auc_trapezoidal
    );
    result.set_item("ci_low", low)?;
    result.set_item("ci_high", high)?;
    // Preserve the serialized float states in stored reports. The public
    // binary_metrics Series converts both forms back to floating-point values.
    for (key, value) in [("ppv", report.ppv), ("npv", report.npv)] {
        if value.is_nan() {
            result.set_item(key, "NaN")?;
        } else {
            result.set_item(key, value)?;
        }
    }
    let confusion = report.confusion;
    result.set_item("confusion", fields!(py, confusion, size, counts))?;
    let mut classes = Vec::with_capacity(report.per_class.len());
    for class in report.per_class {
        classes.push(fields!(
            py,
            class,
            class_index,
            support,
            precision,
            recall,
            f1,
            specificity
        ));
    }
    result.set_item("per_class", classes)?;
    Ok(result)
}

#[pyfunction]
pub fn paired_delong_typed<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'_, u8>,
    a: PyReadonlyArray1<'_, f64>,
    b: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let (y, a, b) = (snapshot(y)?, snapshot(a)?, snapshot(b)?);
    let test = py
        .detach(|| eval::paired_delong(&y, &a, &b))
        .map_err(native_error)?;
    Ok(fields!(
        py, test, auc_a, auc_b, difference, variance, z, p_value
    ))
}

/// Input scores and returned benefits are both model-major matrices.
#[pyfunction]
pub fn decision_curves_typed<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'_, u8>,
    scores: PyReadonlyArray2<'_, f64>,
    thresholds: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let (models, samples) = (scores.shape()[0], scores.shape()[1]);
    let (y, scores, thresholds) = (snapshot(y)?, snapshot(scores)?, snapshot(thresholds)?);
    let (benefits, all, none) = py
        .detach(|| -> core::errors::RadResult<_> {
            if models == 0 || samples == 0 || samples != y.len() {
                return Err(core::errors::RadiomicsError::new(
                    core::errors::ErrorCode::Alignment,
                    "Expected a nonempty model-by-sample matrix matching the labels.",
                ));
            }
            let first = eval::decision_curve(&y, &scores[..samples], &thresholds)?;
            let mut values = first.model_net_benefit;
            for row in scores[samples..].chunks_exact(samples) {
                values.extend(core::net_benefit(&y, row, &thresholds).map_err(|e| {
                    core::errors::RadiomicsError::new(
                        core::errors::ErrorCode::InvalidInput,
                        e.to_string(),
                    )
                })?);
            }
            Ok((values, first.treat_all, first.treat_none))
        })
        .map_err(native_error)?;
    let matrix = Array2::from_shape_vec((models, thresholds.len()), benefits)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let result = PyDict::new(py);
    result.set_item("model_net_benefit", matrix.into_pyarray(py))?;
    result.set_item("treat_all", all.into_pyarray(py))?;
    result.set_item("treat_none", none.into_pyarray(py))?;
    Ok(result)
}

macro_rules! buffers {
    ($py:expr, $result:ident, $source:ident, $($name:ident),+ $(,)?) => {
        $($result.set_item(stringify!($name), $source.$name.into_pyarray($py))?;)+
    };
}

#[pyfunction]
pub fn roc_curve_typed<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'_, u8>,
    scores: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let (y, p) = (snapshot(y)?, snapshot(scores)?);
    let curve = py
        .detach(|| eval::roc_curve(&y, &p))
        .map_err(native_error)?;
    let result = PyDict::new(py);
    buffers!(
        py,
        result,
        curve,
        false_positive_rate,
        true_positive_rate,
        thresholds
    );
    Ok(result)
}

#[pyfunction]
pub fn precision_recall_curve_typed<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'_, u8>,
    scores: PyReadonlyArray1<'_, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let (y, p) = (snapshot(y)?, snapshot(scores)?);
    let curve = py
        .detach(|| eval::precision_recall_curve(&y, &p))
        .map_err(native_error)?;
    let result = fields!(py, curve, average_precision, trapezoidal_auc);
    buffers!(py, result, curve, precision, recall, thresholds);
    Ok(result)
}

#[pyfunction]
pub fn calibration_curve_typed<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'_, u8>,
    scores: PyReadonlyArray1<'_, f64>,
    n_bins: usize,
    strategy: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let strategy_kind = match strategy {
        "uniform" => eval::CalibrationStrategy::Uniform,
        "quantile" => eval::CalibrationStrategy::Quantile,
        _ => {
            return Err(input_error(core::InputError(
                "Calibration strategy must be uniform or quantile.",
            )))
        }
    };
    let (y, p) = (snapshot(y)?, snapshot(scores)?);
    let curve = py
        .detach(|| eval::calibration_curve(&y, &p, n_bins, strategy_kind))
        .map_err(native_error)?;
    let result = fields!(py, curve, n_bins);
    result.set_item("strategy", strategy)?;
    buffers!(
        py,
        result,
        curve,
        edges,
        bin_membership,
        bin_counts,
        nonempty_bins,
        fraction_positive,
        mean_predicted
    );
    Ok(result)
}

#[pyfunction]
pub fn hosmer_lemeshow_typed<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'_, u8>,
    scores: PyReadonlyArray1<'_, f64>,
    n_bins: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let (y, p) = (snapshot(y)?, snapshot(scores)?);
    let hl = py
        .detach(|| eval::hosmer_lemeshow(&y, &p, n_bins))
        .map_err(native_error)?;
    let result = fields!(py, hl, statistic, df, p_value, requested_bins);
    buffers!(py, result, hl, quantile_edges, bin_membership);
    let mut table = Vec::with_capacity(hl.table.len());
    for row in hl.table {
        table.push(fields!(
            py,
            row,
            lower,
            upper,
            include_lowest,
            n,
            observed,
            expected
        ));
    }
    result.set_item("table", table)?;
    Ok(result)
}
