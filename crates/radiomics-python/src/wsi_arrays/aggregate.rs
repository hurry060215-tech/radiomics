//! Each hierarchy output transports its values exactly once. The public report
//! and both FeatureTable views refer to the same detached, row-major matrices.
use super::{array2, invalid, native_error, NativeTiles};
use numpy::PyArray2;
use ov_radiomics_core::{
    contracts::{FeatureTable, NumericBuffer},
    errors::RadResult,
    pathology_aggregate::{aggregate, HierarchyAggregate, Observed},
};
use pyo3::prelude::*;
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Serialize)]
struct Metadata {
    report: HierarchyAggregate,
    slide_features: FeatureTable,
    patient_features: FeatureTable,
}

struct Summaries {
    values: NumericBuffer,
    observed: Vec<u64>,
    weights: Vec<f64>,
}
type SummaryArrays<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<bool>>,
    Bound<'py, PyArray2<u64>>,
    Bound<'py, PyArray2<f64>>,
);

impl Summaries {
    fn take<'a>(
        table: &mut FeatureTable,
        records: impl Iterator<
            Item = (
                &'a mut BTreeMap<String, Option<f64>>,
                &'a mut BTreeMap<String, Observed>,
            ),
        >,
    ) -> RadResult<Self> {
        let n = table.data.values.len();
        let mut observed = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        for (features, counts) in records {
            for feature in &table.features {
                let entry = counts
                    .get(&feature.name)
                    .ok_or_else(|| invalid("Missing tile summary observation counts."))?;
                observed.push(entry.count as u64);
                weights.push(entry.weight_sum);
            }
            // Numeric summaries are already in the validated feature table.
            features.clear();
            counts.clear();
        }
        if observed.len() != n {
            return Err(invalid("Tile summary and feature-table shapes disagree."));
        }
        Ok(Self {
            values: NumericBuffer {
                rows: table.data.rows,
                cols: table.data.cols,
                values: std::mem::take(&mut table.data.values),
                missing: std::mem::take(&mut table.data.missing),
            },
            observed,
            weights,
        })
    }

    fn arrays(self, py: Python<'_>) -> PyResult<SummaryArrays<'_>> {
        let shape = (self.values.rows, self.values.cols);
        Ok((
            array2(py, shape, self.values.values)?,
            array2(py, shape, self.values.missing)?,
            array2(py, shape, self.observed)?,
            array2(py, shape, self.weights)?,
        ))
    }
}

#[pyfunction]
pub fn pathology_aggregate_typed<'py>(
    py: Python<'py>,
    tiles: &NativeTiles,
    config: String,
) -> PyResult<(String, SummaryArrays<'py>, SummaryArrays<'py>)> {
    let (meta, slides, patients) = py
        .detach(move || {
            let mut report = aggregate(&tiles.0, &serde_json::from_str(&config)?)?;
            let (mut slide_features, mut patient_features) = report.to_feature_tables()?;
            let slides = Summaries::take(
                &mut slide_features,
                report
                    .slides
                    .iter_mut()
                    .map(|s| (&mut s.features, &mut s.observed)),
            )?;
            let patients = Summaries::take(
                &mut patient_features,
                report
                    .patients
                    .iter_mut()
                    .map(|p| (&mut p.features, &mut p.observed)),
            )?;
            let meta = Metadata {
                report,
                slide_features,
                patient_features,
            };
            Ok((serde_json::to_string(&meta)?, slides, patients))
        })
        .map_err(native_error)?;
    Ok((meta, slides.arrays(py)?, patients.arrays(py)?))
}
