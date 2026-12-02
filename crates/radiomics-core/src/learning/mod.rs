//! Patient-scoped native learning workflows and portable fitted pipelines.
mod data;
mod fusion;
pub mod inference;
mod input_protocol;
mod io_spec;
mod pipeline;
mod population;
mod training;
pub use data::{Outcome, StudyData};
pub use fusion::{
    aggregate_patient_predictions, fit_fusion, predict_fusion, predict_fusion_tables,
    FittedComponent, FittedFusion, FusionConfig, FusionInput, FusionMethod, FusionOofSource,
    FusionResult,
};
pub use input_protocol::{
    check_input_protocol, compare_protocols, manifest_protocol, merge_protocols, numeric_reference,
    FeatureProtocol, InputProtocol, ProtocolReport,
};
pub use io_spec::{ClinicalJoinKey, FeatureTableManifest, JoinPolicy, StudyTableSpec};
pub use pipeline::{FittedPipeline, PipelineSpec};
pub use training::{
    predict, train, CandidateScore, FitAudit, FoldResult, InnerScore, ModelGrid, ModelRun,
    ScoreUnit, TrainingConfig, TrainingResult, TuningReport,
};

use crate::{
    contracts::PredictionUnit,
    errors::{ErrorCode, RadResult, RadiomicsError},
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// A tile model averages within each slide before averaging the slides of a patient.
fn patient_prediction_subsets<'a, T: Copy>(
    rows: &[T],
    unit: PredictionUnit,
    slide_id: impl Fn(T) -> Option<&'a str>,
) -> RadResult<Vec<Vec<T>>> {
    if unit != PredictionUnit::Tile {
        return Ok(vec![rows.to_vec()]);
    }
    let mut slides = BTreeMap::<&str, Vec<T>>::new();
    for &row in rows {
        let slide =
            slide_id(row).ok_or_else(|| invalid("Tile predictions require slide identity."))?;
        slides.entry(slide).or_default().push(row);
    }
    Ok(slides.into_values().collect())
}

fn patient_prediction_mean<T: Copy>(subsets: &[Vec<T>], value: impl Fn(T) -> f64) -> f64 {
    subsets
        .iter()
        .map(|rows| rows.iter().copied().map(&value).sum::<f64>() / rows.len() as f64)
        .sum::<f64>()
        / subsets.len() as f64
}

fn invalid(message: impl Into<String>) -> RadiomicsError {
    RadiomicsError::new(ErrorCode::InvalidInput, message)
}
fn digest<T: Serialize>(value: &T) -> crate::errors::RadResult<String> {
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(value)?)))
}
