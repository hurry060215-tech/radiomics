//! Explicit allowlist for sharing logistic inference state without training-patient provenance.
use super::{
    aggregate_patient_predictions, compare_protocols, digest, fusion, invalid, manifest_protocol,
    training, FittedFusion, FittedPipeline, FusionMethod, InputProtocol, Outcome, ProtocolReport,
    StudyData,
};
use crate::{
    bundle::ModelBundle,
    contracts::{unique_nonempty, NumericBuffer, PredictionTable, PredictionUnit, Task},
    errors::RadResult,
    models::{self, FittedModel, ModelPrediction, ModelState},
    preprocessing,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

const FORMAT: &str = "radiomics.external-inference";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NumericInput {
    pub name: String,
    pub median: f64,
    pub center: f64,
    pub scale: f64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CategoricalInput {
    pub name: String,
    pub mode: String,
    pub categories: Vec<String>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceRange {
    pub observed: Option<usize>,
    pub missing: Option<usize>,
    pub min: Option<f64>,
    pub max: Option<f64>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogisticParameters {
    pub coefficients: NumericBuffer,
    pub intercepts: Vec<f64>,
}
impl LogisticParameters {
    fn from_fitted(model: &FittedModel) -> RadResult<Self> {
        match &model.state {
            ModelState::Logistic{coefficients,intercepts,..}=>Ok(Self{coefficients:coefficients.clone(),intercepts:intercepts.clone()}),
            ModelState::Knn{..}=>Err(invalid("KNN retains training rows and outcomes and cannot be exported for external inference.")),
            _=>Err(invalid("External inference export currently supports fitted Logistic models.")),
        }
    }
    fn validate(&self, width: usize, classes: &[String]) -> RadResult<()> {
        let c = &self.coefficients;
        c.validate()?;
        let rows = if classes.len() == 2 { 1 } else { classes.len() };
        if width == 0
            || c.rows != rows
            || c.cols != width
            || c.missing.iter().any(|&m| m)
            || self.intercepts.len() != rows
            || self.intercepts.iter().any(|v| !v.is_finite())
        {
            return Err(invalid(
                "External logistic state has invalid dimensions or missing/nonfinite coefficients.",
            ));
        }
        Ok(())
    }
    fn predict(&self, classes: &[String], x: &NumericBuffer) -> RadResult<ModelPrediction> {
        self.validate(x.cols, classes)?;
        models::logistic_prediction(classes, &self.coefficients, &self.intercepts, x)
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pipeline {
    pub numeric: Vec<NumericInput>,
    pub categorical: Vec<CategoricalInput>,
    pub selected_features: Vec<String>,
    pub fit_unit: PredictionUnit,
    pub logistic: LogisticParameters,
    pub input_protocol: Option<InputProtocol>,
    pub numeric_reference: BTreeMap<String, ReferenceRange>,
}
impl Pipeline {
    fn from_full(full: &ModelBundle<FittedPipeline>) -> RadResult<Self> {
        full.validate()?;
        let fitted = &full.fitted;
        let prep = &fitted.preprocessing;
        let mut reference: BTreeMap<String, ReferenceRange> = full
            .manifest
            .training_configuration
            .get("numeric_training_reference")
            .cloned()
            .map(serde_json::from_value)
            .transpose()?
            .unwrap_or_default();
        // Transfer only raw variables needed by the selected design. Keep the
        // complete training vocabulary for each surviving categorical variable.
        let selected: std::collections::BTreeSet<_> = fitted.selected_features.iter().collect();
        let numeric = prep
            .numeric
            .iter()
            .filter(|col| selected.contains(&col.name));
        let categorical = prep.categorical.iter().filter(|col| {
            col.categories
                .iter()
                .any(|value| selected.contains(&format!("{}={value}", col.name)))
        });
        reference.retain(|name, _| {
            selected.contains(name) && prep.numeric.iter().any(|col| col.name == *name)
        });
        for col in numeric.clone() {
            reference.entry(col.name.clone()).or_insert(ReferenceRange {
                observed: None,
                missing: None,
                min: Some(col.minimum),
                max: Some(col.maximum),
            });
        }
        let required: Vec<_> = numeric
            .clone()
            .map(|s| s.name.clone())
            .chain(categorical.clone().map(|s| s.name.clone()))
            .collect();
        Ok(Self {
            numeric: numeric
                .map(|s| NumericInput {
                    name: s.name.clone(),
                    median: s.median,
                    center: s.center,
                    scale: s.scale,
                })
                .collect(),
            categorical: categorical
                .map(|s| CategoricalInput {
                    name: s.name.clone(),
                    mode: s.mode.clone(),
                    categories: s.categories.clone(),
                })
                .collect(),
            selected_features: fitted.selected_features.clone(),
            fit_unit: fitted.fit_unit,
            logistic: LogisticParameters::from_fitted(&fitted.model)?,
            input_protocol: manifest_protocol(&full.manifest)?.map(|p| p.selected(&required)),
            numeric_reference: reference,
        })
    }
    pub fn required(&self) -> Vec<String> {
        self.numeric
            .iter()
            .map(|s| s.name.clone())
            .chain(self.categorical.iter().map(|s| s.name.clone()))
            .collect()
    }
    fn expanded(&self) -> Vec<String> {
        self.numeric
            .iter()
            .map(|s| s.name.clone())
            .chain(
                self.categorical
                    .iter()
                    .flat_map(|s| s.categories.iter().map(|c| format!("{}={c}", s.name))),
            )
            .collect()
    }
    fn positions(&self) -> RadResult<Vec<usize>> {
        let names = self.expanded();
        unique_nonempty(&names, "Encoded external input names")?;
        self.selected_features
            .iter()
            .map(|name| {
                names
                    .iter()
                    .position(|n| n == name)
                    .ok_or_else(|| invalid(format!("Unknown selected input {name}.")))
            })
            .collect()
    }
    fn validate(&self, classes: &[String]) -> RadResult<()> {
        let required = self.required();
        unique_nonempty(&required, "External input names")?;
        unique_nonempty(&self.selected_features, "Selected external model inputs")?;
        if self.numeric.iter().any(|s| {
            !s.median.is_finite() || !s.center.is_finite() || !s.scale.is_finite() || s.scale <= 0.
        }) {
            return Err(invalid("Invalid external numeric imputation or scale."));
        }
        for c in &self.categorical {
            if c.categories.is_empty()
                || c.categories.windows(2).any(|w| w[0] >= w[1])
                || c.categories.binary_search(&c.mode).is_err()
            {
                return Err(invalid("Invalid external categorical encoding."));
            }
        }
        self.logistic.validate(self.positions()?.len(), classes)?;
        if let Some(p) = &self.input_protocol {
            p.validate()?;
            if p.features.keys().any(|n| !required.contains(n)) {
                return Err(invalid("External protocol contains an unused feature."));
            }
        }
        for (n, r) in &self.numeric_reference {
            if !self.numeric.iter().any(|v| v.name == *n)
                || r.min.is_some() != r.max.is_some()
                || r.observed.is_some_and(|n| (n > 0) != r.min.is_some())
                || r.min > r.max
            {
                return Err(invalid("Invalid external training range."));
            }
        }
        Ok(())
    }
    pub fn report(&self, protocol: Option<&InputProtocol>) -> RadResult<ProtocolReport> {
        compare_protocols(&self.required(), self.input_protocol.as_ref(), protocol)
    }
    fn predict(
        &self,
        study: &StudyData,
        classes: &[String],
        source: &str,
    ) -> RadResult<PredictionTable> {
        self.report(study.input_protocol.as_ref())?
            .require_no_conflicts()?;
        if !matches!(study.outcome, Outcome::Unlabeled)
            || study.cohorts.iter().any(|c| c == "train" || c == "test")
        {
            return Err(invalid("External inference requires unlabeled studies with explicitly named external cohorts."));
        }
        let data = study.canonical()?;
        data.validate_unit(self.fit_unit)?;
        let expanded = self.expanded();
        let x = preprocessing::transform_columns(
            &data.features,
            self.numeric
                .iter()
                .map(|s| (s.name.as_str(), s.median, s.center, s.scale)),
            self.categorical
                .iter()
                .map(|s| (s.name.as_str(), s.mode.as_str(), s.categories.as_slice())),
            expanded.len(),
        )?;
        let x = preprocessing::take_columns(&x, &self.positions()?);
        training::prediction_table(
            &data,
            &self.logistic.predict(classes, &x)?,
            self.fit_unit,
            source,
            None,
        )
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Component {
    pub name: String,
    pub pipeline: Pipeline,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ExternalModel {
    Pipeline {
        pipeline: Box<Pipeline>,
    },
    Fusion {
        components: Vec<Component>,
        weights: Option<Vec<f64>>,
        meta_logistic: Option<LogisticParameters>,
    },
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InferencePackage {
    pub format: String,
    pub schema_version: u32,
    pub task: Task,
    pub classes: Vec<String>,
    pub threshold: Option<f64>,
    pub model: ExternalModel,
}
impl InferencePackage {
    fn new(manifest: &crate::bundle::ModelManifest, model: ExternalModel) -> RadResult<Self> {
        let out = Self {
            format: FORMAT.into(),
            schema_version: 1,
            task: manifest.task,
            classes: manifest.classes.clone(),
            threshold: manifest.threshold,
            model,
        };
        out.validate()?;
        Ok(out)
    }
    pub fn from_pipeline(full: &ModelBundle<FittedPipeline>) -> RadResult<Self> {
        let out = Self::new(
            &full.manifest,
            ExternalModel::Pipeline {
                pipeline: Box::new(Pipeline::from_full(full)?),
            },
        )?;
        let plan: crate::split::SplitPlan =
            serde_json::from_value(full.manifest.training_configuration["split_plan"].clone())?;
        out.check_disclosure(
            plan.sample_patients
                .iter()
                .flat_map(|(s, p)| [s.as_str(), p.as_str()]),
        )?;
        Ok(out)
    }
    pub fn from_fusion(full: &ModelBundle<FittedFusion>) -> RadResult<Self> {
        full.validate()?;
        let f = &full.fitted;
        let components = f
            .components
            .iter()
            .map(|c| {
                Ok(Component {
                    name: c.name.clone(),
                    pipeline: Pipeline::from_full(&c.model)?,
                })
            })
            .collect::<RadResult<Vec<_>>>()?;
        let weights = match &f.config.method {
            FusionMethod::Weighted { weights } => Some(weights.clone()),
            _ => None,
        };
        let meta_logistic = f
            .meta_model
            .as_ref()
            .map(LogisticParameters::from_fitted)
            .transpose()?;
        let out = Self::new(
            &full.manifest,
            ExternalModel::Fusion {
                components,
                weights,
                meta_logistic,
            },
        )?;
        out.check_disclosure(
            f.split_plan
                .sample_patients
                .iter()
                .flat_map(|(s, p)| [s.as_str(), p.as_str()]),
        )?;
        Ok(out)
    }
    fn check_disclosure<'a>(&self, ids: impl Iterator<Item = &'a str>) -> RadResult<()> {
        // Even required measurement/category names can identify a patient if incorrectly configured.
        let forbidden: BTreeSet<_> = ids.collect();
        fn inspect(v: &serde_json::Value, ids: &BTreeSet<&str>) -> bool {
            let unsafe_text = |s: &str| {
                (s.len() >= 4 && ids.contains(s))
                    || ids.iter().any(|id| id.len() >= 8 && s.contains(*id))
                    || s.starts_with('/')
                    || s.starts_with("\\\\")
                    || s.as_bytes().windows(3).any(|v| {
                        v[0].is_ascii_alphabetic() && v[1] == b':' && matches!(v[2], b'/' | b'\\')
                    })
            };
            match v {
                serde_json::Value::String(s) => unsafe_text(s),
                serde_json::Value::Array(a) => a.iter().any(|v| inspect(v, ids)),
                serde_json::Value::Object(o) => {
                    o.iter().any(|(k, v)| unsafe_text(k) || inspect(v, ids))
                }
                _ => false,
            }
        }
        if inspect(&serde_json::to_value(self)?, &forbidden) {
            return Err(invalid("An external measurement name, category or protocol value contains a fitted identity or a local path; review the inputs before sharing."));
        }
        Ok(())
    }
    pub fn validate(&self) -> RadResult<()> {
        if self.format != FORMAT || self.schema_version != 1 {
            return Err(invalid("Unknown external inference format/schema."));
        }
        unique_nonempty(&self.classes, "External class order")?;
        match self.task {
            Task::Binary
                if self.classes.len() == 2
                    && self.threshold.is_some_and(|v| (0.0..=1.0).contains(&v)) => {}
            Task::Multiclass if self.classes.len() >= 3 && self.threshold.is_none() => (),
            _ => {
                return Err(invalid(
                    "External inference task, classes and threshold disagree.",
                ))
            }
        }
        match &self.model {
            ExternalModel::Pipeline { pipeline } => pipeline.validate(&self.classes)?,
            ExternalModel::Fusion {
                components,
                weights,
                meta_logistic,
            } => {
                let names: Vec<_> = components.iter().map(|c| c.name.clone()).collect();
                unique_nonempty(&names, "External fusion components")?;
                if names.len() < 2 {
                    return Err(invalid(
                        "External fusion requires at least two named components.",
                    ));
                }
                for c in components {
                    c.pipeline.validate(&self.classes)?;
                }
                match (weights,meta_logistic){
                    (Some(w),None) if w.len()==names.len() && w.iter().all(|v|v.is_finite()&&*v>=0.) && w.iter().sum::<f64>().is_finite() && w.iter().sum::<f64>()>0.=>(),
                    (None,Some(m))=>m.validate(components.len()*if self.task==Task::Binary{1}else{self.classes.len()},&self.classes)?,
                    _=>return Err(invalid("External fusion requires either valid weights or one fitted logistic combiner.")),
                }
            }
        }
        Ok(())
    }
    pub fn pipelines(&self) -> Vec<(&str, &Pipeline)> {
        match &self.model {
            ExternalModel::Pipeline { pipeline } => vec![("pipeline", pipeline.as_ref())],
            ExternalModel::Fusion { components, .. } => components
                .iter()
                .map(|c| (c.name.as_str(), &c.pipeline))
                .collect(),
        }
    }
    pub fn save(&self, path: &std::path::Path) -> RadResult<()> {
        use std::io::Write;
        self.validate()?;
        let bytes = serde_json::to_vec(self)?;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?;
        if let Err(e) = file.write_all(&bytes).and_then(|()| file.sync_all()) {
            drop(file);
            let _ = std::fs::remove_file(path);
            return Err(e.into());
        }
        Ok(())
    }
    pub fn from_full_value(value: serde_json::Value) -> RadResult<Self> {
        match value
            .pointer("/manifest/training_configuration/model_kind")
            .and_then(|v| v.as_str())
        {
            Some("pipeline") => Self::from_pipeline(&serde_json::from_value(value)?),
            Some("fusion") => Self::from_fusion(&serde_json::from_value(value)?),
            _ => Err(invalid(
                "Export requires a full audited pipeline or fusion .rad model.",
            )),
        }
    }
    pub fn predict(&self, studies: &BTreeMap<String, StudyData>) -> RadResult<PredictionTable> {
        self.validate()?;
        let pipelines = self.pipelines();
        if studies.len() != pipelines.len()
            || pipelines.iter().any(|(n, _)| !studies.contains_key(*n))
        {
            return Err(invalid(
                "External inference study names differ from the fitted components.",
            ));
        }
        let source = format!("external_inference:{}", digest(self)?);
        if let ExternalModel::Pipeline { pipeline } = &self.model {
            return pipeline.predict(&studies["pipeline"], &self.classes, &source);
        }
        let ExternalModel::Fusion {
            components,
            weights,
            meta_logistic,
        } = &self.model
        else {
            unreachable!()
        };
        let mut tables = vec![];
        let mut names = vec![];
        for c in components {
            tables.push(aggregate_patient_predictions(&c.pipeline.predict(
                &studies[&c.name],
                &self.classes,
                &source,
            )?)?);
            names.push(c.name.clone());
        }
        fusion::combine_tables(
            &tables,
            &names,
            weights.as_deref(),
            |x| {
                meta_logistic
                    .as_ref()
                    .ok_or_else(|| invalid("Missing meta model."))?
                    .predict(&self.classes, x)
            },
            &source,
            false,
        )
    }
}
