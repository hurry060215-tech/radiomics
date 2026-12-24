use super::common::*;
use clap::Args;
use ov_radiomics_core::{
    bundle::ModelBundle,
    errors::RadResult,
    learning::inference::{ExternalModel, InferencePackage},
    learning::{self, FittedFusion, FittedPipeline},
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

#[derive(Debug, Args, Serialize)]
pub struct PredictCommand {
    #[arg(long)]
    pub model: PathBuf,
    /// Pipeline: StudyTableSpec JSON. Fusion: schema-one named component input map.
    #[arg(long)]
    pub data: PathBuf,
    #[arg(long, default_value = "radiomics-predictions")]
    pub output: PathBuf,
    #[arg(long)]
    pub overwrite: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FusionInputs {
    schema_version: u32,
    #[serde(deserialize_with = "unique_paths")]
    components: BTreeMap<String, PathBuf>,
}
fn unique_paths<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, PathBuf>, D::Error> {
    struct Visitor;
    impl<'de> serde::de::Visitor<'de> for Visitor {
        type Value = BTreeMap<String, PathBuf>;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("unique component names mapped to StudyTableSpec JSON paths")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(
            self,
            mut map: M,
        ) -> Result<Self::Value, M::Error> {
            let mut values = BTreeMap::new();
            while let Some((name, path)) = map.next_entry::<String, PathBuf>()? {
                if name.trim().is_empty() || values.insert(name, path).is_some() {
                    return Err(serde::de::Error::custom(
                        "Fusion component names must be nonempty and unique.",
                    ));
                }
            }
            Ok(values)
        }
    }
    deserializer.deserialize_map(Visitor)
}

#[derive(Debug, Args, Serialize)]
pub struct ExportInferenceCommand {
    #[arg(long)]
    pub model: PathBuf,
    #[arg(long)]
    pub output: PathBuf,
}
pub fn export_inference(args: ExportInferenceCommand) -> RadResult<u8> {
    let model = InferencePackage::from_full_value(read_json(&args.model)?)?;
    model.save(&args.output)?;
    println!(
        "{}",
        json!({"status":"complete","schema_version":model.schema_version,"output":args.output})
    );
    Ok(0)
}
enum Model {
    Pipeline(Box<ModelBundle<FittedPipeline>>),
    Fusion(Box<ModelBundle<FittedFusion>>),
    External(Box<InferencePackage>),
}
pub fn predict(args: PredictCommand) -> RadResult<u8> {
    let raw: serde_json::Value = read_json(&args.model)?;
    let model = if raw.get("format").and_then(|v| v.as_str())
        == Some("radiomics.external-inference")
    {
        let p: InferencePackage = serde_json::from_value(raw)?;
        p.validate()?;
        Model::External(Box::new(p))
    } else {
        match raw.pointer("/manifest/training_configuration/model_kind").and_then(|v|v.as_str()){
            Some("pipeline")=>{let p:ModelBundle<FittedPipeline>=serde_json::from_value(raw)?;p.validate()?;Model::Pipeline(Box::new(p))},
            Some("fusion")=>{let p:ModelBundle<FittedFusion>=serde_json::from_value(raw)?;p.validate()?;Model::Fusion(Box::new(p))},
            _=>return Err(schema("Unknown model_kind; expected an audited pipeline/fusion or external inference package.")),
        }
    };
    let (task, threshold, version, kind) = match &model {
        Model::Pipeline(p) => (
            p.manifest.task,
            p.manifest.threshold,
            p.manifest.schema_version,
            "pipeline",
        ),
        Model::Fusion(p) => (
            p.manifest.task,
            p.manifest.threshold,
            p.manifest.schema_version,
            "fusion",
        ),
        Model::External(p) => (
            p.task,
            p.threshold,
            p.schema_version,
            match p.model {
                ExternalModel::Pipeline { .. } => "external_pipeline",
                ExternalModel::Fusion { .. } => "external_fusion",
            },
        ),
    };
    let output = Output::preflight(
        &args.output,
        args.overwrite,
        [
            "predictions.json",
            "predictions.csv",
            "load_report.json",
            "prediction_metadata.json",
            "input_protocol_report.json",
        ]
        .map(PathBuf::from),
    )?;
    let expected: Option<BTreeSet<String>> = match &model {
        Model::Fusion(m) => Some(m.fitted.components.iter().map(|c| c.name.clone()).collect()),
        Model::External(m) if matches!(m.model, ExternalModel::Fusion { .. }) => {
            Some(m.pipelines().iter().map(|(n, _)| n.to_string()).collect())
        }
        _ => None,
    };
    let paths = if let Some(expected) = expected {
        let inputs: FusionInputs = read_json(&args.data)?;
        if inputs.schema_version != 1
            || inputs.components.keys().cloned().collect::<BTreeSet<_>>() != expected
        {
            return Err(schema(
                "Fusion input schema and names must exactly match the fitted named components.",
            ));
        }
        inputs
            .components
            .into_iter()
            .map(|(n, path)| (n, resolve(parent(&args.data), &path)))
            .collect()
    } else {
        BTreeMap::from([("pipeline".into(), args.data.clone())])
    };
    let mut studies = BTreeMap::new();
    let mut reports = BTreeMap::new();
    let mut specifications = BTreeMap::new();
    let mut protocols = BTreeMap::new();
    for (name, path) in paths {
        let (spec, loaded) = load_study_record(&path, task)?;
        let supplied = loaded.data.input_protocol.as_ref();
        let report = match &model {
            Model::Pipeline(m) => learning::check_input_protocol(&m.manifest, supplied)?,
            Model::Fusion(m) => learning::check_input_protocol(
                &m.fitted
                    .components
                    .iter()
                    .find(|c| c.name == name)
                    .unwrap()
                    .model
                    .manifest,
                supplied,
            )?,
            Model::External(m) => m
                .pipelines()
                .into_iter()
                .find(|(n, _)| *n == name)
                .unwrap()
                .1
                .report(supplied)?,
        };
        protocols.insert(name.clone(), report);
        studies.insert(name.clone(), loaded.data);
        specifications.insert(
            name.clone(),
            json!({"specification":spec,"spec_directory":std::fs::canonicalize(parent(&path))?}),
        );
        reports.insert(name, loaded.report);
    }
    let predictions = match &model {
        Model::Pipeline(m) => learning::predict(m, &studies["pipeline"])?,
        Model::Fusion(m) => learning::predict_fusion(m, &studies)?,
        Model::External(m) => m.predict(&studies)?,
    };
    let output = output.begin()?;
    output.predictions("predictions.json", "predictions.csv", &predictions)?;
    output.json("load_report.json", &reports)?;
    output.json("input_protocol_report.json", &protocols)?;
    output.json("prediction_metadata.json",&json!({"format":"radiomics.cli.prediction","schema_version":1,"task":predictions.task,"classes":predictions.classes,"unit":predictions.unit,"model_kind":kind,"model_schema_version":version,"model_threshold":threshold,"input_specifications":specifications,"rows":predictions.rows.len(),"cohorts":predictions.rows.iter().map(|r|r.cohort.as_str()).collect::<BTreeSet<_>>(),"runtime":"rust","fit_performed":false}))?;
    output.publish()?;
    println!(
        "{}",
        json!({"status":"complete","command":"predict","rows":predictions.rows.len(),"unit":predictions.unit,"output":args.output})
    );
    Ok(0)
}
