//! Per-feature measurement contracts. Unknown declarations stay distinguishable from a match.
use super::{invalid, FeatureTableManifest};
use crate::{bundle::ModelManifest, contracts::TabularData, errors::RadResult};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct FeatureProtocol {
    pub definition: Option<String>,
    pub unit: Option<String>,
    pub roi: Option<Value>,
    pub discretization: Option<Value>,
    pub normalization: Option<Value>,
    pub implementation: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calculation: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputProtocol {
    pub schema_version: u32,
    pub features: BTreeMap<String, FeatureProtocol>,
}

impl InputProtocol {
    pub fn validate(&self) -> RadResult<()> {
        if self.schema_version != 1 {
            return Err(invalid("Unknown input protocol schema version."));
        }
        for (name, feature) in &self.features {
            if name.trim().is_empty()
                || [&feature.definition, &feature.unit, &feature.implementation]
                    .into_iter()
                    .flatten()
                    .any(|v| v.trim().is_empty())
            {
                return Err(invalid(
                    "Input protocol feature names and supplied text must be nonempty.",
                ));
            }
        }
        Ok(())
    }
    pub fn selected(&self, names: &[String]) -> Self {
        Self {
            schema_version: self.schema_version,
            features: names
                .iter()
                .filter_map(|name| self.features.get(name).map(|f| (name.clone(), f.clone())))
                .collect(),
        }
    }
    pub fn from_feature_manifest(manifest: &FeatureTableManifest) -> Self {
        let params = &manifest.effective_parameters;
        let workflow = params.get("workflow");
        let extractor = workflow.and_then(|v| v.get("extraction"));
        let filters = workflow.and_then(|v| v.get("filters"));
        // Only the filtered workflow records the effective (post-override) label.
        // Earlier manifests only have batch defaults and cannot establish it.
        let roi = filters
            .and_then(|v| v.get("roi_label"))
            .and_then(Value::as_u64)
            .map(|label| json!({"label": label}));
        let implementation = params.get("implementation_sha256").and_then(Value::as_str);
        let features = manifest
            .features
            .iter()
            .map(|f| {
                let (channel, suffix) = f.name.split_once('_').unwrap_or_default();
                let filter = filters.and_then(|v| v.get("channels")?.get(channel));
                let metric = if channel == "original" || filter.is_some() {
                    suffix
                } else {
                    ""
                };
                let texture = ["glcm_", "glrlm_", "glszm_", "gldm_", "ngtdm_"]
                    .iter()
                    .any(|prefix| metric.starts_with(prefix));
                let uses_bins =
                    texture || matches!(metric, "firstorder_Entropy" | "firstorder_Uniformity");
                let parameter = if metric.starts_with("glcm_") || metric.starts_with("glrlm_") {
                    Some("aggregation")
                } else if metric.starts_with("gldm_") {
                    Some("gldm_alpha")
                } else if matches!(
                    metric,
                    "firstorder_Energy" | "firstorder_TotalEnergy" | "firstorder_RootMeanSquared"
                ) {
                    Some("voxel_array_shift")
                } else {
                    None
                };
                let mut calculation = serde_json::Map::new();
                if let Some((key, value)) = parameter.and_then(|k| Some((k, extractor?.get(k)?))) {
                    calculation.insert(key.into(), value.clone());
                }
                if let Some(settings) = filter {
                    calculation.insert("filter".into(), settings.clone());
                }
                let feature = FeatureProtocol {
                    definition: Some(f.definition.clone()),
                    unit: f.unit.clone(),
                    roi: roi.clone(),
                    discretization: extractor.and_then(|e| {
                        if uses_bins {
                            e.get("discretization").cloned()
                        } else {
                            Some(json!("not_applicable"))
                        }
                    }),
                    normalization: workflow.and_then(|v| v.get("preparation")).cloned(),
                    implementation: implementation.map(str::to_owned),
                    calculation: (!calculation.is_empty()).then_some(Value::Object(calculation)),
                };
                (f.name.clone(), feature)
            })
            .collect();
        Self {
            schema_version: 1,
            features,
        }
    }
}

/// An explicit study declaration may add missing metadata, but cannot overwrite known values.
pub fn merge_protocols(
    base: Option<InputProtocol>,
    supplied: Option<&InputProtocol>,
) -> RadResult<Option<InputProtocol>> {
    let Some(explicit) = supplied else {
        return Ok(base);
    };
    explicit.validate()?;
    let Some(mut merged) = base else {
        return Ok(Some(explicit.clone()));
    };
    for (name, feature) in &explicit.features {
        let current = merged.features.entry(name.clone()).or_default();
        let mut fields = serde_json::to_value(&*current)?;
        for (field, value) in serde_json::to_value(feature)?.as_object().unwrap() {
            if value.is_null() {
                continue;
            }
            if !fields[field].is_null() && fields[field] != *value {
                return Err(invalid(format!(
                    "Input protocol conflict with feature manifest: {name}.{field}: {} vs {value}",
                    fields[field]
                )));
            }
            fields[field] = value.clone();
        }
        *current = serde_json::from_value(fields)?;
    }
    Ok(Some(merged))
}

#[derive(Debug, Clone, Serialize)]
pub struct FieldDifference {
    pub feature: String,
    pub field: String,
    pub expected: Value,
    pub supplied: Value,
}
#[derive(Debug, Clone, Serialize)]
pub struct ProtocolReport {
    pub schema_version: u32,
    pub status: &'static str,
    pub required_features: Vec<String>,
    pub conflicts: Vec<FieldDifference>,
    pub unknown: Vec<FieldDifference>,
}
impl ProtocolReport {
    pub fn require_no_conflicts(&self) -> RadResult<()> {
        if let Some(d) = self.conflicts.first() {
            return Err(invalid(format!(
                "Input protocol conflict for {}.{}: expected {}, supplied {}.",
                d.feature, d.field, d.expected, d.supplied
            )));
        }
        Ok(())
    }
}
pub fn compare_protocols(
    names: &[String],
    expected: Option<&InputProtocol>,
    supplied: Option<&InputProtocol>,
) -> RadResult<ProtocolReport> {
    for p in [expected, supplied].into_iter().flatten() {
        p.validate()?;
    }
    let mut report = ProtocolReport {
        schema_version: 1,
        status: "compatible",
        required_features: names.to_vec(),
        conflicts: vec![],
        unknown: vec![],
    };
    for name in names {
        let left = serde_json::to_value(expected.and_then(|p| p.features.get(name)))?;
        let right = serde_json::to_value(supplied.and_then(|p| p.features.get(name)))?;
        for field in [
            "definition",
            "unit",
            "roi",
            "discretization",
            "normalization",
            "implementation",
            "calculation",
        ] {
            let a = &left[field];
            let b = &right[field];
            if field == "calculation" && a.is_null() && b.is_null() {
                continue;
            }
            if a.is_null() || b.is_null() || a != b {
                let d = FieldDifference {
                    feature: name.clone(),
                    field: field.into(),
                    expected: a.clone(),
                    supplied: b.clone(),
                };
                if a.is_null() || b.is_null() {
                    report.unknown.push(d);
                } else {
                    report.conflicts.push(d);
                }
            }
        }
    }
    if !report.conflicts.is_empty() {
        report.status = "conflict";
    } else if !report.unknown.is_empty() {
        report.status = "unknown";
    }
    Ok(report)
}
pub fn manifest_protocol(m: &ModelManifest) -> RadResult<Option<InputProtocol>> {
    let p: Option<InputProtocol> = m
        .training_configuration
        .get("input_protocol")
        .cloned()
        .map(serde_json::from_value)
        .transpose()?;
    if let Some(p) = &p {
        p.validate()?;
    }
    Ok(p)
}
pub fn check_input_protocol(
    m: &ModelManifest,
    supplied: Option<&InputProtocol>,
) -> RadResult<ProtocolReport> {
    compare_protocols(&m.feature_names, manifest_protocol(m)?.as_ref(), supplied)
}

/// Aggregate training-only numerics for external drift reports; no individual measurements.
pub fn numeric_reference(data: &TabularData) -> BTreeMap<String, Value> {
    data.numeric_names.iter().enumerate().map(|(col,name)|{
        let mut count=0;let mut min=f64::INFINITY;let mut max=f64::NEG_INFINITY;
        for row in 0..data.rows {
            let i=row*data.numeric.cols+col;
            if !data.numeric.missing[i]{let v=data.numeric.values[i];count+=1;min=min.min(v);max=max.max(v);}
        }
        (name.clone(),json!({"observed":count,"missing":data.rows-count,"min":(count>0).then_some(min),"max":(count>0).then_some(max)}))
    }).collect()
}
