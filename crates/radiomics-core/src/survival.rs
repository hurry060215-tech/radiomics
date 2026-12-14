//! Patient-level right-censored endpoints, with events preceding censoring at tied times.
//! All follow-up times and horizons in a request must use the same unit.

use crate::errors::{ErrorCode, RadResult, RadiomicsError};
use serde::{Deserialize, Serialize};

mod cox;
mod evaluation;
mod penalized;
pub use cox::predict_penalized_cox;
pub use cox::{fit_cox, predict_cox, BaselineHazard, CoxEffect, CoxModel, CoxPrediction};
pub use evaluation::{
    aalen_johansen, score_horizon, uno_c_index, DecisionPoint, HorizonScore, IncidencePoint,
};
pub use penalized::{fit_cox_path, CoxPath, CoxPathConfig, CoxPathPoint, PenalizedCoxModel};

#[cfg(test)]
mod tests;

const SCORE_TOLERANCE: f64 = 1e-8;
const Z95: f64 = 1.959_963_984_540_054;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
pub enum SurvivalRequest {
    KaplanMeier {
        time: Vec<f64>,
        event: Vec<u8>,
    },
    Logrank {
        time: Vec<f64>,
        event: Vec<u8>,
        group: Vec<u8>,
    },
    ConcordanceIndex {
        time: Vec<f64>,
        event: Vec<u8>,
        risk: Vec<f64>,
    },
    TimeDependentRoc {
        train_time: Vec<f64>,
        train_event: Vec<u8>,
        time: Vec<f64>,
        event: Vec<u8>,
        risk: Vec<f64>,
        horizon: f64,
    },
    UnoCIndex {
        train_time: Vec<f64>,
        train_event: Vec<u8>,
        time: Vec<f64>,
        event: Vec<u8>,
        risk: Vec<f64>,
        tau: f64,
    },
    ScoreHorizon {
        train_time: Vec<f64>,
        train_event: Vec<u8>,
        time: Vec<f64>,
        event: Vec<u8>,
        survival: Vec<f64>,
        horizon: f64,
        thresholds: Vec<f64>,
    },
    AalenJohansen {
        time: Vec<f64>,
        event: Vec<u32>,
        cause: u32,
    },
    FitCoxPath {
        time: Vec<f64>,
        event: Vec<u8>,
        features: Vec<String>,
        values: Vec<Vec<f64>>,
        config: CoxPathConfig,
    },
    PredictPenalizedCox {
        model: PenalizedCoxModel,
        features: Vec<String>,
        values: Vec<Vec<f64>>,
        horizons: Vec<f64>,
    },
    FitCox {
        time: Vec<f64>,
        event: Vec<u8>,
        features: Vec<String>,
        values: Vec<Vec<f64>>,
    },
    PredictCox {
        model: CoxModel,
        features: Vec<String>,
        values: Vec<Vec<f64>>,
        horizons: Vec<f64>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "method",
    content = "result",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum SurvivalResponse {
    KaplanMeier(Vec<KmPoint>),
    Logrank(LogrankResult),
    ConcordanceIndex(ConcordanceResult),
    TimeDependentRoc(RocResult),
    UnoCIndex(ConcordanceResult),
    ScoreHorizon(HorizonScore),
    AalenJohansen(Vec<IncidencePoint>),
    FitCoxPath(CoxPath),
    PredictPenalizedCox(Vec<CoxPrediction>),
    FitCox(CoxModel),
    PredictCox(Vec<CoxPrediction>),
}

pub fn analyze(input: &SurvivalRequest) -> RadResult<SurvivalResponse> {
    use SurvivalRequest as Request;
    use SurvivalResponse as Response;
    Ok(match input {
        Request::KaplanMeier { time, event } => Response::KaplanMeier(kaplan_meier(time, event)?),
        Request::Logrank { time, event, group } => Response::Logrank(logrank(time, event, group)?),
        Request::ConcordanceIndex { time, event, risk } => {
            Response::ConcordanceIndex(concordance_index(time, event, risk)?)
        }
        Request::TimeDependentRoc {
            train_time,
            train_event,
            time,
            event,
            risk,
            horizon,
        } => Response::TimeDependentRoc(time_dependent_roc(
            train_time,
            train_event,
            time,
            event,
            risk,
            *horizon,
        )?),
        Request::UnoCIndex {
            train_time,
            train_event,
            time,
            event,
            risk,
            tau,
        } => Response::UnoCIndex(uno_c_index(
            train_time,
            train_event,
            time,
            event,
            risk,
            *tau,
        )?),
        Request::ScoreHorizon {
            train_time,
            train_event,
            time,
            event,
            survival,
            horizon,
            thresholds,
        } => Response::ScoreHorizon(score_horizon(
            train_time,
            train_event,
            time,
            event,
            survival,
            *horizon,
            thresholds,
        )?),
        Request::AalenJohansen { time, event, cause } => {
            Response::AalenJohansen(aalen_johansen(time, event, *cause)?)
        }
        Request::FitCoxPath {
            time,
            event,
            features,
            values,
            config,
        } => Response::FitCoxPath(fit_cox_path(time, event, features, values, config)?),
        Request::PredictPenalizedCox {
            model,
            features,
            values,
            horizons,
        } => {
            Response::PredictPenalizedCox(predict_penalized_cox(model, features, values, horizons)?)
        }
        Request::FitCox {
            time,
            event,
            features,
            values,
        } => Response::FitCox(fit_cox(time, event, features, values)?),
        Request::PredictCox {
            model,
            features,
            values,
            horizons,
        } => Response::PredictCox(predict_cox(model, features, values, horizons)?),
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KmPoint {
    pub time: f64,
    pub at_risk: usize,
    pub events: usize,
    pub censored: usize,
    pub survival: f64,
    pub lower_95: f64,
    pub upper_95: f64,
}

/// A well-formed cohort may have insufficient support for a particular metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricStatus {
    Ok,
    OneGroup,
    NoInformativeEvents,
    NoComparablePairs,
    OutsideTrainingFollowup,
    NoCensoringSupport,
    NoCases,
    NoControls,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogrankResult {
    pub status: MetricStatus,
    pub chi_square: Option<f64>,
    pub p_value: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConcordanceResult {
    pub status: MetricStatus,
    pub comparable_pairs: u64,
    pub c_index: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RocPoint {
    /// None denotes the origin, above the highest observed score.
    pub threshold: Option<f64>,
    pub fpr: f64,
    pub tpr: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RocResult {
    pub status: MetricStatus,
    pub horizon: f64,
    pub cases: usize,
    pub controls: usize,
    pub censored_by_horizon: usize,
    pub auc: Option<f64>,
    pub curve: Vec<RocPoint>,
}

fn invalid(message: &str) -> RadiomicsError {
    RadiomicsError::new(ErrorCode::InvalidInput, message)
}

fn validate(time: &[f64], event: &[u8]) -> RadResult<()> {
    if time.is_empty() || time.len() != event.len() {
        return Err(invalid(
            "Provide matching, nonempty time and event vectors.",
        ));
    }
    if time.iter().any(|t| !t.is_finite() || *t < 0.) || event.iter().any(|v| *v > 1) {
        return Err(invalid(
            "Use nonnegative finite follow-up times and binary events.",
        ));
    }
    Ok(())
}

fn validate_risk(time: &[f64], risk: &[f64]) -> RadResult<()> {
    if risk.len() != time.len() || risk.iter().any(|v| !v.is_finite()) {
        return Err(invalid("Supply one finite risk score per patient."));
    }
    Ok(())
}

fn ordered(time: &[f64]) -> Vec<usize> {
    let mut order: Vec<_> = (0..time.len()).collect();
    order.sort_by(|&i, &j| time[i].total_cmp(&time[j]));
    order
}

struct TimeCount {
    time: f64,
    at_risk: usize,
    events: usize,
    censored: usize,
}

fn counts(time: &[f64], event: &[u8]) -> Vec<TimeCount> {
    let order = ordered(time);
    let mut at_risk = time.len();
    order
        .chunk_by(|&i, &j| time[i] == time[j])
        .map(|group| {
            let events = group.iter().filter(|&&i| event[i] == 1).count();
            let row = TimeCount {
                time: time[group[0]],
                at_risk,
                events,
                censored: group.len() - events,
            };
            at_risk -= group.len();
            row
        })
        .collect()
}

/// Product-limit estimates and Greenwood log-log 95% confidence bounds.
pub fn kaplan_meier(time: &[f64], event: &[u8]) -> RadResult<Vec<KmPoint>> {
    validate(time, event)?;
    let mut survival = 1.;
    let mut greenwood = 0.;
    let mut results = Vec::new();
    for row in counts(time, event) {
        let n = row.at_risk as f64;
        let d = row.events as f64;
        survival *= 1. - d / n;
        if d < n {
            greenwood += d / (n * (n - d));
        }
        let (lower_95, upper_95) = if survival > 0. && survival < 1. {
            let log_s = survival.ln();
            let margin = Z95 * greenwood.sqrt() / -log_s;
            (
                (log_s * margin.exp()).exp(),
                (log_s * (-margin).exp()).exp(),
            )
        } else {
            (survival, survival)
        };
        results.push(KmPoint {
            time: row.time,
            at_risk: row.at_risk,
            events: row.events,
            censored: row.censored,
            survival,
            lower_95,
            upper_95,
        });
    }
    Ok(results)
}

/// Two-group log-rank test, with hypergeometric variance for tied events.
pub fn logrank(time: &[f64], event: &[u8], group: &[u8]) -> RadResult<LogrankResult> {
    validate(time, event)?;
    if group.len() != time.len() || group.iter().any(|&g| g > 1) {
        return Err(invalid("Assign each patient to group 0 or 1."));
    }
    let mut n = time.len();
    let mut n1 = group.iter().filter(|&&g| g == 1).count();
    let unavailable = |status| LogrankResult {
        status,
        chi_square: None,
        p_value: None,
    };
    if n1 == 0 || n1 == n {
        return Ok(unavailable(MetricStatus::OneGroup));
    }
    let mut difference = 0.;
    let mut variance = 0.;
    let order = ordered(time);
    for rows in order.chunk_by(|&i, &j| time[i] == time[j]) {
        let failures = rows.iter().filter(|&&i| event[i] == 1).count() as f64;
        let observed = rows
            .iter()
            .filter(|&&i| event[i] == 1 && group[i] == 1)
            .count() as f64;
        let p = n1 as f64 / n as f64;
        difference += observed - failures * p;
        if n > 1 {
            variance += p * (1. - p) * failures * (n as f64 - failures) / (n - 1) as f64;
        }
        n -= rows.len();
        n1 -= rows.iter().filter(|&&i| group[i] == 1).count();
    }
    if variance <= 0. {
        return Ok(unavailable(MetricStatus::NoInformativeEvents));
    }
    let chi_square = difference * difference / variance;
    Ok(LogrankResult {
        status: MetricStatus::Ok,
        chi_square: Some(chi_square),
        p_value: Some(libm::erfc((chi_square / 2.).sqrt())),
    })
}

// Fenwick tree of scores in the current risk set. Ties use the numerical
// difference itself, avoiding cancellation at values close to the tolerance.
struct ScoreRanks {
    sorted: Vec<f64>,
    counts: Vec<u64>,
}

impl ScoreRanks {
    fn new(risk: &[f64]) -> Self {
        let mut sorted = risk.to_vec();
        sorted.sort_unstable_by(f64::total_cmp);
        sorted.dedup();
        Self {
            counts: vec![0; sorted.len() + 1],
            sorted,
        }
    }

    fn insert(&mut self, score: f64) {
        let mut k = self.sorted.partition_point(|&v| v < score) + 1;
        while k < self.counts.len() {
            self.counts[k] += 1;
            k += k & k.wrapping_neg();
        }
    }

    fn count_through(&self, mut k: usize) -> u64 {
        let mut total = 0;
        while k > 0 {
            total += self.counts[k];
            k &= k - 1;
        }
        total
    }
}

/// Harrell C in O(n log n). Tied events are incomparable; score ties earn half credit.
pub fn concordance_index(time: &[f64], event: &[u8], risk: &[f64]) -> RadResult<ConcordanceResult> {
    evaluation::concordance(time, event, risk, None)
}

/// Cumulative/dynamic ROC. Reverse Kaplan–Meier is fitted exclusively on training data.
pub fn time_dependent_roc(
    train_time: &[f64],
    train_event: &[u8],
    time: &[f64],
    event: &[u8],
    risk: &[f64],
    horizon: f64,
) -> RadResult<RocResult> {
    validate(train_time, train_event)?;
    validate(time, event)?;
    validate_risk(time, risk)?;
    if !horizon.is_finite() || horizon <= 0. {
        return Err(invalid("Specify a positive finite horizon."));
    }
    let cases = (0..time.len())
        .filter(|&i| time[i] <= horizon && event[i] == 1)
        .count();
    let controls = time.iter().filter(|&&t| t > horizon).count();
    let reverse = evaluation::Censoring::fit(train_time, train_event);
    let status = if let Some(status) = reverse.unsupported(horizon) {
        status
    } else if cases == 0 {
        MetricStatus::NoCases
    } else if controls == 0 {
        MetricStatus::NoControls
    } else {
        MetricStatus::Ok
    };
    let mut result = RocResult {
        status,
        horizon,
        cases,
        controls,
        censored_by_horizon: time.len() - cases - controls,
        auc: None,
        curve: Vec::new(),
    };
    if status != MetricStatus::Ok {
        return Ok(result);
    }
    let mut order: Vec<_> = (0..time.len())
        .filter(|&i| time[i] > horizon || event[i] == 1)
        .collect();
    order.sort_by(|&i, &j| risk[j].total_cmp(&risk[i]));
    let weights: Vec<_> = order
        .iter()
        .map(|&i| {
            if time[i] <= horizon {
                1. / reverse.at(time[i])
            } else {
                0.
            }
        })
        .collect();
    let total: f64 = weights.iter().sum();
    if !total.is_finite() {
        return Err(invalid("Censoring weights exceed numerical range."));
    }
    let mut previous = RocPoint {
        threshold: None,
        fpr: 0.,
        tpr: 0.,
    };
    result.curve.push(previous.clone());
    let (mut positives, mut negatives, mut area) = (0., 0., 0.);
    for (k, &i) in order.iter().enumerate() {
        if time[i] > horizon {
            negatives += 1.;
        } else {
            positives += weights[k];
        }
        if k + 1 < order.len() && risk[i] - risk[order[k + 1]] <= SCORE_TOLERANCE {
            continue;
        }
        let point = RocPoint {
            threshold: Some(risk[i]),
            fpr: negatives / controls as f64,
            tpr: positives / total,
        };
        area += (point.fpr - previous.fpr) * (previous.tpr + point.tpr) / 2.;
        previous = point.clone();
        result.curve.push(point);
    }
    result.auc = Some(area);
    Ok(result)
}
