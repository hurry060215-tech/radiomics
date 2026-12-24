//! Unpenalized Cox proportional hazards with Breslow handling of tied events.

use super::{invalid, ordered, validate, Z95};
use crate::contracts::unique_nonempty;
use crate::errors::{ErrorCode, RadResult, RadiomicsError};
use crate::statistics::{population_mean_variance, quantile_linear};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoxEffect {
    pub feature: String,
    pub center: f64,
    pub minimum: f64,
    pub maximum: f64,
    pub coefficient: f64,
    pub standard_error: f64,
    pub hazard_ratio: f64,
    pub lower_95: f64,
    pub upper_95: f64,
    pub p_value: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BaselineHazard {
    pub time: f64,
    pub cumulative_hazard: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoxModel {
    pub effects: Vec<CoxEffect>,
    pub baseline: Vec<BaselineHazard>,
    pub max_followup: f64,
    pub risk_cutoff: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoxPrediction {
    pub risk_score: f64,
    pub risk_group: String,
    /// Requested order. Out-of-support horizons are null, never extrapolated.
    pub survival: Vec<Option<f64>>,
}

fn convergence(message: &str) -> RadiomicsError {
    RadiomicsError::new(ErrorCode::Convergence, message)
}

struct State {
    likelihood: f64,
    score: DVector<f64>,
    information: DMatrix<f64>,
    baseline: Vec<BaselineHazard>,
}

struct Training<'a> {
    x: DMatrix<f64>,
    time: &'a [f64],
    event: &'a [u8],
    order: Vec<usize>,
}

impl Training<'_> {
    fn evaluate(&self, beta: &DVector<f64>) -> RadResult<State> {
        let eta = &self.x * beta;
        let p = beta.len();
        let mut score = DVector::<f64>::zeros(p);
        let mut information = DMatrix::<f64>::zeros(p, p);
        let mut first = DVector::<f64>::zeros(p);
        let mut second = DMatrix::<f64>::zeros(p, p);
        let mut baseline = Vec::new();
        let mut likelihood = 0.;
        let mut sum = 0.;
        let mut shift = f64::NEG_INFINITY;
        // Accumulate risk-set moments backwards, scaling to the largest current log hazard.
        for rows in self
            .order
            .chunk_by(|&i, &j| self.time[i] == self.time[j])
            .rev()
        {
            let mut deaths = 0.;
            for &i in rows {
                if eta[i] > shift {
                    let factor = (shift - eta[i]).exp();
                    sum *= factor;
                    first *= factor;
                    second *= factor;
                    shift = eta[i];
                }
                let w = (eta[i] - shift).exp();
                sum += w;
                let failure = f64::from(self.event[i]);
                deaths += failure;
                likelihood += failure * eta[i];
                for j in 0..p {
                    let x = self.x[(i, j)];
                    score[j] += failure * x;
                    first[j] += w * x;
                    for k in 0..=j {
                        second[(j, k)] += w * x * self.x[(i, k)];
                    }
                }
            }
            if deaths == 0. {
                continue;
            }
            likelihood -= deaths * (sum.ln() + shift);
            for j in 0..p {
                let mean = first[j] / sum;
                score[j] -= deaths * mean;
                for k in 0..=j {
                    information[(j, k)] += deaths * (second[(j, k)] - mean * first[k]) / sum;
                    information[(k, j)] = information[(j, k)];
                }
            }
            baseline.push(BaselineHazard {
                time: self.time[rows[0]],
                cumulative_hazard: deaths / sum * (-shift).exp(),
            });
        }
        if !likelihood.is_finite()
            || baseline
                .iter()
                .any(|row| !row.cumulative_hazard.is_finite() || row.cumulative_hazard <= 0.)
            || score
                .iter()
                .chain(information.iter())
                .any(|v| !v.is_finite())
        {
            return Err(convergence(
                "Cox partial likelihood or derivatives are nonfinite.",
            ));
        }
        Ok(State {
            likelihood,
            score,
            information,
            baseline,
        })
    }

    fn solve(&self) -> RadResult<(DVector<f64>, State)> {
        let mut beta = DVector::<f64>::zeros(self.x.ncols());
        let mut state = self.evaluate(&beta)?;
        for _ in 0..60 {
            let factor = state.information.clone().cholesky().ok_or_else(|| {
                convergence("Singular Cox information matrix; check training covariates.")
            })?;
            let mut step = factor.solve(&state.score);
            if step.amax() < 1e-10 {
                return Ok((beta, state));
            }
            let mut accepted = None;
            for _ in 0..28 {
                let candidate = &beta + &step;
                match self.evaluate(&candidate) {
                    Ok(next) if next.likelihood >= state.likelihood - 1e-11 => {
                        accepted = Some((candidate, next));
                        break;
                    }
                    Err(error) if error.code != ErrorCode::Convergence => return Err(error),
                    // A nonfinite trial or a likelihood decrease only rejects this step.
                    _ => {}
                }
                step *= 0.5;
            }
            (beta, state) = accepted
                .ok_or_else(|| convergence("Cox optimization stalled; check separation."))?;
        }
        Err(convergence(
            "Cox fit did not converge; check for separation.",
        ))
    }
}

pub(super) fn check_features(features: &[String], values: &[Vec<f64>]) -> RadResult<()> {
    unique_nonempty(features, "Cox feature names")?;
    if features.is_empty()
        || values.is_empty()
        || values
            .iter()
            .any(|row| row.len() != features.len() || row.iter().any(|v| !v.is_finite()))
    {
        return Err(invalid(
            "Cox requires a rectangular, finite matrix of named covariates.",
        ));
    }
    Ok(())
}

/// Fit once on a training cohort. Coefficients and intervals use the original units.
pub fn fit_cox(
    time: &[f64],
    event: &[u8],
    features: &[String],
    values: &[Vec<f64>],
) -> RadResult<CoxModel> {
    validate(time, event)?;
    check_features(features, values)?;
    let n = time.len();
    let p = features.len();
    if n != values.len() || !event.contains(&1) {
        return Err(invalid(
            "Cox fitting requires aligned rows and observed training events.",
        ));
    }
    let rank_error = || invalid("Cox training covariates must be nonconstant and full rank.");
    if p >= n {
        return Err(rank_error());
    }
    let mut center = Vec::with_capacity(p);
    let mut scale = Vec::with_capacity(p);
    for j in 0..p {
        let column: Vec<_> = values.iter().map(|v| v[j]).collect();
        let (mean, variance) = population_mean_variance(&column)?;
        if variance == 0. {
            return Err(rank_error());
        }
        center.push(mean);
        scale.push(variance.sqrt());
    }
    let x = DMatrix::from_fn(n, p, |i, j| (values[i][j] - center[j]) / scale[j]);
    let singular = x.clone().svd(false, false).singular_values;
    if singular.min() <= singular.max() * n as f64 * f64::EPSILON {
        return Err(rank_error());
    }
    let training = Training {
        x,
        time,
        event,
        order: ordered(time),
    };
    let (beta, state) = training.solve()?;
    if state
        .information
        .clone()
        .symmetric_eigen()
        .eigenvalues
        .min()
        <= 1e-10
    {
        return Err(convergence("Cox fit is singular or separated."));
    }
    let covariance = state
        .information
        .cholesky()
        .ok_or_else(|| convergence("Singular Cox information matrix."))?
        .inverse();
    let mut effects = Vec::with_capacity(p);
    for j in 0..p {
        let coefficient = beta[j] / scale[j];
        let standard_error = covariance[(j, j)].sqrt() / scale[j];
        let lower = coefficient - Z95 * standard_error;
        let upper = coefficient + Z95 * standard_error;
        if !lower.is_finite()
            || !upper.is_finite()
            || lower < -709.
            || upper > 709.
            || standard_error <= 0.
        {
            return Err(convergence(
                "Unstable hazard ratios; rescale features or check for separation.",
            ));
        }
        effects.push(CoxEffect {
            feature: features[j].clone(),
            center: center[j],
            minimum: values
                .iter()
                .map(|row| row[j])
                .fold(f64::INFINITY, f64::min),
            maximum: values
                .iter()
                .map(|row| row[j])
                .fold(f64::NEG_INFINITY, f64::max),
            coefficient,
            standard_error,
            hazard_ratio: coefficient.exp(),
            lower_95: lower.exp(),
            upper_95: upper.exp(),
            p_value: libm::erfc((coefficient / standard_error).abs() / std::f64::consts::SQRT_2),
        });
    }
    let mut baseline = state.baseline;
    baseline.reverse();
    let mut cumulative = 0.;
    for row in &mut baseline {
        cumulative += row.cumulative_hazard;
        if !cumulative.is_finite() || row.cumulative_hazard <= 0. {
            return Err(convergence("Cox baseline hazard exceeds numerical range."));
        }
        row.cumulative_hazard = cumulative;
    }
    let scores: Vec<_> = values
        .iter()
        .map(|row| {
            effects
                .iter()
                .zip(row)
                .map(|(e, v)| (v - e.center) * e.coefficient)
                .sum()
        })
        .collect();
    Ok(CoxModel {
        effects,
        baseline,
        max_followup: time[training.order[n - 1]],
        risk_cutoff: quantile_linear(&scores, 0.5)?,
    })
}

/// Predict at horizons within the observed training follow-up, aligning columns by name.
pub fn predict_cox(
    model: &CoxModel,
    features: &[String],
    values: &[Vec<f64>],
    horizons: &[f64],
) -> RadResult<Vec<CoxPrediction>> {
    let linear = super::PenalizedCoxModel {
        features: model.effects.iter().map(|e| e.feature.clone()).collect(),
        center: model.effects.iter().map(|e| e.center).collect(),
        coefficients: model.effects.iter().map(|e| e.coefficient).collect(),
        baseline: model.baseline.clone(),
        max_followup: model.max_followup,
        risk_cutoff: model.risk_cutoff,
    };
    predict_penalized_cox(&linear, features, values, horizons)
}

pub fn predict_penalized_cox(
    model: &super::PenalizedCoxModel,
    features: &[String],
    values: &[Vec<f64>],
    horizons: &[f64],
) -> RadResult<Vec<CoxPrediction>> {
    check_features(features, values)?;
    if model.features.len() != features.len()
        || model.center.len() != features.len()
        || model.coefficients.len() != features.len()
        || !model.risk_cutoff.is_finite()
        || !model.max_followup.is_finite()
        || model.baseline.is_empty()
        || model.baseline.iter().any(|v| {
            !v.time.is_finite()
                || v.time < 0.
                || v.time > model.max_followup
                || !v.cumulative_hazard.is_finite()
                || v.cumulative_hazard <= 0.
        })
        || model.baseline.windows(2).any(|pair| {
            pair[0].time >= pair[1].time || pair[0].cumulative_hazard > pair[1].cumulative_hazard
        })
        || model
            .coefficients
            .iter()
            .chain(&model.center)
            .any(|v| !v.is_finite())
    {
        return Err(invalid(
            "Invalid Cox predictor schema or cumulative baseline.",
        ));
    }
    let mut sorted = horizons.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    if horizons.is_empty()
        || horizons.iter().any(|h| !h.is_finite() || *h <= 0.)
        || sorted.windows(2).any(|pair| pair[0] == pair[1])
    {
        return Err(invalid("Specify distinct positive finite horizons."));
    }
    unique_nonempty(&model.features, "Fitted Cox feature names")?;
    let positions: std::collections::BTreeMap<_, _> =
        features.iter().enumerate().map(|(i, s)| (s, i)).collect();
    let order: Vec<_> = model
        .features
        .iter()
        .map(|name| {
            positions
                .get(name)
                .copied()
                .ok_or_else(|| invalid("Provide each fitted predictor exactly once."))
        })
        .collect::<RadResult<_>>()?;
    let hazards: Vec<_> = horizons
        .iter()
        .map(|&h| {
            let pos = model.baseline.partition_point(|v| v.time <= h);
            (h <= model.max_followup).then(|| {
                if pos == 0 {
                    0.
                } else {
                    model.baseline[pos - 1].cumulative_hazard
                }
            })
        })
        .collect();
    values
        .iter()
        .map(|row| {
            let risk_score: f64 = model
                .center
                .iter()
                .zip(&model.coefficients)
                .zip(&order)
                .map(|((&center, &coef), &j)| (row[j] - center) * coef)
                .sum();
            if !risk_score.is_finite() {
                return Err(invalid("Cox risk score exceeds numerical range."));
            }
            let risk_group = if risk_score >= model.risk_cutoff {
                "High"
            } else {
                "Low"
            }
            .to_string();
            let survival = hazards
                .iter()
                .map(|h| h.map(|value| (-(value.ln() + risk_score).exp()).exp()))
                .collect();
            Ok(CoxPrediction {
                risk_score,
                risk_group,
                survival,
            })
        })
        .collect()
}
