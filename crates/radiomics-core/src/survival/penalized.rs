//! Elastic-net Cox paths with Breslow ties and training-only standardization.

use super::{invalid, ordered, validate, BaselineHazard};
use crate::errors::{ErrorCode, RadResult, RadiomicsError};
use crate::statistics::{population_mean_variance, quantile_linear};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoxPathConfig {
    /// Multipliers of the current training fold's alpha_max, or absolute penalties.
    pub grid: Vec<f64>,
    pub relative: bool,
    pub l1_ratio: f64,
    pub screen_k: Option<usize>,
    pub tolerance: f64,
    pub max_iterations: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PenalizedCoxModel {
    pub features: Vec<String>,
    pub center: Vec<f64>,
    pub coefficients: Vec<f64>,
    pub baseline: Vec<BaselineHazard>,
    pub risk_cutoff: f64,
    pub max_followup: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoxPathPoint {
    pub alpha: f64,
    pub iterations: usize,
    pub kkt: f64,
    pub loss: f64,
    pub model: PenalizedCoxModel,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoxPath {
    pub alpha_max: f64,
    pub scales: Vec<f64>,
    /// Score-test z statistics, in input order. Constant columns are unavailable.
    pub scores: Vec<Option<f64>>,
    pub screened: Vec<usize>,
    pub path: Vec<CoxPathPoint>,
}

struct Failure {
    /// First row at risk in the ascending time ordering.
    start: usize,
    deaths: f64,
}

struct Design {
    time: Vec<f64>,
    failures: Vec<Failure>,
    event: Vec<f64>,
    columns: Vec<Vec<f64>>,
    centers: Vec<f64>,
    scales: Vec<f64>,
}

struct Loss {
    value: f64,
    residual: Vec<f64>,
    baseline: Vec<BaselineHazard>,
}

fn convergence(message: impl Into<String>) -> RadiomicsError {
    RadiomicsError::new(ErrorCode::Convergence, message)
}

impl Design {
    fn new(time: &[f64], event: &[u8], values: &[Vec<f64>]) -> RadResult<Self> {
        let order = ordered(time);
        let time: Vec<_> = order.iter().map(|&i| time[i]).collect();
        let event: Vec<_> = order.iter().map(|&i| f64::from(event[i])).collect();
        let mut failures = Vec::new();
        let mut start = 0;
        while start < time.len() {
            let mut end = start + 1;
            while end < time.len() && time[end] == time[start] {
                end += 1;
            }
            let deaths = event[start..end].iter().sum::<f64>();
            if deaths > 0. {
                failures.push(Failure { start, deaths });
            }
            start = end;
        }
        let mut columns = Vec::new();
        let mut centers = Vec::new();
        let mut scales = Vec::new();
        for (j, _) in values[0].iter().enumerate() {
            let mut column: Vec<_> = order.iter().map(|&i| values[i][j]).collect();
            let (center, variance) = population_mean_variance(&column)?;
            let scale = variance.sqrt();
            if scale > 0. && column.iter().any(|&v| v != column[0]) {
                for v in &mut column {
                    *v = (*v - center) / scale;
                }
                scales.push(scale);
            } else {
                column.fill(0.);
                scales.push(0.);
            }
            columns.push(column);
            centers.push(center);
        }
        Ok(Self {
            time,
            event,
            failures,
            columns,
            centers,
            scales,
        })
    }

    fn linear(&self, beta: &[f64], active: &[usize]) -> Vec<f64> {
        let mut eta = vec![0.; self.time.len()];
        for &j in active {
            if beta[j] != 0. {
                for (v, &x) in eta.iter_mut().zip(&self.columns[j]) {
                    *v += x * beta[j];
                }
            }
        }
        eta
    }

    /// Negative partial log likelihood per subject, derivative with respect
    /// to each linear predictor and Breslow baseline in one forward/backward pass.
    fn evaluate(&self, eta: &[f64]) -> RadResult<Loss> {
        let n = eta.len();
        let shift = eta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<_> = eta.iter().map(|v| (v - shift).exp()).collect();
        let mut residual = vec![0.; n];
        let mut loss = 0.;
        let mut position = n;
        let mut denominator = 0.;
        for group in self.failures.iter().rev() {
            while position > group.start {
                position -= 1;
                denominator += weights[position];
            }
            if denominator < f64::MIN_POSITIVE {
                return Err(convergence("Unstable Cox path; use a larger penalty."));
            }
            loss += group.deaths * denominator.ln();
            residual[group.start] = group.deaths / denominator;
        }
        let mut baseline = Vec::with_capacity(self.failures.len());
        let mut hazard = 0.;
        let unscale = (-shift).exp();
        for i in 0..n {
            if residual[i] > 0. {
                hazard += residual[i];
                baseline.push(BaselineHazard {
                    time: self.time[i],
                    cumulative_hazard: hazard * unscale,
                });
            }
            loss -= self.event[i] * (eta[i] - shift);
            residual[i] = (hazard * weights[i] - self.event[i]) / n as f64;
        }
        if !loss.is_finite()
            || residual.iter().any(|v| !v.is_finite())
            || baseline
                .iter()
                .any(|r| !r.cumulative_hazard.is_finite() || r.cumulative_hazard <= 0.)
        {
            return Err(convergence(
                "Nonfinite Cox path likelihood, gradient or baseline.",
            ));
        }
        Ok(Loss {
            value: loss / n as f64,
            residual,
            baseline,
        })
    }

    fn gradient(&self, j: usize, state: &Loss) -> f64 {
        self.columns[j]
            .iter()
            .zip(&state.residual)
            .map(|(x, r)| x * r)
            .sum()
    }

    fn screen(&self, null: &Loss) -> Vec<Option<f64>> {
        let n = self.time.len();
        (0..self.columns.len())
            .map(|j| {
                if self.scales[j] == 0. {
                    return None;
                }
                let mut count = 0.;
                let mut mean = 0.;
                let mut m2 = 0.;
                let mut information = 0.;
                let mut position = n;
                for group in self.failures.iter().rev() {
                    while position > group.start {
                        position -= 1;
                        count += 1.;
                        let x = self.columns[j][position];
                        let delta = x - mean;
                        mean += delta / count;
                        m2 += delta * (x - mean);
                    }
                    information += group.deaths * m2 / count;
                }
                (information > 0.).then(|| -self.gradient(j, null) * n as f64 / information.sqrt())
            })
            .collect()
    }
}

fn residual(beta: f64, gradient: f64, l1: f64, l2: f64) -> f64 {
    if beta == 0. {
        (gradient.abs() - l1).max(0.)
    } else {
        (gradient + l2 * beta + l1 * beta.signum()).abs()
    }
}

struct Solution {
    beta: Vec<f64>,
    eta: Vec<f64>,
    loss: Loss,
    kkt: f64,
    iterations: usize,
}

/// Backtracking accelerated proximal descent. Only active columns enter
/// matrix products; all screened coordinates pass a final KKT check.
fn solve(
    design: &Design,
    screened: &[usize],
    warm: Vec<f64>,
    alpha: f64,
    cfg: &CoxPathConfig,
) -> RadResult<Solution> {
    let l1 = alpha * cfg.l1_ratio;
    let l2 = alpha * (1. - cfg.l1_ratio);
    let mut beta = warm;
    let mut extrapolated = beta.clone();
    let mut active: Vec<_> = screened
        .iter()
        .copied()
        .filter(|&j| beta[j] != 0.)
        .collect();
    let mut momentum: f64 = 1.;
    let mut lipschitz: f64 = 1.;
    let mut gradient = vec![0.; beta.len()];
    for iteration in 0..=cfg.max_iterations {
        let eta = design.linear(&extrapolated, &active);
        let loss = design.evaluate(&eta)?;
        if iteration == 0 || iteration % 5 == 0 || iteration == cfg.max_iterations {
            let current = design.linear(&beta, &active);
            let state = design.evaluate(&current)?;
            let mut kkt: f64 = 0.;
            let mut violations = Vec::new();
            for &j in screened {
                let error = residual(beta[j], design.gradient(j, &state), l1, l2);
                kkt = kkt.max(error);
                if error > cfg.tolerance && active.binary_search(&j).is_err() {
                    violations.push((error, j));
                }
            }
            if kkt <= cfg.tolerance {
                return Ok(Solution {
                    beta,
                    eta: current,
                    loss: state,
                    kkt,
                    iterations: iteration,
                });
            }
            if !violations.is_empty() {
                violations.sort_by(|a, b| b.0.total_cmp(&a.0));
                let capacity = active.len().max(16);
                active.extend(violations.iter().take(capacity).map(|entry| entry.1));
                active.sort_unstable();
            }
        }
        for &j in &active {
            gradient[j] = design.gradient(j, &loss);
        }
        let mut next = beta.clone();
        lipschitz = (lipschitz * 0.85).max(1e-12);
        loop {
            let mut majorant = loss.value;
            for &j in &active {
                let z = lipschitz * extrapolated[j] - gradient[j];
                next[j] = z.signum() * (z.abs() - l1).max(0.) / (lipschitz + l2);
                let diff = next[j] - extrapolated[j];
                majorant += gradient[j] * diff + 0.5 * lipschitz * diff * diff;
            }
            let candidate = design.linear(&next, &active);
            if design
                .evaluate(&candidate)
                .is_ok_and(|state| state.value <= majorant + 1e-13)
            {
                break;
            }
            lipschitz *= 2.;
            if !lipschitz.is_finite() || lipschitz > 1e16 {
                return Err(convergence("Cox path line search failed."));
            }
        }
        let restart = active
            .iter()
            .map(|&j| (extrapolated[j] - next[j]) * (next[j] - beta[j]))
            .sum::<f64>()
            > 0.;
        let t = if restart {
            1.
        } else {
            (1. + (1. + 4. * momentum * momentum).sqrt()) / 2.
        };
        let rate = if restart { 0. } else { (momentum - 1.) / t };
        for &j in &active {
            extrapolated[j] = next[j] + rate * (next[j] - beta[j]);
        }
        beta = next;
        momentum = t;
    }
    Err(convergence(format!("Cox path did not meet the KKT tolerance at alpha={alpha}. Increase the penalty or iteration limit.")))
}

pub fn fit_cox_path(
    time: &[f64],
    event: &[u8],
    features: &[String],
    values: &[Vec<f64>],
    config: &CoxPathConfig,
) -> RadResult<CoxPath> {
    validate(time, event)?;
    super::cox::check_features(features, values)?;
    if values.len() != time.len() || !event.contains(&1) {
        return Err(invalid(
            "A Cox path needs aligned training rows with observed events.",
        ));
    }
    if config.grid.is_empty()
        || config
            .grid
            .iter()
            .any(|v| !v.is_finite() || *v <= 0. || (config.relative && *v > 1.))
        || config.grid.windows(2).any(|pair| pair[0] <= pair[1])
        || !config.l1_ratio.is_finite()
        || config.l1_ratio <= 0.
        || config.l1_ratio > 1.
        || config.max_iterations == 0
        || !config.tolerance.is_finite()
        || config.tolerance <= 0.
        || config.screen_k == Some(0)
    {
        return Err(invalid("Use descending positive penalties, 0 < l1_ratio <= 1, positive tolerance, screen size and iteration limit."));
    }
    let design = Design::new(time, event, values)?;
    let null = design.evaluate(&vec![0.; time.len()])?;
    let scores = design.screen(&null);
    let mut screened: Vec<_> = (0..features.len())
        .filter(|&j| scores[j].is_some())
        .collect();
    if screened.is_empty() {
        return Err(invalid(
            "No informative covariate varies in a training risk set.",
        ));
    }
    if let Some(k) = config.screen_k {
        screened.sort_by(|&a, &b| {
            scores[b]
                .unwrap()
                .abs()
                .total_cmp(&scores[a].unwrap().abs())
        });
        screened.truncate(k);
        screened.sort_unstable();
    }
    let alpha_max = screened
        .iter()
        .map(|&j| design.gradient(j, &null).abs())
        .fold(0., f64::max)
        / config.l1_ratio;
    if config.relative && alpha_max <= 0. {
        return Err(invalid(
            "All Cox score statistics are zero; specify absolute penalties.",
        ));
    }
    let mut beta = vec![0.; features.len()];
    let mut path = Vec::new();
    for &grid_value in &config.grid {
        let alpha = if config.relative {
            grid_value * alpha_max
        } else {
            grid_value
        };
        let solution = solve(&design, &screened, beta, alpha, config)?;
        beta = solution.beta;
        let coefficients: Vec<_> = beta
            .iter()
            .zip(&design.scales)
            .map(
                |(&weight, &scale)| {
                    if scale > 0. {
                        weight / scale
                    } else {
                        0.
                    }
                },
            )
            .collect();
        if coefficients.iter().any(|v| !v.is_finite()) {
            return Err(convergence(
                "Cox path coefficients exceed the raw measurement range.",
            ));
        }
        let risk_cutoff = quantile_linear(&solution.eta, 0.5)?;
        let model = PenalizedCoxModel {
            features: features.to_vec(),
            center: design.centers.clone(),
            coefficients,
            baseline: solution.loss.baseline,
            max_followup: *design.time.last().unwrap(),
            risk_cutoff,
        };
        path.push(CoxPathPoint {
            alpha,
            iterations: solution.iterations,
            kkt: solution.kkt,
            loss: solution.loss.value,
            model,
        });
    }
    Ok(CoxPath {
        alpha_max,
        scales: design.scales,
        scores,
        screened,
        path,
    })
}
