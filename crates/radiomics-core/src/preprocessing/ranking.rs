//! Training-only ranking on a complete, preprocessed design matrix.
use super::{invalid, take_columns, NumericBuffer, RadResult};
use crate::models::{self, ModelSpec, ModelState, ModelTarget};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RankingMethod {
    Mrmr,
    Rfe,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RankingConfig {
    pub method: RankingMethod,
    pub top_k: usize,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RankedFeature {
    pub feature_index: usize,
    pub score: f64,
}

/// Preserve discrete values with up to five levels. Otherwise use training
/// midranks in five equally sized bins, without breaking ties.
fn codes(values: &[f64]) -> Vec<usize> {
    let n = values.len();
    let mut order: Vec<_> = (0..n).collect();
    order.sort_unstable_by(|&i, &j| values[i].partial_cmp(&values[j]).unwrap());
    let discrete = order
        .windows(2)
        .filter(|w| values[w[0]] != values[w[1]])
        .take(5)
        .count()
        < 5;
    let mut result = vec![0; n];
    let mut first = 0;
    let mut level = 0;
    while first < n {
        let mut end = first + 1;
        while end < n && values[order[end]] == values[order[first]] {
            end += 1;
        }
        let code = if discrete {
            level
        } else {
            (first + end) * 5 / (2 * n)
        };
        for &i in &order[first..end] {
            result[i] = code;
        }
        first = end;
        level += 1;
    }
    result
}

fn information(a: &[usize], b: &[usize], states: usize) -> f64 {
    let mut joint = vec![[0usize; 5]; states];
    let mut counts = [0usize; 5];
    for (&x, &y) in a.iter().zip(b) {
        joint[y][x] += 1;
        counts[x] += 1;
    }
    let n = a.len() as f64;
    let mut score = 0.;
    for row in joint {
        let marginal = row.iter().sum::<usize>() as f64;
        for (count, total) in row.into_iter().zip(counts) {
            if count > 0 {
                let p = count as f64 / n;
                score += p * (count as f64 * n / (total as f64 * marginal)).ln();
            }
        }
    }
    score
}

fn mrmr(x: &NumericBuffer, target: &ModelTarget, k: usize) -> Vec<RankedFeature> {
    let (outcomes, states) = match target {
        ModelTarget::Classification { labels, classes } => (labels.clone(), classes.len()),
        ModelTarget::Regression { values } => (codes(values), 5),
    };
    let columns: Vec<_> = (0..x.cols)
        .map(|j| codes(&super::selector::column(x, j)))
        .collect();
    let relevance: Vec<_> = columns
        .iter()
        .map(|c| information(c, &outcomes, states))
        .collect();
    let mut redundancy = vec![0.; x.cols];
    let mut chosen = vec![false; x.cols];
    let mut result = Vec::with_capacity(k);
    for step in 0..k {
        let mut best = RankedFeature {
            feature_index: 0,
            score: f64::NEG_INFINITY,
        };
        for j in 0..x.cols {
            let score = relevance[j] - redundancy[j] / step.max(1) as f64;
            if !chosen[j] && score > best.score {
                best = RankedFeature {
                    feature_index: j,
                    score,
                };
            }
        }
        chosen[best.feature_index] = true;
        if step + 1 < k {
            for j in 0..x.cols {
                if !chosen[j] {
                    redundancy[j] += information(&columns[j], &columns[best.feature_index], 5);
                }
            }
        }
        result.push(best);
    }
    result
}

/// Eliminate 15% of the starting width per step (at least one). Use a unit
/// penalty on the sum loss; the native estimators optimize the mean loss.
fn rfe(x: &NumericBuffer, target: &ModelTarget, k: usize) -> RadResult<Vec<RankedFeature>> {
    let lambda = 1. / x.rows as f64;
    let spec = match target {
        ModelTarget::Classification { .. } => ModelSpec::LR {
            lambda,
            tolerance: 1e-8,
            max_iterations: 2000,
        },
        ModelTarget::Regression { .. } => ModelSpec::Ridge {
            lambda,
            rank_tolerance: 1e-12,
        },
    };
    let step = (x.cols * 15 / 100).max(1);
    let mut retained: Vec<_> = (0..x.cols).collect();
    loop {
        let fit = models::fit(&spec, &take_columns(x, &retained), target)?;
        let importance = match fit.state {
            ModelState::Logistic { coefficients, .. } => {
                let mut norm = vec![0.0_f64; retained.len()];
                for row in coefficients.values.chunks_exact(retained.len()) {
                    for (value, weight) in norm.iter_mut().zip(row) {
                        *value = value.hypot(*weight);
                    }
                }
                norm
            }
            ModelState::Linear { coefficients, .. } => {
                coefficients.into_iter().map(f64::abs).collect()
            }
            _ => return Err(invalid("RFE needs linear model weights.")),
        };
        let mut ranked: Vec<_> = retained
            .iter()
            .zip(importance)
            .map(|(&feature_index, score)| RankedFeature {
                feature_index,
                score,
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then(a.feature_index.cmp(&b.feature_index))
        });
        if retained.len() == k {
            return Ok(ranked);
        }
        ranked.truncate(k.max(retained.len().saturating_sub(step)));
        retained = ranked.iter().map(|r| r.feature_index).collect();
        retained.sort_unstable();
    }
}

/// Return selected indices in score/selection order, with ties resolved by input order.
pub fn rank_features(
    x: &NumericBuffer,
    target: &ModelTarget,
    config: RankingConfig,
) -> RadResult<Vec<RankedFeature>> {
    models::design(x, true)?;
    target.validate(x.rows)?;
    if config.top_k == 0 || x.rows < 2 {
        return Err(invalid(
            "Ranking requires positive top_k and at least two training rows.",
        ));
    }
    let k = config.top_k.min(x.cols);
    match config.method {
        RankingMethod::Mrmr => Ok(mrmr(x, target, k)),
        RankingMethod::Rfe => rfe(x, target, k),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bins_do_not_split_equal_values() {
        assert_eq!(
            codes(&[4., 0., 1., 2., 2., 3., 5., 6.]),
            vec![3, 0, 0, 1, 1, 2, 4, 4]
        );
        assert_eq!(codes(&[-0., 0., 3., 2., 3.]), vec![0, 0, 2, 1, 2]);
    }

    #[test]
    fn prefer_a_distinct_signal_over_a_redundant_copy() {
        let x = models::buffer(
            8,
            3,
            vec![
                0., 0., 0., 0., 0., 1., 1., 1., 1., 1., 1., 0., 0., 0., 1., 0., 0., 0., 1., 1., 1.,
                1., 1., 0.,
            ],
        );
        let target = ModelTarget::Classification {
            classes: vec!["a".into(), "b".into()],
            labels: vec![0, 0, 1, 1, 0, 0, 1, 0],
        };
        let config = RankingConfig {
            method: RankingMethod::Mrmr,
            top_k: 2,
        };
        let result = rank_features(&x, &target, config).unwrap();
        assert_eq!(result[0].feature_index, 0);
        assert_eq!(result[1].feature_index, 2);
        assert!(rank_features(&x, &target, RankingConfig { top_k: 0, ..config }).is_err());
    }
}
