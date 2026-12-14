//! Paired binary risk comparison. The two models always use the same bootstrap rows.
use super::{invalid, kernel, RadResult};
use crate::{auc, random::legacy_binary_bootstrap, statistics::quantile_linear};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IncrementConfig {
    /// Empty cut points specify category-free (continuous) NRI.
    pub cutoffs: Vec<f64>,
    pub replicates: usize,
    pub confidence: f64,
    pub seed: u32,
}

#[derive(Debug, Serialize)]
pub struct Interval {
    pub metric: &'static str,
    pub estimate: f64,
    pub lower: f64,
    pub upper: f64,
}

fn statistics(labels: &[u8], base: &[f64], candidate: &[f64], cuts: &[f64]) -> RadResult<[f64; 6]> {
    let difference = auc(labels, candidate).map_err(kernel)? - auc(labels, base).map_err(kernel)?;
    let mut changes = [0.; 2];
    let mut movement = [0.; 2];
    let mut count = [0.; 2];
    let mut brier = 0.;
    for ((&label, &a), &b) in labels.iter().zip(base).zip(candidate) {
        let i = usize::from(label);
        count[i] += 1.;
        changes[i] += b - a;
        let direction = if cuts.is_empty() {
            f64::from(b > a) - f64::from(a > b)
        } else {
            let old = cuts.partition_point(|t| a >= *t);
            let new = cuts.partition_point(|t| b >= *t);
            f64::from(new > old) - f64::from(old > new)
        };
        movement[i] += direction;
        brier += (a - f64::from(label)).powi(2) - (b - f64::from(label)).powi(2);
    }
    let event = movement[1] / count[1];
    let nonevent = -movement[0] / count[0];
    Ok([
        difference,
        brier / labels.len() as f64,
        changes[1] / count[1] - changes[0] / count[0],
        event,
        nonevent,
        event + nonevent,
    ])
}

pub fn compare(
    labels: &[u8],
    base: &[f64],
    candidate: &[f64],
    config: &IncrementConfig,
) -> RadResult<Vec<Interval>> {
    if config.cutoffs.iter().any(|v| !(*v > 0. && *v < 1.))
        || config.cutoffs.windows(2).any(|w| w[0] >= w[1])
        || !(config.confidence > 0. && config.confidence < 1.)
        || config.replicates < 2
    {
        return Err(invalid("Ordered distinct cutoffs in (0,1), confidence in (0,1) and at least two draws are required."));
    }
    let estimates = statistics(labels, base, candidate, &config.cutoffs)?;
    let mut values: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::new());
    for rows in legacy_binary_bootstrap(labels, config.replicates, config.seed)? {
        let subset: Vec<_> = rows.iter().map(|&i| labels[i]).collect();
        let old: Vec<_> = rows.iter().map(|&i| base[i]).collect();
        let new: Vec<_> = rows.iter().map(|&i| candidate[i]).collect();
        let replicate = statistics(&subset, &old, &new, &config.cutoffs)?;
        for (column, value) in values.iter_mut().zip(replicate) {
            column.push(value);
        }
    }
    let alpha = (1. - config.confidence) / 2.;
    [
        "auc_gain",
        "brier_reduction",
        "idi",
        "nri_event",
        "nri_nonevent",
        "nri",
    ]
    .into_iter()
    .enumerate()
    .map(|(i, metric)| {
        Ok(Interval {
            metric,
            estimate: estimates[i],
            lower: quantile_linear(&values[i], alpha)?,
            upper: quantile_linear(&values[i], 1. - alpha)?,
        })
    })
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reclassification_respects_threshold_equality_and_unmoved_pairs() {
        let y = [1, 1, 0, 0];
        let a = [0.1, 0.6, 0.7, 0.2];
        let b = [0.5, 0.6, 0.3, 0.4];
        let values = statistics(&y, &a, &b, &[0.5]).unwrap();
        assert_eq!(values[3..], [0.5, 0.5, 1.]);
        assert!((values[2] - 0.3).abs() < 1e-12);
        assert_eq!(statistics(&y, &a, &b, &[]).unwrap()[5], 0.5);
        assert_eq!(statistics(&y, &a, &a, &[]).unwrap(), [0.; 6]);
        assert!(statistics(&y, &a[..2], &b, &[]).is_err());
    }
}
