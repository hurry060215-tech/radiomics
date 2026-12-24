//! Right-censoring weights, horizon-specific clinical utility and competing risks.
use super::{
    counts, invalid, ordered, validate, validate_risk, ConcordanceResult, MetricStatus, ScoreRanks,
};
use crate::errors::RadResult;
use serde::{Deserialize, Serialize};

pub(super) struct Censoring(Vec<(f64, f64)>);

impl Censoring {
    pub(super) fn fit(time: &[f64], event: &[u8]) -> Self {
        let mut g = 1.;
        Self(
            counts(time, event)
                .into_iter()
                .map(|row| {
                    // Events at the same time precede censoring.
                    g *= 1. - row.censored as f64 / (row.at_risk - row.events).max(1) as f64;
                    (row.time, g)
                })
                .collect(),
        )
    }

    /// A failure precedes censoring at the same instant, so it is observed
    /// with probability G(t-). An event-free control at h instead needs G(h).
    pub(super) fn before(&self, t: f64) -> f64 {
        match self.0.partition_point(|v| v.0 < t) {
            0 => 1.,
            k => self.0[k - 1].1,
        }
    }

    pub(super) fn at(&self, t: f64) -> f64 {
        match self.0.partition_point(|v| v.0 <= t) {
            0 => 1.,
            k => self.0[k - 1].1,
        }
    }

    pub(super) fn unsupported(&self, t: f64) -> Option<MetricStatus> {
        if t > self.0.last().unwrap().0 {
            Some(MetricStatus::OutsideTrainingFollowup)
        } else if self.at(t) <= 0. {
            Some(MetricStatus::NoCensoringSupport)
        } else {
            None
        }
    }
}

/// Count pairs once. Uno uses only pairs whose earlier event is strictly before tau.
pub(super) fn concordance(
    time: &[f64],
    event: &[u8],
    risk: &[f64],
    ipcw: Option<(&Censoring, f64)>,
) -> RadResult<ConcordanceResult> {
    validate(time, event)?;
    validate_risk(time, risk)?;
    let mut ranks = ScoreRanks::new(risk);
    let mut comparable_pairs = 0;
    let mut at_risk = 0;
    let (mut total, mut credit) = (0., 0.);
    let order = ordered(time);
    for rows in order.chunk_by(|&i, &j| time[i] == time[j]).rev() {
        for &i in rows.iter().filter(|&&i| event[i] == 0) {
            ranks.insert(risk[i]);
            at_risk += 1;
        }
        for &i in rows.iter().filter(|&&i| event[i] == 1) {
            let weight = if let Some((g, tau)) = ipcw {
                if time[i] >= tau {
                    continue;
                }
                // Training follow-up and G(tau-) were checked before this loop.
                1. / g.before(time[i]).powi(2)
            } else {
                1.
            };
            let lower = ranks.sorted.partition_point(|&v| v < risk[i]);
            let upper = ranks.sorted.partition_point(|&v| v <= risk[i]);
            credit +=
                weight * (ranks.count_through(lower) + ranks.count_through(upper)) as f64 / 2.;
            total += weight * at_risk as f64;
            comparable_pairs += at_risk;
        }
        for &i in rows.iter().filter(|&&i| event[i] == 1) {
            ranks.insert(risk[i]);
            at_risk += 1;
        }
    }
    if !total.is_finite() || !credit.is_finite() {
        return Err(invalid("Concordance weights exceed numerical range."));
    }
    let available = comparable_pairs > 0;
    Ok(ConcordanceResult {
        status: if available {
            MetricStatus::Ok
        } else {
            MetricStatus::NoComparablePairs
        },
        comparable_pairs,
        c_index: available.then(|| credit / total),
    })
}

pub fn uno_c_index(
    train_time: &[f64],
    train_event: &[u8],
    time: &[f64],
    event: &[u8],
    risk: &[f64],
    tau: f64,
) -> RadResult<ConcordanceResult> {
    validate(train_time, train_event)?;
    if !tau.is_finite() || tau <= 0. {
        return Err(invalid("Specify a finite positive Uno truncation time."));
    }
    let g = Censoring::fit(train_time, train_event);
    // Uno truncation excludes events exactly at tau, so censoring at tau
    // itself cannot invalidate earlier pairs.
    let unsupported = if tau > g.0.last().unwrap().0 {
        Some(MetricStatus::OutsideTrainingFollowup)
    } else if g.before(tau) <= 0. {
        Some(MetricStatus::NoCensoringSupport)
    } else {
        None
    };
    if let Some(status) = unsupported {
        validate(time, event)?;
        validate_risk(time, risk)?;
        return Ok(ConcordanceResult {
            status,
            comparable_pairs: 0,
            c_index: None,
        });
    }
    concordance(time, event, risk, Some((&g, tau)))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionPoint {
    pub threshold: f64,
    pub net_benefit: f64,
    pub treat_all: f64,
    pub treat_none: f64,
    pub predicted_high: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HorizonScore {
    pub horizon: f64,
    pub status: MetricStatus,
    pub brier: Option<f64>,
    pub curve: Vec<DecisionPoint>,
}

/// IPCW Brier loss and decision curve for a prespecified prediction time.
pub fn score_horizon(
    train_time: &[f64],
    train_event: &[u8],
    time: &[f64],
    event: &[u8],
    survival: &[f64],
    horizon: f64,
    thresholds: &[f64],
) -> RadResult<HorizonScore> {
    validate(train_time, train_event)?;
    validate(time, event)?;
    if !horizon.is_finite()
        || horizon <= 0.
        || thresholds
            .iter()
            .any(|p| !p.is_finite() || *p <= 0. || *p >= 1.)
        || thresholds.windows(2).any(|p| p[0] >= p[1])
    {
        return Err(invalid(
            "Require a finite positive horizon and increasing thresholds in (0,1).",
        ));
    }
    let g = Censoring::fit(train_time, train_event);
    if let Some(status) = g.unsupported(horizon) {
        return Ok(HorizonScore {
            horizon,
            status,
            brier: None,
            curve: vec![],
        });
    }
    if survival.len() != time.len() || survival.iter().any(|p| !(0.0..=1.0).contains(p)) {
        return Err(invalid(
            "One survival probability in [0,1] is required per record.",
        ));
    }
    let mut brier = 0.;
    let mut cases = 0.;
    let mut controls = 0.;
    let mut treated = vec![(0., 0., 0usize); thresholds.len()];
    for i in 0..time.len() {
        let risk = 1. - survival[i];
        let (w_pos, w_neg) = if time[i] > horizon {
            (0., 1. / g.at(horizon))
        } else if event[i] == 1 {
            (1. / g.before(time[i]), 0.)
        } else {
            (0., 0.)
        };
        cases += w_pos;
        controls += w_neg;
        brier += w_pos * survival[i].powi(2) + w_neg * risk.powi(2);
        for (&threshold, (pos, neg, n)) in thresholds.iter().zip(&mut treated) {
            if risk >= threshold {
                *pos += w_pos;
                *neg += w_neg;
                *n += 1;
            }
        }
    }
    if !(brier + cases + controls).is_finite() {
        return Err(invalid("Inverse censoring weights exceed numerical range."));
    }
    if cases + controls == 0. {
        return Ok(HorizonScore {
            horizon,
            status: MetricStatus::NoInformativeEvents,
            brier: None,
            curve: vec![],
        });
    }
    let n = time.len() as f64;
    let curve = thresholds
        .iter()
        .zip(treated)
        .map(|(&threshold, (pos, neg, predicted_high))| {
            let cost = threshold / (1. - threshold);
            DecisionPoint {
                threshold,
                net_benefit: (pos - neg * cost) / n,
                treat_all: (cases - controls * cost) / n,
                treat_none: 0.,
                predicted_high,
            }
        })
        .collect();
    Ok(HorizonScore {
        horizon,
        status: MetricStatus::Ok,
        brier: Some(brier / n),
        curve,
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IncidencePoint {
    pub time: f64,
    pub at_risk: usize,
    pub events: usize,
    pub competing_events: usize,
    pub censored: usize,
    pub event_free: f64,
    pub cumulative_incidence: f64,
}

/// Aalen–Johansen cumulative incidence for one cause; zero indicates censoring.
pub fn aalen_johansen(time: &[f64], event: &[u32], cause: u32) -> RadResult<Vec<IncidencePoint>> {
    if cause == 0
        || time.is_empty()
        || time.len() != event.len()
        || time.iter().any(|v| !v.is_finite() || *v < 0.)
    {
        return Err(invalid(
            "Use aligned nonnegative time and cause codes, and a positive cause of interest.",
        ));
    }
    let mut at_risk = time.len();
    let mut event_free = 1.;
    let mut cumulative_incidence = 0.;
    let mut result = Vec::new();
    let order = ordered(time);
    for group in order.chunk_by(|&i, &j| time[i] == time[j]) {
        let events = group.iter().filter(|&&i| event[i] == cause).count();
        let censored = group.iter().filter(|&&i| event[i] == 0).count();
        let competing_events = group.len() - events - censored;
        cumulative_incidence += event_free * events as f64 / at_risk as f64;
        event_free *= 1. - (events + competing_events) as f64 / at_risk as f64;
        result.push(IncidencePoint {
            time: time[group[0]],
            at_risk,
            events,
            competing_events,
            censored,
            event_free,
            cumulative_incidence,
        });
        at_risk -= group.len();
    }
    Ok(result)
}
