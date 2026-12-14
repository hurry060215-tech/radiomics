//! Empirical Bayes location/scale harmonization on a training design.
//! Each row is one observation. Batch indicator columns are constructed here.
use crate::{
    contracts::NumericBuffer,
    errors::{ErrorCode, RadResult, RadiomicsError},
    models::buffer,
};
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

fn invalid(message: &str) -> RadiomicsError {
    RadiomicsError::new(ErrorCode::InvalidInput, message)
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    Parametric,
    Nonparametric,
    LocationScale,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub method: Method,
    pub reference: Option<usize>,
    /// Ridge penalties for the nonlinear part of the additive design only.
    pub penalties: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Adjustment {
    pub count: usize,
    pub location: Vec<f64>,
    pub variance: Vec<f64>,
    pub zero_variance: Vec<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Harmonizer {
    pub config: Config,
    pub intercept: Vec<f64>,
    pub coefficients: NumericBuffer,
    pub scale: Vec<f64>,
    pub batches: Vec<Adjustment>,
    pub constants: Vec<usize>,
}

fn validate_inputs(x: &NumericBuffer, design: &NumericBuffer, batch: &[usize]) -> RadResult<()> {
    x.validate()?;
    design.validate()?;
    if x.rows == 0
        || x.cols == 0
        || design.rows != x.rows
        || batch.len() != x.rows
        || x.missing.contains(&true)
        || design.missing.contains(&true)
    {
        return Err(invalid(
            "ComBat requires a nonempty complete matrix with matching design and batch rows.",
        ));
    }
    Ok(())
}

fn moments(v: &[f64]) -> (f64, f64) {
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let variance = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (v.len() - 1) as f64;
    (mean, variance)
}

fn posterior(
    mean: &[f64],
    variance: &[f64],
    n: usize,
    method: Method,
) -> RadResult<(Vec<f64>, Vec<f64>)> {
    if method == Method::LocationScale || mean.len() < 2 {
        return Ok((mean.to_vec(), variance.to_vec()));
    }
    let size = n as f64;
    let mut loc = Vec::with_capacity(mean.len());
    let mut var = Vec::with_capacity(mean.len());
    let (prior_loc, between) = moments(mean);
    let (prior_scale, spread) = moments(variance);
    for (j, (&center, &v)) in mean.iter().zip(variance).enumerate() {
        let sse = v * (size - 1.);
        if method == Method::Nonparametric {
            // Leave this feature out of its empirical prior. Computing in log
            // space avoids underflow even for large, well separated cohorts.
            let mut peak = f64::NEG_INFINITY;
            let mut weight = 0.;
            let mut xsum = 0.;
            let mut dsum = 0.;
            for (i, (&g, &d)) in mean.iter().zip(variance).enumerate() {
                if i == j {
                    continue;
                }
                let log_w = -0.5 * (size * d.ln() + (sse + size * (g - center).powi(2)) / d);
                if !log_w.is_finite() {
                    continue;
                }
                if log_w > peak {
                    let factor = (peak - log_w).exp();
                    xsum *= factor;
                    dsum *= factor;
                    weight *= factor;
                    peak = log_w;
                }
                let w = (log_w - peak).exp();
                xsum += w * g;
                dsum += w * d;
                weight += w;
            }
            if weight == 0. {
                return Err(invalid(
                    "Degenerate empirical prior. Check feature scaling.",
                ));
            }
            loc.push(xsum / weight);
            var.push(dsum / weight);
        } else {
            let mut d = v;
            let mut converged = false;
            for _ in 0..1000 {
                let g = (size * between * center + d * prior_loc) / (size * between + d);
                let residual = sse + size * (g - center).powi(2);
                // Multiply the inverse-gamma moment expression by spread,
                // including its continuous limit when all variances agree.
                let d_next = (spread * (residual * 0.5 + prior_scale) + prior_scale.powi(3))
                    / (spread * (size * 0.5 + 1.) + prior_scale.powi(2));
                if (d_next - d).abs() <= 1e-10 * d.abs().max(1e-12) {
                    loc.push(g);
                    var.push(d_next);
                    converged = true;
                    break;
                }
                d = d_next;
            }
            if !converged {
                return Err(RadiomicsError::new(
                    ErrorCode::Convergence,
                    "ComBat posterior did not converge.",
                ));
            }
        }
    }
    Ok((loc, var))
}

fn groups(batch: &[usize]) -> RadResult<Vec<Vec<usize>>> {
    let largest = *batch
        .iter()
        .max()
        .ok_or_else(|| invalid("No batch labels."))?;
    if largest >= batch.len() {
        return Err(invalid("Invalid batch indices."));
    }
    let mut rows = vec![Vec::new(); largest + 1];
    for (i, &b) in batch.iter().enumerate() {
        rows[b].push(i);
    }
    if rows.iter().any(|r| r.len() < 2) {
        return Err(invalid(
            "Each fitted center requires at least two observations.",
        ));
    }
    Ok(rows)
}

impl Harmonizer {
    pub fn validate(&self) -> RadResult<()> {
        self.coefficients.validate()?;
        let p = self.intercept.len();
        if p == 0
            || self.batches.len() < 2
            || self.coefficients.cols != p
            || self.coefficients.missing.contains(&true)
            || self.config.penalties.len() != self.coefficients.rows
            || self
                .config
                .penalties
                .iter()
                .any(|d| !d.is_finite() || *d < 0.)
            || self
                .config
                .reference
                .is_some_and(|i| i >= self.batches.len())
            || self.scale.len() != p
            || self.scale.iter().any(|x| !x.is_finite() || *x <= 0.)
            || self.intercept.iter().any(|x| !x.is_finite())
            || self.constants.iter().any(|&j| j >= p)
            || self.constants.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(invalid("Inconsistent harmonization state."));
        }
        for (b, a) in self.batches.iter().enumerate() {
            if a.count < 2
                || a.location.len() != p
                || a.variance.len() != p
                || a.zero_variance.iter().any(|&j| j >= p)
                || a.location.iter().any(|v| !v.is_finite())
                || a.variance.iter().any(|v| !v.is_finite() || *v <= 0.)
                || (self.config.reference == Some(b)
                    && (a.location.iter().any(|&v| v != 0.) || a.variance.iter().any(|&v| v != 1.)))
            {
                return Err(invalid("Invalid center-specific ComBat parameters."));
            }
        }
        Ok(())
    }

    fn expected(&self, design: &NumericBuffer, row: usize, col: usize) -> f64 {
        let width = self.intercept.len();
        self.intercept[col]
            + (0..design.cols)
                .map(|j| {
                    design.values[row * design.cols + j] * self.coefficients.values[j * width + col]
                })
                .sum::<f64>()
    }

    fn adjustment(
        &self,
        data: &NumericBuffer,
        design: &NumericBuffer,
        rows: &[usize],
    ) -> RadResult<Adjustment> {
        let mut result = Adjustment {
            count: rows.len(),
            location: vec![0.; data.cols],
            variance: vec![1.; data.cols],
            zero_variance: vec![],
        };
        let mut means = vec![];
        let mut variances = vec![];
        let mut active = vec![];
        for j in 0..data.cols {
            if self.constants.binary_search(&j).is_ok() {
                continue;
            }
            let values: Vec<_> = rows
                .iter()
                .map(|&i| {
                    (data.values[i * data.cols + j] - self.expected(design, i, j)) / self.scale[j]
                })
                .collect();
            let (mu, v) = moments(&values);
            if !mu.is_finite() || !v.is_finite() {
                return Err(invalid("Non-finite standardized observations."));
            }
            if v <= 1e-24 {
                result.zero_variance.push(j);
                result.location[j] = mu;
            } else {
                active.push(j);
                means.push(mu);
                variances.push(v);
            }
        }
        let (locations, vars) = posterior(&means, &variances, rows.len(), self.config.method)?;
        for ((&j, g), d) in active.iter().zip(locations).zip(vars) {
            result.location[j] = g;
            result.variance[j] = d;
        }
        Ok(result)
    }

    /// Estimate parameters for additional centers on an explicit independent calibration sample.
    pub fn extend(
        &self,
        x: &NumericBuffer,
        design: &NumericBuffer,
        batch: &[usize],
    ) -> RadResult<Self> {
        self.validate()?;
        validate_inputs(x, design, batch)?;
        if x.cols != self.scale.len() || design.cols != self.coefficients.rows {
            return Err(invalid(
                "Calibration design differs from the fitted schema.",
            ));
        }
        let mut next = self.clone();
        for rows in groups(batch)? {
            next.batches.push(self.adjustment(x, design, &rows)?);
        }
        next.validate()?;
        Ok(next)
    }

    pub fn transform(
        &self,
        x: &NumericBuffer,
        design: &NumericBuffer,
        batch: &[usize],
    ) -> RadResult<NumericBuffer> {
        self.validate()?;
        validate_inputs(x, design, batch)?;
        if x.cols != self.scale.len() || design.cols != self.coefficients.rows {
            return Err(invalid("Prediction design differs from the fitted schema."));
        }
        let mut out = x.clone();
        for (i, &index) in batch.iter().enumerate() {
            let a = self
                .batches
                .get(index)
                .ok_or_else(|| invalid("Unknown center."))?;
            if Some(index) == self.config.reference {
                continue;
            }
            for j in 0..x.cols {
                if self.constants.binary_search(&j).is_ok() {
                    continue;
                }
                let expected = self.expected(design, i, j);
                let value = x.values[i * x.cols + j];
                out.values[i * x.cols + j] = expected
                    + (value - expected - a.location[j] * self.scale[j]) / a.variance[j].sqrt();
            }
        }
        out.validate()?;
        Ok(out)
    }
}

pub fn fit(
    x: &NumericBuffer,
    design: &NumericBuffer,
    batch: &[usize],
    config: Config,
) -> RadResult<Harmonizer> {
    validate_inputs(x, design, batch)?;
    let groups = groups(batch)?;
    let n = x.rows;
    let m = groups.len();
    let q = design.cols;
    let p = x.cols;
    if m < 2
        || config.reference.is_some_and(|i| i >= m)
        || config.penalties.len() != q
        || config.penalties.iter().any(|d| !d.is_finite() || *d < 0.)
    {
        return Err(invalid(
            "ComBat requires at least two centers and a valid reference and design.",
        ));
    }
    let extra = config.penalties.iter().filter(|&&v| v > 0.).count();
    if m + q >= n + extra {
        return Err(invalid("Insufficient residual degrees of freedom."));
    }
    let mut a = DMatrix::<f64>::zeros(n + extra, m + q);
    for (i, &b) in batch.iter().enumerate() {
        a[(i, b)] = 1.;
        for j in 0..q {
            a[(i, m + j)] = design.values[i * q + j];
        }
    }
    let mut penalty_row = n;
    for (j, &value) in config.penalties.iter().enumerate() {
        if value > 0. {
            a[(penalty_row, m + j)] = value.sqrt();
            penalty_row += 1;
        }
    }
    let y = DMatrix::from_fn(
        n + extra,
        p,
        |i, j| if i < n { x.values[i * p + j] } else { 0. },
    );
    let svd = a.clone().svd(true, true);
    let tolerance = svd.singular_values.max() * 1e-12;
    if svd.singular_values.min() <= tolerance {
        return Err(invalid(
            "Confounded or linearly dependent center and covariate design.",
        ));
    }
    let beta = svd
        .solve(&y, tolerance)
        .map_err(|_| invalid("Failed to solve ComBat training design."))?;
    let residual = y - a * &beta;
    let mut intercept = vec![0.; p];
    let mut scale = vec![1.; p];
    let mut weights = vec![];
    let mut constants = vec![];
    for j in 0..p {
        let reference = config.reference;
        intercept[j] = if let Some(r) = reference {
            beta[(r, j)]
        } else {
            (0..m)
                .map(|b| beta[(b, j)] * (groups[b].len() as f64 / n as f64))
                .sum()
        };
        let mut squared = 0.;
        let mut count = 0;
        for (i, &b) in batch.iter().enumerate() {
            if reference.is_none() || reference == Some(b) {
                squared += residual[(i, j)].powi(2);
                count += 1;
            }
        }
        if (1..n).all(|i| x.values[i * p + j] == x.values[j]) {
            constants.push(j);
            continue;
        }
        let magnitude = (0..n).map(|i| x.values[i * p + j].abs()).fold(0., f64::max);
        scale[j] = (squared / count as f64).sqrt();
        if scale[j] <= 1e-12 * magnitude {
            return Err(invalid("No residual variation after adjustment. Check confounding or a constant reference site."));
        }
    }
    for i in 0..q {
        for j in 0..p {
            weights.push(beta[(m + i, j)]);
        }
    }
    let mut model = Harmonizer {
        config,
        intercept,
        scale,
        coefficients: buffer(q, p, weights),
        batches: Vec::with_capacity(m),
        constants,
    };
    for (b, rows) in groups.iter().enumerate() {
        let adj = if model.config.reference == Some(b) {
            Adjustment {
                count: rows.len(),
                location: vec![0.; p],
                variance: vec![1.; p],
                zero_variance: vec![],
            }
        } else {
            model.adjustment(x, design, rows)?
        };
        model.batches.push(adj);
    }
    model.validate()?;
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn location_scale_centers_and_scales_with_fixed_covariates() {
        let x = buffer(
            6,
            2,
            vec![1., 4., 2., 4., 3., 4., 10., 4., 12., 4., 14., 4.],
        );
        let blocks = [0, 0, 0, 1, 1, 1];
        let d = buffer(6, 0, vec![]);
        let cfg = Config {
            method: Method::LocationScale,
            reference: None,
            penalties: vec![],
        };
        let h = fit(&x, &d, &blocks, cfg).unwrap();
        let out = h.transform(&x, &d, &blocks).unwrap();
        for i in 0..3 {
            assert!((out.values[2 * i] - out.values[2 * i + 6]).abs() < 1e-12);
            assert_eq!(out.values[2 * i + 1], 4.);
        }
        let mut bad = h;
        bad.batches[0].variance[0] = -1.;
        assert!(bad.transform(&x, &d, &blocks).is_err());
    }
}
