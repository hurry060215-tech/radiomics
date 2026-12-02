//! Additional Original descriptors, computed from the same ROI and count matrices.
use super::{entropy, quantile, CountMatrix};
use nalgebra::DMatrix;
use std::collections::BTreeMap;

pub(super) fn first_order(
    values: &[f64],
    energy: f64,
    voxel_measure: f64,
) -> Vec<(&'static str, f64)> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let lo = quantile(&sorted, 0.10);
    let hi = quantile(&sorted, 0.90);
    let trimmed =
        &sorted[sorted.partition_point(|v| *v < lo)..sorted.partition_point(|v| *v <= hi)];
    let mean = trimmed.iter().sum::<f64>() / trimmed.len() as f64;
    let deviation = trimmed.iter().map(|v| (v - mean).abs()).sum::<f64>() / trimmed.len() as f64;
    vec![
        ("RobustMeanAbsoluteDeviation", deviation),
        ("TotalEnergy", energy * voxel_measure),
    ]
}

// Haralick's second eigenvalue of Q. Occupied gray levels are represented in
// their original order, including levels isolated in a particular direction.
fn maximal_correlation(p: &DMatrix<f64>, marginal: &[f64]) -> f64 {
    if marginal.len() == 1 {
        return 1.;
    }
    let weighted = DMatrix::from_fn(p.nrows(), p.ncols(), |i, k| {
        p[(i, k)] / (marginal[i] * marginal[k] + f64::EPSILON)
    });
    let q = weighted * p.transpose();
    let mut roots = q.complex_eigenvalues().as_slice().to_vec();
    roots.sort_by(|a, b| a.re.total_cmp(&b.re).then_with(|| a.im.total_cmp(&b.im)));
    let second = roots[roots.len() - 2];
    // Real part of the complex principal square root, including tiny roundoff.
    ((second.norm() + second.re) * 0.5).sqrt()
}

pub(super) fn glcm(matrix: &CountMatrix) -> Vec<(&'static str, f64)> {
    const NAMES: [&str; 14] = [
        "Autocorrelation",
        "ClusterProminence",
        "ClusterShade",
        "ClusterTendency",
        "DifferenceEntropy",
        "DifferenceVariance",
        "Idmn",
        "Idn",
        "Imc1",
        "Imc2",
        "InverseVariance",
        "MCC",
        "SumAverage",
        "SumEntropy",
    ];
    let total = matrix.total();
    if total == 0.0 {
        return NAMES.into_iter().map(|name| (name, f64::NAN)).collect();
    }
    let levels = &matrix.row_values;
    let ng = f64::from(*levels.last().unwrap());
    let mut p = DMatrix::zeros(levels.len(), levels.len());
    let mut marginal = vec![0.; levels.len()];
    let mut differences = BTreeMap::<u32, f64>::new();
    let mut sums = BTreeMap::<u64, f64>::new();
    let mut autocorr = 0.;
    let mut idmn = 0.;
    let mut idn = 0.;
    let mut inverse_variance = 0.;
    for (row, &gray) in levels.iter().enumerate() {
        for (col, &other) in matrix.column_values.iter().enumerate() {
            let probability = matrix.counts[row * matrix.column_values.len() + col] as f64 / total;
            if probability == 0. {
                continue;
            }
            let j = levels
                .binary_search(&other)
                .expect("symmetric GLCM gray-level axis");
            p[(row, j)] = probability;
            marginal[row] += probability;
            let delta = gray.abs_diff(other);
            *differences.entry(delta).or_default() += probability;
            *sums.entry(u64::from(gray) + u64::from(other)).or_default() += probability;
            autocorr += f64::from(gray) * f64::from(other) * probability;
            let scaled = f64::from(delta) / ng;
            idmn += probability / (1. + scaled * scaled);
            idn += probability / (1. + scaled);
            if delta != 0 {
                inverse_variance += probability / f64::from(delta).powi(2);
            }
        }
    }
    let sum_mean = sums.iter().map(|(&g, &v)| g as f64 * v).sum::<f64>();
    let cluster = |power: i32| {
        sums.iter()
            .map(|(&g, &v)| (g as f64 - sum_mean).powi(power) * v)
            .sum()
    };
    let diff_mean = differences
        .iter()
        .map(|(&d, &v)| f64::from(d) * v)
        .sum::<f64>();
    let diff_var = differences
        .iter()
        .map(|(&d, &v)| (f64::from(d) - diff_mean).powi(2) * v)
        .sum();
    let hx = entropy(marginal.iter().copied());
    let hxy = entropy(p.iter().copied());
    let mut hxy1 = 0.;
    let mut hxy2 = 0.;
    for (i, &px) in marginal.iter().enumerate() {
        for (j, &py) in marginal.iter().enumerate() {
            let product = px * py;
            let information = -(product + f64::EPSILON).log2();
            hxy1 += p[(i, j)] * information;
            hxy2 += product * information;
        }
    }
    let imc1 = if hx == 0. { 0. } else { (hxy - hxy1) / hx };
    let imc2 = (1. - (-2. * (hxy2 - hxy)).exp()).max(0.).sqrt();
    let values = [
        autocorr,
        cluster(4),
        cluster(3),
        cluster(2),
        entropy(differences.values().copied()),
        diff_var,
        idmn,
        idn,
        imc1,
        imc2,
        inverse_variance,
        maximal_correlation(&p, &marginal),
        sum_mean,
        entropy(sums.values().copied()),
    ];
    NAMES.into_iter().zip(values).collect()
}

pub(super) fn size_features(matrix: &CountMatrix, family: &str) -> Vec<(&'static str, f64)> {
    let n = matrix.total();
    let (mut low, mut high, mut short_low, mut short_high, mut long_low, mut long_high) =
        (0., 0., 0., 0., 0., 0.);
    let (mut mean_gray, mut mean_size) = (0., 0.);
    for (gray, size, count) in matrix.entries() {
        let prob = count / n;
        let i = f64::from(gray);
        let j = f64::from(size);
        let g2 = i * i;
        let s2 = j * j;
        low += prob / g2;
        high += prob * g2;
        short_low += prob / (g2 * s2);
        short_high += prob * g2 / s2;
        long_low += prob * s2 / g2;
        long_high += prob * g2 * s2;
        mean_gray += prob * i;
        mean_size += prob * j;
    }
    let names = match family {
        "glrlm" => [
            "LowGrayLevelRunEmphasis",
            "HighGrayLevelRunEmphasis",
            "ShortRunLowGrayLevelEmphasis",
            "ShortRunHighGrayLevelEmphasis",
            "LongRunLowGrayLevelEmphasis",
            "LongRunHighGrayLevelEmphasis",
        ],
        "glszm" => [
            "LowGrayLevelZoneEmphasis",
            "HighGrayLevelZoneEmphasis",
            "SmallAreaLowGrayLevelEmphasis",
            "SmallAreaHighGrayLevelEmphasis",
            "LargeAreaLowGrayLevelEmphasis",
            "LargeAreaHighGrayLevelEmphasis",
        ],
        "gldm" => [
            "LowGrayLevelEmphasis",
            "HighGrayLevelEmphasis",
            "SmallDependenceLowGrayLevelEmphasis",
            "SmallDependenceHighGrayLevelEmphasis",
            "LargeDependenceLowGrayLevelEmphasis",
            "LargeDependenceHighGrayLevelEmphasis",
        ],
        _ => unreachable!("run, zone or dependence family"),
    };
    let mut out: Vec<_> = names
        .into_iter()
        .zip([low, high, short_low, short_high, long_low, long_high])
        .collect();
    if family != "gldm" {
        let (mut vg, mut vs) = (0., 0.);
        for (gray, size, count) in matrix.entries() {
            vg += (f64::from(gray) - mean_gray).powi(2) * count / n;
            vs += (f64::from(size) - mean_size).powi(2) * count / n;
        }
        out.push(("GrayLevelVariance", vg));
        out.push((
            if family == "glrlm" {
                "RunVariance"
            } else {
                "ZoneVariance"
            },
            vs,
        ));
    }
    out
}
