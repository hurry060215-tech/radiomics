//! Masked, multi-scale voxel features with global ROI bin edges and local pair counts.
use super::{invalid, RadResult};
use crate::contracts::{Discretization, ImageVolume, MaskVolume};
use crate::features::{coordinates, directions, discretize, shifted};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalFeature {
    Intensity,
    Gray,
    Count,
    Mean,
    Variance,
    Std,
    Minimum,
    Maximum,
    Range,
    Energy,
    Rms,
    Entropy,
    Uniformity,
    PairCount,
    Contrast,
    Dissimilarity,
    Homogeneity,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalConfig {
    pub features: Vec<LocalFeature>,
    pub radii: Vec<usize>,
    pub in_plane: bool,
    pub discretization: Discretization,
    pub label: u32,
    pub n_jobs: usize,
}

#[derive(Default)]
struct Window {
    count: usize,
    mean: f64,
    m2: f64,
    min: f64,
    max: f64,
    energy: f64,
    pairs: usize,
    contrast: f64,
    dissimilarity: f64,
    homogeneity: f64,
    entropy: f64,
    uniformity: f64,
}

impl Window {
    fn observe(&mut self, value: f64) {
        if self.count == 0 {
            self.min = value;
            self.max = value;
        }
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / self.count as f64;
        self.m2 += delta * (value - self.mean);
        self.energy += value * value;
        self.min = self.min.min(value);
        self.max = self.max.max(value);
    }

    fn pair(&mut self, a: u32, b: u32) {
        let delta = f64::from(a.abs_diff(b));
        self.pairs += 1;
        self.contrast += delta * delta;
        self.dissimilarity += delta;
        self.homogeneity += 1. / (1. + delta * delta);
    }

    fn histogram(&mut self, labels: &mut [u32]) {
        labels.sort_unstable();
        let mut start = 0;
        while start < labels.len() {
            let mut end = start + 1;
            while end < labels.len() && labels[start] == labels[end] {
                end += 1;
            }
            let p = (end - start) as f64 / labels.len() as f64;
            self.entropy -= p * p.log2();
            self.uniformity += p * p;
            start = end;
        }
    }

    fn get(&self, feature: LocalFeature, value: f64, gray: u32) -> f64 {
        let n = self.count.max(1) as f64;
        let edges = self.pairs.max(1) as f64;
        match feature {
            LocalFeature::Intensity => value,
            LocalFeature::Gray => f64::from(gray),
            LocalFeature::Count => self.count as f64,
            LocalFeature::Mean => self.mean,
            LocalFeature::Variance => self.m2 / n,
            LocalFeature::Std => (self.m2 / n).sqrt(),
            LocalFeature::Minimum => self.min,
            LocalFeature::Maximum => self.max,
            LocalFeature::Range => self.max - self.min,
            LocalFeature::Energy => self.energy,
            LocalFeature::Rms => (self.energy / n).sqrt(),
            LocalFeature::Entropy => self.entropy,
            LocalFeature::Uniformity => self.uniformity,
            LocalFeature::PairCount => self.pairs as f64,
            LocalFeature::Contrast => self.contrast / edges,
            LocalFeature::Dissimilarity => self.dissimilarity / edges,
            LocalFeature::Homogeneity if self.pairs == 0 => f64::NAN,
            LocalFeature::Homogeneity => self.homogeneity / edges,
        }
    }
}

struct Neighborhood<'a> {
    shape: [usize; 3],
    values: &'a [f64],
    discrete: &'a [u32],
    offsets: Vec<[i32; 3]>,
    in_plane: bool,
    histogram: bool,
}

impl Neighborhood<'_> {
    fn at(&self, index: usize, radius: usize, labels: &mut Vec<u32>) -> Window {
        let point = coordinates(index, self.shape);
        let r = [radius, radius, if self.in_plane { 0 } else { radius }];
        let lo: [usize; 3] = std::array::from_fn(|d| point[d].saturating_sub(r[d]));
        let hi: [usize; 3] =
            std::array::from_fn(|d| point[d].saturating_add(r[d]).min(self.shape[d] - 1));
        let mut stats = Window::default();
        labels.clear();
        for z in lo[2]..=hi[2] {
            for y in lo[1]..=hi[1] {
                let start = (z * self.shape[1] + y) * self.shape[0];
                for x in lo[0]..=hi[0] {
                    let i = start + x;
                    let gray = self.discrete[i];
                    if gray == 0 {
                        continue;
                    }
                    stats.observe(self.values[i]);
                    if self.histogram {
                        labels.push(gray);
                    }
                    let p = [x, y, z];
                    for &offset in &self.offsets {
                        if (0..3).any(|d| {
                            (offset[d] < 0 && p[d] == lo[d]) || (offset[d] > 0 && p[d] == hi[d])
                        }) {
                            continue;
                        }
                        if let Some(j) = shifted(p, offset, self.shape) {
                            let other = self.discrete[j];
                            if other > 0 {
                                stats.pair(gray, other);
                            }
                        }
                    }
                }
            }
        }
        if self.histogram {
            stats.histogram(labels);
        }
        stats
    }
}

/// Rows follow the selected voxels in x-fastest storage order. Columns are
/// ordered first by radius, then by feature, exactly as requested.
pub fn maps(image: &ImageVolume, mask: &MaskVolume, config: &LocalConfig) -> RadResult<Vec<f64>> {
    let features = &config.features;
    let radii = &config.radii;
    if features.is_empty()
        || !radii.iter().all(|r| *r > 0)
        || radii.is_empty()
        || features.iter().collect::<BTreeSet<_>>().len() != features.len()
        || radii.iter().collect::<BTreeSet<_>>().len() != radii.len()
    {
        return Err(invalid(
            "Choose distinct local features and positive, distinct kernel radii.",
        ));
    }
    crate::features::validate_thread_budget(1, config.n_jobs)?;
    let discrete = discretize(image, mask, config.label, &config.discretization)?;
    let mut shape = image.geometry.shape;
    if config.in_plane {
        shape[2] = 1;
    }
    let centers: Vec<_> = discrete
        .values
        .iter()
        .enumerate()
        .filter_map(|(i, &g)| (g > 0).then_some(i))
        .collect();
    let only_centers = features
        .iter()
        .all(|f| matches!(f, LocalFeature::Intensity | LocalFeature::Gray));
    let pairs = features.iter().any(|f| {
        matches!(
            f,
            LocalFeature::PairCount
                | LocalFeature::Contrast
                | LocalFeature::Dissimilarity
                | LocalFeature::Homogeneity
        )
    });
    let neighborhood = Neighborhood {
        shape: image.geometry.shape,
        values: &image.values,
        discrete: &discrete.values,
        offsets: if pairs {
            directions(shape, false)
        } else {
            Vec::new()
        },
        in_plane: config.in_plane,
        histogram: features
            .iter()
            .any(|f| matches!(f, LocalFeature::Entropy | LocalFeature::Uniformity)),
    };
    let width = radii
        .len()
        .checked_mul(features.len())
        .ok_or_else(|| invalid("Too many features."))?;
    let total = centers
        .len()
        .checked_mul(width)
        .ok_or_else(|| invalid("Map dimensions overflow."))?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(total)
        .map_err(|_| invalid("Insufficient memory for local map values."))?;
    values.resize(total, 0.0);
    let fill = |scratch: &mut Vec<u32>, (row, chunk): (usize, &mut [f64])| {
        let index = centers[row];
        for (&radius, block) in radii.iter().zip(chunk.chunks_mut(features.len())) {
            let stats = if only_centers {
                Window::default()
            } else {
                neighborhood.at(index, radius, scratch)
            };
            for (out, &feature) in block.iter_mut().zip(features) {
                *out = stats.get(feature, image.values[index], discrete.values[index]);
            }
        }
    };
    if config.n_jobs == 1 {
        let mut scratch = Vec::new();
        for pair in values.chunks_mut(width).enumerate() {
            fill(&mut scratch, pair);
        }
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(config.n_jobs)
            .build()
            .map_err(|e| invalid(e.to_string()))?;
        pool.install(|| {
            values
                .par_chunks_mut(width)
                .enumerate()
                .for_each_init(Vec::new, fill)
        });
    }
    if values.iter().enumerate().any(|(i, x)| {
        !x.is_finite() && !(x.is_nan() && features[i % features.len()] == LocalFeature::Homogeneity)
    }) {
        return Err(invalid(
            "Local measurement overflowed. Check intensity scale.",
        ));
    }
    Ok(values)
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Components {
    pub voxels: usize,
    pub components: usize,
    pub largest_component: usize,
}

/// Measure each positive label independently on the supplied lattice.
pub fn components(
    labels: &[u32],
    shape: [usize; 3],
    connectivity: u8,
) -> RadResult<BTreeMap<u32, Components>> {
    if shape.contains(&0)
        || shape.iter().try_fold(1usize, |len, &n| len.checked_mul(n)) != Some(labels.len())
    {
        return Err(invalid("Invalid label map dimensions."));
    }
    let max_axes = match connectivity {
        4 if shape[2] == 1 => 1,
        8 if shape[2] == 1 => 2,
        6 => 1,
        18 => 2,
        26 => 3,
        _ => {
            return Err(invalid(
                "Use connectivity 4 or 8 in 2D, or 6, 18, or 26 in 3D.",
            ))
        }
    };
    let offsets: Vec<_> = directions(shape, true)
        .into_iter()
        .filter(|d| d.iter().filter(|&&v| v != 0).count() <= max_axes)
        .collect();
    let mut visited = vec![false; labels.len()];
    let mut stack = Vec::new();
    let mut result = BTreeMap::<u32, Components>::new();
    for (start, &label) in labels.iter().enumerate() {
        if label == 0 || visited[start] {
            continue;
        }
        let mut count = 0;
        visited[start] = true;
        stack.push(start);
        while let Some(i) = stack.pop() {
            count += 1;
            let point = coordinates(i, shape);
            for &offset in &offsets {
                if let Some(j) = shifted(point, offset, shape) {
                    if !visited[j] && labels[j] == label {
                        visited[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        let entry = result.entry(label).or_default();
        entry.voxels += count;
        entry.components += 1;
        entry.largest_component = entry.largest_component.max(count);
    }
    if result.is_empty() {
        return Err(invalid("No positive habitat labels."));
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contracts::{Geometry, SpatialUnit};

    #[test]
    fn handles_holes_and_in_plane_edges() {
        let g = Geometry {
            shape: [2, 2, 2],
            ndim: 3,
            affine: [
                [1., 0., 0., 0.],
                [0., 1., 0., 0.],
                [0., 0., 1., 0.],
                [0., 0., 0., 1.],
            ],
            unit: SpatialUnit::Millimeter,
            diagnostics: vec![],
        };
        let img = ImageVolume {
            geometry: g.clone(),
            values: vec![0., 2., 6., 0., 8., 8., 8., 8.],
        };
        let mask = MaskVolume {
            geometry: g,
            labels: vec![1, 1, 1, 0, 1, 1, 1, 1],
        };
        let mut c = LocalConfig {
            features: vec![
                LocalFeature::Mean,
                LocalFeature::PairCount,
                LocalFeature::Contrast,
            ],
            radii: vec![1],
            in_plane: true,
            discretization: Discretization::FixedWidth { width: 2. },
            label: 1,
            n_jobs: 1,
        };
        let result = maps(&img, &mask, &c).unwrap();
        assert_eq!(result.len(), 21);
        assert_eq!(result[1], 3.);
        assert!((result[2] - 14. / 3.).abs() < 1e-12);
        c.in_plane = false;
        assert_eq!(maps(&img, &mask, &c).unwrap()[1], 21.);
        let mut isolated = mask.clone();
        isolated.labels.fill(0);
        isolated.labels[0] = 1;
        c.features = vec![LocalFeature::Homogeneity, LocalFeature::PairCount];
        c.radii = vec![1, 2];
        for threads in [1, 2] {
            if threads > std::thread::available_parallelism().unwrap().get() {
                continue;
            }
            c.n_jobs = threads;
            let values = maps(&img, &isolated, &c).unwrap();
            assert!(values[0].is_nan() && values[2].is_nan());
            assert_eq!([values[1], values[3]], [0., 0.]);
        }
        c.radii = vec![0];
        assert!(maps(&img, &mask, &c).is_err());
    }

    #[test]
    fn connectivity_affects_fragment_counts() {
        let labels = [1, 2, 2, 1];
        assert_eq!(components(&labels, [2, 2, 1], 4).unwrap()[&1].components, 2);
        assert_eq!(
            components(&labels, [2, 2, 1], 8).unwrap()[&1].largest_component,
            2
        );
        assert!(components(&[0], [1, 1, 1], 4).is_err());
        assert!(components(&labels, [1, 2, 2], 4).is_err());
    }
}
