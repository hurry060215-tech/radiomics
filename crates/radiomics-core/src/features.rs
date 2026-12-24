//! Original first-order, basic shape and distance-one texture features.
//!
//! `python_golden_v1` follows PyRadiomics 3.0.1, including non-contiguous
//! discretized gray labels and the distinction between direction averaging and
//! count-matrix merging. No Python code or external extraction engine is called.
//! Mean uses stable compensated summation; high-dynamic-range cancellation can
//! intentionally differ from the frozen Python mean (scalar-accuracy-audit.md).
use crate::contracts::{
    Discretization, ExtractionConfig, Geometry, ImageVolume, MaskVolume, SpatialUnit,
    TextureAggregation,
};
use crate::errors::{ErrorCode, RadResult, RadiomicsError};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

mod mesh;
mod mesh_table;
mod planar;
pub use planar::extract_planar;
mod original;
/// Notice shipped with the half-case triangle topology and standalone CLI.
pub const MESH_TABLE_LICENSE: &str = include_str!("features/MESH_TABLE_LICENSE.txt");

fn invalid(message: &str) -> RadiomicsError {
    RadiomicsError::new(ErrorCode::InvalidInput, message)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureFamily {
    #[serde(rename = "firstorder")]
    FirstOrder,
    ShapeBasic,
    Shape,
    Glcm,
    Glrlm,
    Glszm,
    Gldm,
    Ngtdm,
}
pub const ALL_FAMILIES: [FeatureFamily; 7] = [
    FeatureFamily::FirstOrder,
    FeatureFamily::ShapeBasic,
    FeatureFamily::Glcm,
    FeatureFamily::Glrlm,
    FeatureFamily::Glszm,
    FeatureFamily::Gldm,
    FeatureFamily::Ngtdm,
];
const STATISTICS_FAMILIES: [FeatureFamily; 6] = [
    FeatureFamily::FirstOrder,
    FeatureFamily::Glcm,
    FeatureFamily::Glrlm,
    FeatureFamily::Glszm,
    FeatureFamily::Gldm,
    FeatureFamily::Ngtdm,
];
pub fn default_families(config: &ExtractionConfig) -> &'static [FeatureFamily] {
    const ORIGINAL: [FeatureFamily; 7] = [
        FeatureFamily::FirstOrder,
        FeatureFamily::Shape,
        FeatureFamily::Glcm,
        FeatureFamily::Glrlm,
        FeatureFamily::Glszm,
        FeatureFamily::Gldm,
        FeatureFamily::Ngtdm,
    ];
    match config.profile.as_str() {
        "python_original93_v1" => &STATISTICS_FAMILIES,
        "python_original_v1" => &ORIGINAL,
        _ => &ALL_FAMILIES,
    }
}
pub fn validate_families(families: &[FeatureFamily]) -> RadResult<()> {
    if families.is_empty() || families.iter().collect::<BTreeSet<_>>().len() != families.len() {
        return Err(invalid(
            "Select a nonempty unique list of supported Original feature families.",
        ));
    }
    Ok(())
}

pub fn validate_profile_families(
    config: &ExtractionConfig,
    families: &[FeatureFamily],
) -> RadResult<()> {
    validate_families(families)?;
    if families
        .iter()
        .any(|f| !default_families(config).contains(f))
    {
        return Err(invalid(
            "Requested feature family is outside the selected extraction profile.",
        ));
    }
    Ok(())
}

/// A compact matrix with explicit axis values; `counts` is row-major.
/// Missing gray labels are not silently renumbered to consecutive values.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CountMatrix {
    pub row_values: Vec<u32>,
    pub column_values: Vec<u32>,
    pub counts: Vec<u64>,
}
impl CountMatrix {
    fn from_entries(entries: BTreeMap<(u32, u32), u64>, rows: &[u32]) -> Self {
        let column_values: Vec<u32> = entries
            .keys()
            .map(|(_, c)| *c)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let counts = rows
            .iter()
            .flat_map(|r| {
                column_values
                    .iter()
                    .map(|c| *entries.get(&(*r, *c)).unwrap_or(&0))
            })
            .collect();
        Self {
            row_values: rows.to_vec(),
            column_values,
            counts,
        }
    }
    fn total(&self) -> f64 {
        self.counts.iter().sum::<u64>() as f64
    }
    fn entries(&self) -> impl Iterator<Item = (u32, u32, f64)> + '_ {
        self.row_values
            .iter()
            .enumerate()
            .flat_map(move |(r, &rv)| {
                self.column_values.iter().enumerate().map(move |(c, &cv)| {
                    (rv, cv, self.counts[r * self.column_values.len() + c] as f64)
                })
            })
    }
    fn merged(matrices: &[DirectionalMatrix]) -> Self {
        let rows = matrices
            .first()
            .map_or(&[][..], |m| m.matrix.row_values.as_slice());
        let mut entries = BTreeMap::new();
        for matrix in matrices {
            for (r, c, n) in matrix.matrix.entries() {
                if n > 0.0 {
                    *entries.entry((r, c)).or_insert(0) += n as u64;
                }
            }
        }
        Self::from_entries(entries, rows)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectionalMatrix {
    /// x,y,z offset in voxel indices. The sign is not a physical orientation.
    pub offset: [i32; 3],
    pub matrix: CountMatrix,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NgtdmRow {
    pub gray_level: u32,
    pub count: u64,
    pub difference_sum: f64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextureMatrices {
    pub glcm: Vec<DirectionalMatrix>,
    pub glrlm: Vec<DirectionalMatrix>,
    pub glszm: CountMatrix,
    pub gldm: CountMatrix,
    pub ngtdm: Vec<NgtdmRow>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiscretizedImage {
    pub shape: [usize; 3],
    /// Zero outside ROI, positive labels inside; x-fastest order.
    pub values: Vec<u32>,
    pub gray_levels: Vec<u32>,
}

/// Read-only image view used by owned and shared-buffer boundaries alike.
#[derive(Clone, Copy)]
pub struct ImageView<'a> {
    pub geometry: &'a Geometry,
    pub values: &'a [f64],
}

impl<'a> From<&'a ImageVolume> for ImageView<'a> {
    fn from(image: &'a ImageVolume) -> Self {
        Self {
            geometry: &image.geometry,
            values: &image.values,
        }
    }
}

fn validate_pair(image: ImageView<'_>, mask: &MaskVolume, roi_label: u32) -> RadResult<()> {
    if roi_label == 0 {
        return Err(invalid("Choose a nonzero ROI label; 0 is background."));
    }
    image.geometry.validate()?;
    if image.values.len() != image.geometry.voxel_count()? {
        return Err(invalid("Image buffer length differs from geometry."));
    }
    mask.validate()?;
    image.geometry.aligned_with(&mask.geometry)?;
    if !mask.labels.contains(&roi_label) {
        return Err(RadiomicsError::new(
            ErrorCode::EmptyResult,
            "Requested ROI is empty or absent.",
        ));
    }
    if image
        .values
        .iter()
        .zip(&mask.labels)
        .any(|(&v, &m)| m == roi_label && !v.is_finite())
    {
        return Err(invalid("ROI intensities must be finite."));
    }
    Ok(())
}

/// NumPy constructs floating edges before digitizing. Applying an idealized
/// floor formula can change exact gray labels at representable boundaries.
/// Store those edges implicitly, so a wide intensity range does not allocate a
/// huge intermediate edge vector merely to perform a binary search.
struct BinEdges {
    low: f64,
    step: f64,
    length: usize,
    last: Option<f64>,
    denormal_delta: Option<f64>,
}
impl BinEdges {
    fn new(minimum: f64, maximum: f64, method: &Discretization) -> RadResult<Self> {
        match *method {
            Discretization::FixedWidth { width } => {
                if !width.is_finite() || width <= 0.0 {
                    return Err(invalid("Fixed bin width must be positive and finite."));
                }
                // Python's positive-divisor modulo has the sign of the divisor.
                let low = minimum - minimum.rem_euclid(width);
                let high = maximum + 2.0 * width;
                let size = ((high - low) / width).ceil();
                if !low.is_finite()
                    || !high.is_finite()
                    || !size.is_finite()
                    || size <= 0.0
                    || size > u32::MAX as f64
                {
                    return Err(invalid("Fixed-width edges are unrepresentable or exceed the u32 gray-label range; adjust binning explicitly."));
                }
                if size == 1.0 {
                    // PyRadiomics' explicit flat-region fallback.
                    return Ok(Self {
                        low: low - 0.5,
                        step: 1.0,
                        length: 2,
                        last: Some(low + 0.5),
                        denormal_delta: None,
                    });
                }
                // np.arange uses the difference between its first two stored
                // values as the fill step, including rounding at the origin.
                Ok(Self {
                    low,
                    step: (low + width) - low,
                    length: size as usize,
                    last: None,
                    denormal_delta: None,
                })
            }
            Discretization::FixedCount { count } => {
                if count == 0 || count > u32::MAX as usize {
                    return Err(invalid("Fixed bin count is outside the u32 label range."));
                }
                let (low, high) = if minimum == maximum {
                    (minimum - 0.5, maximum + 0.5)
                } else {
                    (minimum, maximum)
                };
                let delta = high - low;
                if !delta.is_finite() || delta <= 0.0 {
                    return Err(invalid(
                        "Fixed-count histogram range is not representable at these intensities.",
                    ));
                }
                let step = delta / count as f64;
                Ok(Self {
                    low,
                    step,
                    length: count + 1,
                    last: Some(high + 1.0),
                    denormal_delta: (step == 0.0).then_some(delta),
                })
            }
        }
    }
    fn edge(&self, index: usize) -> f64 {
        if index == self.length - 1 {
            if let Some(last) = self.last {
                return last;
            }
        }
        if let Some(delta) = self.denormal_delta {
            (index as f64 / (self.length - 1) as f64) * delta + self.low
        } else {
            index as f64 * self.step + self.low
        }
    }
    fn digitize(&self, value: f64) -> RadResult<u32> {
        let (mut left, mut right) = (0usize, self.length);
        while left < right {
            let middle = left + (right - left) / 2;
            if self.edge(middle) <= value {
                left = middle + 1;
            } else {
                right = middle;
            }
        }
        if left == 0 || left > u32::MAX as usize {
            return Err(invalid("Discretization produced a nonpositive or out-of-range gray label; adjust binning explicitly."));
        }
        Ok(left as u32)
    }
}

/// Freeze binning before computing any texture. Fixed-width bins are aligned to
/// zero; fixed-count constant inputs follow NumPy histogram's expanded range.
pub fn discretize(
    image: &ImageVolume,
    mask: &MaskVolume,
    roi_label: u32,
    method: &Discretization,
) -> RadResult<DiscretizedImage> {
    validate_pair(image.into(), mask, roi_label)?;
    Ok(discretize_region(image.into(), mask, roi_label, method, false, false)?.0)
}

/// Internal extraction may discard all-background margins, including for
/// resegmented masks. This never changes the morphology grid, local maps or
/// the public discretized-image dimensions. Traversal stays x-fastest.
fn discretize_region(
    image: ImageView<'_>,
    mask: &MaskVolume,
    roi_label: u32,
    method: &Discretization,
    crop: bool,
    collect_values: bool,
) -> RadResult<(DiscretizedImage, Vec<f64>, usize)> {
    let source = image.geometry.shape;
    let mut lo = if crop { source } else { [0; 3] };
    let mut end = if crop { [0; 3] } else { source };
    let mut minimum = f64::INFINITY;
    let mut maximum = f64::NEG_INFINITY;
    let mut count = 0;
    for (i, (&v, &m)) in image.values.iter().zip(&mask.labels).enumerate() {
        if m == roi_label {
            minimum = minimum.min(v);
            maximum = maximum.max(v);
            count += 1;
            if crop {
                let p = coordinates(i, source);
                for d in 0..3 {
                    lo[d] = lo[d].min(p[d]);
                    end[d] = end[d].max(p[d] + 1);
                }
            }
        }
    }
    let edges = BinEdges::new(minimum, maximum, method)?;
    let shape = std::array::from_fn(|d| end[d] - lo[d]);
    let mut values = Vec::with_capacity(shape.iter().product());
    let mut intensities = Vec::with_capacity(if collect_values { count } else { 0 });
    let mut gray_levels = BTreeSet::new();
    for z in lo[2]..end[2] {
        for y in lo[1]..end[1] {
            let offset = source[0] * (y + z * source[1]);
            for x in lo[0]..end[0] {
                let i = offset + x;
                if mask.labels[i] == roi_label {
                    let v = image.values[i];
                    let value = edges.digitize(v)?;
                    values.push(value);
                    gray_levels.insert(value);
                    if collect_values {
                        intensities.push(v);
                    }
                } else {
                    values.push(0);
                }
            }
        }
    }
    Ok((
        DiscretizedImage {
            shape,
            values,
            gray_levels: gray_levels.into_iter().collect(),
        },
        intensities,
        count,
    ))
}

pub(crate) fn coordinates(index: usize, shape: [usize; 3]) -> [usize; 3] {
    [
        index % shape[0],
        (index / shape[0]) % shape[1],
        index / (shape[0] * shape[1]),
    ]
}
pub(crate) fn shifted(point: [usize; 3], offset: [i32; 3], shape: [usize; 3]) -> Option<usize> {
    let mut q = [0usize; 3];
    for d in 0..3 {
        let v = point[d] as i64 + i64::from(offset[d]);
        if v < 0 || v >= shape[d] as i64 {
            return None;
        }
        q[d] = v as usize;
    }
    Some(q[0] + shape[0] * (q[1] + shape[1] * q[2]))
}

fn count_run_line(
    values: impl Iterator<Item = u32>,
    entries: &mut BTreeMap<(u32, u32), u64>,
) -> bool {
    let (mut gray, mut length, mut elements) = (0, 0u32, 0usize);
    for value in values {
        elements += usize::from(value > 0);
        if gray != value {
            if gray > 0 {
                *entries.entry((gray, length)).or_insert(0) += 1;
            }
            gray = value;
            length = 0;
        }
        length += u32::from(value > 0);
    }
    if gray > 0 {
        *entries.entry((gray, length)).or_insert(0) += 1;
    }
    // A hole stops a run, but does not end the geometric line.
    elements > 1
}

fn directional_runs(image: &DiscretizedImage, dir: [i32; 3], gray_levels: &[u32]) -> CountMatrix {
    let shape = image.shape;
    let plane = shape[0] * shape[1];
    let stride =
        dir[0] as isize + dir[1] as isize * shape[0] as isize + dir[2] as isize * plane as isize;
    let mut entries = BTreeMap::new();
    let mut multi_element = false;
    let mut remaining = shape.map(|size| 0..size);
    for axis in 0..3 {
        if dir[axis] == 0 {
            continue;
        }
        // A line enters at a boundary face. Remove that face before visiting
        // the next axis so that starts on shared edges and corners count once.
        let mut face = remaining.clone();
        if dir[axis] > 0 {
            face[axis] = 0..1;
            remaining[axis].start = 1;
        } else {
            face[axis] = shape[axis] - 1..shape[axis];
            remaining[axis].end -= 1;
        }
        for z in face[2].clone() {
            for y in face[1].clone() {
                for x in face[0].clone() {
                    let position = [x, y, z];
                    let steps = (0..3)
                        .map(|d| match dir[d] {
                            1 => shape[d] - position[d],
                            -1 => position[d] + 1,
                            _ => usize::MAX,
                        })
                        .min()
                        .unwrap();
                    let start = (x + shape[0] * y + plane * z) as isize;
                    let values = (0..steps)
                        .map(|step| image.values[(start + step as isize * stride) as usize]);
                    multi_element |= count_run_line(values, &mut entries);
                }
            }
        }
    }
    if !multi_element {
        entries.clear();
    }
    CountMatrix::from_entries(entries, gray_levels)
}
/// Half-neighborhood in PyRadiomics C angle order, converted from z,y,x to x,y,z.
pub(crate) fn directions(shape: [usize; 3], full: bool) -> Vec<[i32; 3]> {
    let mut output = Vec::new();
    for z in (-1i32..=1).rev() {
        for y in (-1i32..=1).rev() {
            for x in (-1i32..=1).rev() {
                if [x, y, z] == [0, 0, 0] {
                    if !full {
                        return output;
                    } else {
                        continue;
                    }
                }
                if [x, y, z]
                    .iter()
                    .zip(shape)
                    .any(|(&v, n)| v.unsigned_abs() as usize >= n)
                {
                    continue;
                }
                output.push([x, y, z]);
            }
        }
    }
    output
}

/// Raw symmetric GLCM and run/zone/dependence counts. This diagnostic is also the
/// exact matrix path used for extraction; it is not an independent implementation.
pub fn texture_matrices(discrete: &DiscretizedImage, alpha: u32) -> RadResult<TextureMatrices> {
    texture_matrices_selected(discrete, alpha, &ALL_FAMILIES.into_iter().collect(), false)
}

fn texture_matrices_selected(
    discrete: &DiscretizedImage,
    alpha: u32,
    selected: &BTreeSet<FeatureFamily>,
    parallel: bool,
) -> RadResult<TextureMatrices> {
    texture_matrices_in_plane(discrete, alpha, selected, parallel, false)
}

fn texture_matrices_in_plane(
    discrete: &DiscretizedImage,
    alpha: u32,
    selected: &BTreeSet<FeatureFamily>,
    parallel: bool,
    in_plane: bool,
) -> RadResult<TextureMatrices> {
    if discrete
        .shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d).filter(|_| d > 0))
        != Some(discrete.values.len())
        || discrete.values.iter().all(|&v| v == 0)
    {
        return Err(invalid("Discretized image shape or ROI is invalid."));
    }
    let actual: Vec<_> = discrete
        .values
        .iter()
        .copied()
        .filter(|&v| v > 0)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if actual != discrete.gray_levels {
        return Err(invalid(
            "Discretized image gray level metadata differ from buffer.",
        ));
    }
    // In 2.5D only the neighborhood is planar. All slices use the same
    // discretization and contribute to the same count matrices.
    let mut shape = discrete.shape;
    if in_plane {
        shape[2] = 1;
    }
    let half = directions(shape, false);
    let full = directions(shape, true);
    // Resolve gray labels once. Repeated BTreeMap lookups inside every pair
    // would dominate the distance-one kernels on ordinary CT volumes.
    let ranks: Vec<usize> = discrete
        .values
        .iter()
        .map(|&v| actual.binary_search(&v).unwrap_or(usize::MAX))
        .collect();
    let pair_size = actual
        .len()
        .checked_mul(actual.len())
        .ok_or_else(|| invalid("GLCM dimensions overflow usize; adjust binning."))?;
    if !parallel {
        return texture_counts(
            discrete, alpha, selected, &actual, &ranks, &half, &full, pair_size,
        );
    }
    // GLCM and GLRLM each have ordered independent half-direction tasks.
    // The remaining texture families run as whole-family tasks. No voxel jobs.
    let mut tasks = Vec::new();
    for family in [FeatureFamily::Glcm, FeatureFamily::Glrlm] {
        if selected.contains(&family) {
            tasks.extend((0..half.len()).map(|index| (family, Some(index))));
        }
    }
    for family in [
        FeatureFamily::Glszm,
        FeatureFamily::Gldm,
        FeatureFamily::Ngtdm,
    ] {
        if selected.contains(&family) {
            tasks.push((family, None));
        }
    }
    // Indexed parallel collection writes results into the task's fixed slot.
    // Floating directional reductions below still consume the original order.
    let results: Vec<_> = tasks
        .par_iter()
        .map(|(family, index)| {
            let directions = index.map_or(&[][..], |index| std::slice::from_ref(&half[index]));
            texture_counts(
                discrete,
                alpha,
                &BTreeSet::from([*family]),
                &actual,
                &ranks,
                directions,
                &full,
                pair_size,
            )
        })
        .collect();
    let mut output = TextureMatrices {
        glcm: Vec::new(),
        glrlm: Vec::new(),
        glszm: CountMatrix::from_entries(BTreeMap::new(), &actual),
        gldm: CountMatrix::from_entries(BTreeMap::new(), &actual),
        ngtdm: actual
            .iter()
            .map(|&gray_level| NgtdmRow {
                gray_level,
                count: 0,
                difference_sum: 0.,
            })
            .collect(),
    };
    for ((family, _), result) in tasks.into_iter().zip(results) {
        let result = result?;
        match family {
            FeatureFamily::Glcm => output.glcm.extend(result.glcm),
            FeatureFamily::Glrlm => output.glrlm.extend(result.glrlm),
            FeatureFamily::Glszm => output.glszm = result.glszm,
            FeatureFamily::Gldm => output.gldm = result.gldm,
            FeatureFamily::Ngtdm => output.ngtdm = result.ngtdm,
            _ => unreachable!("Only texture families create matrix tasks."),
        }
    }
    Ok(output)
}

#[allow(clippy::too_many_arguments)] // One shared validated context, no per-task voxel clones.
fn texture_counts(
    discrete: &DiscretizedImage,
    alpha: u32,
    selected: &BTreeSet<FeatureFamily>,
    actual: &[u32],
    ranks: &[usize],
    half: &[[i32; 3]],
    full: &[[i32; 3]],
    pair_size: usize,
) -> RadResult<TextureMatrices> {
    let shape = discrete.shape;
    let gldm_enabled = selected.contains(&FeatureFamily::Gldm);
    let ngtdm_enabled = selected.contains(&FeatureFamily::Ngtdm);
    let mut glcm = Vec::new();
    let mut glrlm = Vec::new();
    for &offset in half {
        if selected.contains(&FeatureFamily::Glcm) {
            let mut counts = Vec::new();
            counts.try_reserve_exact(pair_size).map_err(|_| {
                invalid("GLCM allocation failed; increase bin width or decrease bin count.")
            })?;
            counts.resize(pair_size, 0u64);
            for (i, _) in discrete.values.iter().enumerate().filter(|(_, v)| **v > 0) {
                if let Some(j) = shifted(coordinates(i, shape), offset, shape) {
                    let w = discrete.values[j];
                    if w > 0 {
                        counts[ranks[i] * actual.len() + ranks[j]] += 1;
                        counts[ranks[j] * actual.len() + ranks[i]] += 1;
                    }
                }
            }
            // GLCM keeps both actual gray-level axes, even if a direction has no
            // pairs for a particular gray. Empty directions are excluded downstream.
            let pair = CountMatrix {
                row_values: actual.to_vec(),
                column_values: actual.to_vec(),
                counts,
            };
            glcm.push(DirectionalMatrix {
                offset,
                matrix: pair,
            });
        }
        if selected.contains(&FeatureFamily::Glrlm) {
            glrlm.push(DirectionalMatrix {
                offset,
                matrix: directional_runs(discrete, offset, actual),
            });
        }
    }
    let mut zones = BTreeMap::new();
    if selected.contains(&FeatureFamily::Glszm) {
        let mut visited = vec![false; discrete.values.len()];
        for (start, &gray) in discrete.values.iter().enumerate() {
            if gray == 0 || visited[start] {
                continue;
            }
            let mut stack = vec![start];
            visited[start] = true;
            let mut size = 0u32;
            while let Some(i) = stack.pop() {
                size = size
                    .checked_add(1)
                    .ok_or_else(|| invalid("A texture zone exceeds u32 size."))?;
                for &offset in full {
                    if let Some(j) = shifted(coordinates(i, shape), offset, shape) {
                        if !visited[j] && discrete.values[j] == gray {
                            visited[j] = true;
                            stack.push(j);
                        }
                    }
                }
            }
            *zones.entry((gray, size)).or_insert(0) += 1;
        }
    }
    let mut dependencies = BTreeMap::new();
    let mut differences: BTreeMap<u32, (u64, f64)> =
        actual.iter().map(|&g| (g, (0, 0.0))).collect();
    if gldm_enabled || ngtdm_enabled {
        for (i, &gray) in discrete.values.iter().enumerate().filter(|(_, v)| **v > 0) {
            let (mut dependence, mut count, mut sum) = (1u32, 0u32, 0.0);
            for &offset in full {
                if let Some(j) = shifted(coordinates(i, shape), offset, shape) {
                    let other = discrete.values[j];
                    if other > 0 {
                        if ngtdm_enabled {
                            count += 1;
                            sum += f64::from(other);
                        }
                        if gldm_enabled && gray.abs_diff(other) <= alpha {
                            dependence += 1;
                        }
                    }
                }
            }
            if gldm_enabled {
                *dependencies.entry((gray, dependence)).or_insert(0) += 1;
            }
            // PyRadiomics C counts isolated centers with zero difference, despite
            // the prose definition saying at least one neighbor is required.
            if ngtdm_enabled {
                let entry = differences.get_mut(&gray).unwrap();
                entry.0 += 1;
                if count > 0 {
                    entry.1 += (f64::from(gray) - sum / f64::from(count)).abs();
                }
            }
        }
    }
    Ok(TextureMatrices {
        glcm,
        glrlm,
        glszm: CountMatrix::from_entries(zones, actual),
        gldm: CountMatrix::from_entries(dependencies, actual),
        ngtdm: differences
            .into_iter()
            .map(|(gray_level, (count, difference_sum))| NgtdmRow {
                gray_level,
                count,
                difference_sum,
            })
            .collect(),
    })
}

fn quantile(sorted: &[f64], p: f64) -> f64 {
    let position = (sorted.len() - 1) as f64 * p;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    let fraction = position - lower as f64;
    let difference = sorted[upper] - sorted[lower];
    if difference.is_finite() {
        sorted[lower] + difference * fraction
    } else {
        sorted[lower] * (1. - fraction) + sorted[upper] * fraction
    }
}
fn entropy(probabilities: impl Iterator<Item = f64>) -> f64 {
    -probabilities
        .map(|p| p * (p + f64::EPSILON).log2())
        .sum::<f64>()
}
// Neumaier compensation preserves low-order terms even when the next value is
// larger than the running total. Standard Kahan alone does not fix the frozen
// cancellation input; this is a documented mean-compatibility deviation.
fn compensated_sum(values: &[f64]) -> f64 {
    let mut total = 0.0_f64;
    let mut correction = 0.0_f64;
    for &value in values {
        let next = total + value;
        correction += if total.abs() >= value.abs() {
            (total - next) + value
        } else {
            (value - next) + total
        };
        total = next;
    }
    total + correction
}
fn first_order(values: &[f64], discrete: &DiscretizedImage, shift: f64) -> BTreeMap<String, f64> {
    let n = values.len() as f64;
    let mean = compensated_sum(values) / n;
    let moments = |p: i32| values.iter().map(|v| (v - mean).powi(p)).sum::<f64>() / n;
    let variance = moments(2);
    let energy = values.iter().map(|v| (v + shift).powi(2)).sum::<f64>();
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mut counts = BTreeMap::new();
    for &gray in &discrete.values {
        if gray > 0 {
            *counts.entry(gray).or_insert(0usize) += 1;
        }
    }
    [
        ("Mean", mean),
        ("Median", quantile(&sorted, 0.5)),
        ("Minimum", sorted[0]),
        ("Maximum", sorted[sorted.len() - 1]),
        ("10Percentile", quantile(&sorted, 0.1)),
        ("90Percentile", quantile(&sorted, 0.9)),
        ("Range", sorted[sorted.len() - 1] - sorted[0]),
        (
            "InterquartileRange",
            quantile(&sorted, 0.75) - quantile(&sorted, 0.25),
        ),
        ("Variance", variance),
        (
            "MeanAbsoluteDeviation",
            values.iter().map(|v| (v - mean).abs()).sum::<f64>() / n,
        ),
        (
            "Skewness",
            if variance == 0.0 {
                0.0
            } else {
                moments(3) / variance.powf(1.5)
            },
        ),
        (
            "Kurtosis",
            if variance == 0.0 {
                0.0
            } else {
                moments(4) / variance.powi(2)
            },
        ),
        ("Energy", energy),
        ("RootMeanSquared", (energy / n).sqrt()),
        ("Entropy", entropy(counts.values().map(|&c| c as f64 / n))),
        (
            "Uniformity",
            counts.values().map(|&c| (c as f64 / n).powi(2)).sum(),
        ),
    ]
    .into_iter()
    .map(|(k, v)| (format!("original_firstorder_{k}"), v))
    .collect()
}

fn glcm_features(matrix: &CountMatrix) -> Vec<(&'static str, f64)> {
    let total = matrix.total();
    if total == 0.0 {
        return glcm_features_names()
            .into_iter()
            .map(|k| (k, f64::NAN))
            .collect();
    }
    let entries: Vec<_> = matrix
        .entries()
        .map(|(i, j, n)| (f64::from(i), f64::from(j), n / total))
        .collect();
    let ux = entries.iter().map(|(i, _, p)| i * p).sum::<f64>();
    let uy = entries.iter().map(|(_, j, p)| j * p).sum::<f64>();
    let vx = entries
        .iter()
        .map(|(i, _, p)| (i - ux).powi(2) * p)
        .sum::<f64>();
    let vy = entries
        .iter()
        .map(|(_, j, p)| (j - uy).powi(2) * p)
        .sum::<f64>();
    vec![
        ("JointAverage", ux),
        ("JointEnergy", entries.iter().map(|(_, _, p)| p * p).sum()),
        ("JointEntropy", entropy(entries.iter().map(|(_, _, p)| *p))),
        (
            "MaximumProbability",
            entries.iter().map(|(_, _, p)| *p).fold(0.0, f64::max),
        ),
        (
            "Contrast",
            entries.iter().map(|(i, j, p)| (i - j).powi(2) * p).sum(),
        ),
        (
            "Correlation",
            if vx * vy == 0.0 {
                1.0
            } else {
                entries
                    .iter()
                    .map(|(i, j, p)| (i - ux) * (j - uy) * p)
                    .sum::<f64>()
                    / ((vx * vy).sqrt() + f64::EPSILON)
            },
        ),
        (
            "DifferenceAverage",
            entries.iter().map(|(i, j, p)| (i - j).abs() * p).sum(),
        ),
        (
            "Id",
            entries
                .iter()
                .map(|(i, j, p)| p / (1.0 + (i - j).abs()))
                .sum(),
        ),
        (
            "Idm",
            entries
                .iter()
                .map(|(i, j, p)| p / (1.0 + (i - j).powi(2)))
                .sum(),
        ),
        ("SumSquares", vx),
    ]
}
fn glcm_features_names() -> Vec<&'static str> {
    vec![
        "JointAverage",
        "JointEnergy",
        "JointEntropy",
        "MaximumProbability",
        "Contrast",
        "Correlation",
        "DifferenceAverage",
        "Id",
        "Idm",
        "SumSquares",
    ]
}

/// Run/zone/dependence equations share one implementation, with explicit names
/// and feature subsets. The denominator is the count of runs/zones/dependencies.
fn size_features(matrix: &CountMatrix, family: &str, voxel_count: f64) -> Vec<(&'static str, f64)> {
    let n = matrix.total();
    let mut row_sums = vec![0.0; matrix.row_values.len()];
    let mut column_sums = vec![0.0; matrix.column_values.len()];
    for (r, row) in matrix
        .counts
        .chunks(matrix.column_values.len().max(1))
        .enumerate()
    {
        for (c, &v) in row.iter().enumerate() {
            row_sums[r] += v as f64;
            column_sums[c] += v as f64;
        }
    }
    let small = matrix
        .entries()
        .map(|(_, j, v)| v / f64::from(j).powi(2))
        .sum::<f64>()
        / n;
    let large = matrix
        .entries()
        .map(|(_, j, v)| v * f64::from(j).powi(2))
        .sum::<f64>()
        / n;
    let gln = row_sums.iter().map(|v| v * v).sum::<f64>() / n;
    let sn = column_sums.iter().map(|v| v * v).sum::<f64>() / n;
    let ent = entropy(matrix.counts.iter().map(|&v| v as f64 / n));
    match family {
        "glrlm" => vec![
            ("ShortRunEmphasis", small),
            ("LongRunEmphasis", large),
            ("GrayLevelNonUniformity", gln),
            ("GrayLevelNonUniformityNormalized", gln / n),
            ("RunLengthNonUniformity", sn),
            ("RunLengthNonUniformityNormalized", sn / n),
            ("RunPercentage", n / voxel_count),
            ("RunEntropy", ent),
        ],
        "glszm" => vec![
            ("SmallAreaEmphasis", small),
            ("LargeAreaEmphasis", large),
            ("GrayLevelNonUniformity", gln),
            ("GrayLevelNonUniformityNormalized", gln / n),
            ("SizeZoneNonUniformity", sn),
            ("SizeZoneNonUniformityNormalized", sn / n),
            ("ZonePercentage", n / voxel_count),
            ("ZoneEntropy", ent),
        ],
        _ => {
            let mean_gray = matrix
                .entries()
                .map(|(i, _, v)| f64::from(i) * v / n)
                .sum::<f64>();
            let mean_size = matrix
                .entries()
                .map(|(_, j, v)| f64::from(j) * v / n)
                .sum::<f64>();
            vec![
                ("SmallDependenceEmphasis", small),
                ("LargeDependenceEmphasis", large),
                ("GrayLevelNonUniformity", gln),
                ("DependenceNonUniformity", sn),
                ("DependenceNonUniformityNormalized", sn / n),
                (
                    "GrayLevelVariance",
                    matrix
                        .entries()
                        .map(|(i, _, v)| (f64::from(i) - mean_gray).powi(2) * v / n)
                        .sum(),
                ),
                (
                    "DependenceVariance",
                    matrix
                        .entries()
                        .map(|(_, j, v)| (f64::from(j) - mean_size).powi(2) * v / n)
                        .sum(),
                ),
                ("DependenceEntropy", ent),
            ]
        }
    }
}

fn ngtdm_features(rows: &[NgtdmRow]) -> Vec<(&'static str, f64)> {
    let n = rows.iter().map(|r| r.count).sum::<u64>() as f64;
    let probabilities: Vec<_> = rows.iter().map(|r| r.count as f64 / n).collect();
    let ps = rows
        .iter()
        .zip(&probabilities)
        .map(|(r, p)| r.difference_sum * p)
        .sum::<f64>();
    let ng = rows.iter().filter(|r| r.count > 0).count() as f64;
    let (mut contrast, mut busy, mut complexity, mut strength) = (0.0, 0.0, 0.0, 0.0);
    for (i, a) in rows.iter().enumerate() {
        for (j, b) in rows.iter().enumerate() {
            if a.count == 0 || b.count == 0 {
                continue;
            }
            let (pi, pj) = (probabilities[i], probabilities[j]);
            let delta = f64::from(a.gray_level) - f64::from(b.gray_level);
            contrast += pi * pj * delta.powi(2);
            busy += (f64::from(a.gray_level) * pi - f64::from(b.gray_level) * pj).abs();
            complexity += delta.abs() * (pi * a.difference_sum + pj * b.difference_sum) / (pi + pj);
            strength += (pi + pj) * delta.powi(2);
        }
    }
    let sum_s = rows.iter().map(|r| r.difference_sum).sum::<f64>();
    vec![
        ("Coarseness", if ps == 0.0 { 1e6 } else { 1.0 / ps }),
        (
            "Contrast",
            if ng <= 1.0 {
                0.0
            } else {
                contrast * sum_s / n / (ng * (ng - 1.0))
            },
        ),
        ("Busyness", if busy == 0.0 { 0.0 } else { ps / busy }),
        ("Complexity", complexity / n),
        (
            "Strength",
            if sum_s == 0.0 { 0.0 } else { strength / sum_s },
        ),
    ]
}

fn insert_family(
    output: &mut BTreeMap<String, f64>,
    family: &str,
    values: Vec<(&'static str, f64)>,
) {
    for (name, value) in values {
        output.insert(format!("original_{family}_{name}"), value);
    }
}
fn insert_directional(
    output: &mut BTreeMap<String, f64>,
    family: &str,
    matrices: &[DirectionalMatrix],
    aggregation: TextureAggregation,
    voxel_count: f64,
    extended: bool,
) -> RadResult<()> {
    let feature_fn = |m: &CountMatrix, denominator: f64| -> RadResult<Vec<(&'static str, f64)>> {
        let mut features = if family == "glcm" {
            glcm_features(m)
        } else {
            size_features(m, family, denominator)
        };
        if extended {
            features.extend(if family == "glcm" {
                original::glcm(m)?
            } else {
                original::size_features(m, family)
            });
        }
        Ok(features)
    };
    if aggregation == TextureAggregation::MergeMatrices {
        let merged = CountMatrix::merged(matrices);
        // A merged GLRLM represents one copy of each voxel for every valid
        // direction; RunPercentage's denominator must follow that multiplicity.
        let denominator = if family == "glrlm" {
            voxel_count * matrices.iter().filter(|m| m.matrix.total() > 0.0).count() as f64
        } else {
            voxel_count
        };
        let mut features = feature_fn(&merged, denominator)?;
        // The frozen 55-column profile defines empty merged RunEntropy as 0.
        // Extended profiles treat all descriptors of a missing direction as undefined.
        if extended && merged.total() == 0. {
            for (_, value) in &mut features {
                *value = f64::NAN;
            }
        }
        insert_family(output, family, features);
    } else {
        let mut sums: BTreeMap<&'static str, (f64, usize)> = BTreeMap::new();
        for matrix in matrices.iter().filter(|m| m.matrix.total() > 0.0) {
            for (name, value) in feature_fn(&matrix.matrix, voxel_count)? {
                let state = sums.entry(name).or_insert((0.0, 0));
                if !value.is_nan() {
                    state.0 += value;
                    state.1 += 1;
                }
            }
        }
        if sums.is_empty() {
            // Preserve undefined scalar positions when all directions are empty.
            let empty = CountMatrix {
                row_values: vec![],
                column_values: vec![],
                counts: vec![],
            };
            insert_family(
                output,
                family,
                feature_fn(&empty, voxel_count)?
                    .into_iter()
                    .map(|(name, _)| (name, f64::NAN))
                    .collect(),
            );
        } else {
            insert_family(
                output,
                family,
                sums.into_iter()
                    .map(|(name, (sum, count))| {
                        (
                            name,
                            if count == 0 {
                                f64::NAN
                            } else {
                                sum / count as f64
                            },
                        )
                    })
                    .collect(),
            );
        }
    }
    Ok(())
}

fn shape_basic(mask: &MaskVolume, label: u32) -> BTreeMap<String, f64> {
    let mut output = BTreeMap::new();
    let shape = mask.geometry.shape;
    let mut minimum = [usize::MAX; 3];
    let mut maximum = [0usize; 3];
    let mut center = [0.0; 3];
    let mut n = 0.0;
    for (i, &m) in mask.labels.iter().enumerate() {
        if m != label {
            continue;
        }
        let point = coordinates(i, shape);
        for d in 0..3 {
            minimum[d] = minimum[d].min(point[d]);
            maximum[d] = maximum[d].max(point[d]);
            center[d] += point[d] as f64;
        }
        n += 1.0;
    }
    output.insert("original_shape_basic_VoxelCount".into(), n);
    for value in &mut center {
        *value /= n;
    }
    let world = mask.geometry.world(center);
    let unit = match mask.geometry.unit {
        SpatialUnit::Unknown => "native",
        _ => "mm",
    };
    let factor = mask.geometry.unit.millimeter_factor().unwrap_or(1.0);
    for (d, axis) in ["X", "Y", "Z"].into_iter().enumerate() {
        output.insert(
            format!("original_shape_basic_BoundingBoxMin{axis}_index"),
            minimum[d] as f64,
        );
        output.insert(
            format!("original_shape_basic_BoundingBoxSize{axis}_voxels"),
            (maximum[d] - minimum[d] + 1) as f64,
        );
        output.insert(
            format!("original_shape_basic_Centroid{axis}_{unit}"),
            world[d] * factor,
        );
    }
    let (quantity, dimension) = if mask.geometry.ndim == 3 {
        ("Volume", 3)
    } else {
        ("Area", 2)
    };
    output.insert(
        format!("original_shape_basic_{quantity}_{unit}{dimension}"),
        n * voxel_measure_native(&mask.geometry) * factor.powi(dimension),
    );
    output
}

/// Area of a pixel parallelogram, or volume of a voxel parallelepiped. Using
/// the product of axis lengths would overestimate these on sheared grids.
fn voxel_measure_native(geometry: &Geometry) -> f64 {
    let a = &geometry.affine;
    if geometry.ndim == 3 {
        (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
            .abs()
    } else {
        let cross = [
            a[1][0] * a[2][1] - a[2][0] * a[1][1],
            a[2][0] * a[0][1] - a[0][0] * a[2][1],
            a[0][0] * a[1][1] - a[1][0] * a[0][1],
        ];
        cross.iter().map(|v| v * v).sum::<f64>().sqrt()
    }
}

/// Extract only the supported Original subset. Shape uses the morphology mask;
/// first-order/texture use the optional, separately supplied intensity mask.
/// Nonfinite ROI intensities and empty masks are errors. Undefined texture
/// features remain NaN and must become explicit missing flags at table export.
pub fn extract(
    image: &ImageVolume,
    morphology_mask: &MaskVolume,
    intensity_mask: Option<&MaskVolume>,
    roi_label: u32,
    config: &ExtractionConfig,
) -> RadResult<BTreeMap<String, f64>> {
    extract_families(
        image,
        morphology_mask,
        intensity_mask,
        roi_label,
        config,
        default_families(config),
    )
}

/// Selective extraction shares formulas/counting with `extract`, without building unselected matrices.
pub fn extract_families(
    image: &ImageVolume,
    morphology_mask: &MaskVolume,
    intensity_mask: Option<&MaskVolume>,
    roi_label: u32,
    config: &ExtractionConfig,
    families: &[FeatureFamily],
) -> RadResult<BTreeMap<String, f64>> {
    extract_families_view(
        image.into(),
        morphology_mask,
        intensity_mask,
        roi_label,
        config,
        families,
    )
}

/// Extract directly from a borrowed image buffer; no image clone or JSON conversion.
pub fn extract_families_view(
    image: ImageView<'_>,
    morphology_mask: &MaskVolume,
    intensity_mask: Option<&MaskVolume>,
    roi_label: u32,
    config: &ExtractionConfig,
    families: &[FeatureFamily],
) -> RadResult<BTreeMap<String, f64>> {
    extract_families_view_with_threads(
        image,
        morphology_mask,
        intensity_mask,
        roi_label,
        config,
        families,
        1,
    )
}

/// Validate the caller's explicit outer x inner budget; never resize global pools.
pub fn validate_thread_budget(n_jobs: usize, threads: usize) -> RadResult<()> {
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    validate_thread_budget_for(n_jobs, threads, available)
}

fn validate_thread_budget_for(n_jobs: usize, threads: usize, available: usize) -> RadResult<()> {
    if n_jobs == 0 || threads == 0 {
        return Err(invalid(
            "n_jobs and threads must be positive worker counts.",
        ));
    }
    // Preserve the existing outer-worker API when inner parallelism is off.
    // Only the new opt-in inner pool introduces a multiplied worker budget.
    if threads == 1 {
        return Ok(());
    }
    if n_jobs
        .checked_mul(threads)
        .is_none_or(|budget| budget > available)
    {
        return Err(invalid(
            "n_jobs * threads exceeds the available logical CPU budget.",
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn extract_families_with_threads(
    image: &ImageVolume,
    morphology_mask: &MaskVolume,
    intensity_mask: Option<&MaskVolume>,
    roi_label: u32,
    config: &ExtractionConfig,
    families: &[FeatureFamily],
    threads: usize,
) -> RadResult<BTreeMap<String, f64>> {
    extract_families_view_with_threads(
        image.into(),
        morphology_mask,
        intensity_mask,
        roi_label,
        config,
        families,
        threads,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn extract_families_view_with_threads(
    image: ImageView<'_>,
    morphology_mask: &MaskVolume,
    intensity_mask: Option<&MaskVolume>,
    roi_label: u32,
    config: &ExtractionConfig,
    families: &[FeatureFamily],
    threads: usize,
) -> RadResult<BTreeMap<String, f64>> {
    validate_thread_budget(1, threads)?;
    let pool = feature_pool(threads)?;
    extract_families_in_pool(
        image,
        morphology_mask,
        intensity_mask,
        roi_label,
        config,
        families,
        pool.as_ref(),
    )
}

pub(crate) fn feature_pool(threads: usize) -> RadResult<Option<rayon::ThreadPool>> {
    if threads == 1 {
        return Ok(None);
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map(Some)
        .map_err(|e| invalid(&e.to_string()))
}

pub(crate) fn extract_families_in_pool(
    image: ImageView<'_>,
    morphology_mask: &MaskVolume,
    intensity_mask: Option<&MaskVolume>,
    roi_label: u32,
    config: &ExtractionConfig,
    families: &[FeatureFamily],
    pool: Option<&rayon::ThreadPool>,
) -> RadResult<BTreeMap<String, f64>> {
    let work = || {
        extract_families_view_impl(
            image,
            morphology_mask,
            intensity_mask,
            roi_label,
            config,
            families,
            pool.is_some(),
            MeasurementGrid::Volume,
        )
    };
    if let Some(pool) = pool {
        pool.install(work)
    } else {
        work()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MeasurementGrid {
    Volume,
    Planar,
    Raster,
}

pub(crate) fn extract_patch_statistics(
    image: &ImageVolume,
    mask: &MaskVolume,
    config: &ExtractionConfig,
) -> RadResult<BTreeMap<String, f64>> {
    extract_families_view_impl(
        image.into(),
        mask,
        None,
        1,
        config,
        &STATISTICS_FAMILIES,
        false,
        MeasurementGrid::Raster,
    )
}

#[allow(clippy::too_many_arguments)]
fn extract_families_view_impl(
    image: ImageView<'_>,
    morphology_mask: &MaskVolume,
    intensity_mask: Option<&MaskVolume>,
    roi_label: u32,
    config: &ExtractionConfig,
    families: &[FeatureFamily],
    parallel: bool,
    grid: MeasurementGrid,
) -> RadResult<BTreeMap<String, f64>> {
    config.validate()?;
    validate_profile_families(config, families)?;
    let extended = matches!(
        config.profile.as_str(),
        "python_original93_v1" | "python_original_v1"
    );
    let selected: BTreeSet<_> = families.iter().copied().collect();
    validate_pair(image, morphology_mask, roi_label)?;
    let mask = intensity_mask.unwrap_or(morphology_mask);
    if intensity_mask.is_some() {
        validate_pair(image, mask, roi_label)?;
    }
    // Resegmentation may remove ROI voxels, but may not add voxels outside the
    // morphology ROI; this catches swapped/misaligned intensity masks.
    if intensity_mask.is_some()
        && mask
            .labels
            .iter()
            .zip(&morphology_mask.labels)
            .any(|(&i, &m)| i == roi_label && m != roi_label)
    {
        return Err(invalid("Intensity ROI must be a subset of morphology ROI."));
    }
    let mut output = BTreeMap::new();
    if selected.contains(&FeatureFamily::ShapeBasic) {
        output.extend(shape_basic(morphology_mask, roi_label));
    }
    if selected.contains(&FeatureFamily::Shape) {
        insert_family(
            &mut output,
            "shape",
            mesh::shape(morphology_mask, roi_label)?,
        );
    }
    if selected
        .iter()
        .all(|f| matches!(f, FeatureFamily::ShapeBasic | FeatureFamily::Shape))
    {
        return Ok(output);
    }
    let (discrete, values, count) = discretize_region(
        image,
        mask,
        roi_label,
        &config.discretization,
        true,
        selected.contains(&FeatureFamily::FirstOrder),
    )?;
    let n = count as f64;
    if selected.contains(&FeatureFamily::FirstOrder) {
        output.extend(first_order(&values, &discrete, config.voxel_array_shift));
        if extended {
            let measure = if grid == MeasurementGrid::Raster
                && image.geometry.unit == SpatialUnit::Unknown
            {
                // An uncalibrated grayscale patch has no physical pixel area.
                f64::NAN
            } else {
                let scale = image.geometry.unit.millimeter_factor()?;
                voxel_measure_native(image.geometry) * scale.powi(i32::from(image.geometry.ndim))
            };
            let energy = output["original_firstorder_Energy"];
            insert_family(
                &mut output,
                "firstorder",
                original::first_order(&values, energy, measure),
            );
        }
    }
    if selected.iter().all(|family| {
        matches!(
            family,
            FeatureFamily::FirstOrder | FeatureFamily::ShapeBasic | FeatureFamily::Shape
        )
    }) {
        return Ok(output);
    }
    let matrices = if grid == MeasurementGrid::Planar {
        texture_matrices_in_plane(&discrete, config.gldm_alpha, &selected, false, true)?
    } else {
        texture_matrices_selected(&discrete, config.gldm_alpha, &selected, parallel)?
    };
    if selected.contains(&FeatureFamily::Glcm) {
        insert_directional(
            &mut output,
            "glcm",
            &matrices.glcm,
            config.aggregation,
            n,
            extended,
        )?;
    }
    if selected.contains(&FeatureFamily::Glrlm) {
        insert_directional(
            &mut output,
            "glrlm",
            &matrices.glrlm,
            config.aggregation,
            n,
            extended,
        )?;
    }
    if selected.contains(&FeatureFamily::Glszm) {
        insert_family(
            &mut output,
            "glszm",
            size_features(&matrices.glszm, "glszm", n),
        );
    }
    if selected.contains(&FeatureFamily::Gldm) {
        insert_family(
            &mut output,
            "gldm",
            size_features(&matrices.gldm, "gldm", n),
        );
    }
    if extended {
        for (family, name, matrix) in [
            (FeatureFamily::Glszm, "glszm", &matrices.glszm),
            (FeatureFamily::Gldm, "gldm", &matrices.gldm),
        ] {
            if selected.contains(&family) {
                insert_family(&mut output, name, original::size_features(matrix, name));
            }
        }
    }
    if selected.contains(&FeatureFamily::Ngtdm) {
        insert_family(&mut output, "ngtdm", ngtdm_features(&matrices.ngtdm));
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glrlm_raw_counts_match_voxel_run_starts() {
        // Count each maximal run from its first foreground voxel. Independently
        // check the two-foreground-voxels-on-a-line rule, including across holes.
        fn expected(image: &DiscretizedImage, dir: [i32; 3]) -> CountMatrix {
            let mut entries = BTreeMap::new();
            let mut has_multiple = false;
            let next = |i, step| shifted(coordinates(i, image.shape), step, image.shape);
            for (i, &gray) in image.values.iter().enumerate().filter(|(_, v)| **v > 0) {
                let ray = std::iter::successors(next(i, dir), |&j| next(j, dir));
                has_multiple |= ray.clone().any(|j| image.values[j] > 0);
                if next(i, dir.map(|x| -x)).is_some_and(|j| image.values[j] == gray) {
                    continue;
                }
                let length = 1 + ray.take_while(|&j| image.values[j] == gray).count() as u32;
                *entries.entry((gray, length)).or_insert(0) += 1;
            }
            if !has_multiple {
                entries.clear();
            }
            CountMatrix::from_entries(entries, &image.gray_levels)
        }

        for shape in [
            [6, 5, 1],
            [4, 5, 3],
            [1, 5, 4],
            [6, 1, 3],
            [5, 1, 1],
            [1, 1, 1],
        ] {
            for single_voxel in [false, true] {
                let values: Vec<_> = (0..shape.iter().product())
                    .map(|i| {
                        let [x, y, z] = coordinates(i, shape);
                        if single_voxel {
                            u32::from(i == 0)
                        } else {
                            [1, 7, 0, 0, 59, 7][(x / 2 + y + 3 * z) % 6]
                        }
                    })
                    .collect();
                let gray_levels = values
                    .iter()
                    .copied()
                    .filter(|v| *v > 0)
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();
                let image = DiscretizedImage {
                    shape,
                    values,
                    gray_levels,
                };
                let matrices = texture_matrices_selected(
                    &image,
                    0,
                    &[FeatureFamily::Glrlm].into_iter().collect(),
                    false,
                )
                .unwrap();
                let dirs = directions(shape, false);
                assert_eq!(matrices.glrlm.len(), dirs.len());
                for (actual, dir) in matrices.glrlm.iter().zip(dirs) {
                    assert_eq!(actual.offset, dir);
                    assert_eq!(actual.matrix, expected(&image, dir), "{shape:?}, {dir:?}");
                }
            }
        }
    }
    use crate::contracts::{Geometry, SpatialUnit};

    #[test]
    fn thread_budget_preserves_legacy_outer_workers_and_bounds_opt_in() {
        assert!(validate_thread_budget_for(3, 1, 2).is_ok());
        assert!(validate_thread_budget_for(1, 2, 2).is_ok());
        assert!(validate_thread_budget_for(3, 2, 2).is_err());
        assert!(validate_thread_budget_for(0, 1, 2).is_err());
        assert!(validate_thread_budget_for(1, 0, 2).is_err());
        assert!(validate_thread_budget_for(usize::MAX, 2, 2).is_err());
    }
    fn sample(
        shape: [usize; 3],
        values: Vec<f64>,
        mask: Vec<u32>,
        ndim: u8,
    ) -> (ImageVolume, MaskVolume) {
        let geometry = Geometry {
            shape,
            ndim,
            affine: [
                [1., 0., 0., 0.],
                [0., 1., 0., 0.],
                [0., 0., 1., 0.],
                [0., 0., 0., 1.],
            ],
            unit: SpatialUnit::Millimeter,
            diagnostics: vec![],
        };
        (
            ImageVolume {
                geometry: geometry.clone(),
                values,
            },
            MaskVolume {
                geometry,
                labels: mask,
            },
        )
    }
    fn config() -> ExtractionConfig {
        ExtractionConfig {
            profile: "python_golden_v1".into(),
            discretization: Discretization::FixedWidth { width: 1.0 },
            aggregation: TextureAggregation::DirectionMean,
            gldm_alpha: 0,
            voxel_array_shift: 0.0,
        }
    }
    fn hand() -> (ImageVolume, MaskVolume) {
        sample([3, 2, 1], vec![1., 1., 2., 2., 3., 3.], vec![1; 6], 2)
    }
    fn check(actual: f64, reference: f64) {
        assert!(
            (actual - reference).abs() <= 1e-10 + 1e-8 * reference.abs(),
            "{actual} != {reference}"
        );
    }
    #[test]
    fn frozen_hand_firstorder_and_matrices() {
        // Independent hand fixture frozen by A in 5dbbee1 before this code.
        let (image, mask) = hand();
        let output = extract(&image, &mask, None, 1, &config()).unwrap();
        for (name, value) in [
            ("Mean", 2.0),
            ("Median", 2.0),
            ("Variance", 2.0 / 3.0),
            ("Kurtosis", 1.5),
            ("Energy", 28.0),
            ("Entropy", 3f64.log2()),
            ("InterquartileRange", 1.5),
        ] {
            check(output[&format!("original_firstorder_{name}")], value);
        }
        let discrete = discretize(&image, &mask, 1, &config().discretization).unwrap();
        let m = texture_matrices(&discrete, 0).unwrap();
        assert_eq!(
            m.glcm
                .iter()
                .find(|m| m.offset == [1, 0, 0])
                .unwrap()
                .matrix
                .counts,
            vec![2, 1, 0, 1, 0, 1, 0, 1, 2]
        );
        assert_eq!(
            m.glrlm
                .iter()
                .find(|m| m.offset == [1, 0, 0])
                .unwrap()
                .matrix
                .counts,
            vec![0, 1, 2, 0, 0, 1]
        );
        assert_eq!(m.glszm.counts, vec![0, 1, 2, 0, 0, 1]);
        assert_eq!(m.gldm.counts, vec![0, 2, 2, 0, 0, 2]);
        for (row, s) in m.ngtdm.iter().zip([2.2, 2.0 / 3.0, 2.2]) {
            assert_eq!(row.count, 2);
            check(row.difference_sum, s);
        }
    }
    #[test]
    fn missing_gray_labels_and_negative_width_boundaries() {
        let (image, mask) = sample([3, 2, 1], vec![-4., -2., -1., 0., 2., 6.], vec![1; 6], 2);
        let d = discretize(&image, &mask, 1, &Discretization::FixedWidth { width: 2.0 }).unwrap();
        assert_eq!(d.values, vec![1, 2, 2, 3, 4, 6]);
        assert_eq!(d.gray_levels, vec![1, 2, 3, 4, 6]);
        let m = texture_matrices(&d, 0).unwrap();
        assert_eq!(m.gldm.row_values, vec![1, 2, 3, 4, 6]);
    }
    #[test]
    fn floating_binning_matches_independently_frozen_numpy_edges() {
        // Independent 3.0.1 execution frozen in c64ed4c before this repair.
        let fixture: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("RAD_GOLDEN_DIR"),
            "/python_golden_v1/binning_edges.json"
        )))
        .unwrap();
        for case in fixture["cases"].as_array().unwrap() {
            let id = case["id"].as_str().unwrap();
            let values: Vec<f64> = case["values"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let dims = case["shape"].as_array().unwrap();
            let shape = [
                dims[0].as_u64().unwrap() as usize,
                dims[1].as_u64().unwrap() as usize,
                1,
            ];
            let method = if let Some(width) = case["binWidth"].as_f64() {
                Discretization::FixedWidth { width }
            } else {
                Discretization::FixedCount {
                    count: case["binCount"].as_u64().unwrap() as usize,
                }
            };
            let (image, mask) = sample(shape, values.clone(), vec![1; values.len()], 2);
            let output = discretize(&image, &mask, 1, &method);
            if case["native_rule"] == "exact_discrete_labels" {
                let output = output.unwrap_or_else(|e| panic!("{id}: {e}"));
                let expected: Vec<u32> = case["discretized"]["value"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                assert_eq!(output.values, expected, "{id}");
                let minimum = values.iter().copied().fold(f64::INFINITY, f64::min);
                let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let edges = BinEdges::new(minimum, maximum, &method).unwrap();
                let expected_edges = case["bin_edges"]["value"].as_array().unwrap();
                assert_eq!(edges.length, expected_edges.len(), "{id} edge count");
                for (i, reference) in expected_edges.iter().enumerate() {
                    assert_eq!(
                        edges.edge(i).to_bits(),
                        reference.as_f64().unwrap().to_bits(),
                        "{id} edge {i}"
                    );
                }
            } else {
                let error = output.unwrap_err();
                assert!(
                    matches!(error.code, ErrorCode::InvalidInput | ErrorCode::Unsupported),
                    "{id}: {error}"
                );
            }
        }
    }
    #[test]
    fn direction_mean_and_merged_are_distinct() {
        let (image, mask) = hand();
        let averaged = extract(&image, &mask, None, 1, &config()).unwrap();
        let mut merged_config = config();
        merged_config.aggregation = TextureAggregation::MergeMatrices;
        let merged = extract(&image, &mask, None, 1, &merged_config).unwrap();
        assert!(
            (averaged["original_glcm_JointEnergy"] - merged["original_glcm_JointEnergy"]).abs()
                > 1e-4
        );
    }
    #[test]
    fn frozen_singleton_preserves_mode_specific_undefined_values() {
        // PyRadiomics 3.0.1 reference frozen independently in 4e424ec.
        let (image, mask) = sample(
            [3, 3, 1],
            vec![0., 0., 0., 0., 7., 0., 0., 0., 0.],
            vec![0, 0, 0, 0, 1, 0, 0, 0, 0],
            2,
        );
        let averaged = extract(&image, &mask, None, 1, &config()).unwrap();
        for (name, value) in &averaged {
            if name.starts_with("original_glcm_") || name.starts_with("original_glrlm_") {
                assert!(value.is_nan(), "{name} must remain NaN, got {value}");
            }
        }
        assert_eq!(averaged["original_ngtdm_Coarseness"], 1e6);
        let mut merged_config = config();
        merged_config.aggregation = TextureAggregation::MergeMatrices;
        let merged = extract(&image, &mask, None, 1, &merged_config).unwrap();
        assert_eq!(merged["original_glrlm_RunEntropy"], 0.0);
        assert!(merged["original_glrlm_RunPercentage"].is_nan());
    }
    #[test]
    fn compact_texture_counts_match_full_volume_with_holes_and_singleton_axes() {
        let shape = [11, 10, 7];
        let n = shape.iter().product();
        let source = (0..n).map(|i| (i * 7 % 5) as f64).collect::<Vec<_>>();
        for (lo, end) in [
            ([2, 3, 1], [9, 8, 5]),
            ([0, 1, 2], [8, 7, 3]),
            ([3, 0, 0], [4, 10, 7]),
            ([4, 5, 1], [5, 6, 2]),
        ] {
            let labels = (0..n)
                .map(|i| {
                    let p = coordinates(i, shape);
                    u32::from(
                        (0..3).all(|d| p[d] >= lo[d] && p[d] < end[d]) && (i % 5 != 1 || p == lo),
                    )
                })
                .collect();
            let (image, mask) = sample(shape, source.clone(), labels, 3);
            let full = discretize(&image, &mask, 1, &config().discretization).unwrap();
            assert_eq!(full.shape, shape);
            let (cropped, values, count) = discretize_region(
                (&image).into(),
                &mask,
                1,
                &config().discretization,
                true,
                true,
            )
            .unwrap();
            assert_eq!(count, values.len());
            assert_eq!(
                values,
                image
                    .values
                    .iter()
                    .zip(&mask.labels)
                    .filter_map(|(v, m)| (*m == 1).then_some(*v))
                    .collect::<Vec<_>>()
            );
            assert!(cropped.values.len() < full.values.len());
            for in_plane in [true, false] {
                let matrices = |d: &DiscretizedImage| {
                    let mut m = texture_matrices_in_plane(
                        d,
                        0,
                        &ALL_FAMILIES.into_iter().collect(),
                        false,
                        in_plane,
                    )
                    .unwrap();
                    m.glcm.retain(|item| item.matrix.total() > 0.);
                    m.glrlm.retain(|item| item.matrix.total() > 0.);
                    m
                };
                assert_eq!(matrices(&full), matrices(&cropped));
            }
        }
    }

    #[test]
    fn empty_extended_run_matrix_flags_all_descriptors() {
        let (image, mask) = sample(
            [4, 4, 1],
            vec![7.; 16],
            (0..16).map(|i| u32::from(i == 1 || i == 15)).collect(),
            2,
        );
        let mut cfg = config();
        cfg.profile = "python_original93_v1".into();
        for aggregation in [
            TextureAggregation::MergeMatrices,
            TextureAggregation::DirectionMean,
        ] {
            cfg.aggregation = aggregation;
            let values =
                extract_families(&image, &mask, None, 1, &cfg, &[FeatureFamily::Glrlm]).unwrap();
            assert_eq!(values.len(), 16);
            assert!(values.values().all(|x| x.is_nan()), "{values:?}");
            let empty = CountMatrix {
                row_values: vec![1],
                column_values: vec![1],
                counts: vec![0],
            };
            assert!(original::size_features(&empty, "glrlm")
                .iter()
                .all(|(_, v)| v.is_nan()));
        }
    }

    #[test]
    fn total_energy_respects_physical_sheared_volume_and_oblique_area() {
        let mut cfg = config();
        cfg.profile = "python_original93_v1".into();
        for ndim in [2, 3] {
            let (mut image, mut mask) = sample([3, 1, 1], vec![1., 2., 3.], vec![1; 3], ndim);
            // c0 x c1 = (-12, 0, 9), determinant = -18.
            image.geometry.affine = [
                [3., 2., 0., 21.],
                [0., 3., 1., 31.],
                [4., 8. / 3., -2., 41.],
                [0., 0., 0., 1.],
            ];
            for (unit, scale) in [
                (SpatialUnit::Millimeter, 1_f64),
                (SpatialUnit::Micron, 0.001),
                (SpatialUnit::Meter, 1e3),
            ] {
                image.geometry.unit = unit;
                mask.geometry = image.geometry.clone();
                let values =
                    extract_families(&image, &mask, None, 1, &cfg, &[FeatureFamily::FirstOrder])
                        .unwrap();
                let expected =
                    14. * if ndim == 2 { 15. } else { 18. } * scale.powi(i32::from(ndim));
                assert!((values["original_firstorder_TotalEnergy"] / expected - 1.).abs() < 1e-14);
            }
            image.geometry.unit = SpatialUnit::Unknown;
            mask.geometry = image.geometry.clone();
            assert!(
                extract_families(&image, &mask, None, 1, &cfg, &[FeatureFamily::FirstOrder])
                    .is_err()
            );
        }
    }
    #[test]
    fn empty_nonfinite_misaligned_and_resegmentation_errors() {
        let (image, mask) = hand();
        let mut empty = mask.clone();
        empty.labels.fill(0);
        assert_eq!(
            extract(&image, &empty, None, 1, &config())
                .unwrap_err()
                .code,
            ErrorCode::EmptyResult
        );
        let mut nonfinite = image.clone();
        nonfinite.values[0] = f64::NAN;
        assert!(extract(&nonfinite, &mask, None, 1, &config()).is_err());
        let mut different = mask.clone();
        different.geometry.affine[0][3] = 1.0;
        assert_eq!(
            extract(&image, &different, None, 1, &config())
                .unwrap_err()
                .code,
            ErrorCode::Alignment
        );
        let mut subset = mask.clone();
        subset.labels[0] = 0;
        let normal = extract(&image, &mask, None, 1, &config()).unwrap();
        let resegmented = extract(&image, &mask, Some(&subset), 1, &config()).unwrap();
        assert_eq!(
            normal["original_shape_basic_VoxelCount"],
            resegmented["original_shape_basic_VoxelCount"]
        );
        assert_ne!(
            normal["original_firstorder_Mean"],
            resegmented["original_firstorder_Mean"]
        );
        assert!(extract(&image, &subset, Some(&mask), 1, &config()).is_err());
    }
    #[test]
    fn exact_affine_basic_shape_and_unknown_units() {
        let (image, mask) = hand();
        let mut image = image;
        let mut mask = mask;
        let affine = [
            [-2., 0., 0., 10.],
            [0., 3., 0., -4.],
            [0., 0., 5., 2.],
            [0., 0., 0., 1.],
        ];
        image.geometry.affine = affine;
        mask.geometry.affine = affine;
        let output = extract(&image, &mask, None, 1, &config()).unwrap();
        check(output["original_shape_basic_Area_mm2"], 36.0);
        check(output["original_shape_basic_CentroidX_mm"], 8.0);
        check(output["original_shape_basic_CentroidY_mm"], -2.5);
        image.geometry.unit = SpatialUnit::Unknown;
        mask.geometry.unit = SpatialUnit::Unknown;
        let unknown = extract(&image, &mask, None, 1, &config()).unwrap();
        assert!(!unknown.contains_key("original_shape_basic_Area_mm2"));
        assert!(unknown.contains_key("original_shape_basic_Area_native2"));
    }
}
