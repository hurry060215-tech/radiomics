//! Shape descriptors on a closed, half-voxel marching-cubes isosurface.
use super::{coordinates, invalid, mesh_table::TRIANGLES, MaskVolume, RadResult};
use nalgebra::{Matrix3, Vector3};
use std::collections::BTreeMap;

type Point = [i64; 3];
// x/y/z, in twice the voxel index: every possible edge midpoint is integral.
const MIDPOINTS: [Point; 12] = [
    [1, 0, 0],
    [2, 1, 0],
    [1, 2, 0],
    [0, 1, 0],
    [1, 0, 2],
    [2, 1, 2],
    [1, 2, 2],
    [0, 1, 2],
    [0, 0, 1],
    [2, 0, 1],
    [2, 2, 1],
    [0, 2, 1],
];
const CORNERS: [Point; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [1, 1, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [1, 1, 1],
    [0, 1, 1],
];

#[derive(Default)]
struct Cell {
    area: f64,
    triangle_determinants: i64,
    normals: Vector3<i64>,
}

fn cells(spacing: Vector3<f64>) -> [Cell; 128] {
    // Triangulation and physical area depend on the eight occupancy bits, not
    // on the cube's position. Signed-volume translation uses its summed normal.
    std::array::from_fn(|case| {
        let mut cell = Cell::default();
        for tri in TRIANGLES[case].chunks_exact(3) {
            let a = Vector3::from(MIDPOINTS[tri[0] as usize]);
            let b = Vector3::from(MIDPOINTS[tri[1] as usize]) - a;
            let c = Vector3::from(MIDPOINTS[tri[2] as usize]) - a;
            let normal = b.cross(&c);
            cell.triangle_determinants += a.dot(&normal);
            cell.normals += normal;
            let u = b.cast::<f64>().component_mul(&spacing);
            let v = c.cast::<f64>().component_mul(&spacing);
            cell.area += u.cross(&v).norm() / 8.;
        }
        cell
    })
}

fn turn(o: Point, a: Point, b: Point, x: usize, y: usize) -> i128 {
    i128::from(a[x] - o[x]) * i128::from(b[y] - o[y])
        - i128::from(a[y] - o[y]) * i128::from(b[x] - o[x])
}

pub(super) fn planar_hull(points: &mut [Point], axis: usize) -> Vec<Point> {
    let (x, y) = ((axis + 1) % 3, (axis + 2) % 3);
    points.sort_unstable_by_key(|p| (p[x], p[y]));
    if points.len() < 3 {
        return points.to_vec();
    }
    let mut hull = Vec::with_capacity(points.len() + 1);
    for reversed in [false, true] {
        let start = hull.len();
        for i in 0..points.len() {
            let p = points[if reversed { points.len() - 1 - i } else { i }];
            while hull.len() >= start + 2
                && turn(hull[hull.len() - 2], hull[hull.len() - 1], p, x, y) <= 0
            {
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
    }
    hull
}

pub(super) fn diameter(points: &[Point], spacing: Vector3<f64>) -> f64 {
    let mut maximum = 0.0f64;
    for (index, a) in points.iter().enumerate() {
        for b in &points[..index] {
            let squared = (0..3)
                .map(|d| ((a[d] - b[d]) as f64 * spacing[d]).powi(2))
                .sum();
            maximum = maximum.max(squared);
        }
    }
    maximum.sqrt() / 2.
}

fn diameters(vertices: &[Point], spacing: Vector3<f64>) -> [f64; 4] {
    let mut out = [0.0f64; 4];
    let mut spatial_candidates = Vec::new();
    for (axis, planar) in out[..3].iter_mut().enumerate() {
        let mut planes = BTreeMap::<i64, Vec<Point>>::new();
        for &p in vertices {
            planes.entry(p[axis]).or_default().push(p);
        }
        for points in planes.values_mut() {
            let hull = planar_hull(points, axis);
            *planar = planar.max(diameter(&hull, spacing));
            // The distance to any fixed point is convex. A plane's interior
            // points cannot increase either its planar or the full 3D maximum.
            if axis == 2 {
                spatial_candidates.extend(hull);
            }
        }
    }
    out[3] = diameter(&spatial_candidates, spacing);
    out
}

pub(super) fn shape(mask: &MaskVolume, label: u32) -> RadResult<Vec<(&'static str, f64)>> {
    if mask.geometry.ndim != 3 {
        return Err(invalid(
            "Original mesh shape requires an explicit 3D image.",
        ));
    }
    mask.geometry.require_orthogonal()?;
    let spacing = Vector3::from(mask.geometry.spacing_mm()?);
    let shape = mask.geometry.shape;
    let mut minimum = [i64::MAX; 3];
    let mut maximum = [i64::MIN; 3];
    let mut n = 0.;
    let mut mean = Vector3::zeros();
    let mut scatter = Matrix3::zeros();
    for (i, &value) in mask.labels.iter().enumerate() {
        if value != label {
            continue;
        }
        let pos = coordinates(i, shape).map(|v| v as i64);
        for dim in 0..3 {
            minimum[dim] = minimum[dim].min(pos[dim]);
            maximum[dim] = maximum[dim].max(pos[dim]);
        }
        let mm = Vector3::from(pos).cast::<f64>().component_mul(&spacing);
        n += 1.;
        let delta = mm - mean;
        mean += delta / n;
        scatter += delta * (mm - mean).transpose();
    }
    if n == 0. {
        return Err(invalid("Requested shape label is absent."));
    }
    let mut roots = (scatter / n)
        .symmetric_eigen()
        .eigenvalues
        .as_slice()
        .to_vec();
    roots.sort_by(f64::total_cmp);
    let axes = roots
        .iter()
        .map(|v| 4. * v.max(0.).sqrt())
        .collect::<Vec<_>>();
    let lookup = cells(spacing);
    let voxel_measure = spacing.product();
    let mut area = 0.;
    let mut determinant_sum = 0i128;
    let mut vertices = Vec::new();
    let inside = |p: Point| {
        (0..3).all(|d| p[d] >= 0 && p[d] < (shape[d] as i64))
            && mask.labels[p[0] as usize + shape[0] * (p[1] as usize + shape[1] * p[2] as usize)]
                == label
    };
    // Virtual background padding closes lesions touching any image border.
    for z in minimum[2] - 1..=maximum[2] {
        for y in minimum[1] - 1..=maximum[1] {
            for x in minimum[0] - 1..=maximum[0] {
                let origin = [x, y, z];
                let mut bits = 0u8;
                for (i, corner) in CORNERS.iter().enumerate() {
                    if inside(std::array::from_fn(|d| origin[d] + corner[d])) {
                        bits |= 1 << i;
                    }
                }
                if bits == 0 || bits == 255 {
                    continue;
                }
                let doubled = Vector3::new(2 * x, 2 * y, 2 * z);
                // Each global x/y/z edge is inserted by its unique low endpoint.
                for (axis, corner) in [1, 3, 4].into_iter().enumerate() {
                    if (bits & 1 != 0) != (bits & (1 << corner) != 0) {
                        let mut point: Point = doubled.into();
                        point[axis] += 1;
                        vertices.push(point);
                    }
                }
                let (case, sign) = if bits & 128 == 0 {
                    (bits, 1i128)
                } else {
                    (!bits, -1i128)
                };
                let cell = &lookup[usize::from(case)];
                area += cell.area;
                // PyRadiomics crops to the morphological ROI bounding box and pads one
                // voxel before its signed tetrahedral sum. Its ambiguous half-cases
                // need this exact origin: their oriented triangle normals need not sum to zero.
                let padded = doubled - Vector3::from(minimum) * 2 + Vector3::repeat(2);
                determinant_sum +=
                    sign * i128::from(cell.triangle_determinants + padded.dot(&cell.normals));
            }
        }
    }
    // 1/6 determinant for a tetrahedron and 1/8 for doubled index coordinates.
    // The lookup was oriented in z/y/x; our x/y/z basis has opposite handedness.
    let volume = -(determinant_sum as f64) * voxel_measure / 48.;
    let diam = diameters(&vertices, spacing);
    Ok(vec![
        ("Elongation", axes[1] / axes[2]),
        ("Flatness", axes[0] / axes[2]),
        ("LeastAxisLength", axes[0]),
        ("MajorAxisLength", axes[2]),
        ("MinorAxisLength", axes[1]),
        ("Maximum2DDiameterColumn", diam[1]),
        ("Maximum2DDiameterRow", diam[0]),
        ("Maximum2DDiameterSlice", diam[2]),
        ("Maximum3DDiameter", diam[3]),
        ("MeshVolume", volume),
        (
            "Sphericity",
            (36. * std::f64::consts::PI * volume.powi(2)).cbrt() / area,
        ),
        ("SurfaceArea", area),
        ("SurfaceVolumeRatio", area / volume),
        ("VoxelVolume", n * voxel_measure),
    ])
}
