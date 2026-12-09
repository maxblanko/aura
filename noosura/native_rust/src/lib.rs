//! # `noosura_rust` -- zero-copy geometry kernels for NOOSURA_CORE (Part 2 of 19)
//!
//! Four Rayon-parallel triangle-mesh kernels, exposed to Python through PyO3 + rust-numpy:
//!
//! | Python callable (module `noosura_rust`) | Returns |
//! |---|---|
//! | `validate_and_repair_manifold(vertices, faces)` | `(repaired_faces, report)` |
//! | `compute_geodesic_heat_distances(vertices, faces, source_indices, time_step=0.0)` | `(distances, info)` |
//! | `extract_4_rosy_frame_field(vertices, faces, sharp_creases=None)` | `(directions_u, directions_v, singularity_index4, info)` |
//! | `build_spatial_bvh_and_sdf(vertices, faces, query_points)` | `(signed_distance, closest_points, face_indices, barycentric)` |
//! | `rayon_thread_count()` | `int` |
//!
//! ## Layering
//!
//! 1. **Pure kernels** (`*_core` functions and their helpers).  They borrow `&[f32]` / `&[i64]`
//!    slices -- exactly the memory of the NumPy buffers -- do all arithmetic in `f64`, own only
//!    their outputs and never touch Python.  They are what `cargo test` exercises.
//! 2. **PyO3 bindings** (`python_bindings`, compiled when the `python` feature is enabled and the
//!    crate is not being unit-tested).  They validate shapes, borrow the NumPy buffers without
//!    copying (a copy happens only for non C-contiguous inputs), release the GIL around the
//!    kernel call and hand the output vectors to NumPy without copying them.
//!
//! ## Buffer contract (identical for the native module and the Part 4 fallback)
//!
//! * `vertices`: `float32`, shape `(V, 3)`.  `faces`: `int64`, shape `(F, 3)`, entries in `[0, V)`.
//! * `source_indices`: `int64`, shape `(S,)`, `S >= 1`.  `sharp_creases`: `int64`, shape `(K, 2)`
//!   vertex pairs, or `None`.  `query_points`: `float32`, shape `(Q, 3)`.
//! * Other dtypes raise `TypeError` (no silent conversion); wrong shapes and out-of-range indices
//!   raise `ValueError`; non-finite coordinates raise `ValueError` in every kernel except
//!   `validate_and_repair_manifold`, which reports them instead.
//! * All floating-point outputs are `float32`, all index outputs are `int64`.  No output ever
//!   contains NaN; `+inf` is used only for geodesic distances of vertices that cannot be reached
//!   from any source.
//! * Inputs must not be mutated by other threads while a kernel runs (the GIL is released).
//!
//! ## Python fallback hooks (to be implemented in Part 4)
//!
//! The dispatcher must import the native module optionally and expose the same four callables:
//!
//! ```text
//! try:
//!     import noosura_rust as _native          # built by `maturin develop --release`
//! except ImportError:
//!     _native = None                           # PyTorch / SciPy fallback takes over
//! ```
//!
//! Each fallback has to reproduce the contract below so that `pytest` passes in `tiny_local`
//! mode without a Rust toolchain.  Every constant named here is a `pub const` of this crate.
//!
//! **`validate_and_repair_manifold`**
//! * A face is *topologically valid* when its three indices are distinct.  It is *degenerate* when
//!   it is not valid or `|(b-a) x (c-a)| <= DEGENERATE_ASPECT_EPS * max(|b-a|^2, |c-b|^2, |a-c|^2)`
//!   (float64; NaN compares as degenerate).
//! * Half-edge `3f + k` runs from `faces[f, k]` to `faces[f, (k+1) % 3]`.  Undirected edges with
//!   one / two / more incident valid faces are boundary / manifold / non-manifold.  A manifold
//!   edge is *inconsistent* when both half-edges run in the same direction.
//! * Orientation: breadth-first flood fill over manifold edges, components seeded in ascending
//!   face order; a face discovered by several faces of the previous level takes the parity
//!   proposed by the lowest-index one.  A closed, orientable component is then oriented so that
//!   its signed volume is positive; any other component keeps the orientation that flips the
//!   fewer faces (ties keep the seed).  A flipped face `(a, b, c)` becomes `(a, c, b)`.
//! * Vertex fans are found by a union-find over face corners across manifold edges; a vertex with
//!   more than one fan is non-manifold.
//! * `report` keys: `num_vertices`, `num_faces`, `num_edges`, `num_boundary_edges`,
//!   `num_non_manifold_edges`, `num_non_manifold_vertices`, `num_degenerate_faces`,
//!   `num_non_finite_vertices`, `num_unreferenced_vertices`, `num_inconsistent_edges`,
//!   `num_unresolved_edges`, `num_flipped_faces`, `num_components`, `euler_characteristic`,
//!   `is_edge_manifold`, `is_vertex_manifold`, `is_closed`, `is_orientable`,
//!   `is_consistently_oriented`, `is_watertight`, `signed_volume_before`, `signed_volume_after`,
//!   `surface_area`, and the `int64` arrays `degenerate_faces (D,)`, `flipped_faces (K,)`,
//!   `boundary_edges (B, 2)`, `non_manifold_edges (N, 2)`, `non_manifold_vertices (M,)`,
//!   `face_component (F,)` (`-1` for topologically invalid faces).
//!
//! **`compute_geodesic_heat_distances`** (Crane, Weischedel, Wardetzky)
//! * Lumped mass `M_i = sum(area) / 3`, positive semi-definite cotangent stiffness `K`
//!   (`K_ij = -(cot a + cot b) / 2`), degenerate faces skipped.
//! * `t = time_step` if it is finite and positive, else `h^2` with `h` the mean length of the
//!   unique mesh edges.  Dynamic-range guard: `t = max(t, (D / HEAT_MAX_DECAY_NEPERS)^2)` where `D`
//!   is the largest finite multi-source Dijkstra distance along mesh edges
//!   (`scipy.sparse.csgraph.dijkstra(..., min_only=True)`).
//! * Heat step `(M + t K) u = delta_sources`, then `X = -grad u / |grad u|` per face, integrated
//!   divergence `b`, Poisson step `K phi = -b` (right-hand side made zero-mean per connected
//!   component), `phi -= min(phi)` per component, sources forced to `0`, unreachable vertices `+inf`.
//! * Both systems are solved here with Jacobi-preconditioned conjugate gradients; a sparse direct
//!   solve (`scipy.sparse.linalg.splu`) yields the same solution to about `1e-8` relative.
//! * `info` keys: `time_step`, `time_step_requested`, `mean_edge_length`,
//!   `dynamic_range_guard_active`, `heat_iterations`, `heat_backward_error`, `heat_converged`,
//!   `poisson_iterations`, `poisson_relative_residual`, `poisson_converged`, `converged`,
//!   `num_unreachable`, `num_source_components`.
//!
//! **`extract_4_rosy_frame_field`**
//! * Winding is first made consistent with the manifold kernel (the returned crosses do not depend
//!   on the input winding; `u x v` is the input face normal).
//! * Per face frame `ex = normalize(p1 - p0)`, `ey = n x ex`; the cross is the complex number
//!   `z = exp(4 i theta)`.  Adjacent faces are coupled across manifold edges with weight
//!   `|e| / max(|c_f - c_g|, 1e-6 |e|)` (`c` = centroid) and transport `z_g ~ t_gf z_f`, where
//!   `t_gf = d_g^4 conj(d_f^4)` and `d_f` is the shared edge direction (low to high vertex index)
//!   expressed in the frame of `f`.
//! * Curvature targets: angle-weighted vertex normals, per-face least-squares shape operator
//!   (Rusinkiewicz), target `= (major principal direction)^4`, strength
//!   `q = (k1 - k2)^2 / (k1^2 + k2^2 + (ROSY_CURVATURE_FLOOR / bbox_diagonal)^2)`, weight
//!   `q * area / h^2` when `q >= ROSY_ANISOTROPY_THRESHOLD`, else `0` (`h` = mean edge length).
//! * Every face incident to a listed crease edge receives weight `ROSY_CREASE_WEIGHT` towards the
//!   crease direction.  A coupling component whose constraint weight is at most
//!   `ROSY_SEED_RATIO` times its smoothness weight is seeded on its lowest-index face (target `1`,
//!   i.e. aligned with that face's first edge, weight = mean smoothness diagonal).
//! * Solve the Hermitian positive definite system `(L + Lambda) z = Lambda c`, normalise `z`,
//!   `theta = arg(z) / 4`, `u = cos(theta) ex + sin(theta) ey`, `v = n x u`.
//! * `singularity_index4[v]` is four times the cross-field index of an interior manifold vertex:
//!   `round((sum_k Arg(z_{k+1} conj(t z_k)) + 4 * angle_defect) / (2 pi))` over the
//!   counter-clockwise fan; `0` for boundary / non-manifold vertices.  When every vertex is
//!   regular the indices sum to `4 * euler_characteristic` (Poincare-Hopf).
//! * `info` keys: `iterations`, `relative_residual`, `converged`, `num_crease_edges_matched`,
//!   `num_crease_edges_unmatched`, `num_constrained_faces`, `num_seeded_components`,
//!   `num_singular_vertices`, `singularity_index_sum4`, `max_index_defect`, `euler_characteristic`.
//!
//! **`build_spatial_bvh_and_sdf`**
//! * Closest point by Ericson's triangle test in float64 over all non-degenerate faces; among
//!   equally distant faces the lowest face index wins (the BVH only accelerates this search).
//! * Sign from the angle-weighted pseudonormal of the closest feature (Baerentzen and Aanaes):
//!   face normal, sum of the incident face normals for an edge, angle-weighted normal sum for a
//!   vertex; the feature is read from the zero pattern of the barycentric coordinates.  Negative
//!   inside for consistently outward-oriented closed meshes (run the manifold kernel first when
//!   the winding is unknown).
//!
//! ## Determinism
//!
//! All kernels are bitwise reproducible for a given input, independent of the Rayon thread count:
//! reductions use fixed chunking, sorts are total orders, the flood fill resolves races by
//! minimum, and ties in the closest-point search are broken by face index.

#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity)]

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fmt;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use glam::{DVec3, Vec3A};
use nalgebra::{Matrix2, Matrix3, Vector3};
use rayon::prelude::*;

// =====================================================================================
// Constants (part of the fallback contract)
// =====================================================================================

/// Sentinel meaning "no index" in compact `u32` index arrays.
pub const NONE: u32 = u32::MAX;
/// Largest vertex count / half-edge count representable with `u32` indices.
pub const MAX_INDEX: usize = (u32::MAX - 1) as usize;

/// A triangle is degenerate when `2 * area <= DEGENERATE_ASPECT_EPS * (longest edge)^2`.
pub const DEGENERATE_ASPECT_EPS: f64 = 1.0e-7;

/// Largest admissible `distance / sqrt(time_step)` before the heat kernel leaves the range
/// that double precision conjugate gradients can resolve.
pub const HEAT_MAX_DECAY_NEPERS: f64 = 250.0;
/// Relative residual that must be reached before the componentwise test is evaluated.
pub const HEAT_GLOBAL_TOLERANCE: f64 = 1.0e-8;
/// Componentwise (Oettli-Prager) backward error accepted for the heat solve.
pub const HEAT_COMPONENTWISE_TOLERANCE: f64 = 1.0e-9;
/// Number of iterations between two componentwise backward error evaluations.
pub const HEAT_CHECK_INTERVAL: usize = 8;
/// Relative residual accepted for the Poisson solve.
pub const POISSON_TOLERANCE: f64 = 1.0e-10;

/// Curvature below `ROSY_CURVATURE_FLOOR / bounding_box_diagonal` is treated as flat.
pub const ROSY_CURVATURE_FLOOR: f64 = 1.0e-3;
/// Minimum curvature anisotropy for a face to receive a principal-direction constraint.
pub const ROSY_ANISOTROPY_THRESHOLD: f64 = 0.05;
/// Alignment weight of a face incident to a sharp crease edge.
pub const ROSY_CREASE_WEIGHT: f64 = 1.0e4;
/// Components whose constraint weight is below this fraction of their smoothness weight are seeded.
pub const ROSY_SEED_RATIO: f64 = 1.0e-6;
/// Relative residual accepted for the cross-field solve.
pub const ROSY_TOLERANCE: f64 = 1.0e-9;

/// Relative slack applied to single-precision box distances so that pruning stays conservative.
pub const BVH_BOUND_SLACK: f64 = 1.0e-6;

const PAR_GRAIN: usize = 1024;
const DOT_CHUNK: usize = 4096;
const ROW_CHUNK: usize = 2048;
const BFS_PAR_THRESHOLD: usize = 2048;
const BVH_PAR_THRESHOLD: usize = 8192;
const BVH_MIN_LEAF_SIZE: usize = 2;
const BVH_STACK_SIZE: usize = 64;
const TWO_PI: f64 = 2.0 * std::f64::consts::PI;

// =====================================================================================
// Errors
// =====================================================================================

/// Failure modes of the kernels; mapped to `ValueError` / `RuntimeError` by the bindings.
#[derive(Debug, Clone, PartialEq)]
pub enum KernelError {
    /// The caller supplied buffers that violate the documented contract.
    InvalidInput(String),
    /// An internal numerical step could not be completed.
    Numerical(String),
}

impl fmt::Display for KernelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KernelError::InvalidInput(message) => write!(formatter, "invalid input: {message}"),
            KernelError::Numerical(message) => write!(formatter, "numerical failure: {message}"),
        }
    }
}

impl std::error::Error for KernelError {}

/// Result alias used by every kernel.
pub type KernelResult<T> = Result<T, KernelError>;

fn invalid_input(message: String) -> KernelError {
    KernelError::InvalidInput(message)
}

// =====================================================================================
// Zero-copy mesh view and shared geometry helpers
// =====================================================================================

/// Borrowed view over a triangle mesh stored in NumPy-compatible row-major buffers.
#[derive(Clone, Copy, Debug)]
pub struct MeshView<'a> {
    vertices: &'a [f32],
    faces: &'a [i64],
}

impl<'a> MeshView<'a> {
    /// Validates buffer lengths and index ranges; never copies.
    pub fn new(vertices: &'a [f32], faces: &'a [i64]) -> KernelResult<Self> {
        if vertices.len() % 3 != 0 {
            return Err(invalid_input(format!(
                "vertex buffer length {} is not a multiple of 3",
                vertices.len()
            )));
        }
        if faces.len() % 3 != 0 {
            return Err(invalid_input(format!(
                "face buffer length {} is not a multiple of 3",
                faces.len()
            )));
        }
        let num_vertices = vertices.len() / 3;
        if num_vertices > MAX_INDEX {
            return Err(invalid_input(format!(
                "{num_vertices} vertices exceed the supported maximum of {MAX_INDEX}"
            )));
        }
        if faces.len() > MAX_INDEX {
            return Err(invalid_input(format!(
                "{} faces exceed the supported maximum of {}",
                faces.len() / 3,
                MAX_INDEX / 3
            )));
        }
        let limit = num_vertices as i64;
        let offending = faces
            .par_iter()
            .with_min_len(PAR_GRAIN)
            .position_first(|&index| index < 0 || index >= limit);
        if let Some(position) = offending {
            return Err(invalid_input(format!(
                "faces[{}, {}] = {} is outside the valid vertex range [0, {})",
                position / 3,
                position % 3,
                faces[position],
                num_vertices
            )));
        }
        Ok(Self { vertices, faces })
    }

    /// Number of vertices.
    #[inline]
    pub fn num_vertices(&self) -> usize {
        self.vertices.len() / 3
    }

    /// Number of faces.
    #[inline]
    pub fn num_faces(&self) -> usize {
        self.faces.len() / 3
    }

    /// Vertex position promoted to double precision (exact).
    #[inline]
    pub fn position(&self, vertex: usize) -> DVec3 {
        let base = 3 * vertex;
        DVec3::new(
            self.vertices[base] as f64,
            self.vertices[base + 1] as f64,
            self.vertices[base + 2] as f64,
        )
    }

    /// Vertex position as a SIMD single-precision vector.
    #[inline]
    pub fn position_f32(&self, vertex: usize) -> Vec3A {
        let base = 3 * vertex;
        Vec3A::new(self.vertices[base], self.vertices[base + 1], self.vertices[base + 2])
    }

    /// Vertex indices of a face.
    #[inline]
    pub fn face(&self, face: usize) -> [usize; 3] {
        let base = 3 * face;
        [
            self.faces[base] as usize,
            self.faces[base + 1] as usize,
            self.faces[base + 2] as usize,
        ]
    }

    /// Corner positions of a face.
    #[inline]
    pub fn corners(&self, face: usize) -> [DVec3; 3] {
        let [i, j, k] = self.face(face);
        [self.position(i), self.position(j), self.position(k)]
    }

    /// Normal, doubled area and degeneracy flag of a face.
    #[inline]
    pub fn face_geometry(&self, face: usize) -> TriangleGeometry {
        let [i, j, k] = self.face(face);
        if i == j || j == k || i == k {
            return TriangleGeometry::DEGENERATE;
        }
        triangle_geometry(self.position(i), self.position(j), self.position(k))
    }

    /// Fails when any vertex coordinate is NaN or infinite.
    pub fn require_finite(&self) -> KernelResult<()> {
        let offending = self
            .vertices
            .par_iter()
            .with_min_len(PAR_GRAIN)
            .position_first(|value| !value.is_finite());
        match offending {
            Some(position) => Err(invalid_input(format!(
                "vertices[{}, {}] is not finite",
                position / 3,
                position % 3
            ))),
            None => Ok(()),
        }
    }
}

/// Unit normal, doubled area and degeneracy flag of a triangle.
#[derive(Clone, Copy, Debug)]
pub struct TriangleGeometry {
    /// Unit normal following the winding; zero for degenerate triangles.
    pub normal: DVec3,
    /// Twice the triangle area; zero for degenerate triangles.
    pub double_area: f64,
    /// `true` when the triangle has no usable area.
    pub degenerate: bool,
}

impl TriangleGeometry {
    /// Geometry reported for triangles without usable area.
    pub const DEGENERATE: TriangleGeometry = TriangleGeometry {
        normal: DVec3::ZERO,
        double_area: 0.0,
        degenerate: true,
    };
}

/// Evaluates [`TriangleGeometry`] with the scale-invariant degeneracy test of the contract.
#[inline]
pub fn triangle_geometry(a: DVec3, b: DVec3, c: DVec3) -> TriangleGeometry {
    let e0 = b - a;
    let e1 = c - b;
    let e2 = a - c;
    let cross = e0.cross(c - a);
    let double_area = cross.length();
    let scale = e0
        .length_squared()
        .max(e1.length_squared())
        .max(e2.length_squared());
    if double_area.is_finite() && double_area > DEGENERATE_ASPECT_EPS * scale {
        TriangleGeometry {
            normal: cross / double_area,
            double_area,
            degenerate: false,
        }
    } else {
        TriangleGeometry::DEGENERATE
    }
}

/// Interior angle at `at` of the triangle `(at, next, previous)`.
#[inline]
fn corner_angle(at: DVec3, next: DVec3, previous: DVec3) -> f64 {
    let u = next - at;
    let v = previous - at;
    u.cross(v).length().atan2(u.dot(v))
}

/// Interior angles at the three corners of a triangle.
#[inline]
fn corner_angles(corners: [DVec3; 3]) -> [f64; 3] {
    let [a, b, c] = corners;
    [corner_angle(a, b, c), corner_angle(b, c, a), corner_angle(c, a, b)]
}

/// Axis-aligned bounding box of all finite coordinates, `None` when there are none.
pub fn bounding_box(vertices: &[f32]) -> Option<(DVec3, DVec3)> {
    let identity = || ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    let (lo, hi) = vertices
        .par_chunks_exact(3)
        .with_min_len(PAR_GRAIN)
        .map(|point| {
            let mut lo = [f32::INFINITY; 3];
            let mut hi = [f32::NEG_INFINITY; 3];
            for axis in 0..3 {
                if point[axis].is_finite() {
                    lo[axis] = point[axis];
                    hi[axis] = point[axis];
                }
            }
            (lo, hi)
        })
        .reduce(identity, |(a_lo, a_hi), (b_lo, b_hi)| {
            (
                [a_lo[0].min(b_lo[0]), a_lo[1].min(b_lo[1]), a_lo[2].min(b_lo[2])],
                [a_hi[0].max(b_hi[0]), a_hi[1].max(b_hi[1]), a_hi[2].max(b_hi[2])],
            )
        });
    let lo = DVec3::new(lo[0] as f64, lo[1] as f64, lo[2] as f64);
    let hi = DVec3::new(hi[0] as f64, hi[1] as f64, hi[2] as f64);
    if lo.is_finite() && hi.is_finite() {
        Some((lo, hi))
    } else {
        None
    }
}

/// Dot product with fixed chunking: the result does not depend on the thread count.
fn par_dot(a: &[f64], b: &[f64], partial: &mut Vec<f64>) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.par_chunks(DOT_CHUNK)
        .zip(b.par_chunks(DOT_CHUNK))
        .map(|(x, y)| x.iter().zip(y.iter()).map(|(p, q)| p * q).sum::<f64>())
        .collect_into_vec(partial);
    partial.iter().sum()
}

// =====================================================================================
// Half-edge topology
// =====================================================================================

/// Half-edge of a topologically invalid face (repeated vertex index).
pub const HE_INVALID: u8 = 0;
/// Half-edge on an edge with exactly one incident face.
pub const HE_BOUNDARY: u8 = 1;
/// Half-edge on an edge with exactly two incident faces.
pub const HE_MANIFOLD: u8 = 2;
/// Half-edge on an edge with three or more incident faces.
pub const HE_NON_MANIFOLD: u8 = 3;
/// Mask selecting the edge class from a half-edge flag byte.
pub const HE_CLASS_MASK: u8 = 3;
/// Flag bit: the twin half-edge runs in the same direction (winding conflict).
pub const HE_CONFLICT: u8 = 4;

/// Order-independent key of the undirected edge `{a, b}`.
#[inline]
pub fn edge_key(a: usize, b: usize) -> u64 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    ((lo as u64) << 32) | (hi as u64)
}

/// Inverse of [`edge_key`]: `(lower vertex, higher vertex)`.
#[inline]
pub fn edge_key_vertices(key: u64) -> (usize, usize) {
    ((key >> 32) as usize, (key & 0xFFFF_FFFF) as usize)
}

/// Half-edge connectivity of a triangle mesh; half-edge `3f + k` runs from corner `k` to `k + 1`.
#[derive(Debug, Clone)]
pub struct HalfEdgeTopology {
    /// Opposite half-edge across a manifold edge, [`NONE`] otherwise.
    pub twin: Vec<u32>,
    /// Edge class in the low bits plus the [`HE_CONFLICT`] flag.
    pub flags: Vec<u8>,
    /// `(edge key, half-edge)` records of all valid faces, sorted ascending.
    pub sorted: Vec<(u64, u32)>,
    /// Keys of the boundary edges, ascending.
    pub boundary_keys: Vec<u64>,
    /// Keys of the non-manifold edges, ascending.
    pub non_manifold_keys: Vec<u64>,
    /// Number of unique undirected edges.
    pub num_edges: usize,
    /// Number of manifold edges whose two faces disagree on the winding.
    pub num_conflict_edges: usize,
}

impl HalfEdgeTopology {
    /// Edge class of a half-edge.
    #[inline]
    pub fn class(&self, half_edge: usize) -> u8 {
        self.flags[half_edge] & HE_CLASS_MASK
    }

    /// `true` when the half-edge and its twin run in the same direction.
    #[inline]
    pub fn has_conflict(&self, half_edge: usize) -> bool {
        (self.flags[half_edge] & HE_CONFLICT) != 0
    }

    /// `true` when the face has three distinct vertex indices.
    #[inline]
    pub fn face_is_valid(&self, face: usize) -> bool {
        self.class(3 * face) != HE_INVALID
    }

    /// All half-edge records lying on the undirected edge `{a, b}`.
    pub fn edge_run(&self, a: usize, b: usize) -> &[(u64, u32)] {
        let key = edge_key(a, b);
        let start = self.sorted.partition_point(|record| record.0 < key);
        let end = self.sorted.partition_point(|record| record.0 <= key);
        &self.sorted[start..end]
    }
}

/// Builds the half-edge structure with a parallel sort of the edge keys.
pub fn build_half_edges(mesh: &MeshView<'_>) -> HalfEdgeTopology {
    let num_faces = mesh.num_faces();
    let mut sorted: Vec<(u64, u32)> = vec![(u64::MAX, NONE); 3 * num_faces];
    sorted
        .par_chunks_mut(3)
        .enumerate()
        .with_min_len(PAR_GRAIN)
        .for_each(|(face, records)| {
            let [a, b, c] = mesh.face(face);
            if a != b && b != c && a != c {
                let base = (3 * face) as u32;
                records[0] = (edge_key(a, b), base);
                records[1] = (edge_key(b, c), base + 1);
                records[2] = (edge_key(c, a), base + 2);
            }
        });
    sorted.par_sort_unstable();
    let live = sorted.partition_point(|record| record.0 != u64::MAX);
    sorted.truncate(live);

    let forward = |half_edge: u32| -> bool {
        let face = (half_edge / 3) as usize;
        let slot = (half_edge % 3) as usize;
        let triangle = mesh.face(face);
        triangle[slot] < triangle[(slot + 1) % 3]
    };

    let mut twin = vec![NONE; 3 * num_faces];
    let mut flags = vec![HE_INVALID; 3 * num_faces];
    let mut boundary_keys = Vec::new();
    let mut non_manifold_keys = Vec::new();
    let mut num_edges = 0usize;
    let mut num_conflict_edges = 0usize;
    let mut start = 0usize;
    while start < sorted.len() {
        let key = sorted[start].0;
        let mut end = start + 1;
        while end < sorted.len() && sorted[end].0 == key {
            end += 1;
        }
        num_edges += 1;
        match end - start {
            1 => {
                flags[sorted[start].1 as usize] = HE_BOUNDARY;
                boundary_keys.push(key);
            }
            2 => {
                let first = sorted[start].1;
                let second = sorted[start + 1].1;
                twin[first as usize] = second;
                twin[second as usize] = first;
                let conflict = forward(first) == forward(second);
                let flag = if conflict { HE_MANIFOLD | HE_CONFLICT } else { HE_MANIFOLD };
                flags[first as usize] = flag;
                flags[second as usize] = flag;
                if conflict {
                    num_conflict_edges += 1;
                }
            }
            _ => {
                for record in &sorted[start..end] {
                    flags[record.1 as usize] = HE_NON_MANIFOLD;
                }
                non_manifold_keys.push(key);
            }
        }
        start = end;
    }

    HalfEdgeTopology {
        twin,
        flags,
        sorted,
        boundary_keys,
        non_manifold_keys,
        num_edges,
        num_conflict_edges,
    }
}

// =====================================================================================
// Kernel 1: manifold validation and orientation repair
// =====================================================================================

/// Result of the parallel orientation flood fill.
#[derive(Debug, Clone)]
pub struct OrientationSolution {
    /// Winding parity of each face relative to the seed of its component.
    pub parity: Vec<bool>,
    /// Component of each face, [`NONE`] for topologically invalid faces.
    pub component: Vec<u32>,
    /// Number of components connected through manifold edges.
    pub num_components: usize,
}

/// Level-synchronous, lock-free breadth-first flood fill of winding parities.
///
/// Every frontier face proposes a parity to its unvisited neighbours with an atomic
/// `fetch_min`; the proposal of the lowest-index parent wins, which makes the outcome
/// independent of thread scheduling even on non-orientable surfaces.
pub fn flood_fill_orientation(num_faces: usize, topology: &HalfEdgeTopology) -> OrientationSolution {
    const UNVISITED: u32 = u32::MAX;
    let state: Vec<AtomicU32> = (0..num_faces).map(|_| AtomicU32::new(UNVISITED)).collect();
    let proposal: Vec<AtomicU64> = (0..num_faces).map(|_| AtomicU64::new(u64::MAX)).collect();

    let expand = |face: u32, discovered: &mut Vec<u32>| {
        let parity = state[face as usize].load(Ordering::Relaxed) & 1;
        for slot in 0..3u32 {
            let half_edge = (3 * face + slot) as usize;
            let twin = topology.twin[half_edge];
            if twin == NONE {
                continue;
            }
            let neighbour = (twin / 3) as usize;
            if state[neighbour].load(Ordering::Relaxed) != UNVISITED {
                continue;
            }
            let conflict = u32::from(topology.has_conflict(half_edge));
            let packed = ((face as u64) << 1) | u64::from(parity ^ conflict);
            let previous = proposal[neighbour].fetch_min(packed, Ordering::Relaxed);
            if previous == u64::MAX {
                discovered.push(neighbour as u32);
            }
        }
    };
    let settle = |face: u32, component: u32| {
        let winner = proposal[face as usize].load(Ordering::Relaxed);
        state[face as usize].store((component << 1) | ((winner & 1) as u32), Ordering::Relaxed);
    };

    let mut num_components = 0u32;
    let mut frontier: Vec<u32> = Vec::new();
    let mut next: Vec<u32> = Vec::new();
    for seed in 0..num_faces {
        if !topology.face_is_valid(seed) || state[seed].load(Ordering::Relaxed) != UNVISITED {
            continue;
        }
        let component = num_components;
        num_components += 1;
        state[seed].store(component << 1, Ordering::Relaxed);
        frontier.clear();
        frontier.push(seed as u32);
        while !frontier.is_empty() {
            if frontier.len() >= BFS_PAR_THRESHOLD {
                next = frontier
                    .par_iter()
                    .fold(Vec::new, |mut discovered: Vec<u32>, &face| {
                        expand(face, &mut discovered);
                        discovered
                    })
                    .reduce(Vec::new, |mut left, mut right| {
                        left.append(&mut right);
                        left
                    });
                next.par_iter()
                    .with_min_len(PAR_GRAIN)
                    .for_each(|&face| settle(face, component));
            } else {
                next.clear();
                for &face in &frontier {
                    expand(face, &mut next);
                }
                for &face in &next {
                    settle(face, component);
                }
            }
            std::mem::swap(&mut frontier, &mut next);
        }
    }

    let mut parity = vec![false; num_faces];
    let mut component = vec![NONE; num_faces];
    parity
        .par_iter_mut()
        .zip(component.par_iter_mut())
        .zip(state.par_iter())
        .with_min_len(PAR_GRAIN)
        .for_each(|((parity_out, component_out), cell)| {
            let value = cell.load(Ordering::Relaxed);
            if value != UNVISITED {
                *parity_out = (value & 1) == 1;
                *component_out = value >> 1;
            }
        });

    OrientationSolution {
        parity,
        component,
        num_components: num_components as usize,
    }
}

/// Complete manifold audit plus the orientation-repaired face buffer.
#[derive(Debug, Clone)]
pub struct ManifoldReport {
    /// Faces with consistent winding, same shape and order as the input (`3 * F` entries).
    pub repaired_faces: Vec<i64>,
    /// Connected component of every face, `-1` for topologically invalid faces.
    pub face_component: Vec<i64>,
    /// Indices of degenerate faces (repeated index or zero area), ascending.
    pub degenerate_faces: Vec<i64>,
    /// Indices of faces whose winding was reversed, ascending.
    pub flipped_faces: Vec<i64>,
    /// Boundary edges as flattened `(low, high)` vertex pairs.
    pub boundary_edges: Vec<i64>,
    /// Non-manifold edges as flattened `(low, high)` vertex pairs.
    pub non_manifold_edges: Vec<i64>,
    /// Vertices whose incident faces form more than one fan, ascending.
    pub non_manifold_vertices: Vec<i64>,
    /// Number of vertices.
    pub num_vertices: usize,
    /// Number of faces.
    pub num_faces: usize,
    /// Number of unique undirected edges of the topologically valid faces.
    pub num_edges: usize,
    /// Number of edges with exactly one incident face.
    pub num_boundary_edges: usize,
    /// Number of edges with three or more incident faces.
    pub num_non_manifold_edges: usize,
    /// Number of vertices with more than one fan.
    pub num_non_manifold_vertices: usize,
    /// Number of degenerate faces.
    pub num_degenerate_faces: usize,
    /// Number of vertices with a NaN or infinite coordinate.
    pub num_non_finite_vertices: usize,
    /// Number of vertices not used by any topologically valid face.
    pub num_unreferenced_vertices: usize,
    /// Number of manifold edges with conflicting winding in the input.
    pub num_inconsistent_edges: usize,
    /// Number of manifold edges that stay conflicting after the repair (non-orientable surface).
    pub num_unresolved_edges: usize,
    /// Number of faces whose winding was reversed.
    pub num_flipped_faces: usize,
    /// Number of components connected through manifold edges.
    pub num_components: usize,
    /// `V - E + F` over referenced vertices and topologically valid faces.
    pub euler_characteristic: i64,
    /// No edge has three or more incident faces.
    pub is_edge_manifold: bool,
    /// No vertex has more than one fan.
    pub is_vertex_manifold: bool,
    /// There is at least one valid face and no boundary edge.
    pub is_closed: bool,
    /// The repair removed every winding conflict.
    pub is_orientable: bool,
    /// The input winding was already consistent.
    pub is_consistently_oriented: bool,
    /// Closed, manifold, orientable and free of degenerate faces.
    pub is_watertight: bool,
    /// Signed volume enclosed by the input winding.
    pub signed_volume_before: f64,
    /// Signed volume enclosed by the repaired winding.
    pub signed_volume_after: f64,
    /// Total area of all non-degenerate faces.
    pub surface_area: f64,
}

#[derive(Clone, Copy)]
struct FaceMetrics {
    valid: bool,
    degenerate: bool,
    area: f64,
    volume: f64,
}

#[derive(Clone, Copy)]
struct ComponentStats {
    size: usize,
    flipped: usize,
    closed: bool,
    orientable: bool,
    volume: f64,
}

fn find_root(parent: &mut [u32], mut node: u32) -> u32 {
    while parent[node as usize] != node {
        let grandparent = parent[parent[node as usize] as usize];
        parent[node as usize] = grandparent;
        node = grandparent;
    }
    node
}

fn union_roots(parent: &mut [u32], a: u32, b: u32) {
    let root_a = find_root(parent, a);
    let root_b = find_root(parent, b);
    if root_a < root_b {
        parent[root_b as usize] = root_a;
    } else if root_b < root_a {
        parent[root_a as usize] = root_b;
    }
}

fn keys_to_pairs(keys: &[u64]) -> Vec<i64> {
    let mut pairs = Vec::with_capacity(2 * keys.len());
    for &key in keys {
        let (lo, hi) = edge_key_vertices(key);
        pairs.push(lo as i64);
        pairs.push(hi as i64);
    }
    pairs
}

/// Kernel 1: half-edge manifold audit and orientation repair by parallel flood fill.
///
/// `vertices` holds `3 * V` coordinates and `faces` holds `3 * F` vertex indices.  Non-finite
/// coordinates are reported, not rejected.  See the crate documentation for the exact rules.
pub fn validate_and_repair_manifold_core(vertices: &[f32], faces: &[i64]) -> KernelResult<ManifoldReport> {
    let mesh = MeshView::new(vertices, faces)?;
    let num_vertices = mesh.num_vertices();
    let num_faces = mesh.num_faces();

    let num_non_finite_vertices = vertices
        .par_chunks_exact(3)
        .with_min_len(PAR_GRAIN)
        .filter(|point| !(point[0].is_finite() && point[1].is_finite() && point[2].is_finite()))
        .count();
    let origin = match bounding_box(vertices) {
        Some((lo, hi)) => (lo + hi) * 0.5,
        None => DVec3::ZERO,
    };

    let metrics: Vec<FaceMetrics> = (0..num_faces)
        .into_par_iter()
        .with_min_len(PAR_GRAIN)
        .map(|face| {
            let [i, j, k] = mesh.face(face);
            if i == j || j == k || i == k {
                return FaceMetrics {
                    valid: false,
                    degenerate: true,
                    area: 0.0,
                    volume: 0.0,
                };
            }
            let a = mesh.position(i);
            let b = mesh.position(j);
            let c = mesh.position(k);
            let geometry = triangle_geometry(a, b, c);
            let volume = (a - origin).dot((b - origin).cross(c - origin)) / 6.0;
            FaceMetrics {
                valid: true,
                degenerate: geometry.degenerate,
                area: 0.5 * geometry.double_area,
                volume: if volume.is_finite() { volume } else { 0.0 },
            }
        })
        .collect();

    let topology = build_half_edges(&mesh);
    let solution = flood_fill_orientation(num_faces, &topology);

    // A manifold edge is unresolved when its conflict survives the parity assignment.
    let unresolved = |half_edge: usize| -> bool {
        let twin = topology.twin[half_edge];
        if twin == NONE {
            return false;
        }
        let here = solution.parity[half_edge / 3];
        let there = solution.parity[(twin as usize) / 3];
        topology.has_conflict(half_edge) ^ (here != there)
    };
    let num_unresolved_edges = (0..3 * num_faces)
        .into_par_iter()
        .with_min_len(PAR_GRAIN)
        .filter(|&half_edge| {
            let twin = topology.twin[half_edge];
            twin != NONE && half_edge < twin as usize && unresolved(half_edge)
        })
        .count();

    // Per-component statistics (sequential: fixed summation order).
    let mut stats = vec![
        ComponentStats {
            size: 0,
            flipped: 0,
            closed: true,
            orientable: true,
            volume: 0.0,
        };
        solution.num_components
    ];
    for face in 0..num_faces {
        let component = solution.component[face];
        if component == NONE {
            continue;
        }
        let entry = &mut stats[component as usize];
        entry.size += 1;
        if solution.parity[face] {
            entry.flipped += 1;
            entry.volume -= metrics[face].volume;
        } else {
            entry.volume += metrics[face].volume;
        }
        for slot in 0..3 {
            let half_edge = 3 * face + slot;
            if topology.class(half_edge) != HE_MANIFOLD {
                entry.closed = false;
            } else if unresolved(half_edge) {
                entry.orientable = false;
            }
        }
    }
    let invert: Vec<bool> = stats
        .iter()
        .map(|entry| {
            if entry.closed && entry.orientable && entry.volume.is_finite() && entry.volume != 0.0 {
                entry.volume < 0.0
            } else {
                2 * entry.flipped > entry.size
            }
        })
        .collect();
    let flip: Vec<bool> = (0..num_faces)
        .into_par_iter()
        .with_min_len(PAR_GRAIN)
        .map(|face| {
            let component = solution.component[face];
            component != NONE && (solution.parity[face] ^ invert[component as usize])
        })
        .collect();

    let mut repaired_faces = faces.to_vec();
    repaired_faces
        .par_chunks_mut(3)
        .zip(flip.par_iter())
        .with_min_len(PAR_GRAIN)
        .for_each(|(triangle, &reverse)| {
            if reverse {
                triangle.swap(1, 2);
            }
        });

    // Vertex fans: union-find over face corners across manifold edges.
    let mut referenced = vec![false; num_vertices];
    for face in 0..num_faces {
        if metrics[face].valid {
            for vertex in mesh.face(face) {
                referenced[vertex] = true;
            }
        }
    }
    let mut parent: Vec<u32> = (0..(3 * num_faces) as u32).collect();
    for half_edge in 0..3 * num_faces {
        let twin = topology.twin[half_edge];
        if twin == NONE || (twin as usize) < half_edge {
            continue;
        }
        let other = twin as usize;
        let (face, slot) = (half_edge / 3, half_edge % 3);
        let (other_face, other_slot) = (other / 3, other % 3);
        let origin_vertex = mesh.face(face)[slot];
        let corner_origin = half_edge as u32;
        let corner_destination = (3 * face + (slot + 1) % 3) as u32;
        let other_next = (3 * other_face + (other_slot + 1) % 3) as u32;
        let (other_at_origin, other_at_destination) = if mesh.face(other_face)[other_slot] == origin_vertex {
            (other as u32, other_next)
        } else {
            (other_next, other as u32)
        };
        union_roots(&mut parent, corner_origin, other_at_origin);
        union_roots(&mut parent, corner_destination, other_at_destination);
    }
    let mut fan_root = vec![NONE; num_vertices];
    let mut vertex_non_manifold = vec![false; num_vertices];
    for face in 0..num_faces {
        if !metrics[face].valid {
            continue;
        }
        let triangle = mesh.face(face);
        for slot in 0..3 {
            let root = find_root(&mut parent, (3 * face + slot) as u32);
            let vertex = triangle[slot];
            if fan_root[vertex] == NONE {
                fan_root[vertex] = root;
            } else if fan_root[vertex] != root {
                vertex_non_manifold[vertex] = true;
            }
        }
    }

    // Aggregates and index lists (sequential: deterministic order).
    let mut num_valid_faces = 0usize;
    let mut surface_area = 0.0f64;
    let mut signed_volume_before = 0.0f64;
    let mut signed_volume_after = 0.0f64;
    let mut degenerate_faces = Vec::new();
    let mut flipped_faces = Vec::new();
    for face in 0..num_faces {
        let entry = &metrics[face];
        if entry.valid {
            num_valid_faces += 1;
        }
        if entry.degenerate {
            degenerate_faces.push(face as i64);
        }
        surface_area += entry.area;
        signed_volume_before += entry.volume;
        if flip[face] {
            flipped_faces.push(face as i64);
            signed_volume_after -= entry.volume;
        } else {
            signed_volume_after += entry.volume;
        }
    }
    let num_referenced = referenced.iter().filter(|flag| **flag).count();
    let non_manifold_vertices: Vec<i64> = (0..num_vertices)
        .filter(|&vertex| vertex_non_manifold[vertex])
        .map(|vertex| vertex as i64)
        .collect();
    let face_component: Vec<i64> = solution
        .component
        .iter()
        .map(|&component| if component == NONE { -1 } else { component as i64 })
        .collect();

    let num_boundary_edges = topology.boundary_keys.len();
    let num_non_manifold_edges = topology.non_manifold_keys.len();
    let num_non_manifold_vertices = non_manifold_vertices.len();
    let num_degenerate_faces = degenerate_faces.len();
    let is_edge_manifold = num_non_manifold_edges == 0;
    let is_vertex_manifold = num_non_manifold_vertices == 0;
    let is_closed = num_valid_faces > 0 && num_boundary_edges == 0;
    let is_orientable = num_unresolved_edges == 0;

    Ok(ManifoldReport {
        repaired_faces,
        face_component,
        num_flipped_faces: flipped_faces.len(),
        degenerate_faces,
        flipped_faces,
        boundary_edges: keys_to_pairs(&topology.boundary_keys),
        non_manifold_edges: keys_to_pairs(&topology.non_manifold_keys),
        non_manifold_vertices,
        num_vertices,
        num_faces,
        num_edges: topology.num_edges,
        num_boundary_edges,
        num_non_manifold_edges,
        num_non_manifold_vertices,
        num_degenerate_faces,
        num_non_finite_vertices,
        num_unreferenced_vertices: num_vertices - num_referenced,
        num_inconsistent_edges: topology.num_conflict_edges,
        num_unresolved_edges,
        num_components: solution.num_components,
        euler_characteristic: num_referenced as i64 - topology.num_edges as i64 + num_valid_faces as i64,
        is_edge_manifold,
        is_vertex_manifold,
        is_closed,
        is_orientable,
        is_consistently_oriented: topology.num_conflict_edges == 0,
        is_watertight: is_closed && is_edge_manifold && is_vertex_manifold && is_orientable && num_degenerate_faces == 0,
        signed_volume_before,
        signed_volume_after,
        surface_area,
    })
}

// =====================================================================================
// Sparse linear algebra: CSR storage and Rayon-parallel preconditioned conjugate gradients
// =====================================================================================

/// Square sparse matrix in compressed sparse row layout with ascending column indices.
#[derive(Debug, Clone)]
pub struct CsrMatrix {
    /// Number of rows and columns.
    pub dim: usize,
    /// Row start offsets, `dim + 1` entries.
    pub row_ptr: Vec<usize>,
    /// Column index of every stored entry.
    pub col: Vec<u32>,
    /// Value of every stored entry.
    pub val: Vec<f64>,
}

/// Symmetric positive (semi-)definite operator applied by the conjugate gradient solver.
pub trait LinearOperator: Sync {
    /// Number of unknowns.
    fn dim(&self) -> usize;
    /// Computes `output = A * input`.
    fn apply(&self, input: &[f64], output: &mut [f64]);
}

impl LinearOperator for CsrMatrix {
    fn dim(&self) -> usize {
        self.dim
    }

    fn apply(&self, input: &[f64], output: &mut [f64]) {
        output
            .par_iter_mut()
            .enumerate()
            .with_min_len(PAR_GRAIN)
            .for_each(|(row, value)| {
                let mut sum = 0.0;
                for index in self.row_ptr[row]..self.row_ptr[row + 1] {
                    sum += self.val[index] * input[self.col[index] as usize];
                }
                *value = sum;
            });
    }
}

/// Reusable scratch vectors of the conjugate gradient solver (no allocation per iteration).
#[derive(Debug, Clone)]
pub struct CgWorkspace {
    residual: Vec<f64>,
    preconditioned: Vec<f64>,
    direction: Vec<f64>,
    product: Vec<f64>,
    partial: Vec<f64>,
}

impl CgWorkspace {
    /// Allocates scratch storage for systems with `dim` unknowns.
    pub fn new(dim: usize) -> Self {
        Self {
            residual: vec![0.0; dim],
            preconditioned: vec![0.0; dim],
            direction: vec![0.0; dim],
            product: vec![0.0; dim],
            partial: Vec::with_capacity(dim / DOT_CHUNK + 1),
        }
    }
}

/// Convergence record of one conjugate gradient solve.
#[derive(Debug, Clone, Copy)]
pub struct CgOutcome {
    /// Number of iterations performed.
    pub iterations: usize,
    /// Final `|r|_2 / |b|_2` of the recursively updated residual.
    pub relative_residual: f64,
    /// `true` when the tolerance was met and the acceptance test passed.
    pub converged: bool,
}

/// Jacobi-preconditioned conjugate gradients starting from zero.
///
/// Stops when `|r| <= tolerance * |b|` **and** `accept(solution)` holds; `accept` is evaluated
/// at most once every `check_interval` iterations.  Rows whose `inverse_diagonal` entry is zero
/// are decoupled unknowns that stay exactly zero (their right-hand side must be zero).
pub fn pcg<A, F>(
    operator: &A,
    inverse_diagonal: &[f64],
    rhs: &[f64],
    solution: &mut [f64],
    tolerance: f64,
    max_iterations: usize,
    check_interval: usize,
    workspace: &mut CgWorkspace,
    mut accept: F,
) -> CgOutcome
where
    A: LinearOperator,
    F: FnMut(&[f64]) -> bool,
{
    let dim = operator.dim();
    debug_assert_eq!(rhs.len(), dim);
    debug_assert_eq!(solution.len(), dim);
    debug_assert_eq!(inverse_diagonal.len(), dim);
    let CgWorkspace {
        residual,
        preconditioned,
        direction,
        product,
        partial,
    } = workspace;

    solution
        .par_iter_mut()
        .with_min_len(PAR_GRAIN)
        .for_each(|value| *value = 0.0);
    residual.copy_from_slice(rhs);
    let rhs_norm = par_dot(rhs, rhs, partial).sqrt();
    if !(rhs_norm > 0.0) || !rhs_norm.is_finite() {
        return CgOutcome {
            iterations: 0,
            relative_residual: 0.0,
            converged: rhs_norm == 0.0,
        };
    }

    preconditioned
        .par_iter_mut()
        .zip(inverse_diagonal.par_iter().zip(residual.par_iter()))
        .with_min_len(PAR_GRAIN)
        .for_each(|(out, (scale, value))| *out = scale * value);
    direction.copy_from_slice(&preconditioned[..]);
    let mut rz = par_dot(&residual[..], &preconditioned[..], partial);
    let mut relative_residual = 1.0f64;
    let mut iterations = 0usize;
    let mut converged = false;
    let mut last_check = 0usize;
    let mut checked_once = false;

    while iterations < max_iterations {
        if rz == 0.0 {
            // The residual vanished identically: the iterate is exact.
            converged = accept(&solution[..]);
            break;
        }
        if !(rz > 0.0) || !rz.is_finite() {
            break;
        }
        operator.apply(&direction[..], &mut product[..]);
        let curvature = par_dot(&direction[..], &product[..], partial);
        if !(curvature > 0.0) || !curvature.is_finite() {
            break;
        }
        let alpha = rz / curvature;
        solution
            .par_iter_mut()
            .zip(residual.par_iter_mut())
            .zip(direction.par_iter().zip(product.par_iter()))
            .with_min_len(PAR_GRAIN)
            .for_each(|((x, r), (d, q))| {
                *x += alpha * d;
                *r -= alpha * q;
            });
        iterations += 1;
        relative_residual = par_dot(&residual[..], &residual[..], partial).sqrt() / rhs_norm;
        if relative_residual <= tolerance && (!checked_once || iterations - last_check >= check_interval) {
            checked_once = true;
            last_check = iterations;
            if accept(&solution[..]) {
                converged = true;
                break;
            }
        }
        preconditioned
            .par_iter_mut()
            .zip(inverse_diagonal.par_iter().zip(residual.par_iter()))
            .with_min_len(PAR_GRAIN)
            .for_each(|(out, (scale, value))| *out = scale * value);
        let rz_next = par_dot(&residual[..], &preconditioned[..], partial);
        let beta = rz_next / rz;
        rz = rz_next;
        direction
            .par_iter_mut()
            .zip(preconditioned.par_iter())
            .with_min_len(PAR_GRAIN)
            .for_each(|(d, z)| *d = z + beta * *d);
    }

    CgOutcome {
        iterations,
        relative_residual,
        converged,
    }
}

// =====================================================================================
// Cotangent Laplacian assembly
// =====================================================================================

/// Per-face quantities of the cotangent discretisation.
#[derive(Clone, Copy, Debug)]
pub struct FaceCotan {
    /// Cotangent of the interior angle at each corner (zero for degenerate faces).
    pub cot: [f64; 3],
    /// Twice the face area (zero for degenerate faces).
    pub double_area: f64,
}

/// Lumped mass matrix and positive semi-definite cotangent stiffness matrix of a mesh.
#[derive(Debug, Clone)]
pub struct CotanSystem {
    /// Stiffness `K` with `K_ij = -(cot a + cot b) / 2`, `K_ii = -sum_j K_ij`.
    pub stiffness: CsrMatrix,
    /// Diagonal of `K` (zero for vertices without a non-degenerate face).
    pub diagonal: Vec<f64>,
    /// Barycentric lumped mass (one third of the incident face areas).
    pub mass: Vec<f64>,
    /// Cotangents and doubled areas of all faces.
    pub faces: Vec<FaceCotan>,
    /// Mean length of the unique edges of the non-degenerate faces (zero when there are none).
    pub mean_edge_length: f64,
    /// Number of unique edges of the non-degenerate faces.
    pub num_edges: usize,
}

struct RowChunk {
    cols: Vec<u32>,
    vals: Vec<f64>,
    lens: Vec<u32>,
    mass: Vec<f64>,
    diagonal: Vec<f64>,
    edge_length_sum: f64,
    edge_count: usize,
}

/// Assembles the cotangent system; rows are built in parallel in fixed-size vertex chunks and
/// stitched in order, so the entry order and every floating-point sum are deterministic.
pub fn assemble_cotan_system(mesh: &MeshView<'_>) -> CotanSystem {
    let num_vertices = mesh.num_vertices();
    let num_faces = mesh.num_faces();

    let faces: Vec<FaceCotan> = (0..num_faces)
        .into_par_iter()
        .with_min_len(PAR_GRAIN)
        .map(|face| {
            let geometry = mesh.face_geometry(face);
            if geometry.degenerate {
                return FaceCotan {
                    cot: [0.0; 3],
                    double_area: 0.0,
                };
            }
            let [a, b, c] = mesh.corners(face);
            let inverse = 1.0 / geometry.double_area;
            FaceCotan {
                cot: [
                    (b - a).dot(c - a) * inverse,
                    (c - b).dot(a - b) * inverse,
                    (a - c).dot(b - c) * inverse,
                ],
                double_area: geometry.double_area,
            }
        })
        .collect();

    // Vertex -> incident corner lists by counting sort (corner ids ascending per vertex).
    let mut corner_ptr = vec![0usize; num_vertices + 1];
    for face in 0..num_faces {
        if faces[face].double_area > 0.0 {
            for vertex in mesh.face(face) {
                corner_ptr[vertex + 1] += 1;
            }
        }
    }
    for vertex in 0..num_vertices {
        corner_ptr[vertex + 1] += corner_ptr[vertex];
    }
    let mut cursor: Vec<usize> = corner_ptr[..num_vertices].to_vec();
    let mut corner_list = vec![0u32; corner_ptr[num_vertices]];
    for face in 0..num_faces {
        if faces[face].double_area > 0.0 {
            let triangle = mesh.face(face);
            for slot in 0..3 {
                let vertex = triangle[slot];
                corner_list[cursor[vertex]] = (3 * face + slot) as u32;
                cursor[vertex] += 1;
            }
        }
    }

    let num_chunks = (num_vertices + ROW_CHUNK - 1) / ROW_CHUNK;
    let chunks: Vec<RowChunk> = (0..num_chunks)
        .into_par_iter()
        .map(|chunk| {
            let start = chunk * ROW_CHUNK;
            let end = (start + ROW_CHUNK).min(num_vertices);
            let mut out = RowChunk {
                cols: Vec::new(),
                vals: Vec::new(),
                lens: Vec::with_capacity(end - start),
                mass: Vec::with_capacity(end - start),
                diagonal: Vec::with_capacity(end - start),
                edge_length_sum: 0.0,
                edge_count: 0,
            };
            let mut scratch: Vec<(u32, f64)> = Vec::new();
            for vertex in start..end {
                scratch.clear();
                let mut mass = 0.0;
                for &corner in &corner_list[corner_ptr[vertex]..corner_ptr[vertex + 1]] {
                    let face = (corner / 3) as usize;
                    let slot = (corner % 3) as usize;
                    let next = (slot + 1) % 3;
                    let previous = (slot + 2) % 3;
                    let triangle = mesh.face(face);
                    let data = &faces[face];
                    // The edge towards `next` is opposite the corner `previous` and vice versa.
                    scratch.push((triangle[next] as u32, -0.5 * data.cot[previous]));
                    scratch.push((triangle[previous] as u32, -0.5 * data.cot[next]));
                    mass += data.double_area / 6.0;
                }
                scratch.sort_by_key(|entry| entry.0);
                let mut merged = 0usize;
                let mut index = 0usize;
                while index < scratch.len() {
                    let column = scratch[index].0;
                    let mut value = 0.0;
                    while index < scratch.len() && scratch[index].0 == column {
                        value += scratch[index].1;
                        index += 1;
                    }
                    scratch[merged] = (column, value);
                    merged += 1;
                }
                let mut off_diagonal_sum = 0.0;
                for entry in &scratch[..merged] {
                    off_diagonal_sum += entry.1;
                }
                let row_start = out.cols.len();
                let position = mesh.position(vertex);
                let mut diagonal_emitted = merged == 0;
                for entry in &scratch[..merged] {
                    let column = entry.0 as usize;
                    if !diagonal_emitted && column > vertex {
                        out.cols.push(vertex as u32);
                        out.vals.push(-off_diagonal_sum);
                        diagonal_emitted = true;
                    }
                    out.cols.push(entry.0);
                    out.vals.push(entry.1);
                    if column > vertex {
                        out.edge_length_sum += (mesh.position(column) - position).length();
                        out.edge_count += 1;
                    }
                }
                if !diagonal_emitted {
                    out.cols.push(vertex as u32);
                    out.vals.push(-off_diagonal_sum);
                }
                out.lens.push((out.cols.len() - row_start) as u32);
                out.mass.push(mass);
                out.diagonal.push(if merged > 0 { -off_diagonal_sum } else { 0.0 });
            }
            out
        })
        .collect();

    let total: usize = chunks.iter().map(|chunk| chunk.cols.len()).sum();
    let mut row_ptr = Vec::with_capacity(num_vertices + 1);
    let mut col = Vec::with_capacity(total);
    let mut val = Vec::with_capacity(total);
    let mut mass = Vec::with_capacity(num_vertices);
    let mut diagonal = Vec::with_capacity(num_vertices);
    let mut edge_length_sum = 0.0f64;
    let mut num_edges = 0usize;
    let mut offset = 0usize;
    row_ptr.push(0usize);
    for chunk in &chunks {
        for &length in &chunk.lens {
            offset += length as usize;
            row_ptr.push(offset);
        }
        col.extend_from_slice(&chunk.cols);
        val.extend_from_slice(&chunk.vals);
        mass.extend_from_slice(&chunk.mass);
        diagonal.extend_from_slice(&chunk.diagonal);
        edge_length_sum += chunk.edge_length_sum;
        num_edges += chunk.edge_count;
    }
    let mean_edge_length = if num_edges > 0 {
        edge_length_sum / num_edges as f64
    } else {
        0.0
    };

    CotanSystem {
        stiffness: CsrMatrix {
            dim: num_vertices,
            row_ptr,
            col,
            val,
        },
        diagonal,
        mass,
        faces,
        mean_edge_length,
        num_edges,
    }
}

// =====================================================================================
// Kernel 2: geodesic distances by the heat method
// =====================================================================================

/// Labels the connected components (of the mesh edge graph) that contain a source.
fn label_source_components(graph: &CsrMatrix, sources: &[u32]) -> (Vec<u32>, usize) {
    let mut component = vec![NONE; graph.dim];
    let mut queue: Vec<u32> = Vec::new();
    let mut count = 0u32;
    for &source in sources {
        if component[source as usize] != NONE {
            continue;
        }
        component[source as usize] = count;
        queue.clear();
        queue.push(source);
        let mut head = 0usize;
        while head < queue.len() {
            let vertex = queue[head] as usize;
            head += 1;
            for index in graph.row_ptr[vertex]..graph.row_ptr[vertex + 1] {
                let other = graph.col[index] as usize;
                if component[other] == NONE {
                    component[other] = count;
                    queue.push(other as u32);
                }
            }
        }
        count += 1;
    }
    (component, count as usize)
}

/// Shortest path length along mesh edges from the nearest source (`+inf` when unreachable).
fn multi_source_dijkstra(graph: &CsrMatrix, mesh: &MeshView<'_>, sources: &[u32]) -> Vec<f64> {
    let mut distance = vec![f64::INFINITY; graph.dim];
    // Non-negative finite doubles order exactly like their bit patterns.
    let mut heap: BinaryHeap<Reverse<(u64, u32)>> = BinaryHeap::new();
    for &source in sources {
        distance[source as usize] = 0.0;
        heap.push(Reverse((0.0f64.to_bits(), source)));
    }
    while let Some(Reverse((bits, vertex))) = heap.pop() {
        let current = f64::from_bits(bits);
        let vertex = vertex as usize;
        if current > distance[vertex] {
            continue;
        }
        let position = mesh.position(vertex);
        for index in graph.row_ptr[vertex]..graph.row_ptr[vertex + 1] {
            let other = graph.col[index] as usize;
            if other == vertex {
                continue;
            }
            let candidate = current + (mesh.position(other) - position).length();
            if candidate < distance[other] {
                distance[other] = candidate;
                heap.push(Reverse((candidate.to_bits(), other as u32)));
            }
        }
    }
    distance
}

/// The backward Euler heat operator `M + t K`.
struct HeatOperator<'a> {
    stiffness: &'a CsrMatrix,
    mass: &'a [f64],
    time_step: f64,
}

impl LinearOperator for HeatOperator<'_> {
    fn dim(&self) -> usize {
        self.mass.len()
    }

    fn apply(&self, input: &[f64], output: &mut [f64]) {
        let stiffness = self.stiffness;
        output
            .par_iter_mut()
            .enumerate()
            .with_min_len(PAR_GRAIN)
            .for_each(|(row, value)| {
                let mut sum = 0.0;
                for index in stiffness.row_ptr[row]..stiffness.row_ptr[row + 1] {
                    sum += stiffness.val[index] * input[stiffness.col[index] as usize];
                }
                *value = self.mass[row] * input[row] + self.time_step * sum;
            });
    }
}

/// Componentwise (Oettli-Prager) backward error `max_i |b - A x|_i / (|A| |x| + |b|)_i` over the
/// active rows.  An active row that the Krylov front has not reached yet counts as error `1`.
fn heat_backward_error(operator: &HeatOperator<'_>, rhs: &[f64], solution: &[f64], active: &[bool]) -> f64 {
    let stiffness = operator.stiffness;
    (0..rhs.len())
        .into_par_iter()
        .with_min_len(PAR_GRAIN)
        .map(|row| {
            if !active[row] {
                return 0.0;
            }
            let own = operator.mass[row] * solution[row];
            let mut product = own;
            let mut magnitude = own.abs();
            for index in stiffness.row_ptr[row]..stiffness.row_ptr[row + 1] {
                let term = operator.time_step * stiffness.val[index] * solution[stiffness.col[index] as usize];
                product += term;
                magnitude += term.abs();
            }
            let denominator = magnitude + rhs[row].abs();
            if denominator > 0.0 {
                let ratio = (rhs[row] - product).abs() / denominator;
                if ratio.is_finite() {
                    ratio
                } else {
                    f64::INFINITY
                }
            } else {
                1.0
            }
        })
        .reduce(|| 0.0, f64::max)
}

/// Geodesic distances and solver certificates of the heat method.
#[derive(Debug, Clone)]
pub struct HeatGeodesicResult {
    /// Distance of every vertex to the nearest source; `+inf` when unreachable, never NaN.
    pub distances: Vec<f32>,
    /// Time step actually used (after the dynamic-range guard).
    pub time_step: f64,
    /// Time step requested by the caller, or `h^2` when none was given.
    pub time_step_requested: f64,
    /// Mean length `h` of the unique mesh edges.
    pub mean_edge_length: f64,
    /// `true` when the guard had to enlarge the requested time step.
    pub dynamic_range_guard_active: bool,
    /// Conjugate gradient iterations of the heat solve.
    pub heat_iterations: usize,
    /// Componentwise backward error of the heat solution.
    pub heat_backward_error: f64,
    /// `true` when the heat solve met its componentwise tolerance.
    pub heat_converged: bool,
    /// Conjugate gradient iterations of the Poisson solve.
    pub poisson_iterations: usize,
    /// Relative residual of the Poisson solution.
    pub poisson_relative_residual: f64,
    /// `true` when the Poisson solve met its tolerance.
    pub poisson_converged: bool,
    /// Number of vertices that cannot be reached from any source.
    pub num_unreachable: usize,
    /// Number of connected components that contain a source.
    pub num_source_components: usize,
}

/// Kernel 2: Crane's heat method with a sparse cotangent Laplacian and Rayon-parallel
/// Jacobi-preconditioned conjugate gradients for both the heat and the Poisson step.
///
/// `time_step <= 0` (or non-finite) selects `h^2`.  See the crate documentation for details.
pub fn compute_geodesic_heat_distances_core(
    vertices: &[f32],
    faces: &[i64],
    source_indices: &[i64],
    time_step: f64,
) -> KernelResult<HeatGeodesicResult> {
    let mesh = MeshView::new(vertices, faces)?;
    mesh.require_finite()?;
    let num_vertices = mesh.num_vertices();
    let num_faces = mesh.num_faces();
    if source_indices.is_empty() {
        return Err(invalid_input(
            "source_indices must contain at least one vertex index".to_string(),
        ));
    }
    let limit = num_vertices as i64;
    if let Some(position) = source_indices.iter().position(|&index| index < 0 || index >= limit) {
        return Err(invalid_input(format!(
            "source_indices[{}] = {} is outside the valid vertex range [0, {})",
            position, source_indices[position], num_vertices
        )));
    }
    let mut sources: Vec<u32> = source_indices.iter().map(|&index| index as u32).collect();
    sources.sort_unstable();
    sources.dedup();

    let system = assemble_cotan_system(&mesh);
    let stiffness = &system.stiffness;
    let (component, num_source_components) = label_source_components(stiffness, &sources);
    let num_unreachable = component.iter().filter(|&&label| label == NONE).count();

    let mean_edge_length = system.mean_edge_length;
    let time_step_requested = if time_step.is_finite() && time_step > 0.0 {
        time_step
    } else {
        mean_edge_length * mean_edge_length
    };
    let mut result = HeatGeodesicResult {
        distances: vec![f32::INFINITY; num_vertices],
        time_step: time_step_requested,
        time_step_requested,
        mean_edge_length,
        dynamic_range_guard_active: false,
        heat_iterations: 0,
        heat_backward_error: 0.0,
        heat_converged: true,
        poisson_iterations: 0,
        poisson_relative_residual: 0.0,
        poisson_converged: true,
        num_unreachable,
        num_source_components,
    };
    if system.num_edges == 0 {
        // No usable triangle: only the sources themselves are reachable.
        for &source in &sources {
            result.distances[source as usize] = 0.0;
        }
        return Ok(result);
    }

    // Dynamic-range guard: keep the heat kernel inside what double precision can resolve.
    let graph_distance = multi_source_dijkstra(stiffness, &mesh, &sources);
    let mut max_graph_distance = 0.0f64;
    for &value in &graph_distance {
        if value.is_finite() && value > max_graph_distance {
            max_graph_distance = value;
        }
    }
    let ratio = max_graph_distance / HEAT_MAX_DECAY_NEPERS;
    let time_step_floor = ratio * ratio;
    if time_step_floor > time_step_requested {
        result.dynamic_range_guard_active = true;
        result.time_step = time_step_floor;
    }
    let time_step_used = result.time_step;

    // Heat step: (M + t K) u = delta.
    let heat_inverse_diagonal: Vec<f64> = (0..num_vertices)
        .into_par_iter()
        .with_min_len(PAR_GRAIN)
        .map(|vertex| {
            let diagonal = system.mass[vertex] + time_step_used * system.diagonal[vertex];
            if diagonal > 0.0 {
                1.0 / diagonal
            } else {
                0.0
            }
        })
        .collect();
    let mut heat_rhs = vec![0.0f64; num_vertices];
    for &source in &sources {
        if heat_inverse_diagonal[source as usize] > 0.0 {
            heat_rhs[source as usize] = 1.0;
        }
    }
    let active: Vec<bool> = (0..num_vertices)
        .map(|vertex| component[vertex] != NONE && heat_inverse_diagonal[vertex] > 0.0)
        .collect();
    let heat_operator = HeatOperator {
        stiffness,
        mass: &system.mass,
        time_step: time_step_used,
    };
    let mut heat = vec![0.0f64; num_vertices];
    let mut workspace = CgWorkspace::new(num_vertices);
    let heat_max_iterations = (4 * num_vertices + 100).min(50_000);
    let mut backward_error = f64::INFINITY;
    let heat_outcome = pcg(
        &heat_operator,
        &heat_inverse_diagonal,
        &heat_rhs,
        &mut heat,
        HEAT_GLOBAL_TOLERANCE,
        heat_max_iterations,
        HEAT_CHECK_INTERVAL,
        &mut workspace,
        |candidate| {
            backward_error = heat_backward_error(&heat_operator, &heat_rhs, candidate, &active);
            backward_error <= HEAT_COMPONENTWISE_TOLERANCE
        },
    );
    if !heat_outcome.converged || !backward_error.is_finite() {
        // Either the solve stopped early or it never had to iterate (zero right-hand side):
        // certify the returned iterate directly.
        backward_error = heat_backward_error(&heat_operator, &heat_rhs, &heat, &active);
    }
    result.heat_iterations = heat_outcome.iterations;
    result.heat_backward_error = if backward_error.is_finite() { backward_error } else { f64::MAX };
    result.heat_converged = heat_outcome.converged;

    // Normalised gradient field and its integrated divergence (per face, then scattered in order).
    let contributions: Vec<[f64; 3]> = (0..num_faces)
        .into_par_iter()
        .with_min_len(PAR_GRAIN)
        .map(|face| {
            let data = &system.faces[face];
            if !(data.double_area > 0.0) {
                return [0.0; 3];
            }
            let [i, j, k] = mesh.face(face);
            let scale = heat[i].abs().max(heat[j].abs()).max(heat[k].abs());
            if !(scale > 0.0) || !scale.is_finite() {
                return [0.0; 3];
            }
            let (ui, uj, uk) = (heat[i] / scale, heat[j] / scale, heat[k] / scale);
            let [a, b, c] = mesh.corners(face);
            let normal = (b - a).cross(c - a) / data.double_area;
            let gradient =
                (normal.cross(c - b) * ui + normal.cross(a - c) * uj + normal.cross(b - a) * uk) / data.double_area;
            let length = gradient.length();
            if !(length > 0.0) || !length.is_finite() {
                return [0.0; 3];
            }
            let field = -gradient / length;
            let [cot_i, cot_j, cot_k] = data.cot;
            [
                0.5 * (cot_k * (b - a).dot(field) + cot_j * (c - a).dot(field)),
                0.5 * (cot_i * (c - b).dot(field) + cot_k * (a - b).dot(field)),
                0.5 * (cot_j * (a - c).dot(field) + cot_i * (b - c).dot(field)),
            ]
        })
        .collect();
    let mut divergence = vec![0.0f64; num_vertices];
    for face in 0..num_faces {
        let triangle = mesh.face(face);
        for slot in 0..3 {
            divergence[triangle[slot]] += contributions[face][slot];
        }
    }

    // Poisson step: K phi = -div X, right-hand side projected onto the range of K per component.
    let poisson_inverse_diagonal: Vec<f64> = system
        .diagonal
        .iter()
        .map(|&diagonal| if diagonal > 0.0 { 1.0 / diagonal } else { 0.0 })
        .collect();
    let mut poisson_rhs: Vec<f64> = divergence.iter().map(|&value| -value).collect();
    let mut sums = vec![0.0f64; num_source_components];
    let mut counts = vec![0usize; num_source_components];
    for vertex in 0..num_vertices {
        let label = component[vertex];
        if label != NONE && poisson_inverse_diagonal[vertex] > 0.0 {
            sums[label as usize] += poisson_rhs[vertex];
            counts[label as usize] += 1;
        }
    }
    for vertex in 0..num_vertices {
        let label = component[vertex];
        if label == NONE || !(poisson_inverse_diagonal[vertex] > 0.0) {
            poisson_rhs[vertex] = 0.0;
        } else {
            poisson_rhs[vertex] -= sums[label as usize] / counts[label as usize] as f64;
        }
    }
    let mut potential = vec![0.0f64; num_vertices];
    let poisson_max_iterations = (20 * num_vertices + 1000).min(200_000);
    let poisson_outcome = pcg(
        stiffness,
        &poisson_inverse_diagonal,
        &poisson_rhs,
        &mut potential,
        POISSON_TOLERANCE,
        poisson_max_iterations,
        1,
        &mut workspace,
        |_| true,
    );
    result.poisson_iterations = poisson_outcome.iterations;
    result.poisson_relative_residual = poisson_outcome.relative_residual;
    result.poisson_converged = poisson_outcome.converged;
    let solver_broke_down = heat
        .par_iter()
        .chain(potential.par_iter())
        .with_min_len(PAR_GRAIN)
        .any(|value| !value.is_finite());
    if solver_broke_down {
        return Err(KernelError::Numerical(
            "the conjugate gradient solver of the heat method produced non-finite values".to_string(),
        ));
    }

    // Shift every component so that its smallest distance is zero.
    let mut minimum = vec![f64::INFINITY; num_source_components];
    for vertex in 0..num_vertices {
        let label = component[vertex];
        if label != NONE && potential[vertex] < minimum[label as usize] {
            minimum[label as usize] = potential[vertex];
        }
    }
    result
        .distances
        .par_iter_mut()
        .enumerate()
        .with_min_len(PAR_GRAIN)
        .for_each(|(vertex, distance)| {
            let label = component[vertex];
            if label != NONE {
                let value = potential[vertex] - minimum[label as usize];
                *distance = if value.is_finite() && value > 0.0 {
                    value as f32
                } else {
                    0.0
                };
            }
        });
    for &source in &sources {
        result.distances[source as usize] = 0.0;
    }
    Ok(result)
}

// =====================================================================================
// Kernel 3: smooth 4-RoSy cross field
// =====================================================================================

/// Fourth power of the unit complex number `(x, y) / |(x, y)|`; `(1, 0)` for the zero vector.
#[inline]
fn quartic(x: f64, y: f64) -> (f64, f64) {
    let norm = (x * x + y * y).sqrt();
    if !(norm > 0.0) || !norm.is_finite() {
        return (1.0, 0.0);
    }
    let (x, y) = (x / norm, y / norm);
    let (re2, im2) = (x * x - y * y, 2.0 * x * y);
    (re2 * re2 - im2 * im2, 2.0 * re2 * im2)
}

/// Least-squares shape operator of one face (Rusinkiewicz) and its principal cross.
///
/// `edges[m]` and `normal_deltas[m]` are the edge vector and the vertex-normal difference along
/// edge `m`, both expressed in the face frame.  Returns the fourth power of the major principal
/// direction and the anisotropy strength `(k1 - k2)^2 / (k1^2 + k2^2 + floor^2)`.
fn principal_cross(edges: [[f64; 2]; 3], normal_deltas: [[f64; 2]; 3], curvature_floor: f64) -> Option<(f64, f64, f64)> {
    let mut normal_matrix = Matrix3::<f64>::zeros();
    let mut normal_rhs = Vector3::<f64>::zeros();
    for m in 0..3 {
        let [eu, ev] = edges[m];
        let [du, dv] = normal_deltas[m];
        // Unknown second fundamental form [[a, b], [b, c]]:  a eu + b ev = du,  b eu + c ev = dv.
        let row_u = Vector3::new(eu, ev, 0.0);
        let row_v = Vector3::new(0.0, eu, ev);
        normal_matrix += row_u * row_u.transpose() + row_v * row_v.transpose();
        normal_rhs += row_u * du + row_v * dv;
    }
    let form = normal_matrix.cholesky()?.solve(&normal_rhs);
    let (a, b, c) = (form[0], form[1], form[2]);
    if !(a.is_finite() && b.is_finite() && c.is_finite()) {
        return None;
    }
    let eigen = Matrix2::new(a, b, b, c).symmetric_eigen();
    let major = if eigen.eigenvalues[0] >= eigen.eigenvalues[1] { 0 } else { 1 };
    let k1 = eigen.eigenvalues[major];
    let k2 = eigen.eigenvalues[1 - major];
    let ux = eigen.eigenvectors[(0, major)];
    let uy = eigen.eigenvectors[(1, major)];
    let norm = (ux * ux + uy * uy).sqrt();
    if !(norm > 0.0) || !norm.is_finite() {
        return None;
    }
    let (re, im) = quartic(ux, uy);
    let strength = (k1 - k2) * (k1 - k2) / (k1 * k1 + k2 * k2 + curvature_floor * curvature_floor);
    if !strength.is_finite() {
        return None;
    }
    Some((re, im, strength))
}

/// Orthonormal tangent frame and metric data of one face.
#[derive(Clone, Copy)]
struct FaceFrame {
    ex: DVec3,
    ey: DVec3,
    normal: DVec3,
    centroid: DVec3,
    angles: [f64; 3],
    area: f64,
    perimeter: f64,
    degenerate: bool,
}

impl FaceFrame {
    const DEGENERATE: FaceFrame = FaceFrame {
        ex: DVec3::ZERO,
        ey: DVec3::ZERO,
        normal: DVec3::ZERO,
        centroid: DVec3::ZERO,
        angles: [0.0; 3],
        area: 0.0,
        perimeter: 0.0,
        degenerate: true,
    };
}

/// Soft alignment target of one face: unit complex number and weight.
#[derive(Clone, Copy)]
struct CrossTarget {
    re: f64,
    im: f64,
    weight: f64,
}

/// Hermitian positive (semi-)definite cross-field operator on interleaved `(re, im)` unknowns.
struct RosyOperator<'a> {
    neighbor: &'a [u32],
    coefficient: &'a [[f64; 2]],
    diagonal: &'a [f64],
}

impl LinearOperator for RosyOperator<'_> {
    fn dim(&self) -> usize {
        2 * self.diagonal.len()
    }

    fn apply(&self, input: &[f64], output: &mut [f64]) {
        output
            .par_chunks_mut(2)
            .enumerate()
            .with_min_len(PAR_GRAIN)
            .for_each(|(face, value)| {
                let diagonal = self.diagonal[face];
                let mut re = diagonal * input[2 * face];
                let mut im = diagonal * input[2 * face + 1];
                for slot in 0..3 {
                    let other = self.neighbor[3 * face + slot];
                    if other == NONE {
                        continue;
                    }
                    let other = other as usize;
                    let [cr, ci] = self.coefficient[3 * face + slot];
                    let zr = input[2 * other];
                    let zi = input[2 * other + 1];
                    re -= cr * zr - ci * zi;
                    im -= cr * zi + ci * zr;
                }
                value[0] = re;
                value[1] = im;
            });
    }
}

/// Per-face cross field, vertex singularities and solver certificates.
#[derive(Debug, Clone)]
pub struct RosyFieldResult {
    /// First cross direction per face (`3 * F` entries); zero for degenerate faces.
    pub directions_u: Vec<f32>,
    /// Second cross direction per face, `u x v` equals the input face normal.
    pub directions_v: Vec<f32>,
    /// Four times the cross-field index of every vertex (`0` for irregular vertices).
    pub singularity_index4: Vec<i64>,
    /// Conjugate gradient iterations.
    pub iterations: usize,
    /// Final relative residual.
    pub relative_residual: f64,
    /// `true` when the solve met its tolerance.
    pub converged: bool,
    /// Listed crease edges found in the mesh.
    pub num_crease_edges_matched: usize,
    /// Listed crease edges that are not mesh edges (ignored).
    pub num_crease_edges_unmatched: usize,
    /// Faces with a positive alignment weight (curvature, crease or seed).
    pub num_constrained_faces: usize,
    /// Components that had to be seeded because they carried no alignment constraint.
    pub num_seeded_components: usize,
    /// Number of vertices with a non-zero index.
    pub num_singular_vertices: usize,
    /// Sum of `singularity_index4` (equals `4 * euler_characteristic` on regular closed meshes).
    pub singularity_index_sum4: i64,
    /// Largest distance of an index from the nearest integer (certificate of the index formula).
    pub max_index_defect: f64,
    /// Euler characteristic of the mesh.
    pub euler_characteristic: i64,
}

/// Kernel 3: smooth 4-RoSy cross field aligned with principal curvature directions and with
/// the listed sharp crease edges, for quad-dominant remeshing.
///
/// `sharp_creases` holds `2 * K` vertex indices (edge end points).  See the crate documentation
/// for the exact energy, weights and index formula.
pub fn extract_4_rosy_frame_field_core(
    vertices: &[f32],
    faces: &[i64],
    sharp_creases: &[i64],
) -> KernelResult<RosyFieldResult> {
    let input_mesh = MeshView::new(vertices, faces)?;
    input_mesh.require_finite()?;
    let num_vertices = input_mesh.num_vertices();
    let num_faces = input_mesh.num_faces();
    if sharp_creases.len() % 2 != 0 {
        return Err(invalid_input(format!(
            "crease buffer length {} is not a multiple of 2",
            sharp_creases.len()
        )));
    }
    let limit = num_vertices as i64;
    if let Some(position) = sharp_creases.iter().position(|&index| index < 0 || index >= limit) {
        return Err(invalid_input(format!(
            "sharp_creases[{}, {}] = {} is outside the valid vertex range [0, {})",
            position / 2,
            position % 2,
            sharp_creases[position],
            num_vertices
        )));
    }

    // Work on a consistently oriented copy of the connectivity.
    let repair = validate_and_repair_manifold_core(vertices, faces)?;
    let mut flipped = vec![false; num_faces];
    for &face in &repair.flipped_faces {
        flipped[face as usize] = true;
    }
    let mesh = MeshView::new(vertices, &repair.repaired_faces)?;
    let topology = build_half_edges(&mesh);

    let mut result = RosyFieldResult {
        directions_u: vec![0.0; 3 * num_faces],
        directions_v: vec![0.0; 3 * num_faces],
        singularity_index4: vec![0; num_vertices],
        iterations: 0,
        relative_residual: 0.0,
        converged: true,
        num_crease_edges_matched: 0,
        num_crease_edges_unmatched: sharp_creases.len() / 2,
        num_constrained_faces: 0,
        num_seeded_components: 0,
        num_singular_vertices: 0,
        singularity_index_sum4: 0,
        max_index_defect: 0.0,
        euler_characteristic: repair.euler_characteristic,
    };

    // Face frames.
    let frames: Vec<FaceFrame> = (0..num_faces)
        .into_par_iter()
        .with_min_len(PAR_GRAIN)
        .map(|face| {
            let geometry = mesh.face_geometry(face);
            if geometry.degenerate {
                return FaceFrame::DEGENERATE;
            }
            let [a, b, c] = mesh.corners(face);
            let first_edge = b - a;
            let ex = first_edge / first_edge.length();
            let ey = geometry.normal.cross(ex);
            FaceFrame {
                ex,
                ey,
                normal: geometry.normal,
                centroid: (a + b + c) / 3.0,
                angles: corner_angles([a, b, c]),
                area: 0.5 * geometry.double_area,
                perimeter: first_edge.length() + (c - b).length() + (a - c).length(),
                degenerate: false,
            }
        })
        .collect();
    let mut perimeter_sum = 0.0f64;
    let mut num_active = 0usize;
    for frame in &frames {
        if !frame.degenerate {
            perimeter_sum += frame.perimeter;
            num_active += 1;
        }
    }
    if num_active == 0 {
        return Ok(result);
    }
    let mean_edge = perimeter_sum / (3.0 * num_active as f64);
    let diagonal_length = match bounding_box(vertices) {
        Some((lo, hi)) => (hi - lo).length(),
        None => 0.0,
    };
    let curvature_floor = ROSY_CURVATURE_FLOOR / diagonal_length.max(f64::MIN_POSITIVE);

    // Angle-weighted vertex normals (sequential scatter keeps the summation order fixed).
    let mut vertex_normal = vec![DVec3::ZERO; num_vertices];
    for face in 0..num_faces {
        let frame = &frames[face];
        if frame.degenerate {
            continue;
        }
        let triangle = mesh.face(face);
        for slot in 0..3 {
            vertex_normal[triangle[slot]] += frame.normal * frame.angles[slot];
        }
    }
    vertex_normal
        .par_iter_mut()
        .with_min_len(PAR_GRAIN)
        .for_each(|normal| {
            let length = normal.length();
            *normal = if length > 0.0 && length.is_finite() {
                *normal / length
            } else {
                DVec3::ZERO
            };
        });

    // Principal-curvature alignment targets.
    let targets: Vec<CrossTarget> = (0..num_faces)
        .into_par_iter()
        .with_min_len(PAR_GRAIN)
        .map(|face| {
            let frame = &frames[face];
            if frame.degenerate {
                return CrossTarget {
                    re: 1.0,
                    im: 0.0,
                    weight: 0.0,
                };
            }
            let triangle = mesh.face(face);
            let corners = mesh.corners(face);
            let mut edges = [[0.0f64; 2]; 3];
            let mut deltas = [[0.0f64; 2]; 3];
            for m in 0..3 {
                let from = (m + 1) % 3;
                let to = (m + 2) % 3;
                let edge = corners[to] - corners[from];
                let delta = vertex_normal[triangle[to]] - vertex_normal[triangle[from]];
                edges[m] = [edge.dot(frame.ex), edge.dot(frame.ey)];
                deltas[m] = [delta.dot(frame.ex), delta.dot(frame.ey)];
            }
            match principal_cross(edges, deltas, curvature_floor) {
                Some((re, im, strength)) if strength >= ROSY_ANISOTROPY_THRESHOLD => CrossTarget {
                    re,
                    im,
                    weight: strength * frame.area / (mean_edge * mean_edge),
                },
                Some((re, im, _)) => CrossTarget { re, im, weight: 0.0 },
                None => CrossTarget {
                    re: 1.0,
                    im: 0.0,
                    weight: 0.0,
                },
            }
        })
        .collect();

    // Smoothness couplings across consistently oriented manifold edges.
    let mut neighbor = vec![NONE; 3 * num_faces];
    let mut coefficient = vec![[0.0f64; 2]; 3 * num_faces];
    let mut smooth_diagonal = vec![0.0f64; num_faces];
    neighbor
        .par_chunks_mut(3)
        .zip(coefficient.par_chunks_mut(3))
        .zip(smooth_diagonal.par_iter_mut())
        .enumerate()
        .with_min_len(PAR_GRAIN)
        .for_each(|(face, ((neighbors, coefficients), diagonal))| {
            let frame = &frames[face];
            if frame.degenerate {
                return;
            }
            let triangle = mesh.face(face);
            for slot in 0..3 {
                let half_edge = 3 * face + slot;
                let twin = topology.twin[half_edge];
                if twin == NONE || topology.has_conflict(half_edge) {
                    continue;
                }
                let other = (twin / 3) as usize;
                let other_frame = &frames[other];
                if other_frame.degenerate {
                    continue;
                }
                let (from, to) = (triangle[slot], triangle[(slot + 1) % 3]);
                let (lo, hi) = if from < to { (from, to) } else { (to, from) };
                let edge = mesh.position(hi) - mesh.position(lo);
                let length = edge.length();
                if !(length > 0.0) {
                    continue;
                }
                let direction = edge / length;
                let here = quartic(direction.dot(frame.ex), direction.dot(frame.ey));
                let there = quartic(direction.dot(other_frame.ex), direction.dot(other_frame.ey));
                let dual = (frame.centroid - other_frame.centroid).length().max(1.0e-6 * length);
                let weight = length / dual;
                // Transport from the neighbour into this face: here^4 * conj(there^4).
                neighbors[slot] = other as u32;
                coefficients[slot] = [
                    weight * (here.0 * there.0 + here.1 * there.1),
                    weight * (here.1 * there.0 - here.0 * there.1),
                ];
                *diagonal += weight;
            }
        });

    // Alignment constraints: curvature targets plus sharp creases.
    let mut lambda: Vec<f64> = targets.iter().map(|target| target.weight).collect();
    let mut rhs = vec![0.0f64; 2 * num_faces];
    for face in 0..num_faces {
        rhs[2 * face] = targets[face].weight * targets[face].re;
        rhs[2 * face + 1] = targets[face].weight * targets[face].im;
    }
    let mut num_matched = 0usize;
    let mut num_unmatched = 0usize;
    for pair in sharp_creases.chunks_exact(2) {
        let a = pair[0] as usize;
        let b = pair[1] as usize;
        if a == b {
            num_unmatched += 1;
            continue;
        }
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let edge = mesh.position(hi) - mesh.position(lo);
        let length = edge.length();
        let mut hit = false;
        if length > 0.0 {
            let direction = edge / length;
            for record in topology.edge_run(a, b) {
                let face = (record.1 / 3) as usize;
                let frame = &frames[face];
                if frame.degenerate {
                    continue;
                }
                let (re, im) = quartic(direction.dot(frame.ex), direction.dot(frame.ey));
                lambda[face] += ROSY_CREASE_WEIGHT;
                rhs[2 * face] += ROSY_CREASE_WEIGHT * re;
                rhs[2 * face + 1] += ROSY_CREASE_WEIGHT * im;
                hit = true;
            }
        }
        if hit {
            num_matched += 1;
        } else {
            num_unmatched += 1;
        }
    }

    // Seed every coupling component that carries (almost) no constraint.
    let mut label = vec![NONE; num_faces];
    let mut queue: Vec<u32> = Vec::new();
    let mut num_field_components = 0u32;
    let mut num_seeded = 0usize;
    for start in 0..num_faces {
        if frames[start].degenerate || label[start] != NONE {
            continue;
        }
        let id = num_field_components;
        num_field_components += 1;
        queue.clear();
        queue.push(start as u32);
        label[start] = id;
        let mut head = 0usize;
        let mut constraint_sum = 0.0f64;
        let mut smooth_sum = 0.0f64;
        let mut members = 0usize;
        while head < queue.len() {
            let face = queue[head] as usize;
            head += 1;
            constraint_sum += lambda[face];
            smooth_sum += smooth_diagonal[face];
            members += 1;
            for slot in 0..3 {
                let other = neighbor[3 * face + slot];
                if other != NONE && label[other as usize] == NONE {
                    label[other as usize] = id;
                    queue.push(other);
                }
            }
        }
        if constraint_sum <= ROSY_SEED_RATIO * smooth_sum {
            let seed_weight = if smooth_sum > 0.0 {
                smooth_sum / members as f64
            } else {
                1.0
            };
            lambda[start] += seed_weight;
            rhs[2 * start] += seed_weight;
            num_seeded += 1;
        }
    }

    // Solve (L + Lambda) z = Lambda c.
    let diagonal: Vec<f64> = (0..num_faces)
        .map(|face| smooth_diagonal[face] + lambda[face])
        .collect();
    let mut inverse_diagonal = vec![0.0f64; 2 * num_faces];
    for face in 0..num_faces {
        if diagonal[face] > 0.0 {
            let inverse = 1.0 / diagonal[face];
            inverse_diagonal[2 * face] = inverse;
            inverse_diagonal[2 * face + 1] = inverse;
        }
    }
    let operator = RosyOperator {
        neighbor: &neighbor,
        coefficient: &coefficient,
        diagonal: &diagonal,
    };
    let mut solution = vec![0.0f64; 2 * num_faces];
    let mut workspace = CgWorkspace::new(2 * num_faces);
    let max_iterations = (10 * num_faces + 1000).min(20_000);
    let outcome = pcg(
        &operator,
        &inverse_diagonal,
        &rhs,
        &mut solution,
        ROSY_TOLERANCE,
        max_iterations,
        1,
        &mut workspace,
        |_| true,
    );
    let solver_broke_down = solution
        .par_iter()
        .with_min_len(PAR_GRAIN)
        .any(|value| !value.is_finite());
    if solver_broke_down {
        return Err(KernelError::Numerical(
            "the conjugate gradient solver of the cross field produced non-finite values".to_string(),
        ));
    }

    // Unit field with deterministic fallbacks for faces the solve left at zero.
    let field: Vec<[f64; 2]> = (0..num_faces)
        .into_par_iter()
        .with_min_len(PAR_GRAIN)
        .map(|face| {
            if frames[face].degenerate {
                return [0.0, 0.0];
            }
            let re = solution[2 * face];
            let im = solution[2 * face + 1];
            let magnitude = re.hypot(im);
            if magnitude > 0.0 && magnitude.is_finite() {
                [re / magnitude, im / magnitude]
            } else if targets[face].weight > 0.0 {
                [targets[face].re, targets[face].im]
            } else {
                [1.0, 0.0]
            }
        })
        .collect();

    result
        .directions_u
        .par_chunks_mut(3)
        .zip(result.directions_v.par_chunks_mut(3))
        .enumerate()
        .with_min_len(PAR_GRAIN)
        .for_each(|(face, (u_out, v_out))| {
            let frame = &frames[face];
            if frame.degenerate {
                return;
            }
            let angle = field[face][1].atan2(field[face][0]) / 4.0;
            let u = frame.ex * angle.cos() + frame.ey * angle.sin();
            let mut v = frame.normal.cross(u);
            if flipped[face] {
                v = -v;
            }
            u_out[0] = u.x as f32;
            u_out[1] = u.y as f32;
            u_out[2] = u.z as f32;
            v_out[0] = v.x as f32;
            v_out[1] = v.y as f32;
            v_out[2] = v.z as f32;
        });

    // Vertex singularities: rotation of the field around each closed fan plus the angle defect.
    let mut first_corner = vec![NONE; num_vertices];
    let mut corner_count = vec![0u32; num_vertices];
    for face in 0..num_faces {
        if !topology.face_is_valid(face) {
            continue;
        }
        let triangle = mesh.face(face);
        for slot in 0..3 {
            let vertex = triangle[slot];
            if first_corner[vertex] == NONE {
                first_corner[vertex] = (3 * face + slot) as u32;
            }
            corner_count[vertex] += 1;
        }
    }
    let indices: Vec<(i64, f64)> = (0..num_vertices)
        .into_par_iter()
        .with_min_len(PAR_GRAIN)
        .map(|vertex| {
            let start = first_corner[vertex];
            if start == NONE {
                return (0, 0.0);
            }
            let start = start as usize;
            let limit = corner_count[vertex];
            let mut half_edge = start;
            let mut steps = 0u32;
            let mut rotation = 0.0f64;
            let mut angle_sum = 0.0f64;
            loop {
                let face = half_edge / 3;
                let slot = half_edge % 3;
                let frame = &frames[face];
                if frame.degenerate || steps >= limit {
                    return (0, 0.0);
                }
                steps += 1;
                angle_sum += frame.angles[slot];
                // The half-edge arriving at the vertex leads to the next face of the fan.
                let incoming = 3 * face + (slot + 2) % 3;
                let twin = topology.twin[incoming];
                if twin == NONE || neighbor[incoming] == NONE {
                    return (0, 0.0);
                }
                let next = twin as usize;
                let other = next / 3;
                let [cr, ci] = coefficient[next];
                let [zr, zi] = field[face];
                let [wr, wi] = field[other];
                let transported_re = cr * zr - ci * zi;
                let transported_im = cr * zi + ci * zr;
                let product_re = wr * transported_re + wi * transported_im;
                let product_im = wi * transported_re - wr * transported_im;
                if product_re == 0.0 && product_im == 0.0 {
                    return (0, 0.0);
                }
                rotation += product_im.atan2(product_re);
                half_edge = next;
                if half_edge == start {
                    break;
                }
            }
            if steps != limit {
                return (0, 0.0);
            }
            let value = (rotation + 4.0 * (TWO_PI - angle_sum)) / TWO_PI;
            let rounded = value.round();
            (rounded as i64, (value - rounded).abs())
        })
        .collect();

    let mut index_sum = 0i64;
    let mut num_singular = 0usize;
    let mut max_defect = 0.0f64;
    for (vertex, entry) in indices.iter().enumerate() {
        result.singularity_index4[vertex] = entry.0;
        index_sum += entry.0;
        if entry.0 != 0 {
            num_singular += 1;
        }
        if entry.1 > max_defect {
            max_defect = entry.1;
        }
    }
    result.iterations = outcome.iterations;
    result.relative_residual = outcome.relative_residual;
    result.converged = outcome.converged;
    result.num_crease_edges_matched = num_matched;
    result.num_crease_edges_unmatched = num_unmatched;
    result.num_constrained_faces = lambda.iter().filter(|&&weight| weight > 0.0).count();
    result.num_seeded_components = num_seeded;
    result.num_singular_vertices = num_singular;
    result.singularity_index_sum4 = index_sum;
    result.max_index_defect = max_defect;
    Ok(result)
}

// =====================================================================================
// Kernel 4: bounding volume hierarchy and exact signed distance
// =====================================================================================

/// Component-wise lower and upper bounds of a point set.
type Extent = ([f32; 3], [f32; 3]);

const EMPTY_EXTENT: Extent = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);

#[inline]
fn extent_include(extent: Extent, point: &[f32; 3]) -> Extent {
    let (mut lo, mut hi) = extent;
    for axis in 0..3 {
        lo[axis] = lo[axis].min(point[axis]);
        hi[axis] = hi[axis].max(point[axis]);
    }
    (lo, hi)
}

#[inline]
fn extent_merge(a: Extent, b: Extent) -> Extent {
    let (mut lo, mut hi) = a;
    for axis in 0..3 {
        lo[axis] = lo[axis].min(b.0[axis]);
        hi[axis] = hi[axis].max(b.1[axis]);
    }
    (lo, hi)
}

/// Single-precision axis-aligned box; `Vec3A` keeps the distance test in SIMD registers.
#[derive(Clone, Copy, Debug)]
struct Aabb {
    min: Vec3A,
    max: Vec3A,
}

impl Aabb {
    /// Box containing nothing (the identity of [`Aabb::union`]).
    #[inline]
    fn empty() -> Self {
        Aabb {
            min: Vec3A::splat(f32::INFINITY),
            max: Vec3A::splat(f32::NEG_INFINITY),
        }
    }

    #[inline]
    fn grow(&mut self, point: Vec3A) {
        self.min = self.min.min(point);
        self.max = self.max.max(point);
    }

    #[inline]
    fn union(&self, other: &Aabb) -> Aabb {
        Aabb {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    /// Squared distance from `point` to the box (zero inside the box).
    #[inline]
    fn distance_squared(&self, point: Vec3A) -> f32 {
        (self.min - point)
            .max(point - self.max)
            .max(Vec3A::ZERO)
            .length_squared()
    }
}

/// Turns a single-precision squared box distance into a rigorous double-precision lower bound.
///
/// The relative slack covers the rounding of the single-precision arithmetic, the absolute
/// slack covers results in the subnormal range, and an overflowed distance gives no bound.
#[inline]
fn conservative_lower_bound(distance_squared: f32) -> f64 {
    if distance_squared.is_finite() {
        (distance_squared as f64 * (1.0 - BVH_BOUND_SLACK) - f32::MIN_POSITIVE as f64).max(0.0)
    } else {
        0.0
    }
}

/// Triangle range `[start, end)` owned by a leaf of the implicit hierarchy.
#[inline]
fn leaf_range(leaf: usize, num_leaves: usize, count: usize) -> (usize, usize) {
    let start = (leaf as u64 * count as u64) / num_leaves as u64;
    let end = ((leaf as u64 + 1) * count as u64) / num_leaves as u64;
    (start as usize, end as usize)
}

/// Bounds of the centroids of the listed triangles.
fn centroid_extent(ids: &[u32], centroids: &[[f32; 3]]) -> Extent {
    if ids.len() >= BVH_PAR_THRESHOLD {
        ids.par_iter()
            .with_min_len(PAR_GRAIN)
            .fold(
                || EMPTY_EXTENT,
                |extent, &id| extent_include(extent, &centroids[id as usize]),
            )
            .reduce(|| EMPTY_EXTENT, extent_merge)
    } else {
        ids.iter().fold(EMPTY_EXTENT, |extent, &id| {
            extent_include(extent, &centroids[id as usize])
        })
    }
}

/// Recursive median split along the longest centroid axis.
///
/// The node `(level, index)` owns the triangles `[floor(index n / 2^level),
/// floor((index + 1) n / 2^level))` of the final order; `offset` is the start of that range.
/// The comparison is a total order, hence the leaf contents do not depend on the thread count.
fn partition_triangles(
    ids: &mut [u32],
    centroids: &[[f32; 3]],
    total: u64,
    level: u32,
    depth: u32,
    index: u64,
    offset: u64,
) {
    if level == depth || ids.len() < 2 {
        return;
    }
    let (lo, hi) = centroid_extent(ids, centroids);
    let extent = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let axis = if extent[0] >= extent[1] && extent[0] >= extent[2] {
        0
    } else if extent[1] >= extent[2] {
        1
    } else {
        2
    };
    let split = ((2 * index + 1) * total) >> (level + 1);
    let middle = (split - offset) as usize;
    if middle > 0 && middle < ids.len() {
        ids.select_nth_unstable_by(middle, |&a, &b| {
            centroids[a as usize][axis]
                .total_cmp(&centroids[b as usize][axis])
                .then(a.cmp(&b))
        });
    }
    let parallel = ids.len() >= BVH_PAR_THRESHOLD;
    let (left, right) = ids.split_at_mut(middle);
    if parallel {
        rayon::join(
            || partition_triangles(left, centroids, total, level + 1, depth, 2 * index, offset),
            || partition_triangles(right, centroids, total, level + 1, depth, 2 * index + 1, split),
        );
    } else {
        partition_triangles(left, centroids, total, level + 1, depth, 2 * index, offset);
        partition_triangles(right, centroids, total, level + 1, depth, 2 * index + 1, split);
    }
}

/// `numerator / denominator` for `0 <= numerator <= denominator`; `0` when the denominator vanishes.
#[inline]
fn guarded_ratio(numerator: f64, denominator: f64) -> f64 {
    if denominator > 0.0 {
        numerator / denominator
    } else {
        0.0
    }
}

/// Closest point on the segment `[a, b]` and its parameter in `[0, 1]`.
#[inline]
fn closest_point_on_segment(p: DVec3, a: DVec3, b: DVec3) -> (DVec3, f64) {
    let ab = b - a;
    let denominator = ab.length_squared();
    let parameter = if denominator > 0.0 {
        ((p - a).dot(ab) / denominator).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (a + ab * parameter, parameter)
}

/// Closest point on the triangle `(a, b, c)` to `p` and its barycentric coordinates
/// (Ericson, *Real-Time Collision Detection*, 5.1.5).
///
/// Vertex and edge regions return exact zeros in the barycentric coordinates of the corners
/// that do not take part; the signed distance kernel reads the closest feature from that
/// pattern.  Every division is guarded, and interior coordinates that rounding pushed outside
/// the triangle fall back to the nearest of the three edges, so the result is always a finite
/// point of the triangle.
#[inline]
pub fn closest_point_on_triangle(p: DVec3, a: DVec3, b: DVec3, c: DVec3) -> (DVec3, [f64; 3]) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = guarded_ratio(d1, d1 - d3);
        return (a + ab * v, [1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = guarded_ratio(d2, d2 - d6);
        return (a + ac * w, [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    let towards_b = d4 - d3;
    let towards_c = d5 - d6;
    if va <= 0.0 && towards_b >= 0.0 && towards_c >= 0.0 {
        let w = guarded_ratio(towards_b, towards_b + towards_c);
        return (b + (c - b) * w, [0.0, 1.0 - w, w]);
    }
    let sum = va + vb + vc;
    if sum > 0.0 {
        let scale = 1.0 / sum;
        let v = vb * scale;
        let w = vc * scale;
        let u = 1.0 - v - w;
        if u >= 0.0 && v >= 0.0 && w >= 0.0 {
            return (a + ab * v + ac * w, [u, v, w]);
        }
    }
    // Rounding made the region tests inconsistent (needle triangle or extremely distant
    // query): the closest point is then on the boundary, so take the nearest edge point.
    let (point_ab, t_ab) = closest_point_on_segment(p, a, b);
    let (point_bc, t_bc) = closest_point_on_segment(p, b, c);
    let (point_ca, t_ca) = closest_point_on_segment(p, c, a);
    let mut best = (point_ab, [1.0 - t_ab, t_ab, 0.0]);
    let mut best_distance = (p - point_ab).length_squared();
    let distance_bc = (p - point_bc).length_squared();
    if distance_bc < best_distance {
        best = (point_bc, [0.0, 1.0 - t_bc, t_bc]);
        best_distance = distance_bc;
    }
    let distance_ca = (p - point_ca).length_squared();
    if distance_ca < best_distance {
        best = (point_ca, [t_ca, 0.0, 1.0 - t_ca]);
    }
    best
}

/// Closest surface point found by [`TriangleBvh::closest_point`].
#[derive(Clone, Copy, Debug)]
pub struct ClosestHit {
    /// Squared distance between the query and `point`.
    pub distance_squared: f64,
    /// Face holding the closest point.
    pub face: u32,
    /// Closest point on the surface.
    pub point: DVec3,
    /// Barycentric coordinates of `point` with respect to the corners of `face`.
    pub barycentric: [f64; 3],
}

/// Implicit complete binary BVH over the non-degenerate triangles of a mesh.
///
/// Node `i` has the children `2 i + 1` and `2 i + 2`; the `L = 2^depth` leaves are the last
/// `L` nodes and leaf `j` owns the triangles `[floor(j n / L), floor((j + 1) n / L))` of the
/// reordered index array, so the hierarchy stores no child pointers and no leaf ranges.  Every
/// leaf holds between one and four triangles.
pub struct TriangleBvh<'a> {
    mesh: MeshView<'a>,
    triangles: Vec<u32>,
    nodes: Vec<Aabb>,
    num_leaves: usize,
}

impl<'a> TriangleBvh<'a> {
    /// Builds the hierarchy in parallel; `None` when every triangle is degenerate.
    ///
    /// `degenerate[f]` must be the degeneracy flag of face `f` and all vertices must be finite.
    pub fn build(mesh: MeshView<'a>, degenerate: &[bool]) -> Option<Self> {
        let num_faces = mesh.num_faces();
        let mut triangles: Vec<u32> = (0..num_faces as u32)
            .filter(|&face| !degenerate[face as usize])
            .collect();
        let count = triangles.len();
        if count == 0 {
            return None;
        }
        let centroids: Vec<[f32; 3]> = (0..num_faces)
            .into_par_iter()
            .with_min_len(PAR_GRAIN)
            .map(|face| {
                let [a, b, c] = mesh.corners(face);
                let centroid = (a + b + c) / 3.0;
                [centroid.x as f32, centroid.y as f32, centroid.z as f32]
            })
            .collect();
        let mut depth = 0u32;
        while (count >> (depth + 1)) >= BVH_MIN_LEAF_SIZE {
            depth += 1;
        }
        partition_triangles(&mut triangles, &centroids, count as u64, 0, depth, 0, 0);

        let num_leaves = 1usize << depth;
        let mut nodes = vec![Aabb::empty(); 2 * num_leaves - 1];
        {
            let ordered = &triangles;
            nodes[num_leaves - 1..]
                .par_iter_mut()
                .enumerate()
                .with_min_len(64)
                .for_each(|(leaf, bounds)| {
                    let (start, end) = leaf_range(leaf, num_leaves, count);
                    for &triangle in &ordered[start..end] {
                        for vertex in mesh.face(triangle as usize) {
                            bounds.grow(mesh.position_f32(vertex));
                        }
                    }
                });
        }
        for level in (0..depth).rev() {
            let width = 1usize << level;
            let first = width - 1;
            let (upper, lower) = nodes.split_at_mut(first + width);
            let children = &lower[..2 * width];
            upper[first..]
                .par_iter_mut()
                .enumerate()
                .with_min_len(PAR_GRAIN)
                .for_each(|(index, parent)| {
                    *parent = children[2 * index].union(&children[2 * index + 1]);
                });
        }
        Some(TriangleBvh {
            mesh,
            triangles,
            nodes,
            num_leaves,
        })
    }

    /// Number of triangles stored in the hierarchy.
    #[inline]
    pub fn num_triangles(&self) -> usize {
        self.triangles.len()
    }

    /// Number of leaves (a power of two).
    #[inline]
    pub fn num_leaves(&self) -> usize {
        self.num_leaves
    }

    /// Triangles owned by one leaf.
    #[inline]
    pub fn leaf_triangles(&self, leaf: usize) -> &[u32] {
        let (start, end) = leaf_range(leaf, self.num_leaves, self.triangles.len());
        &self.triangles[start..end]
    }

    /// Exact closest point on the surface to a single-precision query point.
    ///
    /// The distance is evaluated in double precision; among equally distant triangles the one
    /// with the lowest face index wins, exactly as in [`TriangleBvh::closest_point_brute_force`].
    pub fn closest_point(&self, query: [f32; 3]) -> ClosestHit {
        let query_simd = Vec3A::from_array(query);
        let query_exact = DVec3::new(query[0] as f64, query[1] as f64, query[2] as f64);
        let first_leaf = self.num_leaves - 1;
        let mut best = ClosestHit {
            distance_squared: f64::INFINITY,
            face: NONE,
            point: DVec3::ZERO,
            barycentric: [0.0; 3],
        };
        let mut stack = [0u32; BVH_STACK_SIZE];
        let mut stack_len = 1usize;
        while stack_len > 0 {
            stack_len -= 1;
            let node = stack[stack_len] as usize;
            let bound = conservative_lower_bound(self.nodes[node].distance_squared(query_simd));
            if bound > best.distance_squared {
                continue;
            }
            if node >= first_leaf {
                for &triangle in self.leaf_triangles(node - first_leaf) {
                    self.test_triangle(query_exact, triangle, &mut best);
                }
            } else {
                let left = 2 * node + 1;
                let right = left + 1;
                let left_distance = self.nodes[left].distance_squared(query_simd);
                let right_distance = self.nodes[right].distance_squared(query_simd);
                // The nearer child is pushed last so that it is visited first.
                let (near, far) = if left_distance <= right_distance {
                    (left, right)
                } else {
                    (right, left)
                };
                stack[stack_len] = far as u32;
                stack[stack_len + 1] = near as u32;
                stack_len += 2;
            }
        }
        best
    }

    /// Reference implementation of [`TriangleBvh::closest_point`] that tests every triangle.
    pub fn closest_point_brute_force(&self, query: [f32; 3]) -> ClosestHit {
        let query_exact = DVec3::new(query[0] as f64, query[1] as f64, query[2] as f64);
        let mut best = ClosestHit {
            distance_squared: f64::INFINITY,
            face: NONE,
            point: DVec3::ZERO,
            barycentric: [0.0; 3],
        };
        for &triangle in &self.triangles {
            self.test_triangle(query_exact, triangle, &mut best);
        }
        best
    }

    #[inline]
    fn test_triangle(&self, query: DVec3, triangle: u32, best: &mut ClosestHit) {
        let [a, b, c] = self.mesh.corners(triangle as usize);
        let (point, barycentric) = closest_point_on_triangle(query, a, b, c);
        let distance_squared = (query - point).length_squared();
        if distance_squared < best.distance_squared
            || (distance_squared == best.distance_squared && triangle < best.face)
        {
            *best = ClosestHit {
                distance_squared,
                face: triangle,
                point,
                barycentric,
            };
        }
    }
}

/// Signed distances, closest points, closest faces and barycentric coordinates per query.
#[derive(Debug, Clone)]
pub struct SdfResult {
    /// Signed distance of every query (`Q` entries), negative inside the surface.
    pub signed_distance: Vec<f32>,
    /// Closest surface point of every query (`3 * Q` entries).
    pub closest_points: Vec<f32>,
    /// Face holding the closest point (`Q` entries).
    pub face_indices: Vec<i64>,
    /// Barycentric coordinates of the closest point on that face (`3 * Q` entries).
    pub barycentric: Vec<f32>,
}

/// Kernel 4: parallel BVH construction plus exact signed distance, closest point, closest
/// face and barycentric coordinates for every query point.
///
/// `query_points` holds `3 * Q` coordinates.  The sign follows the angle-weighted pseudonormal
/// of the closest feature; see the crate documentation.
pub fn build_spatial_bvh_and_sdf_core(
    vertices: &[f32],
    faces: &[i64],
    query_points: &[f32],
) -> KernelResult<SdfResult> {
    let mesh = MeshView::new(vertices, faces)?;
    mesh.require_finite()?;
    if query_points.len() % 3 != 0 {
        return Err(invalid_input(format!(
            "query buffer length {} is not a multiple of 3",
            query_points.len()
        )));
    }
    let offending = query_points
        .par_iter()
        .with_min_len(PAR_GRAIN)
        .position_first(|value| !value.is_finite());
    if let Some(position) = offending {
        return Err(invalid_input(format!(
            "query_points[{}, {}] is not finite",
            position / 3,
            position % 3
        )));
    }
    let num_vertices = mesh.num_vertices();
    let num_faces = mesh.num_faces();
    let num_queries = query_points.len() / 3;

    let geometry: Vec<TriangleGeometry> = (0..num_faces)
        .into_par_iter()
        .with_min_len(PAR_GRAIN)
        .map(|face| mesh.face_geometry(face))
        .collect();
    let degenerate: Vec<bool> = geometry.iter().map(|entry| entry.degenerate).collect();
    let bvh = match TriangleBvh::build(mesh, &degenerate) {
        Some(bvh) => bvh,
        None => {
            return Err(invalid_input(
                "the mesh has no non-degenerate triangle, a signed distance is undefined".to_string(),
            ));
        }
    };

    // Edge pseudonormals: sum of the normals of all faces sharing the edge.
    let topology = build_half_edges(&mesh);
    let records = &topology.sorted;
    let mut edge_normal = vec![DVec3::ZERO; 3 * num_faces];
    let mut start = 0usize;
    while start < records.len() {
        let key = records[start].0;
        let mut end = start;
        let mut sum = DVec3::ZERO;
        while end < records.len() && records[end].0 == key {
            sum += geometry[(records[end].1 / 3) as usize].normal;
            end += 1;
        }
        for record in &records[start..end] {
            edge_normal[record.1 as usize] = sum;
        }
        start = end;
    }

    // Vertex pseudonormals: angle-weighted sum of the incident face normals.
    let corner_weights: Vec<[f64; 3]> = (0..num_faces)
        .into_par_iter()
        .with_min_len(PAR_GRAIN)
        .map(|face| {
            if degenerate[face] {
                [0.0; 3]
            } else {
                corner_angles(mesh.corners(face))
            }
        })
        .collect();
    let mut vertex_normal = vec![DVec3::ZERO; num_vertices];
    for face in 0..num_faces {
        if degenerate[face] {
            continue;
        }
        let triangle = mesh.face(face);
        for slot in 0..3 {
            vertex_normal[triangle[slot]] += geometry[face].normal * corner_weights[face][slot];
        }
    }

    let mut result = SdfResult {
        signed_distance: vec![0.0; num_queries],
        closest_points: vec![0.0; 3 * num_queries],
        face_indices: vec![0; num_queries],
        barycentric: vec![0.0; 3 * num_queries],
    };
    result
        .signed_distance
        .par_iter_mut()
        .zip(result.closest_points.par_chunks_mut(3))
        .zip(result.face_indices.par_iter_mut())
        .zip(result.barycentric.par_chunks_mut(3))
        .zip(query_points.par_chunks_exact(3))
        .with_min_len(64)
        .for_each(|((((distance_out, point_out), face_out), barycentric_out), query)| {
            let hit = bvh.closest_point([query[0], query[1], query[2]]);
            let face = hit.face as usize;
            let zero = [
                hit.barycentric[0] == 0.0,
                hit.barycentric[1] == 0.0,
                hit.barycentric[2] == 0.0,
            ];
            let num_zero = zero.iter().filter(|&&flag| flag).count();
            let pseudonormal = match num_zero {
                0 => geometry[face].normal,
                1 => {
                    // The closest point lies on the edge opposite to the corner with weight zero.
                    let opposite = if zero[0] {
                        0
                    } else if zero[1] {
                        1
                    } else {
                        2
                    };
                    edge_normal[3 * face + (opposite + 1) % 3]
                }
                _ => {
                    let slot = if !zero[0] {
                        0
                    } else if !zero[1] {
                        1
                    } else {
                        2
                    };
                    vertex_normal[mesh.face(face)[slot]]
                }
            };
            let query_exact = DVec3::new(query[0] as f64, query[1] as f64, query[2] as f64);
            let distance = hit.distance_squared.sqrt().min(f32::MAX as f64);
            let side = (query_exact - hit.point).dot(pseudonormal);
            let signed = if side < 0.0 { -distance } else { distance };
            *distance_out = signed as f32;
            point_out[0] = hit.point.x as f32;
            point_out[1] = hit.point.y as f32;
            point_out[2] = hit.point.z as f32;
            *face_out = hit.face as i64;
            barycentric_out[0] = hit.barycentric[0] as f32;
            barycentric_out[1] = hit.barycentric[1] as f32;
            barycentric_out[2] = hit.barycentric[2] as f32;
        });
    Ok(result)
}

// =====================================================================================
// PyO3 + rust-numpy bindings
// =====================================================================================

/// The Python extension module `noosura_rust`.
///
/// Compiled only with the `python` feature and never for `cargo test`, so the kernel unit
/// tests build and run without linking against a Python interpreter.
#[cfg(all(feature = "python", not(test)))]
mod python_bindings {
    use std::borrow::Cow;

    use numpy::ndarray::{Array2, ArrayView1, ArrayView2};
    use numpy::{Element, IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
    use pyo3::exceptions::{PyRuntimeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::PyDict;

    use super::{
        build_spatial_bvh_and_sdf_core, compute_geodesic_heat_distances_core,
        extract_4_rosy_frame_field_core, validate_and_repair_manifold_core, KernelError,
    };

    type ManifoldOutput<'py> = (Bound<'py, PyArray2<i64>>, Bound<'py, PyDict>);
    type HeatOutput<'py> = (Bound<'py, PyArray1<f32>>, Bound<'py, PyDict>);
    type RosyOutput<'py> = (
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyDict>,
    );
    type SdfOutput<'py> = (
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray2<f32>>,
    );

    fn to_py_err(error: KernelError) -> PyErr {
        match error {
            KernelError::InvalidInput(message) => PyValueError::new_err(message),
            KernelError::Numerical(message) => PyRuntimeError::new_err(message),
        }
    }

    /// Borrows an `(N, columns)` array as a flat row-major slice.
    ///
    /// C-contiguous arrays are borrowed without copying; any other memory layout (Fortran
    /// order, strided or reversed views) is gathered into an owned row-major buffer.
    fn rows_as_slice<'a, T: Copy>(view: ArrayView2<'a, T>, columns: usize, name: &str) -> PyResult<Cow<'a, [T]>> {
        let (rows, found) = view.dim();
        if found != columns {
            return Err(PyValueError::new_err(format!(
                "`{name}` must have shape (N, {columns}), got ({rows}, {found})"
            )));
        }
        Ok(match view.to_slice() {
            Some(slice) => Cow::Borrowed(slice),
            None => Cow::Owned(view.iter().copied().collect()),
        })
    }

    /// Borrows a one-dimensional array as a slice; copies only strided views.
    fn vector_as_slice<'a, T: Copy>(view: ArrayView1<'a, T>) -> Cow<'a, [T]> {
        match view.to_slice() {
            Some(slice) => Cow::Borrowed(slice),
            None => Cow::Owned(view.iter().copied().collect()),
        }
    }

    /// Hands a flat row-major vector to NumPy as an `(N, columns)` array without copying it.
    fn matrix_to_py<'py, T: Element + 'static>(
        py: Python<'py>,
        data: Vec<T>,
        columns: usize,
    ) -> PyResult<Bound<'py, PyArray2<T>>> {
        let rows = data.len() / columns;
        let matrix = Array2::from_shape_vec((rows, columns), data)
            .map_err(|error| PyRuntimeError::new_err(format!("internal shape error: {error}")))?;
        Ok(matrix.into_pyarray(py))
    }

    /// Half-edge manifold audit and orientation repair.
    ///
    /// Parameters: `vertices` float32 `(V, 3)`, `faces` int64 `(F, 3)`.
    /// Returns `(repaired_faces, report)`: the int64 `(F, 3)` faces with consistent winding and
    /// a dict with the counts, flags and index arrays listed in the crate documentation.
    #[pyfunction]
    fn validate_and_repair_manifold<'py>(
        py: Python<'py>,
        vertices: PyReadonlyArray2<'py, f32>,
        faces: PyReadonlyArray2<'py, i64>,
    ) -> PyResult<ManifoldOutput<'py>> {
        let vertex_data = rows_as_slice(vertices.as_array(), 3, "vertices")?;
        let face_data = rows_as_slice(faces.as_array(), 3, "faces")?;
        let report = py
            .allow_threads(|| validate_and_repair_manifold_core(&vertex_data, &face_data))
            .map_err(to_py_err)?;

        let info = PyDict::new(py);
        info.set_item("num_vertices", report.num_vertices)?;
        info.set_item("num_faces", report.num_faces)?;
        info.set_item("num_edges", report.num_edges)?;
        info.set_item("num_boundary_edges", report.num_boundary_edges)?;
        info.set_item("num_non_manifold_edges", report.num_non_manifold_edges)?;
        info.set_item("num_non_manifold_vertices", report.num_non_manifold_vertices)?;
        info.set_item("num_degenerate_faces", report.num_degenerate_faces)?;
        info.set_item("num_non_finite_vertices", report.num_non_finite_vertices)?;
        info.set_item("num_unreferenced_vertices", report.num_unreferenced_vertices)?;
        info.set_item("num_inconsistent_edges", report.num_inconsistent_edges)?;
        info.set_item("num_unresolved_edges", report.num_unresolved_edges)?;
        info.set_item("num_flipped_faces", report.num_flipped_faces)?;
        info.set_item("num_components", report.num_components)?;
        info.set_item("euler_characteristic", report.euler_characteristic)?;
        info.set_item("is_edge_manifold", report.is_edge_manifold)?;
        info.set_item("is_vertex_manifold", report.is_vertex_manifold)?;
        info.set_item("is_closed", report.is_closed)?;
        info.set_item("is_orientable", report.is_orientable)?;
        info.set_item("is_consistently_oriented", report.is_consistently_oriented)?;
        info.set_item("is_watertight", report.is_watertight)?;
        info.set_item("signed_volume_before", report.signed_volume_before)?;
        info.set_item("signed_volume_after", report.signed_volume_after)?;
        info.set_item("surface_area", report.surface_area)?;
        info.set_item("degenerate_faces", report.degenerate_faces.into_pyarray(py))?;
        info.set_item("flipped_faces", report.flipped_faces.into_pyarray(py))?;
        info.set_item("boundary_edges", matrix_to_py(py, report.boundary_edges, 2)?)?;
        info.set_item("non_manifold_edges", matrix_to_py(py, report.non_manifold_edges, 2)?)?;
        info.set_item("non_manifold_vertices", report.non_manifold_vertices.into_pyarray(py))?;
        info.set_item("face_component", report.face_component.into_pyarray(py))?;
        let repaired_faces = matrix_to_py(py, report.repaired_faces, 3)?;
        Ok((repaired_faces, info))
    }

    /// Geodesic distances by Crane's heat method.
    ///
    /// Parameters: `vertices` float32 `(V, 3)`, `faces` int64 `(F, 3)`, `source_indices` int64
    /// `(S,)`, `time_step` (non-positive selects the squared mean edge length).
    /// Returns `(distances, info)`: float32 `(V,)` distances (`+inf` for unreachable vertices)
    /// and a dict with the solver certificates listed in the crate documentation.
    #[pyfunction]
    #[pyo3(signature = (vertices, faces, source_indices, time_step = 0.0))]
    fn compute_geodesic_heat_distances<'py>(
        py: Python<'py>,
        vertices: PyReadonlyArray2<'py, f32>,
        faces: PyReadonlyArray2<'py, i64>,
        source_indices: PyReadonlyArray1<'py, i64>,
        time_step: f64,
    ) -> PyResult<HeatOutput<'py>> {
        let vertex_data = rows_as_slice(vertices.as_array(), 3, "vertices")?;
        let face_data = rows_as_slice(faces.as_array(), 3, "faces")?;
        let source_data = vector_as_slice(source_indices.as_array());
        let result = py
            .allow_threads(|| {
                compute_geodesic_heat_distances_core(&vertex_data, &face_data, &source_data, time_step)
            })
            .map_err(to_py_err)?;

        let info = PyDict::new(py);
        info.set_item("time_step", result.time_step)?;
        info.set_item("time_step_requested", result.time_step_requested)?;
        info.set_item("mean_edge_length", result.mean_edge_length)?;
        info.set_item("dynamic_range_guard_active", result.dynamic_range_guard_active)?;
        info.set_item("heat_iterations", result.heat_iterations)?;
        info.set_item("heat_backward_error", result.heat_backward_error)?;
        info.set_item("heat_converged", result.heat_converged)?;
        info.set_item("poisson_iterations", result.poisson_iterations)?;
        info.set_item("poisson_relative_residual", result.poisson_relative_residual)?;
        info.set_item("poisson_converged", result.poisson_converged)?;
        info.set_item("converged", result.heat_converged && result.poisson_converged)?;
        info.set_item("num_unreachable", result.num_unreachable)?;
        info.set_item("num_source_components", result.num_source_components)?;
        Ok((result.distances.into_pyarray(py), info))
    }

    /// Smooth 4-RoSy cross field aligned with principal curvature directions and sharp creases.
    ///
    /// Parameters: `vertices` float32 `(V, 3)`, `faces` int64 `(F, 3)`, `sharp_creases` int64
    /// `(K, 2)` vertex pairs or `None`.
    /// Returns `(directions_u, directions_v, singularity_index4, info)`: two float32 `(F, 3)`
    /// unit tangent fields with `u x v` equal to the face normal, the int64 `(V,)` quadrupled
    /// vertex indices and a dict with the certificates listed in the crate documentation.
    #[pyfunction]
    #[pyo3(signature = (vertices, faces, sharp_creases = None))]
    fn extract_4_rosy_frame_field<'py>(
        py: Python<'py>,
        vertices: PyReadonlyArray2<'py, f32>,
        faces: PyReadonlyArray2<'py, i64>,
        sharp_creases: Option<PyReadonlyArray2<'py, i64>>,
    ) -> PyResult<RosyOutput<'py>> {
        let vertex_data = rows_as_slice(vertices.as_array(), 3, "vertices")?;
        let face_data = rows_as_slice(faces.as_array(), 3, "faces")?;
        let no_creases: &[i64] = &[];
        let crease_data = match sharp_creases.as_ref() {
            Some(array) => rows_as_slice(array.as_array(), 2, "sharp_creases")?,
            None => Cow::Borrowed(no_creases),
        };
        let result = py
            .allow_threads(|| extract_4_rosy_frame_field_core(&vertex_data, &face_data, &crease_data))
            .map_err(to_py_err)?;

        let info = PyDict::new(py);
        info.set_item("iterations", result.iterations)?;
        info.set_item("relative_residual", result.relative_residual)?;
        info.set_item("converged", result.converged)?;
        info.set_item("num_crease_edges_matched", result.num_crease_edges_matched)?;
        info.set_item("num_crease_edges_unmatched", result.num_crease_edges_unmatched)?;
        info.set_item("num_constrained_faces", result.num_constrained_faces)?;
        info.set_item("num_seeded_components", result.num_seeded_components)?;
        info.set_item("num_singular_vertices", result.num_singular_vertices)?;
        info.set_item("singularity_index_sum4", result.singularity_index_sum4)?;
        info.set_item("max_index_defect", result.max_index_defect)?;
        info.set_item("euler_characteristic", result.euler_characteristic)?;
        let directions_u = matrix_to_py(py, result.directions_u, 3)?;
        let directions_v = matrix_to_py(py, result.directions_v, 3)?;
        Ok((directions_u, directions_v, result.singularity_index4.into_pyarray(py), info))
    }

    /// Parallel BVH construction and exact signed distance queries.
    ///
    /// Parameters: `vertices` float32 `(V, 3)`, `faces` int64 `(F, 3)`, `query_points` float32
    /// `(Q, 3)`.
    /// Returns `(signed_distance, closest_points, face_indices, barycentric)` with shapes `(Q,)`,
    /// `(Q, 3)`, `(Q,)` and `(Q, 3)`; the distance is negative inside an outward-oriented
    /// closed surface.
    #[pyfunction]
    fn build_spatial_bvh_and_sdf<'py>(
        py: Python<'py>,
        vertices: PyReadonlyArray2<'py, f32>,
        faces: PyReadonlyArray2<'py, i64>,
        query_points: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<SdfOutput<'py>> {
        let vertex_data = rows_as_slice(vertices.as_array(), 3, "vertices")?;
        let face_data = rows_as_slice(faces.as_array(), 3, "faces")?;
        let query_data = rows_as_slice(query_points.as_array(), 3, "query_points")?;
        let result = py
            .allow_threads(|| build_spatial_bvh_and_sdf_core(&vertex_data, &face_data, &query_data))
            .map_err(to_py_err)?;

        let closest_points = matrix_to_py(py, result.closest_points, 3)?;
        let barycentric = matrix_to_py(py, result.barycentric, 3)?;
        Ok((
            result.signed_distance.into_pyarray(py),
            closest_points,
            result.face_indices.into_pyarray(py),
            barycentric,
        ))
    }

    /// Number of worker threads in the Rayon pool used by the kernels.
    #[pyfunction]
    fn rayon_thread_count() -> usize {
        rayon::current_num_threads()
    }

    #[pymodule]
    fn noosura_rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add("__version__", env!("CARGO_PKG_VERSION"))?;
        module.add("DEGENERATE_ASPECT_EPS", super::DEGENERATE_ASPECT_EPS)?;
        module.add("HEAT_MAX_DECAY_NEPERS", super::HEAT_MAX_DECAY_NEPERS)?;
        module.add("HEAT_GLOBAL_TOLERANCE", super::HEAT_GLOBAL_TOLERANCE)?;
        module.add("HEAT_COMPONENTWISE_TOLERANCE", super::HEAT_COMPONENTWISE_TOLERANCE)?;
        module.add("POISSON_TOLERANCE", super::POISSON_TOLERANCE)?;
        module.add("ROSY_CURVATURE_FLOOR", super::ROSY_CURVATURE_FLOOR)?;
        module.add("ROSY_ANISOTROPY_THRESHOLD", super::ROSY_ANISOTROPY_THRESHOLD)?;
        module.add("ROSY_CREASE_WEIGHT", super::ROSY_CREASE_WEIGHT)?;
        module.add("ROSY_SEED_RATIO", super::ROSY_SEED_RATIO)?;
        module.add("ROSY_TOLERANCE", super::ROSY_TOLERANCE)?;
        module.add_function(wrap_pyfunction!(validate_and_repair_manifold, module)?)?;
        module.add_function(wrap_pyfunction!(compute_geodesic_heat_distances, module)?)?;
        module.add_function(wrap_pyfunction!(extract_4_rosy_frame_field, module)?)?;
        module.add_function(wrap_pyfunction!(build_spatial_bvh_and_sdf, module)?)?;
        module.add_function(wrap_pyfunction!(rayon_thread_count, module)?)?;
        Ok(())
    }
}

// =====================================================================================
// Unit tests (Python-free: the PyO3 wrappers are thin shims over the `*_core` kernels)
// =====================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    type Mesh = (Vec<f32>, Vec<i64>);

    /// Discrete heat-method solution on [`unit_cube`] from vertex 0 with `t = h^2`.
    const CUBE_HEAT_FROM_CORNER: [f64; 8] = [
        0.0, 0.917428, 1.464853, 0.875690, 0.853291, 1.482755, 2.030312, 1.541017,
    ];

    // ---------------------------------------------------------------------------------
    // Fixtures
    // ---------------------------------------------------------------------------------

    /// Outward-oriented unit cube `[0, 1]^3` (8 vertices, 12 faces, 18 edges).
    fn unit_cube() -> Mesh {
        let vertices = vec![
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0,
        ];
        let faces = vec![
            0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, //
            1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7,
        ];
        (vertices, faces)
    }

    /// Flat `nx x ny` quad grid in the plane `z = 0`, every quad split along its `(a, c)` diagonal.
    fn grid(nx: usize, ny: usize, spacing: f64) -> Mesh {
        let mut vertices = Vec::with_capacity(3 * (nx + 1) * (ny + 1));
        for j in 0..=ny {
            for i in 0..=nx {
                vertices.push((i as f64 * spacing) as f32);
                vertices.push((j as f64 * spacing) as f32);
                vertices.push(0.0f32);
            }
        }
        let mut faces = Vec::with_capacity(6 * nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let a = (j * (nx + 1) + i) as i64;
                let b = a + 1;
                let c = a + nx as i64 + 2;
                let d = a + nx as i64 + 1;
                faces.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
        (vertices, faces)
    }

    /// Outward-oriented torus around the z axis with `2 * nu * nv` faces.
    fn torus(nu: usize, nv: usize, major: f64, minor: f64) -> Mesh {
        let mut vertices = Vec::with_capacity(3 * nu * nv);
        for i in 0..nu {
            let phi = TWO_PI * i as f64 / nu as f64;
            for j in 0..nv {
                let theta = TWO_PI * j as f64 / nv as f64;
                let radius = major + minor * theta.cos();
                vertices.push((radius * phi.cos()) as f32);
                vertices.push((radius * phi.sin()) as f32);
                vertices.push((minor * theta.sin()) as f32);
            }
        }
        let mut faces = Vec::with_capacity(6 * nu * nv);
        for i in 0..nu {
            for j in 0..nv {
                let a = (i * nv + j) as i64;
                let b = (((i + 1) % nu) * nv + j) as i64;
                let c = (((i + 1) % nu) * nv + (j + 1) % nv) as i64;
                let d = (i * nv + (j + 1) % nv) as i64;
                faces.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
        (vertices, faces)
    }

    /// Open cylinder around the z axis with `nv` rings of `nu` quads.
    fn cylinder(nu: usize, nv: usize, radius: f64, height: f64) -> Mesh {
        let mut vertices = Vec::with_capacity(3 * nu * (nv + 1));
        for j in 0..=nv {
            let z = height * j as f64 / nv as f64;
            for i in 0..nu {
                let phi = TWO_PI * i as f64 / nu as f64;
                vertices.push((radius * phi.cos()) as f32);
                vertices.push((radius * phi.sin()) as f32);
                vertices.push(z as f32);
            }
        }
        let mut faces = Vec::with_capacity(6 * nu * nv);
        for j in 0..nv {
            for i in 0..nu {
                let a = (j * nu + i) as i64;
                let b = (j * nu + (i + 1) % nu) as i64;
                let c = ((j + 1) * nu + (i + 1) % nu) as i64;
                let d = ((j + 1) * nu + i) as i64;
                faces.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
        (vertices, faces)
    }

    /// Moebius strip with `2 * nu` faces; exactly one seam edge has conflicting winding.
    fn mobius(nu: usize, half_width: f64) -> Mesh {
        let mut vertices = Vec::with_capacity(6 * nu);
        for i in 0..nu {
            let phi = TWO_PI * i as f64 / nu as f64;
            let radial = DVec3::new(phi.cos(), phi.sin(), 0.0);
            let offset = (0.5 * phi).cos() * radial + (0.5 * phi).sin() * DVec3::Z;
            for rim in [radial - half_width * offset, radial + half_width * offset] {
                vertices.extend_from_slice(&[rim.x as f32, rim.y as f32, rim.z as f32]);
            }
        }
        let mut faces = Vec::with_capacity(6 * nu);
        for i in 0..nu {
            let a = 2 * i as i64;
            let b = a + 1;
            let (c, d) = if i + 1 < nu { (a + 2, a + 3) } else { (1, 0) };
            faces.extend_from_slice(&[a, c, b, b, c, d]);
        }
        (vertices, faces)
    }

    /// `mesh` followed by a copy translated by `shift` along every axis.
    fn with_shifted_copy(mesh: &Mesh, shift: f32) -> Mesh {
        let (vertices, faces) = mesh;
        let offset = (vertices.len() / 3) as i64;
        let mut all_vertices = vertices.clone();
        all_vertices.extend(vertices.iter().map(|value| value + shift));
        let mut all_faces = faces.clone();
        all_faces.extend(faces.iter().map(|index| index + offset));
        (all_vertices, all_faces)
    }

    /// Reverses the winding of one face in place.
    fn reverse_face(faces: &mut [i64], face: usize) {
        faces.swap(3 * face + 1, 3 * face + 2);
    }

    /// `true` when both buffers hold the same faces with the same winding (up to rotation).
    fn same_winding(left: &[i64], right: &[i64]) -> bool {
        left.len() == right.len()
            && left
                .chunks_exact(3)
                .zip(right.chunks_exact(3))
                .all(|(p, q)| (0..3).any(|shift| (0..3).all(|k| p[k] == q[(k + shift) % 3])))
    }

    /// Row `index` of a flattened `(N, 3)` single-precision buffer.
    fn point(buffer: &[f32], index: usize) -> DVec3 {
        DVec3::new(
            buffer[3 * index] as f64,
            buffer[3 * index + 1] as f64,
            buffer[3 * index + 2] as f64,
        )
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64, what: &str) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{what}: got {actual}, expected {expected} +- {tolerance}"
        );
    }

    fn is_invalid_input<T>(result: &KernelResult<T>) -> bool {
        matches!(result, Err(KernelError::InvalidInput(_)))
    }

    /// Deterministic 64-bit linear congruential generator (Knuth MMIX constants).
    struct Lcg(u64);

    impl Lcg {
        fn next_unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        fn next_in(&mut self, low: f64, high: f64) -> f64 {
            low + (high - low) * self.next_unit()
        }

        fn next_point(&mut self, half_extent: [f64; 3]) -> [f32; 3] {
            [
                self.next_in(-half_extent[0], half_extent[0]) as f32,
                self.next_in(-half_extent[1], half_extent[1]) as f32,
                self.next_in(-half_extent[2], half_extent[2]) as f32,
            ]
        }
    }

    // ---------------------------------------------------------------------------------
    // Shared helpers
    // ---------------------------------------------------------------------------------

    #[test]
    fn shared_helpers_obey_their_contracts() {
        assert_eq!(edge_key(5, 2), edge_key(2, 5));
        assert_eq!(edge_key_vertices(edge_key(7, 3)), (3, 7));

        let right = triangle_geometry(DVec3::ZERO, DVec3::X, DVec3::Y);
        assert!(!right.degenerate);
        assert_close(right.double_area, 1.0, 1e-15, "doubled area");
        assert!((right.normal - DVec3::Z).length() <= 1e-15);
        let collinear = triangle_geometry(DVec3::ZERO, DVec3::X, 2.0 * DVec3::X);
        assert!(collinear.degenerate);
        assert_eq!(collinear.double_area, 0.0);
        assert_eq!(collinear.normal, DVec3::ZERO);

        let (vertices, faces) = unit_cube();
        assert_eq!(bounding_box(&vertices), Some((DVec3::ZERO, DVec3::ONE)));
        assert_eq!(bounding_box(&[]), None);

        let mesh = MeshView::new(&vertices, &faces).unwrap();
        assert_eq!((mesh.num_vertices(), mesh.num_faces()), (8, 12));
        assert_eq!(mesh.face(1), [0, 3, 2]);
        assert_eq!(mesh.position(6), DVec3::ONE);
        assert!(mesh.require_finite().is_ok());
        assert!(is_invalid_input(&MeshView::new(&vertices[..23], &faces)));
        assert!(is_invalid_input(&MeshView::new(&vertices, &faces[..35])));
    }

    // ---------------------------------------------------------------------------------
    // Kernel 1: validate_and_repair_manifold
    // ---------------------------------------------------------------------------------

    #[test]
    fn manifold_closed_cube_is_watertight() {
        let (vertices, faces) = unit_cube();
        let report = validate_and_repair_manifold_core(&vertices, &faces).unwrap();
        assert_eq!(report.repaired_faces, faces);
        assert_eq!(report.face_component, vec![0i64; 12]);
        assert!(report.degenerate_faces.is_empty() && report.flipped_faces.is_empty());
        assert!(report.boundary_edges.is_empty() && report.non_manifold_edges.is_empty());
        assert!(report.non_manifold_vertices.is_empty());
        assert_eq!((report.num_vertices, report.num_faces, report.num_edges), (8, 12, 18));
        assert_eq!(report.euler_characteristic, 2);
        assert_eq!(report.num_components, 1);
        assert_eq!((report.num_boundary_edges, report.num_non_manifold_edges), (0, 0));
        assert_eq!((report.num_non_manifold_vertices, report.num_degenerate_faces), (0, 0));
        assert_eq!((report.num_non_finite_vertices, report.num_unreferenced_vertices), (0, 0));
        assert_eq!((report.num_inconsistent_edges, report.num_unresolved_edges), (0, 0));
        assert_eq!(report.num_flipped_faces, 0);
        assert!(report.is_edge_manifold && report.is_vertex_manifold && report.is_closed);
        assert!(report.is_orientable && report.is_consistently_oriented && report.is_watertight);
        assert_close(report.signed_volume_before, 1.0, 1e-12, "volume before");
        assert_close(report.signed_volume_after, 1.0, 1e-12, "volume after");
        assert_close(report.surface_area, 6.0, 1e-12, "surface area");
    }

    #[test]
    fn manifold_repairs_locally_flipped_faces() {
        let (vertices, faces) = unit_cube();
        let mut broken = faces.clone();
        reverse_face(&mut broken, 3);
        reverse_face(&mut broken, 8);
        let report = validate_and_repair_manifold_core(&vertices, &broken).unwrap();
        assert_eq!(report.flipped_faces, vec![3, 8]);
        assert_eq!(report.num_flipped_faces, 2);
        assert_eq!((report.num_inconsistent_edges, report.num_unresolved_edges), (6, 0));
        assert!(!report.is_consistently_oriented);
        assert!(report.is_orientable && report.is_closed && report.is_watertight);
        assert!(same_winding(&report.repaired_faces, &faces));
        assert!(report.signed_volume_before < report.signed_volume_after);
        assert_close(report.signed_volume_after, 1.0, 1e-12, "volume after");
    }

    #[test]
    fn manifold_turns_inverted_closed_components_outward() {
        let (vertices, faces) = unit_cube();
        let mut inverted = faces.clone();
        for face in 0..12 {
            reverse_face(&mut inverted, face);
        }
        let report = validate_and_repair_manifold_core(&vertices, &inverted).unwrap();
        assert_eq!(report.flipped_faces, (0..12).collect::<Vec<i64>>());
        assert_eq!(report.num_inconsistent_edges, 0);
        assert!(report.is_consistently_oriented && report.is_watertight);
        assert!(same_winding(&report.repaired_faces, &faces));
        assert_close(report.signed_volume_before, -1.0, 1e-12, "volume before");
        assert_close(report.signed_volume_after, 1.0, 1e-12, "volume after");

        let (pair_vertices, pair_faces) = with_shifted_copy(&unit_cube(), 3.0);
        let mut half_inverted = pair_faces.clone();
        for face in 12..24 {
            reverse_face(&mut half_inverted, face);
        }
        let report = validate_and_repair_manifold_core(&pair_vertices, &half_inverted).unwrap();
        assert_eq!(report.flipped_faces, (12..24).collect::<Vec<i64>>());
        assert_eq!(report.num_components, 2);
        assert_eq!(report.face_component[..12], [0i64; 12]);
        assert_eq!(report.face_component[12..], [1i64; 12]);
        assert_eq!(report.euler_characteristic, 4);
        assert!(report.is_consistently_oriented && report.is_watertight);
        assert!(same_winding(&report.repaired_faces, &pair_faces));
        assert_close(report.signed_volume_before, 0.0, 1e-9, "volume before");
        assert_close(report.signed_volume_after, 2.0, 1e-9, "volume after");
    }

    #[test]
    fn manifold_open_grid_reports_its_boundary() {
        let (vertices, faces) = grid(3, 2, 1.0);
        let report = validate_and_repair_manifold_core(&vertices, &faces).unwrap();
        assert_eq!((report.num_vertices, report.num_faces, report.num_edges), (12, 12, 23));
        assert_eq!(report.num_boundary_edges, 10);
        assert_eq!(report.euler_characteristic, 1);
        assert_eq!(report.num_components, 1);
        assert!(report.is_edge_manifold && report.is_vertex_manifold && report.is_orientable);
        assert!(report.is_consistently_oriented && report.flipped_faces.is_empty());
        assert!(!report.is_closed && !report.is_watertight);
        assert_close(report.surface_area, 6.0, 1e-12, "surface area");

        assert_eq!(report.boundary_edges.len(), 2 * report.num_boundary_edges);
        let on_border = |vertex: i64| {
            let p = point(&vertices, vertex as usize);
            p.x == 0.0 || p.x == 3.0 || p.y == 0.0 || p.y == 2.0
        };
        let edges: Vec<(i64, i64)> = report
            .boundary_edges
            .chunks_exact(2)
            .map(|edge| (edge[0], edge[1]))
            .collect();
        assert!(edges.iter().all(|&(low, high)| low < high && on_border(low) && on_border(high)));
        assert!(edges.windows(2).all(|pair| pair[0] < pair[1]));

        let mut one_flipped = faces.clone();
        reverse_face(&mut one_flipped, 5);
        let report = validate_and_repair_manifold_core(&vertices, &one_flipped).unwrap();
        assert_eq!(report.flipped_faces, vec![5]);
        assert_eq!(report.num_inconsistent_edges, 3);
        assert!(!report.is_consistently_oriented && report.is_orientable);
        assert!(same_winding(&report.repaired_faces, &faces));

        // An open surface has no outward side: a consistent winding is kept as it is.
        let mut all_flipped = faces.clone();
        for face in 0..12 {
            reverse_face(&mut all_flipped, face);
        }
        let report = validate_and_repair_manifold_core(&vertices, &all_flipped).unwrap();
        assert!(report.flipped_faces.is_empty() && report.is_consistently_oriented);
        assert_eq!(report.repaired_faces, all_flipped);
    }

    #[test]
    fn manifold_detects_non_manifold_vertices_and_edges() {
        // Two tetrahedra touching in vertex 0 only; the second one is wound inward.
        let bowtie_vertices: Vec<f32> = vec![
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, //
            -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0,
        ];
        let bowtie_faces: Vec<i64> = vec![
            0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3, 0, 5, 4, 0, 4, 6, 0, 6, 5, 4, 5, 6,
        ];
        let report = validate_and_repair_manifold_core(&bowtie_vertices, &bowtie_faces).unwrap();
        assert_eq!(report.non_manifold_vertices, vec![0]);
        assert_eq!(report.num_non_manifold_vertices, 1);
        assert!(report.is_edge_manifold && !report.is_vertex_manifold);
        assert!(report.is_closed && !report.is_watertight);
        assert_eq!((report.num_edges, report.num_components), (12, 2));
        assert_eq!(report.euler_characteristic, 3);
        assert_eq!(report.flipped_faces, vec![4, 5, 6, 7]);
        assert_close(report.signed_volume_after, 1.0 / 3.0, 1e-12, "volume after");

        // Three triangles sharing the edge (0, 1).
        let fan_vertices: Vec<f32> = vec![
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let fan_faces: Vec<i64> = vec![0, 1, 2, 0, 1, 3, 0, 1, 4];
        let report = validate_and_repair_manifold_core(&fan_vertices, &fan_faces).unwrap();
        assert_eq!(report.non_manifold_edges, vec![0, 1]);
        assert_eq!(report.num_non_manifold_edges, 1);
        assert_eq!(report.non_manifold_vertices, vec![0, 1]);
        assert_eq!((report.num_edges, report.num_boundary_edges), (7, 6));
        assert_eq!(report.num_components, 3);
        assert!(!report.is_edge_manifold && !report.is_vertex_manifold);
        assert!(!report.is_closed && !report.is_watertight);
    }

    #[test]
    fn manifold_flags_degenerate_non_finite_and_unreferenced_data() {
        let vertices: Vec<f32> = vec![
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0, f32::NAN, 0.0, 0.0,
        ];
        // Face 1 is collinear (zero area), face 2 repeats an index (topologically invalid).
        let faces: Vec<i64> = vec![0, 1, 3, 1, 0, 2, 1, 1, 3];
        let report = validate_and_repair_manifold_core(&vertices, &faces).unwrap();
        assert_eq!(report.degenerate_faces, vec![1, 2]);
        assert_eq!(report.num_degenerate_faces, 2);
        assert_eq!(report.face_component, vec![0, 0, -1]);
        assert_eq!((report.num_non_finite_vertices, report.num_unreferenced_vertices), (1, 1));
        assert_eq!((report.num_edges, report.num_boundary_edges), (5, 4));
        assert_eq!((report.num_components, report.euler_characteristic), (1, 1));
        assert!(report.flipped_faces.is_empty());
        assert_eq!(report.repaired_faces, faces);
        assert!(!report.is_watertight);
        assert_close(report.surface_area, 0.5, 1e-12, "surface area");
    }

    #[test]
    fn manifold_moebius_strip_is_not_orientable() {
        let (vertices, faces) = mobius(12, 0.3);
        let report = validate_and_repair_manifold_core(&vertices, &faces).unwrap();
        assert_eq!((report.num_edges, report.num_boundary_edges), (48, 24));
        assert_eq!((report.num_components, report.euler_characteristic), (1, 0));
        assert_eq!((report.num_inconsistent_edges, report.num_unresolved_edges), (1, 1));
        assert!(report.is_edge_manifold && report.is_vertex_manifold);
        assert!(!report.is_orientable && !report.is_consistently_oriented);
        assert!(!report.is_closed && !report.is_watertight);
        assert_eq!(report.flipped_faces.len(), report.num_flipped_faces);
    }

    #[test]
    fn manifold_rejects_malformed_buffers() {
        let (vertices, faces) = unit_cube();
        assert!(is_invalid_input(&validate_and_repair_manifold_core(&vertices[..22], &faces)));
        assert!(is_invalid_input(&validate_and_repair_manifold_core(&vertices, &faces[..34])));
        let mut out_of_range = faces.clone();
        out_of_range[7] = 8;
        assert!(is_invalid_input(&validate_and_repair_manifold_core(&vertices, &out_of_range)));
        let mut negative = faces.clone();
        negative[0] = -1;
        assert!(is_invalid_input(&validate_and_repair_manifold_core(&vertices, &negative)));
    }

    // ---------------------------------------------------------------------------------
    // Kernel 2: compute_geodesic_heat_distances
    // ---------------------------------------------------------------------------------

    /// Runs the kernel and checks the invariants every successful solve must satisfy.
    fn heat(vertices: &[f32], faces: &[i64], sources: &[i64], time_step: f64) -> HeatGeodesicResult {
        let result = compute_geodesic_heat_distances_core(vertices, faces, sources, time_step).unwrap();
        assert_eq!(result.distances.len(), vertices.len() / 3);
        assert!(result.distances.iter().all(|distance| !distance.is_nan() && *distance >= 0.0));
        assert!(result.heat_converged && result.poisson_converged);
        assert!(result.time_step > 0.0 && result.time_step.is_finite());
        for &source in sources {
            assert_eq!(result.distances[source as usize], 0.0);
        }
        result
    }

    #[test]
    fn heat_cube_matches_reference_solution() {
        let (vertices, faces) = unit_cube();
        let result = heat(&vertices, &faces, &[0], 0.0);
        let mean_edge = (12.0 + 6.0 * 2.0f64.sqrt()) / 18.0;
        assert_close(result.mean_edge_length, mean_edge, 1e-12, "mean edge length");
        assert_close(result.time_step, mean_edge * mean_edge, 1e-12, "time step");
        assert_eq!(result.time_step, result.time_step_requested);
        assert!(!result.dynamic_range_guard_active);
        assert_eq!((result.num_unreachable, result.num_source_components), (0, 1));
        assert!(result.heat_backward_error <= HEAT_COMPONENTWISE_TOLERANCE);
        assert!(result.poisson_relative_residual <= POISSON_TOLERANCE);
        for (vertex, expected) in CUBE_HEAT_FROM_CORNER.iter().enumerate() {
            assert_close(result.distances[vertex] as f64, *expected, 2e-3, "cube geodesic");
        }
    }

    #[test]
    fn heat_flat_grid_matches_euclidean_distance() {
        let n = 16usize;
        let spacing = 1.0 / n as f64;
        let (vertices, faces) = grid(n, n, spacing);
        let straight = (2 * n * (n + 1)) as f64;
        let diagonal = (n * n) as f64;
        let mean_edge = (straight + diagonal * 2.0f64.sqrt()) * spacing / (straight + diagonal);
        for source in [0usize, 8 * 17 + 8] {
            let result = heat(&vertices, &faces, &[source as i64], 0.0);
            assert_close(result.mean_edge_length, mean_edge, 1e-9, "mean edge length");
            assert_close(result.time_step, mean_edge * mean_edge, 1e-9, "time step");
            assert!(!result.dynamic_range_guard_active);
            assert_eq!((result.num_unreachable, result.num_source_components), (0, 1));
            let origin = point(&vertices, source);
            for vertex in 0..vertices.len() / 3 {
                let exact = (point(&vertices, vertex) - origin).length();
                assert_close(result.distances[vertex] as f64, exact, 0.08, "grid geodesic");
            }
        }
    }

    #[test]
    fn heat_multiple_sources_measure_the_nearest_one() {
        let (vertices, faces) = grid(16, 16, 1.0 / 16.0);
        let result = heat(&vertices, &faces, &[0, 288], 0.0);
        assert_eq!(result.num_source_components, 1);
        let (first, second) = (point(&vertices, 0), point(&vertices, 288));
        for vertex in 0..vertices.len() / 3 {
            let position = point(&vertices, vertex);
            let exact = (position - first).length().min((position - second).length());
            assert_close(result.distances[vertex] as f64, exact, 0.08, "two-source geodesic");
        }
    }

    #[test]
    fn heat_distances_scale_with_the_mesh() {
        let (vertices, faces) = unit_cube();
        let scaled: Vec<f32> = vertices.iter().map(|value| 4.0 * value).collect();
        let unit = heat(&vertices, &faces, &[0], 0.0);
        let large = heat(&scaled, &faces, &[0], 0.0);
        assert_close(large.time_step, 16.0 * unit.time_step, 1e-9, "time step scaling");
        for vertex in 0..8 {
            let expected = 4.0 * unit.distances[vertex] as f64;
            assert_close(large.distances[vertex] as f64, expected, 1e-4, "distance scaling");
        }
    }

    #[test]
    fn heat_unreachable_vertices_are_infinite() {
        // Two disjoint cubes plus one vertex that no face references.
        let (mut vertices, faces) = with_shifted_copy(&unit_cube(), 3.0);
        vertices.extend_from_slice(&[9.0, 9.0, 9.0]);

        let result = heat(&vertices, &faces, &[0], 0.0);
        assert_eq!((result.num_unreachable, result.num_source_components), (9, 1));
        assert!(result.distances[8..].iter().all(|&distance| distance == f32::INFINITY));
        for (vertex, expected) in CUBE_HEAT_FROM_CORNER.iter().enumerate() {
            assert_close(result.distances[vertex] as f64, *expected, 2e-3, "first cube");
        }

        let result = heat(&vertices, &faces, &[0, 8], 0.0);
        assert_eq!((result.num_unreachable, result.num_source_components), (1, 2));
        assert_eq!(result.distances[16], f32::INFINITY);
        for vertex in 0..8 {
            let (near, far) = (result.distances[vertex] as f64, result.distances[vertex + 8] as f64);
            assert_close(far, near, 1e-5, "congruent components");
            assert_close(near, CUBE_HEAT_FROM_CORNER[vertex], 2e-3, "per-component solve");
        }
    }

    #[test]
    fn heat_time_step_selection_and_dynamic_range_guard() {
        let (vertices, faces) = grid(16, 16, 1.0 / 16.0);
        let default = heat(&vertices, &faces, &[0], 0.0);
        let mean_edge = default.mean_edge_length;
        for unset in [-1.0, f64::NAN, f64::INFINITY] {
            let result = heat(&vertices, &faces, &[0], unset);
            assert_close(result.time_step, default.time_step, 1e-12, "default time step");
            assert_close(result.time_step_requested, mean_edge * mean_edge, 1e-12, "h^2");
            assert!(!result.dynamic_range_guard_active);
        }

        let explicit = heat(&vertices, &faces, &[0], 0.01);
        assert_eq!((explicit.time_step, explicit.time_step_requested), (0.01, 0.01));
        assert!(!explicit.dynamic_range_guard_active);

        // The farthest vertex lies sqrt(2) away along the mesh edges.
        let guarded = heat(&vertices, &faces, &[0], 1.0e-12);
        let floor = (2.0f64.sqrt() / HEAT_MAX_DECAY_NEPERS).powi(2);
        assert!(guarded.dynamic_range_guard_active);
        assert_eq!(guarded.time_step_requested, 1.0e-12);
        assert_close(guarded.time_step, floor, 1e-6 * floor, "guarded time step");
        assert!(guarded.distances.iter().all(|distance| distance.is_finite()));
    }

    #[test]
    fn heat_rejects_invalid_input() {
        let (vertices, faces) = unit_cube();
        let run = |v: &[f32], f: &[i64], s: &[i64]| compute_geodesic_heat_distances_core(v, f, s, 0.0);
        assert!(is_invalid_input(&run(&vertices, &faces, &[])));
        assert!(is_invalid_input(&run(&vertices, &faces, &[8])));
        assert!(is_invalid_input(&run(&vertices, &faces, &[0, -1])));
        assert!(is_invalid_input(&run(&vertices, &faces[..34], &[0])));
        let mut non_finite = vertices.clone();
        non_finite[4] = f32::INFINITY;
        assert!(is_invalid_input(&run(&non_finite, &faces, &[0])));
    }

    // ---------------------------------------------------------------------------------
    // Kernel 3: extract_4_rosy_frame_field
    // ---------------------------------------------------------------------------------

    /// Every non-degenerate face carries a right-handed orthonormal tangent frame.
    fn assert_valid_frames(vertices: &[f32], faces: &[i64], field: &RosyFieldResult) {
        let mesh = MeshView::new(vertices, faces).unwrap();
        assert_eq!(field.directions_u.len(), faces.len());
        assert_eq!(field.directions_v.len(), faces.len());
        assert_eq!(field.singularity_index4.len(), mesh.num_vertices());
        assert!(field.converged && field.relative_residual <= ROSY_TOLERANCE);
        assert_eq!(field.singularity_index_sum4, field.singularity_index4.iter().sum::<i64>());
        let singular = field.singularity_index4.iter().filter(|&&index| index != 0).count();
        assert_eq!(field.num_singular_vertices, singular);
        for face in 0..mesh.num_faces() {
            let u = point(&field.directions_u, face);
            let v = point(&field.directions_v, face);
            let geometry = mesh.face_geometry(face);
            if geometry.degenerate {
                assert_eq!((u, v), (DVec3::ZERO, DVec3::ZERO), "degenerate face {face}");
                continue;
            }
            assert_close(u.length(), 1.0, 1e-5, "|u|");
            assert_close(v.length(), 1.0, 1e-5, "|v|");
            assert_close(u.dot(v), 0.0, 1e-5, "u . v");
            assert!(
                (u.cross(v) - geometry.normal).length() <= 1e-5,
                "face {face}: u x v must equal the face normal"
            );
        }
    }

    /// `max(|u . d|, |v . d|)`: one when an arm of the cross of `face` is parallel to `d`.
    fn cross_alignment(field: &RosyFieldResult, face: usize, direction: DVec3) -> f64 {
        let u = point(&field.directions_u, face);
        let v = point(&field.directions_v, face);
        u.dot(direction).abs().max(v.dot(direction).abs())
    }

    #[test]
    fn rosy_cube_has_eight_quarter_index_corners() {
        let (vertices, faces) = unit_cube();
        let field = extract_4_rosy_frame_field_core(&vertices, &faces, &[]).unwrap();
        assert_valid_frames(&vertices, &faces, &field);
        assert_eq!(field.singularity_index4, vec![1i64; 8]);
        assert_eq!(field.euler_characteristic, 2);
        assert_eq!(field.singularity_index_sum4, 4 * field.euler_characteristic);
        assert_eq!(field.num_singular_vertices, 8);
        assert!(field.max_index_defect <= 1e-9);
        assert_eq!((field.num_crease_edges_matched, field.num_crease_edges_unmatched), (0, 0));
    }

    #[test]
    fn rosy_torus_follows_principal_directions_without_singularities() {
        let (vertices, faces) = torus(24, 12, 2.0, 0.7);
        let field = extract_4_rosy_frame_field_core(&vertices, &faces, &[]).unwrap();
        assert_valid_frames(&vertices, &faces, &field);
        assert_eq!((field.euler_characteristic, field.singularity_index_sum4), (0, 0));
        assert_eq!(field.num_singular_vertices, 0);
        assert_eq!((field.num_constrained_faces, field.num_seeded_components), (576, 0));
        assert!(field.max_index_defect <= 1e-9);

        // One arm of every cross runs along the circles of latitude.
        let mesh = MeshView::new(&vertices, &faces).unwrap();
        for face in 0..mesh.num_faces() {
            let [a, b, c] = mesh.corners(face);
            let centroid = (a + b + c) / 3.0;
            let normal = mesh.face_geometry(face).normal;
            let azimuthal = DVec3::new(-centroid.y, centroid.x, 0.0);
            let tangent = (azimuthal - azimuthal.dot(normal) * normal).normalize();
            assert!(cross_alignment(&field, face, tangent) >= 0.99, "face {face} ignores curvature");
        }

        // Directions do not depend on the size of the mesh.
        let scaled: Vec<f32> = vertices.iter().map(|value| 2.0 * value).collect();
        let large = extract_4_rosy_frame_field_core(&scaled, &faces, &[]).unwrap();
        for (small, big) in field.directions_u.iter().zip(large.directions_u.iter()) {
            assert_close(*big as f64, *small as f64, 1e-4, "scale invariance");
        }
    }

    #[test]
    fn rosy_cylinder_aligns_with_its_axis() {
        let (vertices, faces) = cylinder(24, 6, 1.0, 2.0);
        let field = extract_4_rosy_frame_field_core(&vertices, &faces, &[]).unwrap();
        assert_valid_frames(&vertices, &faces, &field);
        assert_eq!((field.euler_characteristic, field.singularity_index_sum4), (0, 0));
        assert_eq!(field.num_seeded_components, 0);
        for face in 0..faces.len() / 3 {
            assert!(cross_alignment(&field, face, DVec3::Z) >= 0.999, "face {face} ignores the axis");
        }
    }

    #[test]
    fn rosy_flat_grid_is_one_constant_cross() {
        let (vertices, faces) = grid(6, 6, 1.0);
        let field = extract_4_rosy_frame_field_core(&vertices, &faces, &[]).unwrap();
        assert_valid_frames(&vertices, &faces, &field);
        assert_eq!(field.euler_characteristic, 1);
        assert_eq!(field.num_seeded_components, 1);
        assert!(field.singularity_index4.iter().all(|&index| index == 0));
        let reference = point(&field.directions_u, 0);
        for face in 0..faces.len() / 3 {
            assert!(cross_alignment(&field, face, reference) >= 1.0 - 1e-6, "face {face} deviates");
        }
    }

    #[test]
    fn rosy_sharp_creases_steer_the_field() {
        let (vertices, faces) = grid(6, 6, 1.0);
        let diagonal = DVec3::new(1.0, 1.0, 0.0).normalize();

        // Two edges of the bottom border pull every cross onto the coordinate axes.
        let axial = extract_4_rosy_frame_field_core(&vertices, &faces, &[0, 1, 1, 2]).unwrap();
        assert_valid_frames(&vertices, &faces, &axial);
        assert_eq!((axial.num_crease_edges_matched, axial.num_crease_edges_unmatched), (2, 0));
        for face in 0..faces.len() / 3 {
            assert!(cross_alignment(&axial, face, DVec3::X) >= 0.999, "face {face} ignores the border");
            assert!(cross_alignment(&axial, face, diagonal) <= 0.75, "face {face} is diagonal");
        }

        // Six edges of the main diagonal plus one vertex pair that is not a mesh edge.
        let creases: Vec<i64> = vec![0, 8, 8, 16, 16, 24, 24, 32, 32, 40, 40, 48, 0, 48];
        let field = extract_4_rosy_frame_field_core(&vertices, &faces, &creases).unwrap();
        assert_valid_frames(&vertices, &faces, &field);
        assert_eq!((field.num_crease_edges_matched, field.num_crease_edges_unmatched), (6, 1));
        assert_eq!((field.num_constrained_faces, field.num_seeded_components), (12, 0));
        assert!(field.singularity_index4.iter().all(|&index| index == 0));
        for face in 0..faces.len() / 3 {
            assert!(cross_alignment(&field, face, diagonal) >= 0.999, "face {face} ignores the crease");
        }
    }

    #[test]
    fn rosy_degenerate_faces_get_zero_frames() {
        let vertices: Vec<f32> = vec![
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0,
        ];
        // Faces 1 (collinear) and 3 (repeated index) have no tangent plane.
        let faces: Vec<i64> = vec![0, 1, 3, 1, 0, 2, 1, 4, 3, 1, 1, 3];
        let field = extract_4_rosy_frame_field_core(&vertices, &faces, &[]).unwrap();
        assert_valid_frames(&vertices, &faces, &field);
        for face in [1usize, 3] {
            assert_eq!(point(&field.directions_u, face), DVec3::ZERO);
            assert_eq!(point(&field.directions_v, face), DVec3::ZERO);
        }
        for face in [0usize, 2] {
            assert_close(point(&field.directions_u, face).length(), 1.0, 1e-5, "|u|");
        }
        assert!(field.singularity_index4.iter().all(|&index| index == 0));
    }

    #[test]
    fn rosy_rejects_invalid_input() {
        let (vertices, faces) = unit_cube();
        assert!(is_invalid_input(&extract_4_rosy_frame_field_core(&vertices, &faces, &[0])));
        assert!(is_invalid_input(&extract_4_rosy_frame_field_core(&vertices, &faces, &[0, 8])));
        assert!(is_invalid_input(&extract_4_rosy_frame_field_core(&vertices, &faces, &[-1, 0])));
        assert!(is_invalid_input(&extract_4_rosy_frame_field_core(&vertices, &faces[..34], &[])));
        let mut non_finite = vertices.clone();
        non_finite[10] = f32::NAN;
        assert!(is_invalid_input(&extract_4_rosy_frame_field_core(&non_finite, &faces, &[])));
    }

    // ---------------------------------------------------------------------------------
    // Kernel 4: build_spatial_bvh_and_sdf
    // ---------------------------------------------------------------------------------

    /// Exact signed distance to the solid unit cube `[0, 1]^3`.
    fn box_sdf(p: DVec3) -> f64 {
        let q = (p - DVec3::splat(0.5)).abs() - DVec3::splat(0.5);
        q.max(DVec3::ZERO).length() + q.max_element().min(0.0)
    }

    /// Exact signed distance to a solid torus around the z axis.
    fn torus_sdf(p: DVec3, major: f64, minor: f64) -> f64 {
        ((p.x * p.x + p.y * p.y).sqrt() - major).hypot(p.z) - minor
    }

    /// Distance, closest point, face index and barycentric coordinates describe the same hit.
    fn assert_consistent_hits(vertices: &[f32], faces: &[i64], queries: &[f32], result: &SdfResult) {
        let mesh = MeshView::new(vertices, faces).unwrap();
        let count = queries.len() / 3;
        assert_eq!(result.signed_distance.len(), count);
        assert_eq!(result.closest_points.len(), 3 * count);
        assert_eq!(result.face_indices.len(), count);
        assert_eq!(result.barycentric.len(), 3 * count);
        for query in 0..count {
            let face = result.face_indices[query];
            assert!(face >= 0 && (face as usize) < mesh.num_faces(), "query {query}: face {face}");
            let [a, b, c] = mesh.corners(face as usize);
            let weights = point(&result.barycentric, query);
            let closest = point(&result.closest_points, query);
            assert!(weights.min_element() >= -1e-6, "query {query}: negative barycentric weight");
            assert_close(weights.x + weights.y + weights.z, 1.0, 1e-5, "barycentric sum");
            let rebuilt = weights.x * a + weights.y * b + weights.z * c;
            assert!((rebuilt - closest).length() <= 1e-5, "query {query}: closest point mismatch");
            let distance = (point(queries, query) - closest).length();
            assert_close((result.signed_distance[query] as f64).abs(), distance, 1e-5, "distance");
        }
    }

    #[test]
    fn sdf_unit_cube_matches_analytic_box_distance() {
        let (vertices, faces) = unit_cube();
        let mut queries: Vec<f32> = Vec::with_capacity(3 * 729);
        for i in 0..9 {
            for j in 0..9 {
                for k in 0..9 {
                    queries.extend_from_slice(&[
                        0.25 * i as f32 - 0.5,
                        0.25 * j as f32 - 0.5,
                        0.25 * k as f32 - 0.5,
                    ]);
                }
            }
        }
        let result = build_spatial_bvh_and_sdf_core(&vertices, &faces, &queries).unwrap();
        assert_consistent_hits(&vertices, &faces, &queries, &result);
        let mut inside = 0usize;
        for query in 0..queries.len() / 3 {
            let exact = box_sdf(point(&queries, query));
            let found = result.signed_distance[query] as f64;
            assert_close(found, exact, 1e-6, "box distance");
            if exact != 0.0 {
                assert_eq!(found < 0.0, exact < 0.0, "query {query}: wrong sign");
            }
            if found < 0.0 {
                inside += 1;
            }
        }
        assert_eq!(inside, 27);
    }

    #[test]
    fn sdf_torus_matches_analytic_distance_and_sign() {
        let (major, minor) = (2.0, 0.7);
        let (vertices, faces) = torus(48, 24, major, minor);
        let mut rng = Lcg(12345);
        let mut queries: Vec<f32> = Vec::with_capacity(3 * 400);
        for _ in 0..400 {
            queries.extend_from_slice(&rng.next_point([3.5, 3.5, 1.5]));
        }
        // Points on the core circle are deepest inside; the axis lies outside.
        queries.extend_from_slice(&[2.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5]);
        let result = build_spatial_bvh_and_sdf_core(&vertices, &faces, &queries).unwrap();
        assert_consistent_hits(&vertices, &faces, &queries, &result);
        for query in 0..queries.len() / 3 {
            let exact = torus_sdf(point(&queries, query), major, minor);
            let found = result.signed_distance[query] as f64;
            // The inscribed polyhedron deviates from the smooth torus by at most ~0.012.
            assert_close(found, exact, 0.02, "torus distance");
            if exact.abs() > 0.02 {
                assert_eq!(found < 0.0, exact < 0.0, "query {query}: wrong sign");
            }
        }
        assert!(result.signed_distance[400] < -0.65 && result.signed_distance[401] < -0.65);
        assert!(result.signed_distance[402] > 1.25 && result.signed_distance[403] > 1.75);
    }

    #[test]
    fn sdf_bvh_matches_brute_force_search() {
        let (vertices, faces) = torus(48, 24, 2.0, 0.7);
        let mesh = MeshView::new(&vertices, &faces).unwrap();
        let degenerate: Vec<bool> = (0..mesh.num_faces())
            .map(|face| mesh.face_geometry(face).degenerate)
            .collect();
        assert!(degenerate.iter().all(|&flag| !flag));
        let bvh = TriangleBvh::build(mesh, &degenerate).expect("the torus has usable triangles");
        assert_eq!(bvh.num_triangles(), mesh.num_faces());
        assert!(bvh.num_leaves().is_power_of_two());

        // The leaves partition the triangle set.
        let mut owned: Vec<u32> = Vec::with_capacity(bvh.num_triangles());
        for leaf in 0..bvh.num_leaves() {
            owned.extend_from_slice(bvh.leaf_triangles(leaf));
        }
        owned.sort_unstable();
        assert_eq!(owned, (0..mesh.num_faces() as u32).collect::<Vec<u32>>());

        let mut rng = Lcg(2024);
        for _ in 0..256 {
            let query = rng.next_point([3.5, 3.5, 1.5]);
            let fast = bvh.closest_point(query);
            let slow = bvh.closest_point_brute_force(query);
            assert_eq!(fast.face, slow.face);
            assert_eq!(fast.distance_squared, slow.distance_squared);
            assert_eq!(fast.point, slow.point);
            assert_eq!(fast.barycentric, slow.barycentric);
        }

        let all_degenerate = vec![true; mesh.num_faces()];
        assert!(TriangleBvh::build(mesh, &all_degenerate).is_none());
    }

    #[test]
    fn sdf_single_triangle_covers_face_edge_and_vertex_regions() {
        let vertices: Vec<f32> = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let faces: Vec<i64> = vec![0, 1, 2];
        // (query, closest point, barycentric coordinates, unsigned distance)
        let cases: [([f32; 3], [f64; 3], [f64; 3], f64); 7] = [
            ([0.25, 0.25, 0.5], [0.25, 0.25, 0.0], [0.5, 0.25, 0.25], 0.5),
            ([0.25, 0.25, -0.5], [0.25, 0.25, 0.0], [0.5, 0.25, 0.25], 0.5),
            ([-1.0, -1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0f64.sqrt()),
            ([2.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 1.0),
            ([0.5, -1.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0], 1.0),
            ([1.0, 1.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5], 0.5f64.sqrt()),
            ([-1.0, 0.5, 2.0], [0.0, 0.5, 0.0], [0.5, 0.0, 0.5], 5.0f64.sqrt()),
        ];
        let mut queries: Vec<f32> = Vec::with_capacity(3 * cases.len());
        for case in cases.iter() {
            queries.extend_from_slice(&case.0);
        }
        let result = build_spatial_bvh_and_sdf_core(&vertices, &faces, &queries).unwrap();
        assert_consistent_hits(&vertices, &faces, &queries, &result);
        assert!(result.face_indices.iter().all(|&face| face == 0));
        for (query, (position, closest, weights, distance)) in cases.iter().enumerate() {
            let found = result.signed_distance[query] as f64;
            assert_close(found.abs(), *distance, 1e-6, "triangle distance");
            assert!((point(&result.closest_points, query) - DVec3::from_array(*closest)).length() <= 1e-6);
            assert!((point(&result.barycentric, query) - DVec3::from_array(*weights)).length() <= 1e-6);

            let exact_query = DVec3::new(position[0] as f64, position[1] as f64, position[2] as f64);
            let (exact_point, exact_weights) =
                closest_point_on_triangle(exact_query, DVec3::ZERO, DVec3::X, DVec3::Y);
            assert!((exact_point - DVec3::from_array(*closest)).length() <= 1e-12);
            assert!((DVec3::from_array(exact_weights) - DVec3::from_array(*weights)).length() <= 1e-12);
        }
        // The side of the normal decides the sign of an open surface.
        assert!(result.signed_distance[0] > 0.0 && result.signed_distance[6] > 0.0);
        assert!(result.signed_distance[1] < 0.0);
    }

    #[test]
    fn sdf_skips_degenerate_faces_and_follows_the_winding() {
        let (vertices, cube_faces) = unit_cube();
        // Degenerate faces in front and behind keep the input face numbering intact.
        let mut faces: Vec<i64> = vec![0, 0, 1];
        faces.extend_from_slice(&cube_faces);
        faces.extend_from_slice(&[0, 1, 1]);
        let queries: Vec<f32> = vec![0.5, 0.5, 0.25, 0.5, 0.5, -2.0, 2.0, 2.0, 2.0];
        let result = build_spatial_bvh_and_sdf_core(&vertices, &faces, &queries).unwrap();
        assert_consistent_hits(&vertices, &faces, &queries, &result);
        // The first two hits lie on the diagonal shared by faces 1 and 2: the lower index wins.
        assert_eq!(result.face_indices[..2], [1i64, 1]);
        let expected = [-0.25, 2.0, 3.0f64.sqrt()];
        for query in 0..3 {
            assert_close(result.signed_distance[query] as f64, expected[query], 1e-6, "cube distance");
        }
        assert!((point(&result.closest_points, 2) - DVec3::ONE).length() <= 1e-6);

        // Reversing every face turns the surface inside out.
        let mut inverted = cube_faces.clone();
        for face in 0..12 {
            reverse_face(&mut inverted, face);
        }
        let flipped = build_spatial_bvh_and_sdf_core(&vertices, &inverted, &queries).unwrap();
        for query in 0..3 {
            assert_close(flipped.signed_distance[query] as f64, -expected[query], 1e-6, "inverted cube");
        }
    }

    #[test]
    fn sdf_rejects_invalid_input_and_accepts_empty_queries() {
        let (vertices, faces) = unit_cube();
        let empty = build_spatial_bvh_and_sdf_core(&vertices, &faces, &[]).unwrap();
        assert!(empty.signed_distance.is_empty() && empty.closest_points.is_empty());
        assert!(empty.face_indices.is_empty() && empty.barycentric.is_empty());

        assert!(is_invalid_input(&build_spatial_bvh_and_sdf_core(&vertices, &faces, &[0.0, 0.0])));
        assert!(is_invalid_input(&build_spatial_bvh_and_sdf_core(&vertices, &faces, &[0.0, f32::NAN, 0.0])));
        assert!(is_invalid_input(&build_spatial_bvh_and_sdf_core(&vertices, &faces[..34], &[0.0; 3])));
        let mut non_finite = vertices.clone();
        non_finite[0] = f32::NEG_INFINITY;
        assert!(is_invalid_input(&build_spatial_bvh_and_sdf_core(&non_finite, &faces, &[0.0; 3])));
        // Without a single usable triangle a signed distance is undefined.
        let degenerate_only: Vec<i64> = vec![0, 0, 1, 0, 1, 1];
        assert!(is_invalid_input(&build_spatial_bvh_and_sdf_core(&vertices, &degenerate_only, &[0.0; 3])));
    }
}
