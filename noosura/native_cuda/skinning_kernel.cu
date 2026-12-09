// Fused CUDA skinning: bone + Hill-muscle affinity, min-plus surface geodesics, cotangent-Laplacian
// Jacobi heat diffusion, warp-level Top-4 selection and partition-of-unity normalization.
// Compile WITHOUT --use_fast_math: the pipeline relies on IEEE inf and comparison semantics.

#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "skinning_kernel.h"

#if NOOSURA_SKINNING_TOPK != 4
#error "The warp tournament and residual normalization are written for exactly four influences."
#endif

#define NOOSURA_BLOCK_THREADS 256
#define NOOSURA_WARP_SIZE 32
#define NOOSURA_WARP_SHIFT 5
#define NOOSURA_FULL_WARP_MASK 0xffffffffu
#define NOOSURA_GEODESIC_CHECK_INTERVAL 8

// Numerical constants mirrored 1:1 by noosura/native_cuda/__init__.py.
#define NOOSURA_BIG_DISTANCE (1.0e30f)
#define NOOSURA_UNREACHABLE (0.5e30f)
#define NOOSURA_FLOAT_HUGE (3.0e38f)
#define NOOSURA_SEGMENT_EPS (1.0e-20f)
#define NOOSURA_LENGTH_EPS (1.0e-8f)
#define NOOSURA_SUM_EPS (1.0e-30f)
#define NOOSURA_INVALID_VALUE (-1.0f)
#define NOOSURA_INVALID_INDEX INT_MAX

// Thelen (2003) Hill-type muscle shape constants.
#define NOOSURA_HILL_GAMMA (0.45f)
#define NOOSURA_HILL_KPE (5.0f)
#define NOOSURA_HILL_EPS0 (0.6f)

#define NOOSURA_CUDA_CHECK(expr)                         \
    do {                                                 \
        const cudaError_t noosura_status = (expr);       \
        if (noosura_status != cudaSuccess) {             \
            return static_cast<int>(noosura_status);     \
        }                                                \
    } while (0)

// Squared distance from point p to segment [a, b]; degenerate segments collapse to point a.
__device__ __forceinline__ float noosura_point_segment_sq(
    float px, float py, float pz,
    float ax, float ay, float az,
    float bx, float by, float bz) {
    const float abx = bx - ax;
    const float aby = by - ay;
    const float abz = bz - az;
    const float apx = px - ax;
    const float apy = py - ay;
    const float apz = pz - az;
    const float denom = abx * abx + aby * aby + abz * abz;
    float s = 0.0f;
    if (denom > NOOSURA_SEGMENT_EPS) {
        s = (apx * abx + apy * aby + apz * abz) / denom;
        s = fminf(fmaxf(s, 0.0f), 1.0f);
    }
    const float dx = apx - s * abx;
    const float dy = apy - s * aby;
    const float dz = apz - s * abz;
    return dx * dx + dy * dy + dz * dz;
}

// Strict total order of the selection: larger value first, lower bone index on ties.
__device__ __forceinline__ bool noosura_ranks_before(float value_a, int index_a, float value_b, int index_b) {
    return (value_a > value_b) || (value_a == value_b && index_a < index_b);
}

// Stage 0: per-edge lengths and the inverse Jacobi diagonal 1 / (m_i + t * sum_j w_ij).
__global__ void noosura_edge_diag_kernel(
    const float* vertices,
    const int32_t* row_ptr,
    const int32_t* col_idx,
    const float* weights,
    const float* mass,
    float diffusion_time,
    long long num_vertices,
    float* edge_length,
    float* inv_diag) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_vertices) {
        return;
    }
    const float px = vertices[3 * i + 0];
    const float py = vertices[3 * i + 1];
    const float pz = vertices[3 * i + 2];
    float weight_sum = 0.0f;
    const int begin = row_ptr[i];
    const int end = row_ptr[i + 1];
    for (int e = begin; e < end; ++e) {
        const long long j = col_idx[e];
        const float dx = vertices[3 * j + 0] - px;
        const float dy = vertices[3 * j + 1] - py;
        const float dz = vertices[3 * j + 2] - pz;
        edge_length[e] = sqrtf(dx * dx + dy * dy + dz * dz);
        weight_sum += weights[e];
    }
    inv_diag[i] = 1.0f / (mass[i] + diffusion_time * weight_sum);
}

// Stage 1: isometric Hill force gain f_max * (a * f_L + f_PE) * cos(alpha) per muscle (rigid tendon, constant thickness).
__global__ void noosura_hill_gain_kernel(
    const float* origins,
    const float* insertions,
    const float* params,
    long long num_muscles,
    float* force,
    float* inv_two_r2) {
    const long long m = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= num_muscles) {
        return;
    }
    const float dx = insertions[3 * m + 0] - origins[3 * m + 0];
    const float dy = insertions[3 * m + 1] - origins[3 * m + 1];
    const float dz = insertions[3 * m + 2] - origins[3 * m + 2];
    const float musculotendon_length = sqrtf(dx * dx + dy * dy + dz * dz);

    const float* p = params + NOOSURA_SKINNING_MUSCLE_PARAMS * m;
    const float f_max = fmaxf(p[0], 0.0f);
    const float l_opt = fmaxf(p[1], NOOSURA_LENGTH_EPS);
    const float l_slack = p[2];
    const float pennation = p[3];
    const float activation = fminf(fmaxf(p[4], 0.0f), 1.0f);
    const float radius = fmaxf(p[5], NOOSURA_LENGTH_EPS);

    const float height = l_opt * sinf(pennation);
    const float along = fmaxf(musculotendon_length - l_slack, NOOSURA_LENGTH_EPS);
    const float fiber_length = sqrtf(along * along + height * height);
    const float cos_alpha = along / fiber_length;
    const float stretch = fiber_length / l_opt - 1.0f;

    const float f_active = expf(-(stretch * stretch) / NOOSURA_HILL_GAMMA);
    const float pe_denom = expm1f(NOOSURA_HILL_KPE);
    float f_passive = 0.0f;
    if (stretch > NOOSURA_HILL_EPS0) {
        const float slope = (NOOSURA_HILL_KPE / NOOSURA_HILL_EPS0) * ((pe_denom + 1.0f) / pe_denom);
        f_passive = 1.0f + slope * (stretch - NOOSURA_HILL_EPS0);
    } else if (stretch > 0.0f) {
        f_passive = expm1f(NOOSURA_HILL_KPE * stretch / NOOSURA_HILL_EPS0) / pe_denom;
    }

    force[m] = f_max * (activation * f_active + f_passive) * cos_alpha;
    inv_two_r2[m] = 1.0f / (2.0f * radius * radius);
}

// Stage 2: Euclidean nearest bone per vertex (lowest index wins ties).
__global__ void noosura_nearest_bone_kernel(
    const float* vertices,
    const float* bone_heads,
    const float* bone_tails,
    long long num_vertices,
    int num_bones,
    int32_t* nearest_bone,
    float* nearest_dist) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_vertices) {
        return;
    }
    const float px = vertices[3 * i + 0];
    const float py = vertices[3 * i + 1];
    const float pz = vertices[3 * i + 2];
    float best = NOOSURA_FLOAT_HUGE;
    int best_bone = 0;
    for (int b = 0; b < num_bones; ++b) {
        const float d2 = noosura_point_segment_sq(
            px, py, pz,
            bone_heads[3 * b + 0], bone_heads[3 * b + 1], bone_heads[3 * b + 2],
            bone_tails[3 * b + 0], bone_tails[3 * b + 1], bone_tails[3 * b + 2]);
        if (d2 < best) {
            best = d2;
            best_bone = b;
        }
    }
    nearest_bone[i] = best_bone;
    nearest_dist[i] = sqrtf(best);
}

// Stage 3a: geodesic seeds; a vertex seeds bone b with its Euclidean distance when b is (nearly) its nearest bone.
__global__ void noosura_geodesic_seed_kernel(
    const float* vertices,
    const float* bone_heads,
    const float* bone_tails,
    const int32_t* nearest_bone,
    const float* nearest_dist,
    float seed_tolerance,
    long long num_vertices,
    int chunk_offset,
    int chunk_size,
    float* dist) {
    const long long gid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= num_vertices * chunk_size) {
        return;
    }
    const long long v = gid / chunk_size;
    const int c = static_cast<int>(gid - v * chunk_size);
    const int b = chunk_offset + c;
    const float d = sqrtf(noosura_point_segment_sq(
        vertices[3 * v + 0], vertices[3 * v + 1], vertices[3 * v + 2],
        bone_heads[3 * b + 0], bone_heads[3 * b + 1], bone_heads[3 * b + 2],
        bone_tails[3 * b + 0], bone_tails[3 * b + 1], bone_tails[3 * b + 2]));
    const bool seed = (nearest_bone[v] == b) || (d <= seed_tolerance * nearest_dist[v]);
    dist[gid] = seed ? d : NOOSURA_BIG_DISTANCE;
}

// Stage 3b: one Jacobi min-plus (parallel Bellman-Ford) sweep along mesh edges.
__global__ void noosura_geodesic_relax_kernel(
    const int32_t* row_ptr,
    const int32_t* col_idx,
    const float* edge_length,
    const float* dist_in,
    float* dist_out,
    int32_t* changed,
    long long num_vertices,
    int chunk_size) {
    const long long gid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= num_vertices * chunk_size) {
        return;
    }
    const long long v = gid / chunk_size;
    const int c = static_cast<int>(gid - v * chunk_size);
    const float current = dist_in[gid];
    float best = current;
    const int begin = row_ptr[v];
    const int end = row_ptr[v + 1];
    for (int e = begin; e < end; ++e) {
        const long long j = col_idx[e];
        best = fminf(best, dist_in[j * chunk_size + c] + edge_length[e]);
    }
    dist_out[gid] = best;
    if (best < current) {
        *changed = 1;  // benign race: every writer stores the same value
    }
}

// Stage 4: fused affinity = rational bone falloff + Hill-gain muscle Gaussians, zero when geodesically unreachable.
__global__ void noosura_affinity_kernel(
    const float* vertices,
    const float* bone_heads,
    const float* bone_tails,
    const float* bone_radius,
    const float* muscle_origins,
    const float* muscle_insertions,
    const float* muscle_force,
    const float* muscle_inv_two_r2,
    const int32_t* muscle_ptr,
    const float* geodesic,
    float falloff_power,
    float geodesic_blend,
    float muscle_gain,
    long long num_vertices,
    int chunk_offset,
    int chunk_size,
    float* affinity) {
    const long long gid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= num_vertices * chunk_size) {
        return;
    }
    const long long v = gid / chunk_size;
    const int c = static_cast<int>(gid - v * chunk_size);
    const int b = chunk_offset + c;
    const float px = vertices[3 * v + 0];
    const float py = vertices[3 * v + 1];
    const float pz = vertices[3 * v + 2];

    float distance = sqrtf(noosura_point_segment_sq(
        px, py, pz,
        bone_heads[3 * b + 0], bone_heads[3 * b + 1], bone_heads[3 * b + 2],
        bone_tails[3 * b + 0], bone_tails[3 * b + 1], bone_tails[3 * b + 2]));
    if (geodesic != nullptr) {
        const float surface = geodesic[gid];
        if (surface >= NOOSURA_UNREACHABLE) {
            affinity[gid] = 0.0f;
            return;
        }
        distance = (1.0f - geodesic_blend) * distance + geodesic_blend * surface;
    }

    const float ratio = distance / bone_radius[b];
    float value = powf(1.0f + ratio * ratio, -0.5f * falloff_power);

    const int begin = muscle_ptr[b];
    const int end = muscle_ptr[b + 1];
    for (int m = begin; m < end; ++m) {
        const float d2 = noosura_point_segment_sq(
            px, py, pz,
            muscle_origins[3 * m + 0], muscle_origins[3 * m + 1], muscle_origins[3 * m + 2],
            muscle_insertions[3 * m + 0], muscle_insertions[3 * m + 1], muscle_insertions[3 * m + 2]);
        value += (muscle_gain * muscle_force[m]) * expf(-d2 * muscle_inv_two_r2[m]);
    }
    affinity[gid] = value;
}

// Stage 5: one Jacobi sweep of (M + tL) u = M a on the CSR cotangent Laplacian, all bone columns at once.
__global__ void noosura_jacobi_kernel(
    const int32_t* row_ptr,
    const int32_t* col_idx,
    const float* weights,
    const float* mass,
    const float* inv_diag,
    const float* rhs,
    const float* u_in,
    float* u_out,
    float diffusion_time,
    long long num_vertices,
    int chunk_size) {
    const long long gid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= num_vertices * chunk_size) {
        return;
    }
    const long long v = gid / chunk_size;
    const int c = static_cast<int>(gid - v * chunk_size);
    float acc = 0.0f;
    const int begin = row_ptr[v];
    const int end = row_ptr[v + 1];
    for (int e = begin; e < end; ++e) {
        const long long j = col_idx[e];
        acc += weights[e] * u_in[j * chunk_size + c];
    }
    u_out[gid] = (mass[v] * rhs[gid] + diffusion_time * acc) * inv_diag[v];
}

// Stage 6: one warp per vertex; lanes keep a private sorted Top-4 over strided bone columns, then four
// shuffle tournaments merge them (and the running Top-4 of earlier bone tiles) into the new running Top-4.
__global__ void noosura_warp_top4_kernel(
    const float* values,
    long long num_vertices,
    int chunk_offset,
    int chunk_size,
    int32_t* top_index,
    float* top_value) {
    const long long thread = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long vertex = thread >> NOOSURA_WARP_SHIFT;
    const int lane = static_cast<int>(threadIdx.x & (NOOSURA_WARP_SIZE - 1));
    if (vertex >= num_vertices) {
        return;  // all 32 lanes share the vertex, so the warp exits as a whole
    }

    float local_value[NOOSURA_SKINNING_TOPK];
    int local_index[NOOSURA_SKINNING_TOPK];
    for (int k = 0; k < NOOSURA_SKINNING_TOPK; ++k) {
        local_value[k] = NOOSURA_INVALID_VALUE;
        local_index[k] = NOOSURA_INVALID_INDEX;
    }

    // Lane k < 4 adopts slot k of the running Top-4 as its first candidate.
    if (lane < NOOSURA_SKINNING_TOPK) {
        const int previous_index = top_index[NOOSURA_SKINNING_TOPK * vertex + lane];
        if (previous_index >= 0) {
            local_value[0] = top_value[NOOSURA_SKINNING_TOPK * vertex + lane];
            local_index[0] = previous_index;
        }
    }

    // Coalesced strided scan of this vertex's row with insertion into the lane-private sorted list.
    const float* row = values + vertex * chunk_size;
    for (int c = lane; c < chunk_size; c += NOOSURA_WARP_SIZE) {
        const float value = row[c];
        const int index = chunk_offset + c;
        if (noosura_ranks_before(value, index, local_value[NOOSURA_SKINNING_TOPK - 1], local_index[NOOSURA_SKINNING_TOPK - 1])) {
            local_value[NOOSURA_SKINNING_TOPK - 1] = value;
            local_index[NOOSURA_SKINNING_TOPK - 1] = index;
            for (int k = NOOSURA_SKINNING_TOPK - 1; k > 0; --k) {
                if (!noosura_ranks_before(local_value[k], local_index[k], local_value[k - 1], local_index[k - 1])) {
                    break;
                }
                const float swap_value = local_value[k];
                const int swap_index = local_index[k];
                local_value[k] = local_value[k - 1];
                local_index[k] = local_index[k - 1];
                local_value[k - 1] = swap_value;
                local_index[k - 1] = swap_index;
            }
        }
    }

    // Four warp-wide argmax tournaments; the lane owning the winner pops its list head.
    float selected_value[NOOSURA_SKINNING_TOPK];
    int selected_index[NOOSURA_SKINNING_TOPK];
    int head = 0;
    for (int round = 0; round < NOOSURA_SKINNING_TOPK; ++round) {
        const float candidate_value = (head < NOOSURA_SKINNING_TOPK) ? local_value[head] : NOOSURA_INVALID_VALUE;
        const int candidate_index = (head < NOOSURA_SKINNING_TOPK) ? local_index[head] : NOOSURA_INVALID_INDEX;
        float best_value = candidate_value;
        int best_index = candidate_index;
        for (int offset = NOOSURA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float other_value = __shfl_xor_sync(NOOSURA_FULL_WARP_MASK, best_value, offset);
            const int other_index = __shfl_xor_sync(NOOSURA_FULL_WARP_MASK, best_index, offset);
            if (noosura_ranks_before(other_value, other_index, best_value, best_index)) {
                best_value = other_value;
                best_index = other_index;
            }
        }
        selected_value[round] = best_value;
        selected_index[round] = best_index;
        if (best_index == candidate_index && candidate_index != NOOSURA_INVALID_INDEX) {
            ++head;
        }
    }

    if (lane == 0) {
        for (int k = 0; k < NOOSURA_SKINNING_TOPK; ++k) {
            const bool valid = selected_index[k] != NOOSURA_INVALID_INDEX;
            top_index[NOOSURA_SKINNING_TOPK * vertex + k] = valid ? selected_index[k] : -1;
            top_value[NOOSURA_SKINNING_TOPK * vertex + k] = valid ? selected_value[k] : NOOSURA_INVALID_VALUE;
        }
    }
}

// Stage 7: normalize with residual closure so that w0 + ((w1 + w2) + w3) == 1.0f; empty rows bind to the nearest bone.
__global__ void noosura_finalize_kernel(
    const int32_t* nearest_bone,
    long long num_vertices,
    int32_t* top_index,
    float* top_weight) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_vertices) {
        return;
    }
    float value[NOOSURA_SKINNING_TOPK];
    int index[NOOSURA_SKINNING_TOPK];
    for (int k = 0; k < NOOSURA_SKINNING_TOPK; ++k) {
        const int raw_index = top_index[NOOSURA_SKINNING_TOPK * i + k];
        const float raw_value = top_weight[NOOSURA_SKINNING_TOPK * i + k];
        const bool valid = (raw_index >= 0) && (raw_value > 0.0f);
        value[k] = valid ? raw_value : 0.0f;
        index[k] = valid ? raw_index : 0;
    }
    const float total = ((value[0] + value[1]) + value[2]) + value[3];
    if (total > NOOSURA_SUM_EPS) {
        const float w1 = value[1] / total;
        const float w2 = value[2] / total;
        const float w3 = value[3] / total;
        const float w0 = 1.0f - ((w1 + w2) + w3);
        top_index[NOOSURA_SKINNING_TOPK * i + 0] = index[0];
        top_index[NOOSURA_SKINNING_TOPK * i + 1] = (w1 > 0.0f) ? index[1] : 0;
        top_index[NOOSURA_SKINNING_TOPK * i + 2] = (w2 > 0.0f) ? index[2] : 0;
        top_index[NOOSURA_SKINNING_TOPK * i + 3] = (w3 > 0.0f) ? index[3] : 0;
        top_weight[NOOSURA_SKINNING_TOPK * i + 0] = w0;
        top_weight[NOOSURA_SKINNING_TOPK * i + 1] = w1;
        top_weight[NOOSURA_SKINNING_TOPK * i + 2] = w2;
        top_weight[NOOSURA_SKINNING_TOPK * i + 3] = w3;
    } else {
        top_index[NOOSURA_SKINNING_TOPK * i + 0] = nearest_bone[i];
        top_index[NOOSURA_SKINNING_TOPK * i + 1] = 0;
        top_index[NOOSURA_SKINNING_TOPK * i + 2] = 0;
        top_index[NOOSURA_SKINNING_TOPK * i + 3] = 0;
        top_weight[NOOSURA_SKINNING_TOPK * i + 0] = 1.0f;
        top_weight[NOOSURA_SKINNING_TOPK * i + 1] = 0.0f;
        top_weight[NOOSURA_SKINNING_TOPK * i + 2] = 0.0f;
        top_weight[NOOSURA_SKINNING_TOPK * i + 3] = 0.0f;
    }
}

// Number of 256-thread blocks covering total_threads, rejected when it leaves the 1-D grid range.
static cudaError_t noosura_grid_blocks(long long total_threads, unsigned int* blocks) {
    const long long count = (total_threads + NOOSURA_BLOCK_THREADS - 1) / NOOSURA_BLOCK_THREADS;
    if (total_threads <= 0 || count > 2147483647LL) {
        return cudaErrorInvalidValue;
    }
    *blocks = static_cast<unsigned int>(count);
    return cudaSuccess;
}

int noosura_skinning_launch(const NoosuraSkinningArgs* args) {
    if (args == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const long long num_vertices = args->num_vertices;
    const long long num_bones = args->num_bones;
    const long long num_muscles = args->num_muscles;
    const long long num_nonzeros = args->num_nonzeros;
    const long long bone_chunk = args->bone_chunk;
    if (num_vertices <= 0 || num_bones <= 0 || bone_chunk <= 0 || num_muscles < 0 || num_nonzeros < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (num_vertices >= INT_MAX || num_bones >= INT_MAX || num_muscles >= INT_MAX || num_nonzeros >= INT_MAX) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const bool use_geodesic = args->geodesic_blend > 0.0f && args->geodesic_iters > 0 && num_nonzeros > 0;
    const bool use_jacobi = args->jacobi_iters > 0 && args->diffusion_time > 0.0f && num_nonzeros > 0;
    if (args->work_c == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if ((use_geodesic || use_jacobi) && (args->work_a == nullptr || args->work_b == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    cudaStream_t stream = static_cast<cudaStream_t>(args->stream);

    unsigned int vertex_blocks = 0;
    unsigned int warp_blocks = 0;
    NOOSURA_CUDA_CHECK(noosura_grid_blocks(num_vertices, &vertex_blocks));
    NOOSURA_CUDA_CHECK(noosura_grid_blocks(num_vertices * NOOSURA_WARP_SIZE, &warp_blocks));

    noosura_edge_diag_kernel<<<vertex_blocks, NOOSURA_BLOCK_THREADS, 0, stream>>>(
        args->vertices, args->csr_row_ptr, args->csr_col_idx, args->csr_weights, args->vertex_mass,
        args->diffusion_time, num_vertices, args->edge_length, args->inv_diag);
    NOOSURA_CUDA_CHECK(cudaGetLastError());

    if (num_muscles > 0) {
        unsigned int muscle_blocks = 0;
        NOOSURA_CUDA_CHECK(noosura_grid_blocks(num_muscles, &muscle_blocks));
        noosura_hill_gain_kernel<<<muscle_blocks, NOOSURA_BLOCK_THREADS, 0, stream>>>(
            args->muscle_origins, args->muscle_insertions, args->muscle_params, num_muscles,
            args->muscle_force, args->muscle_inv_two_r2);
        NOOSURA_CUDA_CHECK(cudaGetLastError());
    }

    noosura_nearest_bone_kernel<<<vertex_blocks, NOOSURA_BLOCK_THREADS, 0, stream>>>(
        args->vertices, args->bone_heads, args->bone_tails, num_vertices, static_cast<int>(num_bones),
        args->nearest_bone, args->nearest_dist);
    NOOSURA_CUDA_CHECK(cudaGetLastError());

    for (long long offset = 0; offset < num_bones; offset += bone_chunk) {
        const long long remaining = num_bones - offset;
        const int chunk_size = static_cast<int>(remaining < bone_chunk ? remaining : bone_chunk);
        const int chunk_offset = static_cast<int>(offset);
        unsigned int pair_blocks = 0;
        NOOSURA_CUDA_CHECK(noosura_grid_blocks(num_vertices * chunk_size, &pair_blocks));

        // Surface geodesics for this bone tile (ping-pong between work_a and work_b).
        const float* geodesic = nullptr;
        if (use_geodesic) {
            float* dist_in = args->work_a;
            float* dist_out = args->work_b;
            noosura_geodesic_seed_kernel<<<pair_blocks, NOOSURA_BLOCK_THREADS, 0, stream>>>(
                args->vertices, args->bone_heads, args->bone_tails, args->nearest_bone, args->nearest_dist,
                args->seed_tolerance, num_vertices, chunk_offset, chunk_size, dist_in);
            NOOSURA_CUDA_CHECK(cudaGetLastError());

            int done = 0;
            while (done < args->geodesic_iters) {
                const int left = args->geodesic_iters - done;
                const int batch = left < NOOSURA_GEODESIC_CHECK_INTERVAL ? left : NOOSURA_GEODESIC_CHECK_INTERVAL;
                NOOSURA_CUDA_CHECK(cudaMemsetAsync(args->changed_flag, 0, sizeof(int32_t), stream));
                for (int k = 0; k < batch; ++k) {
                    noosura_geodesic_relax_kernel<<<pair_blocks, NOOSURA_BLOCK_THREADS, 0, stream>>>(
                        args->csr_row_ptr, args->csr_col_idx, args->edge_length, dist_in, dist_out,
                        args->changed_flag, num_vertices, chunk_size);
                    NOOSURA_CUDA_CHECK(cudaGetLastError());
                    float* swap = dist_in;
                    dist_in = dist_out;
                    dist_out = swap;
                }
                done += batch;
                int32_t changed = 0;
                NOOSURA_CUDA_CHECK(cudaMemcpyAsync(
                    &changed, args->changed_flag, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                NOOSURA_CUDA_CHECK(cudaStreamSynchronize(stream));
                if (changed == 0) {
                    break;  // fixed point reached: further sweeps are the identity
                }
            }
            geodesic = dist_in;
        }

        // Fused bone + Hill-muscle affinity into work_c (the diffusion right-hand side).
        noosura_affinity_kernel<<<pair_blocks, NOOSURA_BLOCK_THREADS, 0, stream>>>(
            args->vertices, args->bone_heads, args->bone_tails, args->bone_radius,
            args->muscle_origins, args->muscle_insertions, args->muscle_force, args->muscle_inv_two_r2,
            args->muscle_ptr, geodesic, args->falloff_power, args->geodesic_blend, args->muscle_gain,
            num_vertices, chunk_offset, chunk_size, args->work_c);
        NOOSURA_CUDA_CHECK(cudaGetLastError());

        // Jacobi heat diffusion; work_c stays the right-hand side, work_a and work_b ping-pong.
        const float* diffused = args->work_c;
        if (use_jacobi) {
            const float* u_in = args->work_c;
            float* u_out = args->work_a;
            float* u_spare = args->work_b;
            for (int k = 0; k < args->jacobi_iters; ++k) {
                noosura_jacobi_kernel<<<pair_blocks, NOOSURA_BLOCK_THREADS, 0, stream>>>(
                    args->csr_row_ptr, args->csr_col_idx, args->csr_weights, args->vertex_mass, args->inv_diag,
                    args->work_c, u_in, u_out, args->diffusion_time, num_vertices, chunk_size);
                NOOSURA_CUDA_CHECK(cudaGetLastError());
                u_in = u_out;
                float* swap = u_out;
                u_out = u_spare;
                u_spare = swap;
            }
            diffused = u_in;
        }

        // Warp-level merge of this tile into the running Top-4.
        noosura_warp_top4_kernel<<<warp_blocks, NOOSURA_BLOCK_THREADS, 0, stream>>>(
            diffused, num_vertices, chunk_offset, chunk_size, args->top_index, args->top_weight);
        NOOSURA_CUDA_CHECK(cudaGetLastError());
    }

    noosura_finalize_kernel<<<vertex_blocks, NOOSURA_BLOCK_THREADS, 0, stream>>>(
        args->nearest_bone, num_vertices, args->top_index, args->top_weight);
    NOOSURA_CUDA_CHECK(cudaGetLastError());
    NOOSURA_CUDA_CHECK(cudaStreamSynchronize(stream));
    return static_cast<int>(cudaSuccess);
}

int noosura_skinning_free_memory(int64_t* free_bytes, int64_t* total_bytes) {
    if (free_bytes == nullptr || total_bytes == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    size_t free_raw = 0;
    size_t total_raw = 0;
    NOOSURA_CUDA_CHECK(cudaMemGetInfo(&free_raw, &total_raw));
    *free_bytes = static_cast<int64_t>(free_raw);
    *total_bytes = static_cast<int64_t>(total_raw);
    return static_cast<int>(cudaSuccess);
}

const char* noosura_skinning_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}
