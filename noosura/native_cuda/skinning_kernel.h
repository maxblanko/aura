// Host ABI shared by skinning_kernel.cu (nvcc) and binding.cpp (host C++); deliberately free of CUDA and torch headers.
#ifndef NOOSURA_NATIVE_CUDA_SKINNING_KERNEL_H_
#define NOOSURA_NATIVE_CUDA_SKINNING_KERNEL_H_

#include <cstdint>

#define NOOSURA_SKINNING_ABI_VERSION 1
#define NOOSURA_SKINNING_TOPK 4
#define NOOSURA_SKINNING_MUSCLE_PARAMS 6

// Every pointer is a device pointer on one GPU; buffers are row-major and owned by the caller.
struct NoosuraSkinningArgs {
    // Mesh and skeleton.
    const float* vertices;           // [V, 3]
    const float* bone_heads;         // [B, 3]
    const float* bone_tails;         // [B, 3]
    const float* bone_radius;        // [B], strictly positive falloff radius
    int64_t num_vertices;
    int64_t num_bones;

    // Hill-type muscles, sorted by driven bone.
    const float* muscle_origins;     // [M, 3]
    const float* muscle_insertions;  // [M, 3]
    const float* muscle_params;      // [M, 6] = f_max, l_opt, l_slack, pennation, activation, radius
    const int32_t* muscle_ptr;       // [B + 1] CSR offsets of the muscles driving each bone
    int64_t num_muscles;

    // Cotangent Laplacian in CSR form (off-diagonal weights >= 0) and lumped vertex mass (> 0).
    const int32_t* csr_row_ptr;      // [V + 1]
    const int32_t* csr_col_idx;      // [nnz]
    const float* csr_weights;        // [nnz]
    const float* vertex_mass;        // [V]
    int64_t num_nonzeros;

    // Hyper-parameters.
    float falloff_power;             // rational bone falloff exponent p in (1 + (d / r)^2)^(-p / 2)
    float geodesic_blend;            // 0 = Euclidean distance, 1 = surface geodesic distance
    float seed_tolerance;            // vertex seeds bone b when d(v, b) <= tolerance * d_nearest(v)
    float diffusion_time;            // backward-Euler heat time t in (M + tL) u = M a
    float muscle_gain;               // global scale of the Hill-muscle affinity term
    int32_t geodesic_iters;          // min-plus relaxation sweeps (0 disables geodesics)
    int32_t jacobi_iters;            // Jacobi sweeps of the heat solve (0 disables diffusion)

    // Work buffers.
    float* work_a;                   // [V, bone_chunk], required when geodesics or diffusion run
    float* work_b;                   // [V, bone_chunk], required when geodesics or diffusion run
    float* work_c;                   // [V, bone_chunk], always required
    float* edge_length;              // [nnz]
    float* inv_diag;                 // [V]
    float* nearest_dist;             // [V]
    int32_t* nearest_bone;           // [V]
    float* muscle_force;             // [M]
    float* muscle_inv_two_r2;        // [M]
    int32_t* changed_flag;           // [1]
    int64_t bone_chunk;              // bones processed per pass (VRAM tile)

    // Outputs; the caller pre-fills top_index with -1 and top_weight with -1.0f.
    int32_t* top_index;              // [V, 4]
    float* top_weight;               // [V, 4]

    void* stream;                    // cudaStream_t of the caller
};

// Runs the fused pipeline and synchronizes the stream; returns 0 or a cudaError_t code.
int noosura_skinning_launch(const NoosuraSkinningArgs* args);

// Reports free and total device memory of the current context; returns 0 or a cudaError_t code.
int noosura_skinning_free_memory(int64_t* free_bytes, int64_t* total_bytes);

// Maps a code returned by the functions above to the CUDA runtime message.
const char* noosura_skinning_error_string(int code);

#endif  // NOOSURA_NATIVE_CUDA_SKINNING_KERNEL_H_
