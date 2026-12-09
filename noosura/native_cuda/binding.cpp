// pybind11/libtorch binding exposing `noosura_cuda_skinning`: validates tensors, owns the VRAM work buffers, launches the fused pipeline.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>

#include "skinning_kernel.h"

#ifndef TORCH_EXTENSION_NAME
#define TORCH_EXTENSION_NAME _noosura_cuda_skinning
#endif

namespace {

constexpr int64_t kLowVramBytes = 8LL * 1024LL * 1024LL * 1024LL;
constexpr double kLowVramFraction = 0.35;
constexpr double kHighVramFraction = 0.60;
constexpr double kWorkBuffers = 3.0;
constexpr int64_t kIndexLimit = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) - 1;

// Device, dtype and rank contract of one tensor argument.
void check_tensor(const torch::Tensor& tensor, const char* name, torch::Dtype dtype, int64_t dims,
                  const torch::Device& device) {
    TORCH_CHECK(tensor.defined(), "noosura_cuda_skinning: ", name, " must be a defined tensor");
    TORCH_CHECK(tensor.device() == device, "noosura_cuda_skinning: ", name, " must live on ", device,
                " but is on ", tensor.device());
    TORCH_CHECK(tensor.scalar_type() == dtype, "noosura_cuda_skinning: ", name, " has dtype ",
                tensor.scalar_type(), ", expected ", dtype);
    TORCH_CHECK(tensor.dim() == dims, "noosura_cuda_skinning: ", name, " must be ", dims, "-D, got ",
                tensor.dim(), "-D");
}

// CSR offset array contract: length rows + 1, starts at 0, ends at entries, non-decreasing.
void check_csr_pointer(const torch::Tensor& ptr, int64_t rows, int64_t entries, const char* name) {
    TORCH_CHECK(ptr.size(0) == rows + 1, "noosura_cuda_skinning: ", name, " must have ", rows + 1,
                " entries, got ", ptr.size(0));
    TORCH_CHECK(ptr.select(0, 0).item<int32_t>() == 0, "noosura_cuda_skinning: ", name, " must start at 0");
    TORCH_CHECK(static_cast<int64_t>(ptr.select(0, rows).item<int32_t>()) == entries,
                "noosura_cuda_skinning: ", name, " must end at ", entries);
    if (rows > 0) {
        const torch::Tensor steps = ptr.slice(0, 1, rows + 1) - ptr.slice(0, 0, rows);
        TORCH_CHECK(steps.min().item<int32_t>() >= 0, "noosura_cuda_skinning: ", name,
                    " must be non-decreasing");
    }
}

// VRAM guard: honor an explicit tile, otherwise fit three [V, tile] float buffers into a fraction of free memory.
int64_t negotiate_bone_chunk(int64_t requested, int64_t num_vertices, int64_t num_bones) {
    if (requested > 0) {
        return std::min(requested, num_bones);
    }
    int64_t free_bytes = 0;
    int64_t total_bytes = 0;
    const int status = noosura_skinning_free_memory(&free_bytes, &total_bytes);
    TORCH_CHECK(status == 0, "noosura_cuda_skinning: cudaMemGetInfo failed: ",
                noosura_skinning_error_string(status));
    const double fraction = free_bytes < kLowVramBytes ? kLowVramFraction : kHighVramFraction;
    const double per_bone_bytes = kWorkBuffers * static_cast<double>(num_vertices) * static_cast<double>(sizeof(float));
    const int64_t fit = static_cast<int64_t>(fraction * static_cast<double>(free_bytes) / per_bone_bytes);
    return std::max<int64_t>(1, std::min(num_bones, fit));
}

std::tuple<torch::Tensor, torch::Tensor> noosura_cuda_skinning(
    torch::Tensor vertices,
    torch::Tensor bone_heads,
    torch::Tensor bone_tails,
    torch::Tensor bone_radius,
    torch::Tensor muscle_origins,
    torch::Tensor muscle_insertions,
    torch::Tensor muscle_params,
    torch::Tensor muscle_ptr,
    torch::Tensor csr_row_ptr,
    torch::Tensor csr_col_idx,
    torch::Tensor csr_weights,
    torch::Tensor vertex_mass,
    double falloff_power,
    double geodesic_blend,
    double seed_tolerance,
    double diffusion_time,
    double muscle_gain,
    int64_t geodesic_iters,
    int64_t jacobi_iters,
    int64_t bone_chunk) {
    TORCH_CHECK(vertices.defined() && vertices.is_cuda(), "noosura_cuda_skinning: vertices must be a CUDA tensor");
    const torch::Device device = vertices.device();
    c10::cuda::CUDAGuard device_guard(device);

    check_tensor(vertices, "vertices", torch::kFloat32, 2, device);
    check_tensor(bone_heads, "bone_heads", torch::kFloat32, 2, device);
    check_tensor(bone_tails, "bone_tails", torch::kFloat32, 2, device);
    check_tensor(bone_radius, "bone_radius", torch::kFloat32, 1, device);
    check_tensor(muscle_origins, "muscle_origins", torch::kFloat32, 2, device);
    check_tensor(muscle_insertions, "muscle_insertions", torch::kFloat32, 2, device);
    check_tensor(muscle_params, "muscle_params", torch::kFloat32, 2, device);
    check_tensor(muscle_ptr, "muscle_ptr", torch::kInt32, 1, device);
    check_tensor(csr_row_ptr, "csr_row_ptr", torch::kInt32, 1, device);
    check_tensor(csr_col_idx, "csr_col_idx", torch::kInt32, 1, device);
    check_tensor(csr_weights, "csr_weights", torch::kFloat32, 1, device);
    check_tensor(vertex_mass, "vertex_mass", torch::kFloat32, 1, device);

    const int64_t num_vertices = vertices.size(0);
    const int64_t num_bones = bone_heads.size(0);
    const int64_t num_muscles = muscle_origins.size(0);
    const int64_t num_nonzeros = csr_col_idx.size(0);

    TORCH_CHECK(num_vertices > 0 && num_bones > 0,
                "noosura_cuda_skinning: at least one vertex and one bone are required");
    TORCH_CHECK(vertices.size(1) == 3 && bone_heads.size(1) == 3 && bone_tails.size(1) == 3,
                "noosura_cuda_skinning: vertices, bone_heads and bone_tails must be [N, 3]");
    TORCH_CHECK(bone_tails.size(0) == num_bones && bone_radius.size(0) == num_bones,
                "noosura_cuda_skinning: bone_tails and bone_radius must match bone_heads");
    TORCH_CHECK(muscle_origins.size(1) == 3 && muscle_insertions.size(1) == 3 &&
                    muscle_params.size(1) == NOOSURA_SKINNING_MUSCLE_PARAMS,
                "noosura_cuda_skinning: muscles must be [M, 3], [M, 3] and [M, ", NOOSURA_SKINNING_MUSCLE_PARAMS, "]");
    TORCH_CHECK(muscle_insertions.size(0) == num_muscles && muscle_params.size(0) == num_muscles,
                "noosura_cuda_skinning: muscle tensors must share their leading dimension");
    TORCH_CHECK(csr_weights.size(0) == num_nonzeros && vertex_mass.size(0) == num_vertices,
                "noosura_cuda_skinning: csr_weights must match csr_col_idx and vertex_mass must match vertices");
    TORCH_CHECK(num_vertices <= kIndexLimit && num_bones <= kIndexLimit && num_muscles <= kIndexLimit &&
                    num_nonzeros <= kIndexLimit,
                "noosura_cuda_skinning: problem size exceeds the int32 indexing range of the kernels");

    TORCH_CHECK(std::isfinite(falloff_power) && falloff_power > 0.0,
                "noosura_cuda_skinning: falloff_power must be finite and > 0");
    TORCH_CHECK(geodesic_blend >= 0.0 && geodesic_blend <= 1.0,
                "noosura_cuda_skinning: geodesic_blend must lie in [0, 1]");
    TORCH_CHECK(std::isfinite(seed_tolerance) && seed_tolerance >= 1.0,
                "noosura_cuda_skinning: seed_tolerance must be finite and >= 1");
    TORCH_CHECK(std::isfinite(diffusion_time) && diffusion_time >= 0.0,
                "noosura_cuda_skinning: diffusion_time must be finite and >= 0");
    TORCH_CHECK(std::isfinite(muscle_gain) && muscle_gain >= 0.0,
                "noosura_cuda_skinning: muscle_gain must be finite and >= 0");
    TORCH_CHECK(geodesic_iters >= 0 && geodesic_iters <= kIndexLimit && jacobi_iters >= 0 &&
                    jacobi_iters <= kIndexLimit,
                "noosura_cuda_skinning: iteration counts must lie in [0, 2^31 - 2]");

    vertices = vertices.contiguous();
    bone_heads = bone_heads.contiguous();
    bone_tails = bone_tails.contiguous();
    bone_radius = bone_radius.contiguous();
    muscle_origins = muscle_origins.contiguous();
    muscle_insertions = muscle_insertions.contiguous();
    muscle_params = muscle_params.contiguous();
    muscle_ptr = muscle_ptr.contiguous();
    csr_row_ptr = csr_row_ptr.contiguous();
    csr_col_idx = csr_col_idx.contiguous();
    csr_weights = csr_weights.contiguous();
    vertex_mass = vertex_mass.contiguous();

    // Value contracts that keep every device read in bounds and every sweep contractive.
    check_csr_pointer(csr_row_ptr, num_vertices, num_nonzeros, "csr_row_ptr");
    check_csr_pointer(muscle_ptr, num_bones, num_muscles, "muscle_ptr");
    if (num_nonzeros > 0) {
        TORCH_CHECK(csr_col_idx.min().item<int32_t>() >= 0 &&
                        static_cast<int64_t>(csr_col_idx.max().item<int32_t>()) < num_vertices,
                    "noosura_cuda_skinning: csr_col_idx holds an out-of-range vertex index");
        TORCH_CHECK(csr_weights.min().item<float>() >= 0.0f,
                    "noosura_cuda_skinning: csr_weights must be finite and non-negative");
    }
    TORCH_CHECK(vertex_mass.min().item<float>() > 0.0f,
                "noosura_cuda_skinning: vertex_mass must be finite and strictly positive");
    TORCH_CHECK(bone_radius.min().item<float>() > 0.0f,
                "noosura_cuda_skinning: bone_radius must be finite and strictly positive");

    const int64_t chunk = negotiate_bone_chunk(bone_chunk, num_vertices, num_bones);
    const bool use_geodesic = geodesic_blend > 0.0 && geodesic_iters > 0 && num_nonzeros > 0;
    const bool use_jacobi = jacobi_iters > 0 && static_cast<float>(diffusion_time) > 0.0f && num_nonzeros > 0;

    const torch::TensorOptions float_options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
    const torch::TensorOptions int_options = torch::TensorOptions().dtype(torch::kInt32).device(device);

    torch::Tensor work_a;
    torch::Tensor work_b;
    if (use_geodesic || use_jacobi) {
        work_a = torch::empty({num_vertices, chunk}, float_options);
        work_b = torch::empty({num_vertices, chunk}, float_options);
    }
    torch::Tensor work_c = torch::empty({num_vertices, chunk}, float_options);
    torch::Tensor edge_length = torch::empty({std::max<int64_t>(num_nonzeros, 1)}, float_options);
    torch::Tensor inv_diag = torch::empty({num_vertices}, float_options);
    torch::Tensor nearest_dist = torch::empty({num_vertices}, float_options);
    torch::Tensor nearest_bone = torch::empty({num_vertices}, int_options);
    torch::Tensor muscle_force = torch::empty({std::max<int64_t>(num_muscles, 1)}, float_options);
    torch::Tensor muscle_inv_two_r2 = torch::empty({std::max<int64_t>(num_muscles, 1)}, float_options);
    torch::Tensor changed_flag = torch::zeros({1}, int_options);
    torch::Tensor top_index = torch::full({num_vertices, NOOSURA_SKINNING_TOPK}, -1, int_options);
    torch::Tensor top_weight = torch::full({num_vertices, NOOSURA_SKINNING_TOPK}, -1.0, float_options);

    NoosuraSkinningArgs args{};
    args.vertices = vertices.data_ptr<float>();
    args.bone_heads = bone_heads.data_ptr<float>();
    args.bone_tails = bone_tails.data_ptr<float>();
    args.bone_radius = bone_radius.data_ptr<float>();
    args.num_vertices = num_vertices;
    args.num_bones = num_bones;
    args.muscle_origins = muscle_origins.data_ptr<float>();
    args.muscle_insertions = muscle_insertions.data_ptr<float>();
    args.muscle_params = muscle_params.data_ptr<float>();
    args.muscle_ptr = muscle_ptr.data_ptr<int32_t>();
    args.num_muscles = num_muscles;
    args.csr_row_ptr = csr_row_ptr.data_ptr<int32_t>();
    args.csr_col_idx = csr_col_idx.data_ptr<int32_t>();
    args.csr_weights = csr_weights.data_ptr<float>();
    args.vertex_mass = vertex_mass.data_ptr<float>();
    args.num_nonzeros = num_nonzeros;
    args.falloff_power = static_cast<float>(falloff_power);
    args.geodesic_blend = static_cast<float>(geodesic_blend);
    args.seed_tolerance = static_cast<float>(seed_tolerance);
    args.diffusion_time = static_cast<float>(diffusion_time);
    args.muscle_gain = static_cast<float>(muscle_gain);
    args.geodesic_iters = static_cast<int32_t>(geodesic_iters);
    args.jacobi_iters = static_cast<int32_t>(jacobi_iters);
    args.work_a = work_a.defined() ? work_a.data_ptr<float>() : nullptr;
    args.work_b = work_b.defined() ? work_b.data_ptr<float>() : nullptr;
    args.work_c = work_c.data_ptr<float>();
    args.edge_length = edge_length.data_ptr<float>();
    args.inv_diag = inv_diag.data_ptr<float>();
    args.nearest_dist = nearest_dist.data_ptr<float>();
    args.nearest_bone = nearest_bone.data_ptr<int32_t>();
    args.muscle_force = muscle_force.data_ptr<float>();
    args.muscle_inv_two_r2 = muscle_inv_two_r2.data_ptr<float>();
    args.changed_flag = changed_flag.data_ptr<int32_t>();
    args.bone_chunk = chunk;
    args.top_index = top_index.data_ptr<int32_t>();
    args.top_weight = top_weight.data_ptr<float>();
    args.stream = static_cast<void*>(at::cuda::getCurrentCUDAStream().stream());

    int status = 0;
    {
        pybind11::gil_scoped_release release;
        status = noosura_skinning_launch(&args);
    }
    TORCH_CHECK(status == 0, "noosura_cuda_skinning: CUDA failure: ", noosura_skinning_error_string(status));

    return std::make_tuple(top_index.to(torch::kInt64), top_weight);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Fused CUDA skinning kernels of noosura (bone + Hill-muscle affinity, Jacobi heat diffusion, warp Top-4).";
    m.attr("ABI_VERSION") = NOOSURA_SKINNING_ABI_VERSION;
    m.attr("TOPK") = NOOSURA_SKINNING_TOPK;
    m.attr("MUSCLE_PARAMS") = NOOSURA_SKINNING_MUSCLE_PARAMS;
    m.def("noosura_cuda_skinning", &noosura_cuda_skinning,
          "Return (bone_indices [V, 4] int64, bone_weights [V, 4] float32) with rows summing to 1.",
          pybind11::arg("vertices"),
          pybind11::arg("bone_heads"),
          pybind11::arg("bone_tails"),
          pybind11::arg("bone_radius"),
          pybind11::arg("muscle_origins"),
          pybind11::arg("muscle_insertions"),
          pybind11::arg("muscle_params"),
          pybind11::arg("muscle_ptr"),
          pybind11::arg("csr_row_ptr"),
          pybind11::arg("csr_col_idx"),
          pybind11::arg("csr_weights"),
          pybind11::arg("vertex_mass"),
          pybind11::arg("falloff_power"),
          pybind11::arg("geodesic_blend"),
          pybind11::arg("seed_tolerance"),
          pybind11::arg("diffusion_time"),
          pybind11::arg("muscle_gain"),
          pybind11::arg("geodesic_iters"),
          pybind11::arg("jacobi_iters"),
          pybind11::arg("bone_chunk"));
}
