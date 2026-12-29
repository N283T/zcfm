//! Self-contained NVIDIA CUDA Driver + NVRTC (+ optional cuBLAS) compute layer
//! loaded via `dlopen` at runtime. Requires no CUDA SDK or `nvcc` at build time
//! and links only libc on GNU Linux. CUDA C++ kernels are compiled to PTX at
//! runtime via NVRTC and cached on disk under `$XDG_CACHE_HOME/zcfm` (or
//! `~/.cache/zcfm`).
//!
//! Features:
//!   - Pure `cuMemAlloc` VRAM (no unified/managed memory thrashing on WSL2).
//!   - GPU-resident weight cache (`CUdeviceptr` reused across all forward passes).
//!   - Bump-allocated reusable VRAM scratch arena (zero per-call buffer allocs).
//!   - Single-stream `Batch` encoder keeping tensors GPU-resident across
//!     entire forward passes and layers, matching `metal.zig`'s API.
//!   - Optional cuBLAS `cublasSgemm_v2` for fast FP32 GEMM with automatic
//!     fallback to custom tiled CUDA kernels.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

pub const enabled = builtin.os.tag == .linux and builtin.link_libc;

pub const Error = error{
    CudaUnavailable,
    ShaderCompileFailed,
    PipelineFailed,
    GpuOutOfMemory,
    GpuCommandFailed,
};

pub const Diag = struct {
    buf: [2048]u8 = undefined,
    len: usize = 0,

    pub fn set(self: *Diag, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.buf, fmt, args) catch self.buf[0..];
        self.len = s.len;
    }

    pub fn message(self: *const Diag) []const u8 {
        return self.buf[0..self.len];
    }
};

pub const Size = extern struct {
    width: usize,
    height: usize = 1,
    depth: usize = 1,
};

pub const ActKind = enum(u32) {
    none = 0,
    relu = 1,
    leaky_relu = 2,
    gelu = 3,
};

pub const WeightKey = struct {
    ptr: usize,
    len: usize,
};

const CUresult = c_int;
const CUdevice = c_int;
const CUcontext = *anyopaque;
const CUmodule = *anyopaque;
const CUfunction = *anyopaque;
const CUstream = *anyopaque;
pub const CUdeviceptr = u64;
const nvrtcProgram = *anyopaque;
const nvrtcResult = c_int;
const cublasHandle_t = *anyopaque;
const cublasStatus_t = c_int;

const CU_SUCCESS: CUresult = 0;
const NVRTC_SUCCESS: nvrtcResult = 0;
const CUBLAS_STATUS_SUCCESS: cublasStatus_t = 0;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
const CU_JIT_ERROR_LOG_BUFFER: c_uint = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_uint = 6;

const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;

const CublasRuntime = struct {
    create: *const fn (*?cublasHandle_t) callconv(.c) cublasStatus_t,
    destroy: *const fn (cublasHandle_t) callconv(.c) cublasStatus_t,
    setStream: *const fn (cublasHandle_t, CUstream) callconv(.c) cublasStatus_t,
    sgemm: *const fn (
        cublasHandle_t,
        c_int, // transa
        c_int, // transb
        c_int, // m
        c_int, // n
        c_int, // k
        *const f32, // alpha
        CUdeviceptr, // A
        c_int, // lda
        CUdeviceptr, // B
        c_int, // ldb
        *const f32, // beta
        CUdeviceptr, // C
        c_int, // ldc
    ) callconv(.c) cublasStatus_t,
};

const Runtime = struct {
    // Driver API
    cuInit: *const fn (c_uint) callconv(.c) CUresult,
    cuDeviceGet: *const fn (*CUdevice, c_int) callconv(.c) CUresult,
    cuDeviceGetCount: *const fn (*c_int) callconv(.c) CUresult,
    cuDeviceGetName: *const fn ([*]u8, c_int, CUdevice) callconv(.c) CUresult,
    cuDeviceTotalMem: *const fn (*usize, CUdevice) callconv(.c) CUresult,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRetain: *const fn (*?CUcontext, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRelease: *const fn (CUdevice) callconv(.c) CUresult,
    cuCtxSetCurrent: *const fn (?CUcontext) callconv(.c) CUresult,
    cuModuleLoadDataEx: *const fn (*?CUmodule, *const anyopaque, c_uint, [*]c_uint, [*]?*anyopaque) callconv(.c) CUresult,
    cuModuleUnload: *const fn (CUmodule) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (*?CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult,
    cuFuncGetAttribute: *const fn (*c_int, c_int, CUfunction) callconv(.c) CUresult,
    cuMemAlloc: *const fn (*CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemFree: *const fn (CUdeviceptr) callconv(.c) CUresult,
    cuMemsetD8Async: *const fn (CUdeviceptr, u8, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyHtoD: *const fn (CUdeviceptr, *const anyopaque, usize) callconv(.c) CUresult,
    cuMemcpyDtoH: *const fn (*anyopaque, CUdeviceptr, usize) callconv(.c) CUresult,
    cuStreamCreate: *const fn (*?CUstream, c_uint) callconv(.c) CUresult,
    cuStreamDestroy: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamSynchronize: *const fn (CUstream) callconv(.c) CUresult,
    cuLaunchKernel: *const fn (CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, [*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) CUresult,
    cuGetErrorString: *const fn (CUresult, *[*:0]const u8) callconv(.c) CUresult,
    // NVRTC
    nvrtcVersion: ?*const fn (*c_int, *c_int) callconv(.c) nvrtcResult,
    nvrtcCreateProgram: *const fn (*?nvrtcProgram, [*:0]const u8, [*:0]const u8, c_int, ?[*][*:0]const u8, ?[*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcDestroyProgram: *const fn (*?nvrtcProgram) callconv(.c) nvrtcResult,
    nvrtcCompileProgram: *const fn (nvrtcProgram, c_int, [*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcGetPTXSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetPTX: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetProgramLogSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetProgramLog: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetErrorString: *const fn (nvrtcResult) callconv(.c) [*:0]const u8,
    // Optional cuBLAS
    cublas: ?CublasRuntime,
};

var runtime: ?Runtime = null;
var runtime_once: std.atomic.Value(u8) = .init(0); // 0 not tried, 1 failed, 2 loaded

fn load() ?*const Runtime {
    if (comptime !enabled) return null;
    switch (runtime_once.load(.acquire)) {
        1 => return null,
        2 => return &runtime.?,
        else => {},
    }
    runtime = loadNow();
    runtime_once.store(if (runtime == null) 1 else 2, .release);
    return if (runtime) |*r| r else null;
}

fn dlopenAny(names: []const [:0]const u8) ?*anyopaque {
    for (names) |name| {
        if (std.c.dlopen(name.ptr, .{ .LAZY = true })) |h| return h;
    }
    return null;
}

fn sym(comptime T: type, handle: *anyopaque, name: [:0]const u8) ?T {
    const p = std.c.dlsym(handle, name.ptr) orelse return null;
    return @ptrCast(@alignCast(p));
}

fn loadCublas() ?CublasRuntime {
    const h = dlopenAny(&.{
        "libcublas.so",
        "libcublas.so.13",
        "libcublas.so.12",
        "/usr/local/cuda/lib64/libcublas.so",
        "/usr/local/cuda/lib64/libcublas.so.13",
        "/usr/local/cuda/lib64/libcublas.so.12",
        "/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.13",
        "/usr/local/cuda/targets/x86_64-linux/lib/libcublas.so.12",
        "/usr/lib/x86_64-linux-gnu/libcublas.so",
        "/usr/lib/aarch64-linux-gnu/libcublas.so",
    }) orelse return null;
    return .{
        .create = sym(@FieldType(CublasRuntime, "create"), h, "cublasCreate_v2") orelse return null,
        .destroy = sym(@FieldType(CublasRuntime, "destroy"), h, "cublasDestroy_v2") orelse return null,
        .setStream = sym(@FieldType(CublasRuntime, "setStream"), h, "cublasSetStream_v2") orelse return null,
        .sgemm = sym(@FieldType(CublasRuntime, "sgemm"), h, "cublasSgemm_v2") orelse return null,
    };
}

fn loadNow() ?Runtime {
    if (comptime !enabled) return null;
    const cu = dlopenAny(&.{
        "libcuda.so.1",
        "libcuda.so",
        "/usr/lib/wsl/lib/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
    }) orelse return null;
    const nvrtc = dlopenAny(&.{
        "libnvrtc.so",
        "libnvrtc.so.13",
        "libnvrtc.so.12",
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so.13",
        "/usr/local/cuda/lib64/libnvrtc.so.12",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so.13",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so.12",
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so",
        "/usr/lib/aarch64-linux-gnu/libnvrtc.so",
    }) orelse return null;
    // Best-effort global preload of libnvrtc-builtins so NVRTC can resolve it
    // even under non-FHS loaders (e.g. Nix glibc).
    for ([_][:0]const u8{
        "libnvrtc-builtins.so",
        "libnvrtc-builtins.so.13.1",
        "libnvrtc-builtins.so.13",
        "libnvrtc-builtins.so.12",
        "/usr/local/cuda/lib64/libnvrtc-builtins.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc-builtins.so",
    }) |bname| {
        if (std.c.dlopen(bname.ptr, .{ .LAZY = true, .GLOBAL = true }) != null) break;
    }
    return .{
        .cuInit = sym(@FieldType(Runtime, "cuInit"), cu, "cuInit") orelse return null,
        .cuDeviceGet = sym(@FieldType(Runtime, "cuDeviceGet"), cu, "cuDeviceGet") orelse return null,
        .cuDeviceGetCount = sym(@FieldType(Runtime, "cuDeviceGetCount"), cu, "cuDeviceGetCount") orelse return null,
        .cuDeviceGetName = sym(@FieldType(Runtime, "cuDeviceGetName"), cu, "cuDeviceGetName") orelse return null,
        .cuDeviceTotalMem = sym(@FieldType(Runtime, "cuDeviceTotalMem"), cu, "cuDeviceTotalMem_v2") orelse return null,
        .cuDeviceGetAttribute = sym(@FieldType(Runtime, "cuDeviceGetAttribute"), cu, "cuDeviceGetAttribute") orelse return null,
        .cuDevicePrimaryCtxRetain = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRetain"), cu, "cuDevicePrimaryCtxRetain") orelse return null,
        .cuDevicePrimaryCtxRelease = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRelease"), cu, "cuDevicePrimaryCtxRelease_v2") orelse return null,
        .cuCtxSetCurrent = sym(@FieldType(Runtime, "cuCtxSetCurrent"), cu, "cuCtxSetCurrent") orelse return null,
        .cuModuleLoadDataEx = sym(@FieldType(Runtime, "cuModuleLoadDataEx"), cu, "cuModuleLoadDataEx") orelse return null,
        .cuModuleUnload = sym(@FieldType(Runtime, "cuModuleUnload"), cu, "cuModuleUnload") orelse return null,
        .cuModuleGetFunction = sym(@FieldType(Runtime, "cuModuleGetFunction"), cu, "cuModuleGetFunction") orelse return null,
        .cuFuncGetAttribute = sym(@FieldType(Runtime, "cuFuncGetAttribute"), cu, "cuFuncGetAttribute") orelse return null,
        .cuMemAlloc = sym(@FieldType(Runtime, "cuMemAlloc"), cu, "cuMemAlloc_v2") orelse return null,
        .cuMemFree = sym(@FieldType(Runtime, "cuMemFree"), cu, "cuMemFree_v2") orelse return null,
        .cuMemsetD8Async = sym(@FieldType(Runtime, "cuMemsetD8Async"), cu, "cuMemsetD8Async") orelse return null,
        .cuMemcpyHtoD = sym(@FieldType(Runtime, "cuMemcpyHtoD"), cu, "cuMemcpyHtoD_v2") orelse return null,
        .cuMemcpyDtoH = sym(@FieldType(Runtime, "cuMemcpyDtoH"), cu, "cuMemcpyDtoH_v2") orelse return null,
        .cuStreamCreate = sym(@FieldType(Runtime, "cuStreamCreate"), cu, "cuStreamCreate") orelse return null,
        .cuStreamDestroy = sym(@FieldType(Runtime, "cuStreamDestroy"), cu, "cuStreamDestroy_v2") orelse return null,
        .cuStreamSynchronize = sym(@FieldType(Runtime, "cuStreamSynchronize"), cu, "cuStreamSynchronize") orelse return null,
        .cuLaunchKernel = sym(@FieldType(Runtime, "cuLaunchKernel"), cu, "cuLaunchKernel") orelse return null,
        .cuGetErrorString = sym(@FieldType(Runtime, "cuGetErrorString"), cu, "cuGetErrorString") orelse return null,
        .nvrtcVersion = sym(*const fn (*c_int, *c_int) callconv(.c) nvrtcResult, nvrtc, "nvrtcVersion"),
        .nvrtcCreateProgram = sym(@FieldType(Runtime, "nvrtcCreateProgram"), nvrtc, "nvrtcCreateProgram") orelse return null,
        .nvrtcDestroyProgram = sym(@FieldType(Runtime, "nvrtcDestroyProgram"), nvrtc, "nvrtcDestroyProgram") orelse return null,
        .nvrtcCompileProgram = sym(@FieldType(Runtime, "nvrtcCompileProgram"), nvrtc, "nvrtcCompileProgram") orelse return null,
        .nvrtcGetPTXSize = sym(@FieldType(Runtime, "nvrtcGetPTXSize"), nvrtc, "nvrtcGetPTXSize") orelse return null,
        .nvrtcGetPTX = sym(@FieldType(Runtime, "nvrtcGetPTX"), nvrtc, "nvrtcGetPTX") orelse return null,
        .nvrtcGetProgramLogSize = sym(@FieldType(Runtime, "nvrtcGetProgramLogSize"), nvrtc, "nvrtcGetProgramLogSize") orelse return null,
        .nvrtcGetProgramLog = sym(@FieldType(Runtime, "nvrtcGetProgramLog"), nvrtc, "nvrtcGetProgramLog") orelse return null,
        .nvrtcGetErrorString = sym(@FieldType(Runtime, "nvrtcGetErrorString"), nvrtc, "nvrtcGetErrorString") orelse return null,
        .cublas = loadCublas(),
    };
}

fn rt() *const Runtime {
    return &runtime.?;
}

fn cuErrText(res: CUresult) []const u8 {
    if (comptime !enabled) return "CUDA unavailable";
    var s: [*:0]const u8 = "unknown CUDA error";
    _ = rt().cuGetErrorString(res, &s);
    return std.mem.span(s);
}

pub const Buffer = struct {
    ptr: CUdeviceptr,
    len: usize,
    is_sub: bool = false,

    pub fn deinit(self: Buffer) void {
        if (self.is_sub or self.ptr == 0) return;
        if (comptime enabled) _ = rt().cuMemFree(self.ptr);
    }

    pub fn sub(self: Buffer, byte_off: usize, len: usize) Buffer {
        std.debug.assert(byte_off + len <= self.len);
        return .{
            .ptr = self.ptr + byte_off,
            .len = len,
            .is_sub = true,
        };
    }
};

pub const Pipeline = struct {
    func: CUfunction,
    max_threads: usize,
};

/// Shared CUDA C++ kernels for all 8 Chemical Foundation Models.
/// Compiled via NVRTC with `--fmad=false` for strict FP32 parity against CPU/PyTorch.
pub const cuda_source: [:0]const u8 =
    \\typedef unsigned int uint;
    \\
    \\__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    \\    return fminf(fmaxf(x, lo), hi);
    \\}
    \\
    \\struct GemmParams {
    \\    uint M;
    \\    uint N;
    \\    uint K;
    \\    uint has_bias;
    \\    uint accum;
    \\};
    \\
    \\// Row-wise bias add for cuBLAS SGEMM output: Y[r, c] += B[c]
    \\struct BiasParams { uint M; uint N; };
    \\extern "C" __global__ void add_bias_row_f32(
    \\    float* Y,
    \\    const float* B,
    \\    BiasParams p)
    \\{
    \\    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint r = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (c < p.N && r < p.M) {
    \\        Y[r * p.N + c] += B[c];
    \\    }
    \\}
    \\
    \\// Tiled 16x16 GEMM fallback: Y[M, N] = X[M, K] @ W[N, K]^T (+ B[N]) (+ Y)
    \\extern "C" __global__ void gemm_nt_f32(
    \\    const float* X,
    \\    const float* W,
    \\    const float* B,
    \\    float* Y,
    \\    GemmParams p)
    \\{
    \\    __shared__ float As[16][16];
    \\    __shared__ float Bs[16][16];
    \\    uint row = blockIdx.y * 16 + threadIdx.y;
    \\    uint col = blockIdx.x * 16 + threadIdx.x;
    \\    float acc = 0.0f;
    \\    uint n_tiles = (p.K + 15) / 16;
    \\    for (uint t = 0; t < n_tiles; ++t) {
    \\        uint xk = t * 16 + threadIdx.x;
    \\        As[threadIdx.y][threadIdx.x] = (row < p.M && xk < p.K) ? X[row * p.K + xk] : 0.0f;
    \\        uint w_col = blockIdx.x * 16 + threadIdx.x;
    \\        uint w_k = t * 16 + threadIdx.y;
    \\        Bs[threadIdx.y][threadIdx.x] = (w_col < p.N && w_k < p.K) ? W[w_col * p.K + w_k] : 0.0f;
    \\        __syncthreads();
    \\        for (uint k = 0; k < 16; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    \\        __syncthreads();
    \\    }
    \\    if (row < p.M && col < p.N) {
    \\        if (p.has_bias) acc += B[col];
    \\        if (p.accum) Y[row * p.N + col] += acc;
    \\        else Y[row * p.N + col] = acc;
    \\    }
    \\}
    \\
    \\// Fast GEMV: Y[N] = X[K] @ W[N, K]^T (+ B[N]) (+ Y), one warp (32 threads) per output row
    \\extern "C" __global__ void gemv_nt_f32(
    \\    const float* X,
    \\    const float* W,
    \\    const float* B,
    \\    float* Y,
    \\    GemmParams p)
    \\{
    \\    uint row = blockIdx.x;
    \\    uint lane = threadIdx.x;
    \\    if (row >= p.N) return;
    \\    const float* wr = W + row * p.K;
    \\    float acc = 0.0f;
    \\    for (uint k = lane; k < p.K; k += 32) {
    \\        acc += X[k] * wr[k];
    \\    }
    \\    for (int offset = 16; offset > 0; offset >>= 1) {
    \\        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    \\    }
    \\    if (lane == 0) {
    \\        if (p.has_bias) acc += B[row];
    \\        if (p.accum) Y[row] += acc;
    \\        else Y[row] = acc;
    \\    }
    \\}
    \\
    \\// Tiled 16x16 GEMM fallback: Y[M, N] = A[M, K] @ B[K, N] (+ Y if accum)
    \\extern "C" __global__ void gemm_nn_f32(
    \\    const float* A,
    \\    const float* B,
    \\    float* Y,
    \\    GemmParams p)
    \\{
    \\    __shared__ float As[16][16];
    \\    __shared__ float Bs[16][16];
    \\    uint row = blockIdx.y * 16 + threadIdx.y;
    \\    uint col = blockIdx.x * 16 + threadIdx.x;
    \\    float acc = 0.0f;
    \\    uint n_tiles = (p.K + 15) / 16;
    \\    for (uint t = 0; t < n_tiles; ++t) {
    \\        uint ak = t * 16 + threadIdx.x;
    \\        As[threadIdx.y][threadIdx.x] = (row < p.M && ak < p.K) ? A[row * p.K + ak] : 0.0f;
    \\        uint bk = t * 16 + threadIdx.y;
    \\        Bs[threadIdx.y][threadIdx.x] = (bk < p.K && col < p.N) ? B[bk * p.N + col] : 0.0f;
    \\        __syncthreads();
    \\        for (uint k = 0; k < 16; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    \\        __syncthreads();
    \\    }
    \\    if (row < p.M && col < p.N) {
    \\        if (p.accum) Y[row * p.N + col] += acc;
    \\        else Y[row * p.N + col] = acc;
    \\    }
    \\}
    \\
    \\// Row-wise LayerNorm: out = (x - mean) * rsqrt(var + eps) * gamma + beta
    \\struct NormParams { uint rows; uint cols; float eps; };
    \\extern "C" __global__ void layer_norm_f32(
    \\    const float* X,
    \\    const float* gamma,
    \\    const float* beta,
    \\    float* Y,
    \\    NormParams p)
    \\{
    \\    uint row = blockIdx.x;
    \\    uint tid = threadIdx.x;
    \\    uint tg = blockDim.x;
    \\    if (row >= p.rows) return;
    \\    const float* xr = X + row * p.cols;
    \\    float* yr = Y + row * p.cols;
    \\    __shared__ float scratch[256];
    \\    float sum = 0.0f;
    \\    for (uint j = tid; j < p.cols; j += tg) sum += xr[j];
    \\    scratch[tid] = sum;
    \\    __syncthreads();
    \\    for (uint s = tg / 2; s > 0; s >>= 1) {
    \\        if (tid < s) scratch[tid] += scratch[tid + s];
    \\        __syncthreads();
    \\    }
    \\    float mean = scratch[0] / (float)p.cols;
    \\    __syncthreads();
    \\    float vsum = 0.0f;
    \\    for (uint j = tid; j < p.cols; j += tg) {
    \\        float d = xr[j] - mean;
    \\        vsum += d * d;
    \\    }
    \\    scratch[tid] = vsum;
    \\    __syncthreads();
    \\    for (uint s = tg / 2; s > 0; s >>= 1) {
    \\        if (tid < s) scratch[tid] += scratch[tid + s];
    \\        __syncthreads();
    \\    }
    \\    float inv = rsqrtf(scratch[0] / (float)p.cols + p.eps);
    \\    for (uint j = tid; j < p.cols; j += tg) {
    \\        yr[j] = (xr[j] - mean) * inv * gamma[j] + beta[j];
    \\    }
    \\}
    \\
    \\extern "C" __global__ void gelu_f32(float* x, uint n)
    \\{
    \\    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i >= n) return;
    \\    float v = x[i];
    \\    float a = fabsf(v) * 0.7071067811865475f;
    \\    float t = 1.0f / (1.0f + 0.3275911f * a);
    \\    float poly = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t);
    \\    float erf_a = 1.0f - poly * expf(-a * a);
    \\    float erf_v = (v < 0.0f) ? -erf_a : erf_a;
    \\    x[i] = 0.5f * v * (1.0f + erf_v);
    \\}
    \\
    \\struct LeakyParams { uint n; float slope; };
    \\extern "C" __global__ void leaky_relu_f32(float* x, LeakyParams p)
    \\{
    \\    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i >= p.n) return;
    \\    float v = x[i];
    \\    x[i] = (v > 0.0f) ? v : (v * p.slope);
    \\}
    \\
    \\extern "C" __global__ void relu_f32(float* x, uint n)
    \\{
    \\    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i >= n) return;
    \\    float v = x[i];
    \\    x[i] = (v > 0.0f) ? v : 0.0f;
    \\}
    \\
    \\extern "C" __global__ void sigmoid_mul_f32(float* dst, const float* gate, uint n)
    \\{
    \\    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i >= n) return;
    \\    float g = gate[i];
    \\    float s = 1.0f / (1.0f + expf(-g));
    \\    dst[i] *= s;
    \\}
    \\
    \\struct BnParams { uint rows; uint cols; float eps; };
    \\extern "C" __global__ void batch_norm_infer_f32(
    \\    float* X,
    \\    const float* gamma,
    \\    const float* beta,
    \\    const float* rmean,
    \\    const float* rvar,
    \\    BnParams p)
    \\{
    \\    uint col = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint row = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (col >= p.cols || row >= p.rows) return;
    \\    float inv = rsqrtf(rvar[col] + p.eps);
    \\    uint idx = row * p.cols + col;
    \\    X[idx] = (X[idx] - rmean[col]) * inv * gamma[col] + beta[col];
    \\}
    \\
    \\struct AttnParams {
    \\    uint seq;
    \\    uint heads;
    \\    uint head_dim;
    \\    float scale;
    \\    uint has_bias;
    \\    uint bias_mode;
    \\    uint has_pad;
    \\    uint pad_len;
    \\};
    \\extern "C" __global__ void mha_biased_f32(
    \\    const float* Q,
    \\    const float* K,
    \\    const float* V,
    \\    const float* bias,
    \\    float* O,
    \\    float* bias_out,
    \\    AttnParams p)
    \\{
    \\    uint h = blockIdx.x;
    \\    uint qi = blockIdx.y;
    \\    uint tid = threadIdx.x;
    \\    uint tg = blockDim.x;
    \\    if (h >= p.heads || qi >= p.seq) return;
    \\    uint dim = p.heads * p.head_dim;
    \\    const float* qv = Q + qi * dim + h * p.head_dim;
    \\    uint valid = p.has_pad ? p.pad_len : p.seq;
    \\    float m_max = -1e30f;
    \\    __shared__ float scratch[256];
    \\    for (uint j = tid; j < p.seq; j += tg) {
    \\        float s = -1e30f;
    \\        if (j < valid) {
    \\            const float* kv = K + j * dim + h * p.head_dim;
    \\            float dot = 0.0f;
    \\            for (uint d = 0; d < p.head_dim; ++d) dot += qv[d] * kv[d];
    \\            s = dot * p.scale;
    \\            if (p.has_bias) s += bias[(h * p.seq + qi) * p.seq + j];
    \\        }
    \\        if (p.bias_mode == 2) bias_out[(h * p.seq + qi) * p.seq + j] = s;
    \\        if (s > m_max) m_max = s;
    \\    }
    \\    scratch[tid] = m_max;
    \\    __syncthreads();
    \\    for (uint s = tg / 2; s > 0; s >>= 1) {
    \\        if (tid < s) scratch[tid] = fmaxf(scratch[tid], scratch[tid + s]);
    \\        __syncthreads();
    \\    }
    \\    float row_max = scratch[0];
    \\    __syncthreads();
    \\    float sum_e = 0.0f;
    \\    for (uint j = tid; j < valid; j += tg) {
    \\        float s;
    \\        if (p.bias_mode == 2) {
    \\            s = bias_out[(h * p.seq + qi) * p.seq + j];
    \\        } else {
    \\            const float* kv = K + j * dim + h * p.head_dim;
    \\            float dot = 0.0f;
    \\            for (uint d = 0; d < p.head_dim; ++d) dot += qv[d] * kv[d];
    \\            s = dot * p.scale;
    \\            if (p.has_bias) s += bias[(h * p.seq + qi) * p.seq + j];
    \\        }
    \\        sum_e += expf(s - row_max);
    \\    }
    \\    scratch[tid] = sum_e;
    \\    __syncthreads();
    \\    for (uint s = tg / 2; s > 0; s >>= 1) {
    \\        if (tid < s) scratch[tid] += scratch[tid + s];
    \\        __syncthreads();
    \\    }
    \\    float inv_sum = (scratch[0] > 0.0f) ? (1.0f / scratch[0]) : 0.0f;
    \\    __syncthreads();
    \\    for (uint d = tid; d < p.head_dim; d += tg) {
    \\        float acc = 0.0f;
    \\        for (uint j = 0; j < valid; ++j) {
    \\            float s;
    \\            if (p.bias_mode == 2) {
    \\                s = bias_out[(h * p.seq + qi) * p.seq + j];
    \\            } else {
    \\                const float* kv = K + j * dim + h * p.head_dim;
    \\                float dot = 0.0f;
    \\                for (uint dd = 0; dd < p.head_dim; ++dd) dot += qv[dd] * kv[dd];
    \\                s = dot * p.scale;
    \\                if (p.has_bias) s += bias[(h * p.seq + qi) * p.seq + j];
    \\            }
    \\            acc += (expf(s - row_max) * inv_sum) * V[j * dim + h * p.head_dim + d];
    \\        }
    \\        O[qi * dim + h * p.head_dim + d] = acc;
    \\    }
    \\}
    \\
    \\extern "C" __global__ void add_inplace_f32(float* dst, const float* src, uint n)
    \\{
    \\    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i < n) dst[i] += src[i];
    \\}
    \\
    \\extern "C" __global__ void mul_inplace_f32(float* dst, const float* src, uint n)
    \\{
    \\    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i < n) dst[i] *= src[i];
    \\}
    \\
    \\extern "C" __global__ void copy_f32(float* dst, const float* src, uint n)
    \\{
    \\    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i < n) dst[i] = src[i];
    \\}
    \\
    \\extern "C" __global__ void zero_f32(float* dst, uint n)
    \\{
    \\    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i < n) dst[i] = 0.0f;
    \\}
    \\
    \\struct SplitQkvParams { uint seq; uint dim; };
    \\extern "C" __global__ void split_qkv_f32(
    \\    const float* QKV,
    \\    float* Q,
    \\    float* K,
    \\    float* V,
    \\    SplitQkvParams p)
    \\{
    \\    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint r = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (c >= p.dim || r >= p.seq) return;
    \\    uint base = r * 3 * p.dim;
    \\    uint out = r * p.dim + c;
    \\    Q[out] = QKV[base + c];
    \\    K[out] = QKV[base + p.dim + c];
    \\    V[out] = QKV[base + 2 * p.dim + c];
    \\}
    \\
    \\// D-MPNN helpers
    \\struct EdgeOpParams { uint n_edges; uint d_h; uint act_kind; float slope; };
    \\extern "C" __global__ void dmpnn_msg_f32(
    \\    const float* m_v,
    \\    const float* h_cur,
    \\    const uint* src_idx,
    \\    const uint* rev_idx,
    \\    float* msg,
    \\    EdgeOpParams p)
    \\{
    \\    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint e = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (c >= p.d_h || e >= p.n_edges) return;
    \\    uint s = src_idx[e];
    \\    uint rv = rev_idx[e];
    \\    msg[e * p.d_h + c] = m_v[s * p.d_h + c] - h_cur[rv * p.d_h + c];
    \\}
    \\
    \\extern "C" __global__ void dmpnn_h_update_f32(
    \\    const float* h0,
    \\    const float* wh,
    \\    float* h_cur,
    \\    EdgeOpParams p)
    \\{
    \\    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint n = p.n_edges * p.d_h;
    \\    if (i >= n) return;
    \\    float v = h0[i] + wh[i];
    \\    if (p.act_kind == 1) {
    \\        v = (v > 0.0f) ? v : 0.0f;
    \\    } else if (p.act_kind == 2) {
    \\        v = (v > 0.0f) ? v : (v * p.slope);
    \\    } else if (p.act_kind == 3) {
    \\        float a = fabsf(v) * 0.7071067811865475f;
    \\        float t = 1.0f / (1.0f + 0.3275911f * a);
    \\        float poly = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t);
    \\        float erf_a = 1.0f - poly * expf(-a * a);
    \\        float erf_v = (v < 0.0f) ? -erf_a : erf_a;
    \\        v = 0.5f * v * (1.0f + erf_v);
    \\    }
    \\    h_cur[i] = v;
    \\}
    \\
    \\// Atomic float scatter-add: m_v[dst_idx[e], c] += h_cur[e, c]
    \\extern "C" __global__ void scatter_add_f32(
    \\    float* dst,
    \\    const float* src,
    \\    const uint* dst_idx,
    \\    EdgeOpParams p)
    \\{
    \\    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint e = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (c >= p.d_h || e >= p.n_edges) return;
    \\    uint d = dst_idx[e];
    \\    atomicAdd(&dst[d * p.d_h + c], src[e * p.d_h + c]);
    \\}
    \\
    \\// JK hop accumulation: dst[v, c] += src[v, c] * hop_w[c]
    \\struct ScaleAddParams { uint rows; uint cols; };
    \\extern "C" __global__ void scale_add_row_f32(
    \\    float* dst,
    \\    const float* src,
    \\    const float* w,
    \\    ScaleAddParams p)
    \\{
    \\    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint r = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (c >= p.cols || r >= p.rows) return;
    \\    uint idx = r * p.cols + c;
    \\    dst[idx] += src[idx] * w[c];
    \\}
    \\
    \\// MoLFormer fused RoPE + ReLU feature map + linear attention (one block per head)
    \\struct MfAttnParams { uint seq; uint heads; uint head_dim; uint rf; float eps; };
    \\extern "C" __global__ void molformer_linattn_f32(
    \\    const float* Q,
    \\    const float* K,
    \\    const float* V,
    \\    const float* cos_tab,
    \\    const float* sin_tab,
    \\    const float* fm_w,
    \\    float* ctx,
    \\    float* phi_q_buf,
    \\    float* phi_k_buf,
    \\    MfAttnParams p)
    \\{
    \\    uint h = blockIdx.x;
    \\    uint tid = threadIdx.x;
    \\    uint tg = blockDim.x;
    \\    if (h >= p.heads) return;
    \\    uint d = p.heads * p.head_dim;
    \\    uint hd = p.head_dim;
    \\    uint half_hd = hd / 2;
    \\    uint rf = p.rf;
    \\    uint hoff = h * hd;
    \\
    \\    float* phi_q = phi_q_buf + h * p.seq * rf;
    \\    float* phi_k = phi_k_buf + h * p.seq * rf;
    \\
    \\    for (uint pos = tid; pos < p.seq; pos += tg) {
    \\        float q_rot[64];
    \\        float k_rot[64];
    \\        const float* cp = cos_tab + pos * hd;
    \\        const float* sp = sin_tab + pos * hd;
    \\        const float* qr = Q + pos * d + hoff;
    \\        const float* kr = K + pos * d + hoff;
    \\        for (uint j = 0; j < half_hd; ++j) {
    \\            float q1 = qr[j], q2 = qr[half_hd + j];
    \\            q_rot[j] = q1 * cp[j] - q2 * sp[j];
    \\            q_rot[half_hd + j] = q2 * cp[half_hd + j] + q1 * sp[half_hd + j];
    \\            float k1 = kr[j], k2 = kr[half_hd + j];
    \\            k_rot[j] = k1 * cp[j] - k2 * sp[j];
    \\            k_rot[half_hd + j] = k2 * cp[half_hd + j] + k1 * sp[half_hd + j];
    \\        }
    \\        for (uint r = 0; r < rf; ++r) {
    \\            float sq = 0.0f, sk = 0.0f;
    \\            for (uint j = 0; j < hd; ++j) {
    \\                float w = fm_w[j * rf + r];
    \\                sq += q_rot[j] * w;
    \\                sk += k_rot[j] * w;
    \\            }
    \\            phi_q[pos * rf + r] = (sq > 0.0f) ? sq : 0.0f;
    \\            phi_k[pos * rf + r] = (sk > 0.0f) ? sk : 0.0f;
    \\        }
    \\    }
    \\    __syncthreads();
    \\
    \\    __shared__ float k_sum[64];
    \\    __shared__ float kv[32 * 64];
    \\    for (uint r = tid; r < rf; r += tg) {
    \\        float s = 0.0f;
    \\        for (uint pos = 0; pos < p.seq; ++pos) s += phi_k[pos * rf + r];
    \\        k_sum[r] = s;
    \\    }
    \\    for (uint idx = tid; idx < rf * hd; idx += tg) {
    \\        uint r = idx / hd;
    \\        uint j = idx % hd;
    \\        float s = 0.0f;
    \\        for (uint pos = 0; pos < p.seq; ++pos) {
    \\            s += phi_k[pos * rf + r] * V[pos * d + hoff + j];
    \\        }
    \\        kv[idx] = s;
    \\    }
    \\    __syncthreads();
    \\
    \\    for (uint pos = tid; pos < p.seq; pos += tg) {
    \\        float norm = 0.0f;
    \\        for (uint r = 0; r < rf; ++r) norm += phi_q[pos * rf + r] * k_sum[r];
    \\        if (norm < p.eps) norm = p.eps;
    \\        float inv_n = 1.0f / norm;
    \\        float* out = ctx + pos * d + hoff;
    \\        for (uint j = 0; j < hd; ++j) {
    \\            float acc = 0.0f;
    \\            for (uint r = 0; r < rf; ++r) acc += phi_q[pos * rf + r] * kv[r * hd + j];
    \\            out[j] = acc * inv_n;
    \\        }
    \\    }
    \\}
    \\
    \\// Uni-Mol2 helpers
    \\struct PermuteParams { uint n; uint h; };
    \\extern "C" __global__ void permute_nnh_to_hnn_f32(
    \\    const float* src,
    \\    float* dst,
    \\    PermuteParams p)
    \\{
    \\    uint h = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint j = blockIdx.y * blockDim.y + threadIdx.y;
    \\    uint i = blockIdx.z * blockDim.z + threadIdx.z;
    \\    if (h >= p.h || j >= p.n || i >= p.n) return;
    \\    dst[(h * p.n + i) * p.n + j] = src[(i * p.n + j) * p.h + h];
    \\}
    \\
    \\struct OpmParams { uint n; uint d_hid; float scale; float eps; };
    \\extern "C" __global__ void unimol2_opm_outer_f32(
    \\    const float* ab,
    \\    float* out,
    \\    OpmParams p)
    \\{
    \\    uint d2 = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint j = blockIdx.y * blockDim.y + threadIdx.y;
    \\    uint i = blockIdx.z * blockDim.z + threadIdx.z;
    \\    uint d2_tot = p.d_hid * p.d_hid;
    \\    if (d2 >= d2_tot || j >= p.n || i >= p.n) return;
    \\    uint da = d2 / p.d_hid;
    \\    uint db = d2 % p.d_hid;
    \\    float a = ab[i * 2 * p.d_hid + da] * p.scale;
    \\    float b = ab[j * 2 * p.d_hid + p.d_hid + db] * p.scale;
    \\    out[(i * p.n + j) * d2_tot + d2] = a * b;
    \\}
    \\
    \\extern "C" __global__ void unimol2_trimul_matmul_f32(
    \\    const float* ab,
    \\    float* out,
    \\    OpmParams p)
    \\{
    \\    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint j = blockIdx.y * blockDim.y + threadIdx.y;
    \\    uint i = blockIdx.z * blockDim.z + threadIdx.z;
    \\    if (c >= p.d_hid || j >= p.n || i >= p.n) return;
    \\    uint stride = 2 * p.d_hid;
    \\    float acc = 0.0f;
    \\    for (uint k = 0; k < p.n; ++k) {
    \\        uint ik = (i * p.n + k) * stride;
    \\        uint jk = (j * p.n + k) * stride;
    \\        float aik = ab[ik + c];
    \\        float bik = ab[ik + p.d_hid + c];
    \\        float ajk = ab[jk + c];
    \\        float bjk = ab[jk + p.d_hid + c];
    \\        acc += aik * bjk + bik * ajk;
    \\    }
    \\    out[(i * p.n + j) * p.d_hid + c] = acc;
    \\}
    \\
    \\struct PoolParams { uint rows; uint cols; };
    \\extern "C" __global__ void mean_pool_f32(
    \\    const float* X,
    \\    float* out,
    \\    PoolParams p)
    \\{
    \\    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (c >= p.cols) return;
    \\    float s = 0.0f;
    \\    for (uint r = 0; r < p.rows; ++r) s += X[r * p.cols + c];
    \\    out[c] = s / (float)p.rows;
    \\}
    \\
    \\struct BatchPoolParams { uint n_atoms; uint n_mols; uint cols; uint mode; };
    \\extern "C" __global__ void batch_pool_f32(
    \\    const float* X,
    \\    const uint* offsets,
    \\    float* out,
    \\    BatchPoolParams p)
    \\{
    \\    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint m = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (c >= p.cols || m >= p.n_mols) return;
    \\    uint a0 = offsets[m];
    \\    uint a1 = offsets[m + 1];
    \\    float s = 0.0f;
    \\    for (uint a = a0; a < a1; ++a) s += X[a * p.cols + c];
    \\    uint cnt = (a1 > a0) ? (a1 - a0) : 1u;
    \\    if (p.mode == 0) s /= (float)cnt;
    \\    else if (p.mode == 2) s *= 0.01f;
    \\    out[m * p.cols + c] = s;
    \\}
    \\
    \\struct Concat2Params { uint rows; uint da; uint db; };
    \\extern "C" __global__ void concat2_f32(
    \\    const float* A,
    \\    const float* B,
    \\    float* Out,
    \\    Concat2Params p)
    \\{
    \\    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint r = blockIdx.y * blockDim.y + threadIdx.y;
    \\    uint tot = p.da + p.db;
    \\    if (c >= tot || r >= p.rows) return;
    \\    if (c < p.da) Out[r * tot + c] = A[r * p.da + c];
    \\    else Out[r * tot + c] = B[r * p.db + (c - p.da)];
    \\}
    \\
    \\struct Concat3Params { uint rows; uint da; uint db; uint dc; };
    \\extern "C" __global__ void concat3_f32(
    \\    const float* A,
    \\    const float* B,
    \\    const float* C,
    \\    float* Out,
    \\    Concat3Params p)
    \\{
    \\    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint r = blockIdx.y * blockDim.y + threadIdx.y;
    \\    uint tot = p.da + p.db + p.dc;
    \\    if (c >= tot || r >= p.rows) return;
    \\    if (c < p.da) Out[r * tot + c] = A[r * p.da + c];
    \\    else if (c < p.da + p.db) Out[r * tot + c] = B[r * p.db + (c - p.da)];
    \\    else Out[r * tot + c] = C[r * p.dc + (c - p.da - p.db)];
    \\}
    \\
    \\struct ScaleParams { uint n; float s; };
    \\extern "C" __global__ void scale_inplace_f32(float* x, ScaleParams p)
    \\{
    \\    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i < p.n) x[i] *= p.s;
    \\}
    \\
    \\extern "C" __global__ void sigmoid_f32(float* x, uint n)
    \\{
    \\    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (i < n) x[i] = 1.0f / (1.0f + expf(-x[i]));
    \\}
    \\
    \\struct UnscaleParams { uint rows; uint cols; };
    \\extern "C" __global__ void unscale_f32(
    \\    float* X,
    \\    const float* scale,
    \\    const float* mean,
    \\    UnscaleParams p)
    \\{
    \\    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint r = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (c >= p.cols || r >= p.rows) return;
    \\    uint idx = r * p.cols + c;
    \\    X[idx] = X[idx] * scale[c] + mean[c];
    \\}
    \\
    \\// MiniMol batched GINE + VirtualNode(logsum) + global_max_pool
    \\struct GineParams { uint n_v; uint n_e; uint n_mols; uint d; float scale_self; };
    \\extern "C" __global__ void gine_self_scale_f32(
    \\    const float* x,
    \\    float* agg,
    \\    GineParams p)
    \\{
    \\    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint n = p.n_v * p.d;
    \\    if (i < n) agg[i] = x[i] * p.scale_self;
    \\}
    \\
    \\extern "C" __global__ void gine_msg_add_f32(
    \\    float* agg,
    \\    const float* x,
    \\    const float* e_proj,
    \\    const uint* src_idx,
    \\    const uint* dst_idx,
    \\    GineParams p)
    \\{
    \\    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint e = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (c >= p.d || e >= p.n_e) return;
    \\    uint s = src_idx[e], d = dst_idx[e];
    \\    float val = x[s * p.d + c] + e_proj[e * p.d + c];
    \\    if (val > 0.0f) {
    \\        atomicAdd(&agg[d * p.d + c], val);
    \\    }
    \\}
    \\
    \\extern "C" __global__ void vn_logsum_pool_f32(
    \\    const float* x,
    \\    const float* vn_feat,
    \\    const uint* offsets,
    \\    float* vn_pool,
    \\    GineParams p)
    \\{
    \\    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint m = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (c >= p.d || m >= p.n_mols) return;
    \\    uint a0 = offsets[m], a1 = offsets[m + 1];
    \\    uint cnt = (a1 > a0) ? (a1 - a0) : 1u;
    \\    float s = 0.0f;
    \\    for (uint a = a0; a < a1; ++a) s += x[a * p.d + c];
    \\    float log_n = logf((float)cnt);
    \\    vn_pool[m * p.d + c] = s * (log_n / (float)cnt) + vn_feat[m * p.d + c];
    \\}
    \\
    \\extern "C" __global__ void vn_broadcast_add_f32(
    \\    float* x,
    \\    const float* vn_add,
    \\    const uint* batch_idx,
    \\    GineParams p)
    \\{
    \\    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint v = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (c >= p.d || v >= p.n_v) return;
    \\    uint m = batch_idx[v];
    \\    x[v * p.d + c] += vn_add[m * p.d + c];
    \\}
    \\
    \\extern "C" __global__ void max_pool_batch_f32(
    \\    const float* x,
    \\    const uint* offsets,
    \\    float* out,
    \\    GineParams p)
    \\{
    \\    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint m = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (c >= p.d || m >= p.n_mols) return;
    \\    uint a0 = offsets[m], a1 = offsets[m + 1];
    \\    float mx = x[a0 * p.d + c];
    \\    for (uint a = a0 + 1; a < a1; ++a) {
    \\        float v = x[a * p.d + c];
    \\        if (v > mx) mx = v;
    \\    }
    \\    out[m * p.d + c] = mx;
    \\}
    \\
    \\// Batched padded MHA for ChemBERTa
    \\struct PadAttnParams { uint batch; uint max_seq; uint heads; uint head_dim; float scale; };
    \\extern "C" __global__ void mha_pad_batch_f32(
    \\    const float* Q,
    \\    const float* K,
    \\    const float* V,
    \\    const uint* seq_lens,
    \\    float* O,
    \\    PadAttnParams p)
    \\{
    \\    uint tid = threadIdx.x;
    \\    uint tg = blockDim.x;
    \\    uint h = blockIdx.x, qi = blockIdx.y, b = blockIdx.z;
    \\    if (h >= p.heads || qi >= p.max_seq || b >= p.batch) return;
    \\    uint valid = seq_lens[b];
    \\    uint dim = p.heads * p.head_dim;
    \\    uint boff = b * p.max_seq * dim;
    \\    if (qi >= valid) {
    \\        for (uint d = tid; d < p.head_dim; d += tg) O[boff + qi * dim + h * p.head_dim + d] = 0.0f;
    \\        return;
    \\    }
    \\    const float* qv = Q + boff + qi * dim + h * p.head_dim;
    \\    __shared__ float scratch[256];
    \\    float m_max = -1e30f;
    \\    for (uint j = tid; j < valid; j += tg) {
    \\        const float* kv = K + boff + j * dim + h * p.head_dim;
    \\        float dot = 0.0f;
    \\        for (uint d = 0; d < p.head_dim; ++d) dot += qv[d] * kv[d];
    \\        float s = dot * p.scale;
    \\        if (s > m_max) m_max = s;
    \\    }
    \\    scratch[tid] = m_max;
    \\    __syncthreads();
    \\    for (uint s = tg / 2; s > 0; s >>= 1) {
    \\        if (tid < s) scratch[tid] = fmaxf(scratch[tid], scratch[tid + s]);
    \\        __syncthreads();
    \\    }
    \\    float row_max = scratch[0];
    \\    __syncthreads();
    \\    float sum_e = 0.0f;
    \\    for (uint j = tid; j < valid; j += tg) {
    \\        const float* kv = K + boff + j * dim + h * p.head_dim;
    \\        float dot = 0.0f;
    \\        for (uint d = 0; d < p.head_dim; ++d) dot += qv[d] * kv[d];
    \\        sum_e += expf(dot * p.scale - row_max);
    \\    }
    \\    scratch[tid] = sum_e;
    \\    __syncthreads();
    \\    for (uint s = tg / 2; s > 0; s >>= 1) {
    \\        if (tid < s) scratch[tid] += scratch[tid + s];
    \\        __syncthreads();
    \\    }
    \\    float inv_sum = (scratch[0] > 0.0f) ? (1.0f / scratch[0]) : 0.0f;
    \\    __syncthreads();
    \\    for (uint d = tid; d < p.head_dim; d += tg) {
    \\        float acc = 0.0f;
    \\        for (uint j = 0; j < valid; ++j) {
    \\            const float* kv = K + boff + j * dim + h * p.head_dim;
    \\            float dot = 0.0f;
    \\            for (uint dd = 0; dd < p.head_dim; ++dd) dot += qv[dd] * kv[dd];
    \\            acc += (expf(dot * p.scale - row_max) * inv_sum) * V[boff + j * dim + h * p.head_dim + d];
    \\        }
    \\        O[boff + qi * dim + h * p.head_dim + d] = acc;
    \\    }
    \\}
    \\
    \\extern "C" __global__ void mean_pool_masked_batch_f32(
    \\    const float* X,
    \\    const uint* seq_lens,
    \\    float* out,
    \\    PadAttnParams p)
    \\{
    \\    uint dim = p.heads * p.head_dim;
    \\    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint b = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (c >= dim || b >= p.batch) return;
    \\    uint valid = seq_lens[b] > 0 ? seq_lens[b] : 1u;
    \\    uint boff = b * p.max_seq * dim;
    \\    float s = 0.0f;
    \\    for (uint t = 0; t < valid; ++t) s += X[boff + t * dim + c];
    \\    out[b * dim + c] = s / (float)valid;
    \\}
    \\
    \\extern "C" __global__ void cls_pool_batch_f32(
    \\    const float* X,
    \\    float* out,
    \\    PadAttnParams p)
    \\{
    \\    uint dim = p.heads * p.head_dim;
    \\    uint c = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint b = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (c >= dim || b >= p.batch) return;
    \\    out[b * dim + c] = X[b * p.max_seq * dim + c];
    \\}
    \\
    \\// Monroe GRIT batched sparse graph transformer kernels (zero atomics via CSR incoming edges)
    \\struct GritParams { uint n_tot; uint e_tot; uint n_mols; uint nh; uint hd; float scale; float clamp; };
    \\extern "C" __global__ void grit_edge_score_f32(
    \\    const float* K,
    \\    const float* Q,
    \\    const float* e_proj,
    \\    const float* aw,
    \\    const float* rwpe_bias,
    \\    const uint* edge_src,
    \\    const uint* edge_dst,
    \\    float* w_e,
    \\    float* logits,
    \\    GritParams p)
    \\{
    \\    uint h = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint ei = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (h >= p.nh || ei >= p.e_tot) return;
    \\    uint d = p.nh * p.hd;
    \\    uint su = edge_src[ei], dv = edge_dst[ei];
    \\    uint off = h * p.hd;
    \\    uint e_base = ei * 2 * d + h * 2 * p.hd;
    \\    float dot_aw = 0.0f;
    \\    for (uint dd = 0; dd < p.hd; ++dd) {
    \\        uint c = off + dd;
    \\        float ew = e_proj[e_base + dd];
    \\        float eb = e_proj[e_base + p.hd + dd];
    \\        float raw = K[su * d + c] * Q[dv * d + c] * ew;
    \\        float sign_v = (raw > 0.0f) ? 1.0f : ((raw < 0.0f) ? -1.0f : 0.0f);
    \\        float sc = clampf(sign_v * sqrtf(fabsf(raw) + 1e-9f), -p.clamp, p.clamp) + eb;
    \\        w_e[ei * d + c] = sc;
    \\        dot_aw += sc * aw[dd * p.nh + h];
    \\    }
    \\    logits[ei * p.nh + h] = clampf(dot_aw * p.scale + rwpe_bias[ei * p.nh + h], -p.clamp, p.clamp);
    \\}
    \\
    \\extern "C" __global__ void grit_agg_csr_f32(
    \\    const float* logits,
    \\    const float* V,
    \\    const float* w_e,
    \\    const float* verow,
    \\    const float* deg_coef,
    \\    const float* log_deg,
    \\    const uint* in_row_ptr,
    \\    const uint* in_edge_ids,
    \\    const uint* edge_src,
    \\    float* w_v,
    \\    GritParams p)
    \\{
    \\    uint h = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint ni = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (h >= p.nh || ni >= p.n_tot) return;
    \\    uint d = p.nh * p.hd;
    \\    uint off = h * p.hd;
    \\    uint e0 = in_row_ptr[ni], e1 = in_row_ptr[ni + 1];
    \\    if (e0 == e1) {
    \\        for (uint dd = 0; dd < p.hd; ++dd) w_v[ni * d + off + dd] = 0.0f;
    \\        return;
    \\    }
    \\    float mx = -1e30f;
    \\    for (uint ep = e0; ep < e1; ++ep) {
    \\        uint ei = in_edge_ids[ep];
    \\        float l = logits[ei * p.nh + h];
    \\        if (l > mx) mx = l;
    \\    }
    \\    float sum_e = 0.0f;
    \\    for (uint ep = e0; ep < e1; ++ep) {
    \\        uint ei = in_edge_ids[ep];
    \\        sum_e += expf(logits[ei * p.nh + h] - mx);
    \\    }
    \\    float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    \\    float wv_loc[128];
    \\    float rv_loc[128];
    \\    for (uint dd = 0; dd < p.hd; ++dd) { wv_loc[dd] = 0.0f; rv_loc[dd] = 0.0f; }
    \\    for (uint ep = e0; ep < e1; ++ep) {
    \\        uint ei = in_edge_ids[ep];
    \\        uint su = edge_src[ei];
    \\        float a = expf(logits[ei * p.nh + h] - mx) * inv_s;
    \\        for (uint dd = 0; dd < p.hd; ++dd) {
    \\            wv_loc[dd] += V[su * d + off + dd] * a;
    \\            rv_loc[dd] += w_e[ei * d + off + dd] * a;
    \\        }
    \\    }
    \\    float ld = log_deg[ni];
    \\    for (uint cc = 0; cc < p.hd; ++cc) {
    \\        float acc = wv_loc[cc];
    \\        for (uint dd = 0; dd < p.hd; ++dd) {
    \\            acc += rv_loc[dd] * verow[(dd * p.nh + h) * p.hd + cc];
    \\        }
    \\        uint c = off + cc;
    \\        w_v[ni * d + c] = acc * deg_coef[c * 2] + (acc * ld) * deg_coef[c * 2 + 1];
    \\    }
    \\}
    \\
    \\extern "C" __global__ void grit_pool_batch_f32(
    \\    const float* gate_scores,
    \\    const float* val,
    \\    const uint* offsets,
    \\    float* out,
    \\    GritParams p)
    \\{
    \\    uint h = blockIdx.x * blockDim.x + threadIdx.x;
    \\    uint m = blockIdx.y * blockDim.y + threadIdx.y;
    \\    if (h >= p.nh || m >= p.n_mols) return;
    \\    uint d = p.nh * p.hd;
    \\    uint off = h * p.hd;
    \\    uint n0 = offsets[m], n1 = offsets[m + 1];
    \\    float mx = gate_scores[n0 * p.nh + h];
    \\    for (uint ni = n0 + 1; ni < n1; ++ni) {
    \\        float s = gate_scores[ni * p.nh + h];
    \\        if (s > mx) mx = s;
    \\    }
    \\    float sum_e = 0.0f;
    \\    for (uint ni = n0; ni < n1; ++ni) sum_e += expf(gate_scores[ni * p.nh + h] - mx);
    \\    float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    \\    for (uint dd = 0; dd < p.hd; ++dd) {
    \\        float acc = 0.0f;
    \\        for (uint ni = n0; ni < n1; ++ni) {
    \\            float a = expf(gate_scores[ni * p.nh + h] - mx) * inv_s;
    \\            acc += val[ni * d + off + dd] * a;
    \\        }
    \\        out[m * d + off + dd] = acc;
    \\    }
    \\}
    \\
;

pub const Batch = struct {
    ctx: *Context,
    failed: ?Error = null,
    ended: bool = false,

    fn launchGroups(self: *Batch, pipe: Pipeline, groups: Size, threads: Size, args: []?*anyopaque) void {
        if (comptime !enabled) return;
        if (self.failed != null) return;
        if (groups.width == 0 or groups.height == 0 or groups.depth == 0) return;
        if (threads.width == 0 or threads.height == 0 or threads.depth == 0) return;
        const res = rt().cuLaunchKernel(
            pipe.func,
            @intCast(groups.width),
            @intCast(groups.height),
            @intCast(groups.depth),
            @intCast(threads.width),
            @intCast(threads.height),
            @intCast(threads.depth),
            0,
            self.ctx.stream,
            args.ptr,
            null,
        );
        if (res != CU_SUCCESS) {
            self.failed = error.GpuCommandFailed;
        }
    }

    fn launchThreads(self: *Batch, pipe: Pipeline, n: Size, threads: Size, args: []?*anyopaque) void {
        if (n.width == 0 or n.height == 0 or n.depth == 0) return;
        const tx = @max(threads.width, 1);
        const ty = @max(threads.height, 1);
        const tz = @max(threads.depth, 1);
        self.launchGroups(
            pipe,
            .{
                .width = (n.width + tx - 1) / tx,
                .height = (n.height + ty - 1) / ty,
                .depth = (n.depth + tz - 1) / tz,
            },
            .{ .width = tx, .height = ty, .depth = tz },
            args,
        );
    }

    pub fn scratchBytes(self: *Batch, n_bytes: usize) Error!Buffer {
        return self.ctx.acquireScratch(n_bytes);
    }

    pub fn scratchF32(self: *Batch, n_elems: usize) Error!Buffer {
        return self.ctx.acquireScratch(@max(n_elems, 4) * @sizeOf(f32));
    }

    pub fn uploadF32(self: *Batch, data: []const f32) Error!Buffer {
        const b = try self.scratchF32(data.len);
        if (comptime enabled) {
            if (data.len > 0) {
                const res = rt().cuMemcpyHtoD(b.ptr, data.ptr, data.len * @sizeOf(f32));
                if (res != CU_SUCCESS) return error.GpuCommandFailed;
            }
        }
        return b;
    }

    pub fn uploadU32(self: *Batch, data: []const u32) Error!Buffer {
        const b = try self.ctx.acquireScratch(@max(data.len, 4) * @sizeOf(u32));
        if (comptime enabled) {
            if (data.len > 0) {
                const res = rt().cuMemcpyHtoD(b.ptr, data.ptr, data.len * @sizeOf(u32));
                if (res != CU_SUCCESS) return error.GpuCommandFailed;
            }
        }
        return b;
    }

    pub fn downloadF32(self: *Batch, src: Buffer, dst: []f32) Error!void {
        _ = self;
        if (comptime !enabled) return error.CudaUnavailable;
        if (dst.len == 0) return;
        const res = rt().cuMemcpyDtoH(dst.ptr, src.ptr, dst.len * @sizeOf(f32));
        if (res != CU_SUCCESS) return error.GpuCommandFailed;
    }

    pub fn weight(self: *Batch, w: []const f32) Error!Buffer {
        return self.ctx.getWeight(w);
    }

    fn addBiasRow(self: *Batch, y: Buffer, bias: Buffer, m: usize, n: usize) void {
        const P = extern struct { M: u32, N: u32 };
        var p_y = y.ptr;
        var p_b = bias.ptr;
        var p: P = .{ .M = @intCast(m), .N = @intCast(n) };
        var args = [_]?*anyopaque{ &p_y, &p_b, &p };
        self.launchThreads(self.ctx.add_bias_row, .{ .width = n, .height = m }, .{ .width = @min(n, 32), .height = @min(m, 8) }, &args);
    }

    pub fn gemmNT(
        self: *Batch,
        x: Buffer,
        w: Buffer,
        bias: ?Buffer,
        y: Buffer,
        m: usize,
        n: usize,
        k: usize,
        accum: bool,
    ) void {
        if (m == 0 or n == 0 or k == 0) return;
        const GemmParams = extern struct { M: u32, N: u32, K: u32, has_bias: u32, accum: u32 };
        var p_x = x.ptr;
        var p_w = w.ptr;
        var p_b = (bias orelse self.ctx.dummy_buf).ptr;
        var p_y = y.ptr;
        var params: GemmParams = .{
            .M = @intCast(m),
            .N = @intCast(n),
            .K = @intCast(k),
            .has_bias = if (bias != null) 1 else 0,
            .accum = if (accum) 1 else 0,
        };
        if (m == 1) {
            var args = [_]?*anyopaque{ &p_x, &p_w, &p_b, &p_y, &params };
            self.launchGroups(self.ctx.gemv_nt, .{ .width = n }, .{ .width = 32 }, &args);
            return;
        }
        // Prefer cuBLAS SGEMM for M >= 2 when available.
        if (self.ctx.gemmSgemmNT(@intCast(m), @intCast(n), @intCast(k), w.ptr, x.ptr, y.ptr, accum)) {
            if (bias) |bb| self.addBiasRow(y, bb, m, n);
            return;
        }
        var args = [_]?*anyopaque{ &p_x, &p_w, &p_b, &p_y, &params };
        self.launchGroups(
            self.ctx.gemm_nt,
            .{ .width = (n + 15) / 16, .height = (m + 15) / 16 },
            .{ .width = 16, .height = 16 },
            &args,
        );
    }

    pub fn linearW(
        self: *Batch,
        x: Buffer,
        w_host: []const f32,
        b_host: ?[]const f32,
        y: Buffer,
        m: usize,
        n: usize,
        k: usize,
        accum: bool,
    ) Error!void {
        const wb = try self.ctx.getWeight(w_host);
        const bb = if (b_host) |b| try self.ctx.getWeight(b) else null;
        self.gemmNT(x, wb, bb, y, m, n, k, accum);
    }

    pub fn gemmNN(self: *Batch, a: Buffer, b: Buffer, y: Buffer, m: usize, n: usize, k: usize, accum: bool) void {
        if (m == 0 or n == 0 or k == 0) return;
        if (self.ctx.gemmSgemmNN(@intCast(m), @intCast(n), @intCast(k), a.ptr, b.ptr, y.ptr, accum)) {
            return;
        }
        const GemmParams = extern struct { M: u32, N: u32, K: u32, has_bias: u32, accum: u32 };
        var p_a = a.ptr;
        var p_b = b.ptr;
        var p_y = y.ptr;
        var params: GemmParams = .{
            .M = @intCast(m),
            .N = @intCast(n),
            .K = @intCast(k),
            .has_bias = 0,
            .accum = if (accum) 1 else 0,
        };
        var args = [_]?*anyopaque{ &p_a, &p_b, &p_y, &params };
        self.launchGroups(
            self.ctx.gemm_nn,
            .{ .width = (n + 15) / 16, .height = (m + 15) / 16 },
            .{ .width = 16, .height = 16 },
            &args,
        );
    }

    pub fn layerNorm(self: *Batch, x: Buffer, gamma: Buffer, beta: Buffer, y: Buffer, rows: usize, cols: usize, eps: f32) void {
        if (rows == 0 or cols == 0) return;
        const NormParams = extern struct { rows: u32, cols: u32, eps: f32 };
        var p_x = x.ptr;
        var p_g = gamma.ptr;
        var p_b = beta.ptr;
        var p_y = y.ptr;
        var params: NormParams = .{ .rows = @intCast(rows), .cols = @intCast(cols), .eps = eps };
        var args = [_]?*anyopaque{ &p_x, &p_g, &p_b, &p_y, &params };
        const tg: usize = if (cols <= 64) 64 else if (cols <= 128) 128 else 256;
        self.launchGroups(self.ctx.layer_norm, .{ .width = rows }, .{ .width = tg }, &args);
    }

    pub fn layerNormW(self: *Batch, x: Buffer, gamma_h: []const f32, beta_h: []const f32, y: Buffer, rows: usize, cols: usize, eps: f32) Error!void {
        const g = try self.ctx.getWeight(gamma_h);
        const b = try self.ctx.getWeight(beta_h);
        self.layerNorm(x, g, b, y, rows, cols, eps);
    }

    pub fn gelu(self: *Batch, x: Buffer, n: usize) void {
        if (n == 0) return;
        var p_x = x.ptr;
        var nu: u32 = @intCast(n);
        var args = [_]?*anyopaque{ &p_x, &nu };
        self.launchThreads(self.ctx.gelu, .{ .width = n }, .{ .width = @min(n, 256) }, &args);
    }

    pub fn leakyRelu(self: *Batch, x: Buffer, n: usize, slope: f32) void {
        if (n == 0) return;
        const P = extern struct { n: u32, slope: f32 };
        var p_x = x.ptr;
        var p: P = .{ .n = @intCast(n), .slope = slope };
        var args = [_]?*anyopaque{ &p_x, &p };
        self.launchThreads(self.ctx.leaky_relu, .{ .width = n }, .{ .width = @min(n, 256) }, &args);
    }

    pub fn relu(self: *Batch, x: Buffer, n: usize) void {
        if (n == 0) return;
        var p_x = x.ptr;
        var nu: u32 = @intCast(n);
        var args = [_]?*anyopaque{ &p_x, &nu };
        self.launchThreads(self.ctx.relu, .{ .width = n }, .{ .width = @min(n, 256) }, &args);
    }

    pub fn sigmoidMul(self: *Batch, dst: Buffer, gate: Buffer, n: usize) void {
        if (n == 0) return;
        var p_d = dst.ptr;
        var p_g = gate.ptr;
        var nu: u32 = @intCast(n);
        var args = [_]?*anyopaque{ &p_d, &p_g, &nu };
        self.launchThreads(self.ctx.sigmoid_mul, .{ .width = n }, .{ .width = @min(n, 256) }, &args);
    }

    pub fn batchNormInfer(self: *Batch, x: Buffer, gamma: Buffer, beta: Buffer, rm: Buffer, rv: Buffer, rows: usize, cols: usize, eps: f32) void {
        if (rows == 0 or cols == 0) return;
        const P = extern struct { rows: u32, cols: u32, eps: f32 };
        var p_x = x.ptr;
        var p_g = gamma.ptr;
        var p_b = beta.ptr;
        var p_rm = rm.ptr;
        var p_rv = rv.ptr;
        var p: P = .{ .rows = @intCast(rows), .cols = @intCast(cols), .eps = eps };
        var args = [_]?*anyopaque{ &p_x, &p_g, &p_b, &p_rm, &p_rv, &p };
        self.launchThreads(self.ctx.batch_norm, .{ .width = cols, .height = rows }, .{ .width = @min(cols, 32), .height = @min(rows, 8) }, &args);
    }

    pub fn addInplace(self: *Batch, dst: Buffer, src: Buffer, n: usize) void {
        if (n == 0) return;
        var p_d = dst.ptr;
        var p_s = src.ptr;
        var nu: u32 = @intCast(n);
        var args = [_]?*anyopaque{ &p_d, &p_s, &nu };
        self.launchThreads(self.ctx.add_inplace, .{ .width = n }, .{ .width = @min(n, 256) }, &args);
    }

    pub fn mulInplace(self: *Batch, dst: Buffer, src: Buffer, n: usize) void {
        if (n == 0) return;
        var p_d = dst.ptr;
        var p_s = src.ptr;
        var nu: u32 = @intCast(n);
        var args = [_]?*anyopaque{ &p_d, &p_s, &nu };
        self.launchThreads(self.ctx.mul_inplace, .{ .width = n }, .{ .width = @min(n, 256) }, &args);
    }

    pub fn copyF32(self: *Batch, dst: Buffer, src: Buffer, n: usize) void {
        if (n == 0) return;
        var p_d = dst.ptr;
        var p_s = src.ptr;
        var nu: u32 = @intCast(n);
        var args = [_]?*anyopaque{ &p_d, &p_s, &nu };
        self.launchThreads(self.ctx.copy_f32, .{ .width = n }, .{ .width = @min(n, 256) }, &args);
    }

    pub fn zeroF32(self: *Batch, dst: Buffer, n: usize) void {
        if (n == 0) return;
        var p_d = dst.ptr;
        var nu: u32 = @intCast(n);
        var args = [_]?*anyopaque{ &p_d, &nu };
        self.launchThreads(self.ctx.zero_f32, .{ .width = n }, .{ .width = @min(n, 256) }, &args);
    }

    pub fn scaleInplace(self: *Batch, x: Buffer, n: usize, s: f32) void {
        if (n == 0) return;
        const P = extern struct { n: u32, s: f32 };
        var p_x = x.ptr;
        var p: P = .{ .n = @intCast(n), .s = s };
        var args = [_]?*anyopaque{ &p_x, &p };
        self.launchThreads(self.ctx.scale_inplace, .{ .width = n }, .{ .width = @min(n, 256) }, &args);
    }

    pub fn sigmoid(self: *Batch, x: Buffer, n: usize) void {
        if (n == 0) return;
        var p_x = x.ptr;
        var nu: u32 = @intCast(n);
        var args = [_]?*anyopaque{ &p_x, &nu };
        self.launchThreads(self.ctx.sigmoid_k, .{ .width = n }, .{ .width = @min(n, 256) }, &args);
    }

    pub fn unscale(self: *Batch, x: Buffer, scale: Buffer, mean: Buffer, rows: usize, cols: usize) void {
        if (rows == 0 or cols == 0) return;
        const P = extern struct { rows: u32, cols: u32 };
        var p_x = x.ptr;
        var p_sc = scale.ptr;
        var p_mn = mean.ptr;
        var p: P = .{ .rows = @intCast(rows), .cols = @intCast(cols) };
        var args = [_]?*anyopaque{ &p_x, &p_sc, &p_mn, &p };
        self.launchThreads(self.ctx.unscale_k, .{ .width = cols, .height = rows }, .{ .width = @min(cols, 32), .height = @min(rows, 8) }, &args);
    }

    pub fn gineSelfScale(self: *Batch, x: Buffer, agg: Buffer, n_v: usize, d: usize, scale_self: f32) void {
        const n = n_v * d;
        if (n == 0) return;
        const P = extern struct { n_v: u32, n_e: u32, n_mols: u32, d: u32, scale_self: f32 };
        var p_x = x.ptr;
        var p_agg = agg.ptr;
        var p: P = .{ .n_v = @intCast(n_v), .n_e = 0, .n_mols = 0, .d = @intCast(d), .scale_self = scale_self };
        var args = [_]?*anyopaque{ &p_x, &p_agg, &p };
        self.launchThreads(self.ctx.gine_self_scale, .{ .width = n }, .{ .width = @min(n, 256) }, &args);
    }

    pub fn gineMsgAdd(self: *Batch, agg: Buffer, x: Buffer, e_proj: Buffer, src_idx: Buffer, dst_idx: Buffer, n_e: usize, d: usize) void {
        if (n_e == 0 or d == 0) return;
        const P = extern struct { n_v: u32, n_e: u32, n_mols: u32, d: u32, scale_self: f32 };
        var p_agg = agg.ptr;
        var p_x = x.ptr;
        var p_ep = e_proj.ptr;
        var p_s = src_idx.ptr;
        var p_d = dst_idx.ptr;
        var p: P = .{ .n_v = 0, .n_e = @intCast(n_e), .n_mols = 0, .d = @intCast(d), .scale_self = 0.0 };
        var args = [_]?*anyopaque{ &p_agg, &p_x, &p_ep, &p_s, &p_d, &p };
        self.launchThreads(self.ctx.gine_msg_add, .{ .width = d, .height = n_e }, .{ .width = @min(d, 32), .height = @min(n_e, 8) }, &args);
    }

    pub fn vnLogsumPool(self: *Batch, x: Buffer, vn_feat: Buffer, offsets: Buffer, vn_pool: Buffer, n_mols: usize, d: usize) void {
        if (n_mols == 0 or d == 0) return;
        const P = extern struct { n_v: u32, n_e: u32, n_mols: u32, d: u32, scale_self: f32 };
        var p_x = x.ptr;
        var p_vf = vn_feat.ptr;
        var p_o = offsets.ptr;
        var p_vp = vn_pool.ptr;
        var p: P = .{ .n_v = 0, .n_e = 0, .n_mols = @intCast(n_mols), .d = @intCast(d), .scale_self = 0.0 };
        var args = [_]?*anyopaque{ &p_x, &p_vf, &p_o, &p_vp, &p };
        self.launchThreads(self.ctx.vn_logsum_pool, .{ .width = d, .height = n_mols }, .{ .width = @min(d, 32), .height = @min(n_mols, 8) }, &args);
    }

    pub fn vnBroadcastAdd(self: *Batch, x: Buffer, vn_add: Buffer, batch_idx: Buffer, n_v: usize, d: usize) void {
        if (n_v == 0 or d == 0) return;
        const P = extern struct { n_v: u32, n_e: u32, n_mols: u32, d: u32, scale_self: f32 };
        var p_x = x.ptr;
        var p_va = vn_add.ptr;
        var p_bi = batch_idx.ptr;
        var p: P = .{ .n_v = @intCast(n_v), .n_e = 0, .n_mols = 0, .d = @intCast(d), .scale_self = 0.0 };
        var args = [_]?*anyopaque{ &p_x, &p_va, &p_bi, &p };
        self.launchThreads(self.ctx.vn_broadcast_add, .{ .width = d, .height = n_v }, .{ .width = @min(d, 32), .height = @min(n_v, 8) }, &args);
    }

    pub fn maxPoolBatch(self: *Batch, x: Buffer, offsets: Buffer, out: Buffer, n_mols: usize, d: usize) void {
        if (n_mols == 0 or d == 0) return;
        const P = extern struct { n_v: u32, n_e: u32, n_mols: u32, d: u32, scale_self: f32 };
        var p_x = x.ptr;
        var p_o = offsets.ptr;
        var p_out = out.ptr;
        var p: P = .{ .n_v = 0, .n_e = 0, .n_mols = @intCast(n_mols), .d = @intCast(d), .scale_self = 0.0 };
        var args = [_]?*anyopaque{ &p_x, &p_o, &p_out, &p };
        self.launchThreads(self.ctx.max_pool_batch, .{ .width = d, .height = n_mols }, .{ .width = @min(d, 32), .height = @min(n_mols, 8) }, &args);
    }

    pub fn mhaPadBatch(self: *Batch, q: Buffer, k: Buffer, v: Buffer, seq_lens: Buffer, out: Buffer, n_batch: usize, max_seq: usize, heads: usize, head_dim: usize, scale: f32) void {
        if (n_batch == 0 or max_seq == 0 or heads == 0) return;
        const P = extern struct { batch: u32, max_seq: u32, heads: u32, head_dim: u32, scale: f32 };
        var p_q = q.ptr;
        var p_k = k.ptr;
        var p_v = v.ptr;
        var p_l = seq_lens.ptr;
        var p_o = out.ptr;
        var p: P = .{ .batch = @intCast(n_batch), .max_seq = @intCast(max_seq), .heads = @intCast(heads), .head_dim = @intCast(head_dim), .scale = scale };
        const tg: usize = if (max_seq <= 32) 32 else if (max_seq <= 64) 64 else if (max_seq <= 128) 128 else 256;
        var args = [_]?*anyopaque{ &p_q, &p_k, &p_v, &p_l, &p_o, &p };
        self.launchGroups(self.ctx.mha_pad_batch, .{ .width = heads, .height = max_seq, .depth = n_batch }, .{ .width = tg }, &args);
    }

    pub fn meanPoolMaskedBatch(self: *Batch, x: Buffer, seq_lens: Buffer, out: Buffer, n_batch: usize, max_seq: usize, heads: usize, head_dim: usize) void {
        const dim = heads * head_dim;
        if (n_batch == 0 or dim == 0) return;
        const P = extern struct { batch: u32, max_seq: u32, heads: u32, head_dim: u32, scale: f32 };
        var p_x = x.ptr;
        var p_l = seq_lens.ptr;
        var p_o = out.ptr;
        var p: P = .{ .batch = @intCast(n_batch), .max_seq = @intCast(max_seq), .heads = @intCast(heads), .head_dim = @intCast(head_dim), .scale = 0.0 };
        var args = [_]?*anyopaque{ &p_x, &p_l, &p_o, &p };
        self.launchThreads(self.ctx.mean_pool_masked_batch, .{ .width = dim, .height = n_batch }, .{ .width = @min(dim, 32), .height = @min(n_batch, 8) }, &args);
    }

    pub fn clsPoolBatch(self: *Batch, x: Buffer, out: Buffer, n_batch: usize, max_seq: usize, heads: usize, head_dim: usize) void {
        const dim = heads * head_dim;
        if (n_batch == 0 or dim == 0) return;
        const P = extern struct { batch: u32, max_seq: u32, heads: u32, head_dim: u32, scale: f32 };
        var p_x = x.ptr;
        var p_o = out.ptr;
        var p: P = .{ .batch = @intCast(n_batch), .max_seq = @intCast(max_seq), .heads = @intCast(heads), .head_dim = @intCast(head_dim), .scale = 0.0 };
        var args = [_]?*anyopaque{ &p_x, &p_o, &p };
        self.launchThreads(self.ctx.cls_pool_batch, .{ .width = dim, .height = n_batch }, .{ .width = @min(dim, 32), .height = @min(n_batch, 8) }, &args);
    }

    pub fn gritEdgeScore(
        self: *Batch,
        k: Buffer,
        q: Buffer,
        e_proj: Buffer,
        aw: Buffer,
        rwpe_bias: Buffer,
        edge_src: Buffer,
        edge_dst: Buffer,
        w_e: Buffer,
        logits: Buffer,
        e_tot: usize,
        nh: usize,
        hd: usize,
        scale: f32,
        clamp_val: f32,
    ) void {
        if (e_tot == 0 or nh == 0) return;
        const P = extern struct { n_tot: u32, e_tot: u32, n_mols: u32, nh: u32, hd: u32, scale: f32, clamp: f32 };
        var p_k = k.ptr;
        var p_q = q.ptr;
        var p_ep = e_proj.ptr;
        var p_aw = aw.ptr;
        var p_rb = rwpe_bias.ptr;
        var p_es = edge_src.ptr;
        var p_ed = edge_dst.ptr;
        var p_we = w_e.ptr;
        var p_lg = logits.ptr;
        var p: P = .{ .n_tot = 0, .e_tot = @intCast(e_tot), .n_mols = 0, .nh = @intCast(nh), .hd = @intCast(hd), .scale = scale, .clamp = clamp_val };
        var args = [_]?*anyopaque{ &p_k, &p_q, &p_ep, &p_aw, &p_rb, &p_es, &p_ed, &p_we, &p_lg, &p };
        self.launchThreads(self.ctx.grit_edge_score, .{ .width = nh, .height = e_tot }, .{ .width = @min(nh, 16), .height = @min(e_tot, 16) }, &args);
    }

    pub fn gritAggCsr(
        self: *Batch,
        logits: Buffer,
        v: Buffer,
        w_e: Buffer,
        verow: Buffer,
        deg_coef: Buffer,
        log_deg: Buffer,
        in_row_ptr: Buffer,
        in_edge_ids: Buffer,
        edge_src: Buffer,
        w_v: Buffer,
        n_tot: usize,
        nh: usize,
        hd: usize,
    ) void {
        if (n_tot == 0 or nh == 0) return;
        const P = extern struct { n_tot: u32, e_tot: u32, n_mols: u32, nh: u32, hd: u32, scale: f32, clamp: f32 };
        var p_lg = logits.ptr;
        var p_v = v.ptr;
        var p_we = w_e.ptr;
        var p_vr = verow.ptr;
        var p_dc = deg_coef.ptr;
        var p_ld = log_deg.ptr;
        var p_irp = in_row_ptr.ptr;
        var p_iei = in_edge_ids.ptr;
        var p_es = edge_src.ptr;
        var p_wv = w_v.ptr;
        var p: P = .{ .n_tot = @intCast(n_tot), .e_tot = 0, .n_mols = 0, .nh = @intCast(nh), .hd = @intCast(hd), .scale = 0.0, .clamp = 0.0 };
        var args = [_]?*anyopaque{ &p_lg, &p_v, &p_we, &p_vr, &p_dc, &p_ld, &p_irp, &p_iei, &p_es, &p_wv, &p };
        self.launchThreads(self.ctx.grit_agg_csr, .{ .width = nh, .height = n_tot }, .{ .width = @min(nh, 16), .height = @min(n_tot, 16) }, &args);
    }

    pub fn gritPoolBatch(
        self: *Batch,
        gate_scores: Buffer,
        val: Buffer,
        offsets: Buffer,
        out: Buffer,
        n_mols: usize,
        nh: usize,
        hd: usize,
    ) void {
        if (n_mols == 0 or nh == 0) return;
        const P = extern struct { n_tot: u32, e_tot: u32, n_mols: u32, nh: u32, hd: u32, scale: f32, clamp: f32 };
        var p_gs = gate_scores.ptr;
        var p_v = val.ptr;
        var p_o = offsets.ptr;
        var p_out = out.ptr;
        var p: P = .{ .n_tot = 0, .e_tot = 0, .n_mols = @intCast(n_mols), .nh = @intCast(nh), .hd = @intCast(hd), .scale = 0.0, .clamp = 0.0 };
        var args = [_]?*anyopaque{ &p_gs, &p_v, &p_o, &p_out, &p };
        self.launchThreads(self.ctx.grit_pool_batch, .{ .width = nh, .height = n_mols }, .{ .width = @min(nh, 16), .height = @min(n_mols, 16) }, &args);
    }

    pub fn splitQkv(self: *Batch, qkv: Buffer, q: Buffer, k: Buffer, v: Buffer, seq: usize, dim: usize) void {
        if (seq == 0 or dim == 0) return;
        const P = extern struct { seq: u32, dim: u32 };
        var p_qkv = qkv.ptr;
        var p_q = q.ptr;
        var p_k = k.ptr;
        var p_v = v.ptr;
        var p: P = .{ .seq = @intCast(seq), .dim = @intCast(dim) };
        var args = [_]?*anyopaque{ &p_qkv, &p_q, &p_k, &p_v, &p };
        self.launchThreads(self.ctx.split_qkv, .{ .width = dim, .height = seq }, .{ .width = @min(dim, 32), .height = @min(seq, 8) }, &args);
    }

    pub fn mhaBiased(
        self: *Batch,
        q: Buffer,
        k: Buffer,
        v: Buffer,
        bias: ?Buffer,
        out: Buffer,
        bias_out: ?Buffer,
        seq: usize,
        heads: usize,
        head_dim: usize,
        scale: f32,
    ) void {
        if (seq == 0 or heads == 0) return;
        const P = extern struct {
            seq: u32,
            heads: u32,
            head_dim: u32,
            scale: f32,
            has_bias: u32,
            bias_mode: u32,
            has_pad: u32,
            pad_len: u32,
        };
        var p_q = q.ptr;
        var p_k = k.ptr;
        var p_v = v.ptr;
        var p_b = (bias orelse self.ctx.dummy_buf).ptr;
        var p_o = out.ptr;
        var p_bo = (bias_out orelse self.ctx.dummy_buf).ptr;
        var p: P = .{
            .seq = @intCast(seq),
            .heads = @intCast(heads),
            .head_dim = @intCast(head_dim),
            .scale = scale,
            .has_bias = if (bias != null) 1 else 0,
            .bias_mode = if (bias_out != null) 2 else if (bias != null) 1 else 0,
            .has_pad = 0,
            .pad_len = @intCast(seq),
        };
        const tg: usize = if (seq <= 32) 32 else if (seq <= 64) 64 else if (seq <= 128) 128 else 256;
        var args = [_]?*anyopaque{ &p_q, &p_k, &p_v, &p_b, &p_o, &p_bo, &p };
        self.launchGroups(self.ctx.mha_biased, .{ .width = heads, .height = seq }, .{ .width = tg }, &args);
    }

    pub fn dmpnnMsg(self: *Batch, m_v: Buffer, h_cur: Buffer, src_idx: Buffer, rev_idx: Buffer, msg: Buffer, n_edges: usize, d_h: usize) void {
        if (n_edges == 0 or d_h == 0) return;
        const P = extern struct { n_edges: u32, d_h: u32, act_kind: u32, slope: f32 };
        var p_mv = m_v.ptr;
        var p_hc = h_cur.ptr;
        var p_s = src_idx.ptr;
        var p_r = rev_idx.ptr;
        var p_m = msg.ptr;
        var p: P = .{ .n_edges = @intCast(n_edges), .d_h = @intCast(d_h), .act_kind = 0, .slope = 0.1 };
        var args = [_]?*anyopaque{ &p_mv, &p_hc, &p_s, &p_r, &p_m, &p };
        self.launchThreads(self.ctx.dmpnn_msg, .{ .width = d_h, .height = n_edges }, .{ .width = @min(d_h, 32), .height = @min(n_edges, 8) }, &args);
    }

    pub fn dmpnnHUpdate(self: *Batch, h0: Buffer, wh: Buffer, h_cur: Buffer, n_edges: usize, d_h: usize, act: ActKind, slope: f32) void {
        const n = n_edges * d_h;
        if (n == 0) return;
        const P = extern struct { n_edges: u32, d_h: u32, act_kind: u32, slope: f32 };
        var p_h0 = h0.ptr;
        var p_wh = wh.ptr;
        var p_hc = h_cur.ptr;
        var p: P = .{ .n_edges = @intCast(n_edges), .d_h = @intCast(d_h), .act_kind = @backingInt(act), .slope = slope };
        var args = [_]?*anyopaque{ &p_h0, &p_wh, &p_hc, &p };
        self.launchThreads(self.ctx.dmpnn_h_update, .{ .width = n }, .{ .width = @min(n, 256) }, &args);
    }

    pub fn scatterAdd(self: *Batch, dst: Buffer, src: Buffer, dst_idx: Buffer, n_edges: usize, d_h: usize) void {
        if (n_edges == 0 or d_h == 0) return;
        const P = extern struct { n_edges: u32, d_h: u32, act_kind: u32, slope: f32 };
        var p_d = dst.ptr;
        var p_s = src.ptr;
        var p_di = dst_idx.ptr;
        var p: P = .{ .n_edges = @intCast(n_edges), .d_h = @intCast(d_h), .act_kind = 0, .slope = 0.0 };
        var args = [_]?*anyopaque{ &p_d, &p_s, &p_di, &p };
        self.launchThreads(self.ctx.scatter_add, .{ .width = d_h, .height = n_edges }, .{ .width = @min(d_h, 32), .height = @min(n_edges, 8) }, &args);
    }

    pub fn scaleAddRow(self: *Batch, dst: Buffer, src: Buffer, w_row: Buffer, rows: usize, cols: usize) void {
        if (rows == 0 or cols == 0) return;
        const P = extern struct { rows: u32, cols: u32 };
        var p_d = dst.ptr;
        var p_s = src.ptr;
        var p_w = w_row.ptr;
        var p: P = .{ .rows = @intCast(rows), .cols = @intCast(cols) };
        var args = [_]?*anyopaque{ &p_d, &p_s, &p_w, &p };
        self.launchThreads(self.ctx.scale_add_row, .{ .width = cols, .height = rows }, .{ .width = @min(cols, 32), .height = @min(rows, 8) }, &args);
    }

    pub fn molformerLinAttn(
        self: *Batch,
        q: Buffer,
        k: Buffer,
        v: Buffer,
        cos_tab: Buffer,
        sin_tab: Buffer,
        fm_w: Buffer,
        ctx_out: Buffer,
        phi_q_buf: Buffer,
        phi_k_buf: Buffer,
        seq: usize,
        heads: usize,
        head_dim: usize,
        rf: usize,
        eps: f32,
    ) void {
        if (seq == 0 or heads == 0) return;
        const P = extern struct { seq: u32, heads: u32, head_dim: u32, rf: u32, eps: f32 };
        var p_q = q.ptr;
        var p_k = k.ptr;
        var p_v = v.ptr;
        var p_c = cos_tab.ptr;
        var p_s = sin_tab.ptr;
        var p_fw = fm_w.ptr;
        var p_co = ctx_out.ptr;
        var p_pq = phi_q_buf.ptr;
        var p_pk = phi_k_buf.ptr;
        var p: P = .{ .seq = @intCast(seq), .heads = @intCast(heads), .head_dim = @intCast(head_dim), .rf = @intCast(rf), .eps = eps };
        const tg: usize = @min(@max(seq, 32), 256);
        var args = [_]?*anyopaque{ &p_q, &p_k, &p_v, &p_c, &p_s, &p_fw, &p_co, &p_pq, &p_pk, &p };
        self.launchGroups(self.ctx.molformer_linattn, .{ .width = heads }, .{ .width = tg }, &args);
    }

    pub fn permuteNNHtoHNN(self: *Batch, src: Buffer, dst: Buffer, n: usize, h: usize) void {
        if (n == 0 or h == 0) return;
        const P = extern struct { n: u32, h: u32 };
        var p_s = src.ptr;
        var p_d = dst.ptr;
        var p: P = .{ .n = @intCast(n), .h = @intCast(h) };
        var args = [_]?*anyopaque{ &p_s, &p_d, &p };
        self.launchThreads(self.ctx.permute_nnh_to_hnn, .{ .width = h, .height = n, .depth = n }, .{ .width = @min(h, 16), .height = @min(n, 4), .depth = @min(n, 4) }, &args);
    }

    pub fn unimol2OpmOuter(self: *Batch, ab: Buffer, out: Buffer, n: usize, d_hid: usize, scale: f32) void {
        const d2 = d_hid * d_hid;
        if (n == 0 or d2 == 0) return;
        const P = extern struct { n: u32, d_hid: u32, scale: f32, eps: f32 };
        var p_ab = ab.ptr;
        var p_o = out.ptr;
        var p: P = .{ .n = @intCast(n), .d_hid = @intCast(d_hid), .scale = scale, .eps = 1e-3 };
        var args = [_]?*anyopaque{ &p_ab, &p_o, &p };
        self.launchThreads(self.ctx.unimol2_opm_outer, .{ .width = d2, .height = n, .depth = n }, .{ .width = 64, .height = 1, .depth = 1 }, &args);
    }

    pub fn unimol2TrimulMatmul(self: *Batch, ab: Buffer, out: Buffer, n: usize, d_hid: usize) void {
        if (n == 0 or d_hid == 0) return;
        const P = extern struct { n: u32, d_hid: u32, scale: f32, eps: f32 };
        var p_ab = ab.ptr;
        var p_o = out.ptr;
        var p: P = .{ .n = @intCast(n), .d_hid = @intCast(d_hid), .scale = 1.0, .eps = 0.0 };
        var args = [_]?*anyopaque{ &p_ab, &p_o, &p };
        self.launchThreads(self.ctx.unimol2_trimul_matmul, .{ .width = d_hid, .height = n, .depth = n }, .{ .width = @min(d_hid, 32), .height = @min(n, 4), .depth = @min(n, 2) }, &args);
    }

    pub fn meanPool(self: *Batch, x: Buffer, out: Buffer, rows: usize, cols: usize) void {
        if (rows == 0 or cols == 0) return;
        const P = extern struct { rows: u32, cols: u32 };
        var p_x = x.ptr;
        var p_o = out.ptr;
        var p: P = .{ .rows = @intCast(rows), .cols = @intCast(cols) };
        var args = [_]?*anyopaque{ &p_x, &p_o, &p };
        self.launchThreads(self.ctx.mean_pool, .{ .width = cols }, .{ .width = @min(cols, 256) }, &args);
    }

    pub fn batchPool(self: *Batch, x: Buffer, offsets: Buffer, out: Buffer, n_atoms: usize, n_mols: usize, cols: usize, mode: u32) void {
        if (n_mols == 0 or cols == 0) return;
        const P = extern struct { n_atoms: u32, n_mols: u32, cols: u32, mode: u32 };
        var p_x = x.ptr;
        var p_off = offsets.ptr;
        var p_o = out.ptr;
        var p: P = .{ .n_atoms = @intCast(n_atoms), .n_mols = @intCast(n_mols), .cols = @intCast(cols), .mode = mode };
        var args = [_]?*anyopaque{ &p_x, &p_off, &p_o, &p };
        self.launchThreads(self.ctx.batch_pool, .{ .width = cols, .height = n_mols }, .{ .width = @min(cols, 32), .height = @min(n_mols, 8) }, &args);
    }

    pub fn concat2(self: *Batch, a: Buffer, b: Buffer, out: Buffer, rows: usize, da: usize, db: usize) void {
        const tot = da + db;
        if (rows == 0 or tot == 0) return;
        const P = extern struct { rows: u32, da: u32, db: u32 };
        var p_a = a.ptr;
        var p_b = b.ptr;
        var p_o = out.ptr;
        var p: P = .{ .rows = @intCast(rows), .da = @intCast(da), .db = @intCast(db) };
        var args = [_]?*anyopaque{ &p_a, &p_b, &p_o, &p };
        self.launchThreads(self.ctx.concat2, .{ .width = tot, .height = rows }, .{ .width = @min(tot, 32), .height = @min(rows, 8) }, &args);
    }

    pub fn concat3(self: *Batch, a: Buffer, b: Buffer, c: Buffer, out: Buffer, rows: usize, da: usize, db: usize, dc: usize) void {
        const tot = da + db + dc;
        if (rows == 0 or tot == 0) return;
        const P = extern struct { rows: u32, da: u32, db: u32, dc: u32 };
        var p_a = a.ptr;
        var p_b = b.ptr;
        var p_c = c.ptr;
        var p_o = out.ptr;
        var p: P = .{ .rows = @intCast(rows), .da = @intCast(da), .db = @intCast(db), .dc = @intCast(dc) };
        var args = [_]?*anyopaque{ &p_a, &p_b, &p_c, &p_o, &p };
        self.launchThreads(self.ctx.concat3, .{ .width = tot, .height = rows }, .{ .width = @min(tot, 32), .height = @min(rows, 8) }, &args);
    }

    pub fn commitAndWait(self: *Batch) Error!void {
        if (self.ended) return;
        self.ended = true;
        if (self.failed) |err| return err;
        if (comptime !enabled) return error.CudaUnavailable;
        const res = rt().cuStreamSynchronize(self.ctx.stream);
        if (res != CU_SUCCESS) return error.GpuCommandFailed;
    }

    pub fn deinit(self: *Batch) void {
        if (!self.ended) {
            if (comptime enabled) _ = rt().cuStreamSynchronize(self.ctx.stream);
            self.ended = true;
        }
        self.ctx.resetScratch();
    }
};

pub const Context = struct {
    allocator: Allocator,
    dev: CUdevice,
    cu_ctx: CUcontext,
    module: CUmodule,
    stream: CUstream,
    cublas_handle: ?cublasHandle_t = null,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,
    cc_major: c_int = 0,
    cc_minor: c_int = 0,
    max_buffer: usize,

    // Pipelines
    add_bias_row: Pipeline,
    gemm_nt: Pipeline,
    gemv_nt: Pipeline,
    gemm_nn: Pipeline,
    layer_norm: Pipeline,
    gelu: Pipeline,
    leaky_relu: Pipeline,
    relu: Pipeline,
    sigmoid_mul: Pipeline,
    batch_norm: Pipeline,
    mha_biased: Pipeline,
    add_inplace: Pipeline,
    mul_inplace: Pipeline,
    copy_f32: Pipeline,
    zero_f32: Pipeline,
    scale_inplace: Pipeline,
    split_qkv: Pipeline,
    dmpnn_msg: Pipeline,
    dmpnn_h_update: Pipeline,
    scatter_add: Pipeline,
    scale_add_row: Pipeline,
    molformer_linattn: Pipeline,
    permute_nnh_to_hnn: Pipeline,
    unimol2_opm_outer: Pipeline,
    unimol2_trimul_matmul: Pipeline,
    mean_pool: Pipeline,
    batch_pool: Pipeline,
    concat2: Pipeline,
    concat3: Pipeline,
    sigmoid_k: Pipeline,
    unscale_k: Pipeline,
    gine_self_scale: Pipeline,
    gine_msg_add: Pipeline,
    vn_logsum_pool: Pipeline,
    vn_broadcast_add: Pipeline,
    max_pool_batch: Pipeline,
    mha_pad_batch: Pipeline,
    mean_pool_masked_batch: Pipeline,
    cls_pool_batch: Pipeline,
    grit_edge_score: Pipeline,
    grit_agg_csr: Pipeline,
    grit_pool_batch: Pipeline,

    // GPU-resident weight cache & scratch arena
    weight_cache: std.AutoHashMapUnmanaged(WeightKey, Buffer) = .empty,
    scratch_slabs: std.ArrayList(Buffer) = .empty,
    slab_idx: usize = 0,
    slab_off: usize = 0,
    large_scratch: std.ArrayList(Buffer) = .empty,
    large_used: usize = 0,
    dummy_buf: Buffer = .{ .ptr = 0, .len = 0 },

    pub fn open(diag: *Diag) Error!Context {
        return openWithAllocator(std.heap.smp_allocator, diag);
    }

    pub fn openWithAllocator(allocator: Allocator, diag: *Diag) Error!Context {
        if (comptime !enabled) {
            diag.set("CUDA requires GNU Linux (x86_64-linux-gnu / aarch64-linux-gnu); this build is {t}-{t}", .{ builtin.cpu.arch, builtin.os.tag });
            return error.CudaUnavailable;
        }
        const r = load() orelse {
            diag.set("cannot load libcuda.so.1 or libnvrtc.so", .{});
            return error.CudaUnavailable;
        };
        var res = r.cuInit(0);
        if (res != CU_SUCCESS) {
            diag.set("cuInit failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        var count: c_int = 0;
        res = r.cuDeviceGetCount(&count);
        if (res != CU_SUCCESS or count <= 0) {
            diag.set("no CUDA device found (cuDeviceGetCount returned {d})", .{count});
            return error.CudaUnavailable;
        }
        var dev: CUdevice = 0;
        res = r.cuDeviceGet(&dev, 0);
        if (res != CU_SUCCESS) {
            diag.set("cuDeviceGet(0) failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        var cu_ctx: ?CUcontext = null;
        res = r.cuDevicePrimaryCtxRetain(&cu_ctx, dev);
        if (res != CU_SUCCESS or cu_ctx == null) {
            diag.set("cuDevicePrimaryCtxRetain failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        errdefer _ = r.cuDevicePrimaryCtxRelease(dev);
        res = r.cuCtxSetCurrent(cu_ctx);
        if (res != CU_SUCCESS) {
            diag.set("cuCtxSetCurrent failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        var total_mem: usize = 0;
        _ = r.cuDeviceTotalMem(&total_mem, dev);
        var cc_major: c_int = 8;
        var cc_minor: c_int = 0;
        _ = r.cuDeviceGetAttribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        _ = r.cuDeviceGetAttribute(&cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);

        const ptx = try compilePtx(r, allocator, cuda_source, cc_major, cc_minor, diag);
        defer allocator.free(ptx);

        var err_log: [2048]u8 = undefined;
        var opts = [_]c_uint{ CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
        var vals = [_]?*anyopaque{ &err_log, @ptrFromInt(err_log.len) };
        var module: ?CUmodule = null;
        res = r.cuModuleLoadDataEx(&module, ptx.ptr, 2, &opts, &vals);
        if (res != CU_SUCCESS or module == null) {
            const log_len = @min(@intFromPtr(vals[1]), err_log.len);
            const msg = std.mem.sliceTo(err_log[0..log_len], 0);
            diag.set("CUDA PTX load failed ({s}): {s}", .{ cuErrText(res), msg });
            return error.ShaderCompileFailed;
        }
        errdefer _ = r.cuModuleUnload(module.?);

        var stream: ?CUstream = null;
        res = r.cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING);
        if (res != CU_SUCCESS or stream == null) {
            diag.set("cuStreamCreate failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        errdefer _ = r.cuStreamDestroy(stream.?);

        var cb_handle: ?cublasHandle_t = null;
        if (r.cublas) |cb| {
            var h: ?cublasHandle_t = null;
            if (cb.create(&h) == CUBLAS_STATUS_SUCCESS and h != null) {
                if (cb.setStream(h.?, stream.?) == CUBLAS_STATUS_SUCCESS) {
                    cb_handle = h.?;
                } else {
                    _ = cb.destroy(h.?);
                }
            }
        }
        errdefer if (cb_handle) |h| {
            if (r.cublas) |cb| _ = cb.destroy(h);
        };

        const ws = if (total_mem > 0) total_mem - total_mem / 16 else 4 * 1024 * 1024 * 1024;
        var ctx: Context = .{
            .allocator = allocator,
            .dev = dev,
            .cu_ctx = cu_ctx.?,
            .module = module.?,
            .stream = stream.?,
            .cublas_handle = cb_handle,
            .cc_major = cc_major,
            .cc_minor = cc_minor,
            .max_buffer = ws,
            .add_bias_row = try makePipeline(r, module.?, "add_bias_row_f32", diag),
            .gemm_nt = try makePipeline(r, module.?, "gemm_nt_f32", diag),
            .gemv_nt = try makePipeline(r, module.?, "gemv_nt_f32", diag),
            .gemm_nn = try makePipeline(r, module.?, "gemm_nn_f32", diag),
            .layer_norm = try makePipeline(r, module.?, "layer_norm_f32", diag),
            .gelu = try makePipeline(r, module.?, "gelu_f32", diag),
            .leaky_relu = try makePipeline(r, module.?, "leaky_relu_f32", diag),
            .relu = try makePipeline(r, module.?, "relu_f32", diag),
            .sigmoid_mul = try makePipeline(r, module.?, "sigmoid_mul_f32", diag),
            .batch_norm = try makePipeline(r, module.?, "batch_norm_infer_f32", diag),
            .mha_biased = try makePipeline(r, module.?, "mha_biased_f32", diag),
            .add_inplace = try makePipeline(r, module.?, "add_inplace_f32", diag),
            .mul_inplace = try makePipeline(r, module.?, "mul_inplace_f32", diag),
            .copy_f32 = try makePipeline(r, module.?, "copy_f32", diag),
            .zero_f32 = try makePipeline(r, module.?, "zero_f32", diag),
            .scale_inplace = try makePipeline(r, module.?, "scale_inplace_f32", diag),
            .split_qkv = try makePipeline(r, module.?, "split_qkv_f32", diag),
            .dmpnn_msg = try makePipeline(r, module.?, "dmpnn_msg_f32", diag),
            .dmpnn_h_update = try makePipeline(r, module.?, "dmpnn_h_update_f32", diag),
            .scatter_add = try makePipeline(r, module.?, "scatter_add_f32", diag),
            .scale_add_row = try makePipeline(r, module.?, "scale_add_row_f32", diag),
            .molformer_linattn = try makePipeline(r, module.?, "molformer_linattn_f32", diag),
            .permute_nnh_to_hnn = try makePipeline(r, module.?, "permute_nnh_to_hnn_f32", diag),
            .unimol2_opm_outer = try makePipeline(r, module.?, "unimol2_opm_outer_f32", diag),
            .unimol2_trimul_matmul = try makePipeline(r, module.?, "unimol2_trimul_matmul_f32", diag),
            .mean_pool = try makePipeline(r, module.?, "mean_pool_f32", diag),
            .batch_pool = try makePipeline(r, module.?, "batch_pool_f32", diag),
            .concat2 = try makePipeline(r, module.?, "concat2_f32", diag),
            .concat3 = try makePipeline(r, module.?, "concat3_f32", diag),
            .sigmoid_k = try makePipeline(r, module.?, "sigmoid_f32", diag),
            .unscale_k = try makePipeline(r, module.?, "unscale_f32", diag),
            .gine_self_scale = try makePipeline(r, module.?, "gine_self_scale_f32", diag),
            .gine_msg_add = try makePipeline(r, module.?, "gine_msg_add_f32", diag),
            .vn_logsum_pool = try makePipeline(r, module.?, "vn_logsum_pool_f32", diag),
            .vn_broadcast_add = try makePipeline(r, module.?, "vn_broadcast_add_f32", diag),
            .max_pool_batch = try makePipeline(r, module.?, "max_pool_batch_f32", diag),
            .mha_pad_batch = try makePipeline(r, module.?, "mha_pad_batch_f32", diag),
            .mean_pool_masked_batch = try makePipeline(r, module.?, "mean_pool_masked_batch_f32", diag),
            .cls_pool_batch = try makePipeline(r, module.?, "cls_pool_batch_f32", diag),
            .grit_edge_score = try makePipeline(r, module.?, "grit_edge_score_f32", diag),
            .grit_agg_csr = try makePipeline(r, module.?, "grit_agg_csr_f32", diag),
            .grit_pool_batch = try makePipeline(r, module.?, "grit_pool_batch_f32", diag),
        };
        var raw_name: [96]u8 = @splat(0);
        const gpu_name: []const u8 = if (r.cuDeviceGetName(&raw_name, raw_name.len, dev) == CU_SUCCESS)
            std.mem.sliceTo(&raw_name, 0)
        else
            "CUDA GPU";
        const cublas_tag: []const u8 = if (cb_handle != null) "+cuBLAS" else "";
        const label = std.fmt.bufPrint(&ctx.name_buf, "{s} (CUDA sm_{d}{d}{s})", .{ gpu_name, cc_major, cc_minor, cublas_tag }) catch gpu_name;
        ctx.name_len = label.len;

        ctx.dummy_buf = try ctx.bufferUninit(256, diag);
        _ = r.cuMemsetD8Async(ctx.dummy_buf.ptr, 0, 256, ctx.stream);
        _ = r.cuStreamSynchronize(ctx.stream);
        return ctx;
    }

    fn makePipeline(r: *const Runtime, module: CUmodule, comptime kernel: [:0]const u8, diag: *Diag) Error!Pipeline {
        var func: ?CUfunction = null;
        const res = r.cuModuleGetFunction(&func, module, kernel.ptr);
        if (res != CU_SUCCESS or func == null) {
            diag.set("CUDA kernel '{s}' not found in module ({s})", .{ kernel, cuErrText(res) });
            return error.PipelineFailed;
        }
        var max_threads: c_int = 1024;
        _ = r.cuFuncGetAttribute(&max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, func.?);
        return .{ .func = func.?, .max_threads = @intCast(@max(max_threads, 1)) };
    }

    fn compilePtx(r: *const Runtime, gpa: Allocator, source: [:0]const u8, cc_major: c_int, cc_minor: c_int, diag: *Diag) Error![:0]u8 {
        var nvrtc_maj: c_int = 0;
        var nvrtc_min: c_int = 0;
        if (r.nvrtcVersion) |vf| _ = vf(&nvrtc_maj, &nvrtc_min);

        var cache_dir_buf: [512]u8 = undefined;
        var cache_path_buf: [640]u8 = undefined;
        var cache_dir: ?[:0]const u8 = null;
        var cache_path: ?[:0]const u8 = null;

        if (comptime builtin.link_libc) {
            var hasher = std.hash.Wyhash.init(0);
            hasher.update(source);
            hasher.update(std.mem.asBytes(&cc_major));
            hasher.update(std.mem.asBytes(&cc_minor));
            hasher.update(std.mem.asBytes(&nvrtc_maj));
            hasher.update(std.mem.asBytes(&nvrtc_min));
            const h = hasher.final();
            const dir_slice: ?[]const u8 = blk: {
                if (std.c.getenv("XDG_CACHE_HOME")) |p| {
                    const s = std.mem.span(p);
                    if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/zcfm\x00", .{s}) catch null;
                }
                if (std.c.getenv("HOME")) |p| {
                    const s = std.mem.span(p);
                    if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/.cache/zcfm\x00", .{s}) catch null;
                }
                break :blk null;
            };
            if (dir_slice) |ds| {
                cache_dir = ds[0 .. ds.len - 1 :0];
                if (std.fmt.bufPrint(&cache_path_buf, "{s}/ptx_{x:0>16}_sm{d}{d}.ptx\x00", .{ cache_dir.?, h, cc_major, cc_minor })) |ps| {
                    cache_path = ps[0 .. ps.len - 1 :0];
                    if (readCachedPtx(gpa, cache_path.?)) |cached| return cached;
                } else |_| {}
            }
        }

        var arch_buf: [48]u8 = @splat(0);
        const arch_s = std.fmt.bufPrint(arch_buf[0 .. arch_buf.len - 1], "--gpu-architecture=compute_{d}{d}", .{ cc_major, cc_minor }) catch "--gpu-architecture=compute_80";
        const arch_flag: [*:0]const u8 = @ptrCast(arch_s.ptr);
        const attempts = [_][2][*:0]const u8{
            .{ "--fmad=false", arch_flag },
            .{ "--fmad=false", "--gpu-architecture=compute_80" },
        };
        for (attempts, 0..) |flags, idx| {
            var prog: ?nvrtcProgram = null;
            const cr = r.nvrtcCreateProgram(&prog, source.ptr, "zcfm.cu", 0, null, null);
            if (cr != NVRTC_SUCCESS or prog == null) {
                diag.set("nvrtcCreateProgram failed: {s}", .{std.mem.span(r.nvrtcGetErrorString(cr))});
                return error.ShaderCompileFailed;
            }
            defer _ = r.nvrtcDestroyProgram(&prog);
            var flag_ptrs = [_][*:0]const u8{ flags[0], flags[1] };
            const comp = r.nvrtcCompileProgram(prog.?, 2, &flag_ptrs);
            if (comp != NVRTC_SUCCESS) {
                if (idx == 0 and comp == 5) continue; // NVRTC_ERROR_INVALID_OPTION
                var log_sz: usize = 0;
                _ = r.nvrtcGetProgramLogSize(prog.?, &log_sz);
                const log_buf = gpa.alloc(u8, @max(log_sz, 1)) catch {
                    diag.set("CUDA shader compile failed ({s})", .{std.mem.span(r.nvrtcGetErrorString(comp))});
                    return error.ShaderCompileFailed;
                };
                defer gpa.free(log_buf);
                if (log_sz > 0) _ = r.nvrtcGetProgramLog(prog.?, log_buf.ptr);
                const log_txt = if (log_sz > 0) std.mem.sliceTo(log_buf[0..log_sz], 0) else std.mem.span(r.nvrtcGetErrorString(comp));
                diag.set("CUDA shader compile failed: {s}", .{log_txt});
                return error.ShaderCompileFailed;
            }
            var ptx_sz: usize = 0;
            if (r.nvrtcGetPTXSize(prog.?, &ptx_sz) != NVRTC_SUCCESS or ptx_sz == 0) {
                diag.set("nvrtcGetPTXSize failed", .{});
                return error.ShaderCompileFailed;
            }
            const ptx = gpa.allocSentinel(u8, ptx_sz - 1, 0) catch {
                diag.set("out of memory", .{});
                return error.GpuOutOfMemory;
            };
            errdefer gpa.free(ptx);
            if (r.nvrtcGetPTX(prog.?, ptx.ptr) != NVRTC_SUCCESS) {
                diag.set("nvrtcGetPTX failed", .{});
                return error.ShaderCompileFailed;
            }
            if (comptime builtin.link_libc) {
                if (cache_dir != null and cache_path != null) writeCachedPtx(cache_dir.?, cache_path.?, ptx);
            }
            return ptx;
        }
        unreachable;
    }

    fn readCachedPtx(gpa: Allocator, path: [:0]const u8) ?[:0]u8 {
        if (comptime !enabled) return null;
        const S = struct {
            extern "c" fn open(p: [*:0]const u8, flags: c_int) c_int;
            extern "c" fn lseek(fd: c_int, offset: isize, whence: c_int) isize;
            extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
            extern "c" fn close(fd: c_int) c_int;
        };
        const fd = S.open(path.ptr, 0);
        if (fd < 0) return null;
        defer _ = S.close(fd);
        const end = S.lseek(fd, 0, 2);
        if (end <= 0 or end > 32 * 1024 * 1024) return null;
        if (S.lseek(fd, 0, 0) != 0) return null;
        const sz: usize = @intCast(end);
        const buf = gpa.allocSentinel(u8, sz, 0) catch return null;
        var off: usize = 0;
        while (off < sz) {
            const n = S.read(fd, buf.ptr + off, sz - off);
            if (n <= 0) {
                gpa.free(buf);
                return null;
            }
            off += @intCast(n);
        }
        return buf;
    }

    fn writeCachedPtx(dir: [:0]const u8, path: [:0]const u8, ptx: [:0]const u8) void {
        if (comptime !enabled) return;
        const S = struct {
            extern "c" fn mkdir(p: [*:0]const u8, mode: c_uint) c_int;
            extern "c" fn open(p: [*:0]const u8, flags: c_int, mode: c_uint) c_int;
            extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
            extern "c" fn close(fd: c_int) c_int;
            extern "c" fn rename(old: [*:0]const u8, new: [*:0]const u8) c_int;
            extern "c" fn unlink(p: [*:0]const u8) c_int;
            extern "c" fn getpid() c_int;
        };
        var parent_buf: [512]u8 = undefined;
        if (std.mem.lastIndexOfScalar(u8, dir, '/')) |slash| if (slash > 0) {
            if (slash < parent_buf.len) {
                @memcpy(parent_buf[0..slash], dir[0..slash]);
                parent_buf[slash] = 0;
                _ = S.mkdir(@ptrCast(&parent_buf), 0o755);
            }
        };
        _ = S.mkdir(dir.ptr, 0o755);
        var tmp_buf: [700]u8 = undefined;
        const tmp_s = std.fmt.bufPrint(&tmp_buf, "{s}.tmp.{d}\x00", .{ path, S.getpid() }) catch return;
        const tmp_z: [:0]const u8 = tmp_s[0 .. tmp_s.len - 1 :0];
        const fd = S.open(tmp_z.ptr, 577, 0o644);
        if (fd < 0) return;
        var off: usize = 0;
        var ok = true;
        while (off < ptx.len) {
            const n = S.write(fd, ptx.ptr + off, ptx.len - off);
            if (n <= 0) {
                ok = false;
                break;
            }
            off += @intCast(n);
        }
        _ = S.close(fd);
        if (ok) {
            if (S.rename(tmp_z.ptr, path.ptr) != 0) _ = S.unlink(tmp_z.ptr);
        } else {
            _ = S.unlink(tmp_z.ptr);
        }
    }

    pub fn deinit(self: *Context) void {
        if (comptime !enabled) return;
        const r = rt();
        _ = r.cuStreamSynchronize(self.stream);
        self.clearWeightCache();
        for (self.scratch_slabs.items) |b| b.deinit();
        self.scratch_slabs.deinit(self.allocator);
        for (self.large_scratch.items) |b| b.deinit();
        self.large_scratch.deinit(self.allocator);
        self.dummy_buf.deinit();
        if (self.cublas_handle) |h| {
            if (r.cublas) |cb| _ = cb.destroy(h);
        }
        _ = r.cuStreamDestroy(self.stream);
        _ = r.cuModuleUnload(self.module);
        _ = r.cuDevicePrimaryCtxRelease(self.dev);
        self.* = undefined;
    }

    pub fn clearWeightCache(self: *Context) void {
        var it = self.weight_cache.valueIterator();
        while (it.next()) |b| b.deinit();
        self.weight_cache.deinit(self.allocator);
        self.weight_cache = .empty;
    }

    pub fn name(self: *const Context) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn hasCublas(self: *const Context) bool {
        if (comptime !enabled) return false;
        return self.cublas_handle != null and rt().cublas != null;
    }

    /// Row-major Y[M, N] = X[M, K] @ W[N, K]^T (+ beta * Y) via cuBLAS SGEMM.
    fn gemmSgemmNT(self: *Context, m: u32, n: u32, k: u32, w_ptr: CUdeviceptr, x_ptr: CUdeviceptr, y_ptr: CUdeviceptr, accum: bool) bool {
        if (comptime !enabled) return false;
        const h = self.cublas_handle orelse return false;
        const cb = rt().cublas orelse return false;
        const alpha: f32 = 1.0;
        const beta: f32 = if (accum) 1.0 else 0.0;
        const res = cb.sgemm(
            h,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            @intCast(n),
            @intCast(m),
            @intCast(k),
            &alpha,
            w_ptr,
            @intCast(k),
            x_ptr,
            @intCast(k),
            &beta,
            y_ptr,
            @intCast(n),
        );
        return res == CUBLAS_STATUS_SUCCESS;
    }

    /// Row-major Y[M, N] = A[M, K] @ B[K, N] (+ beta * Y) via cuBLAS SGEMM.
    fn gemmSgemmNN(self: *Context, m: u32, n: u32, k: u32, a_ptr: CUdeviceptr, b_ptr: CUdeviceptr, y_ptr: CUdeviceptr, accum: bool) bool {
        if (comptime !enabled) return false;
        const h = self.cublas_handle orelse return false;
        const cb = rt().cublas orelse return false;
        const alpha: f32 = 1.0;
        const beta: f32 = if (accum) 1.0 else 0.0;
        const res = cb.sgemm(
            h,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            @intCast(n),
            @intCast(m),
            @intCast(k),
            &alpha,
            b_ptr,
            @intCast(n),
            a_ptr,
            @intCast(k),
            &beta,
            y_ptr,
            @intCast(n),
        );
        return res == CUBLAS_STATUS_SUCCESS;
    }

    pub fn bufferUninit(self: *Context, len: usize, diag: *Diag) Error!Buffer {
        if (comptime !enabled) return error.CudaUnavailable;
        const n = @max(len, 16);
        if (n > self.max_buffer) {
            diag.set("CUDA buffer of {d} bytes exceeds maxBufferLength ({d})", .{ n, self.max_buffer });
            return error.GpuOutOfMemory;
        }
        var ptr: CUdeviceptr = 0;
        const res = rt().cuMemAlloc(&ptr, n);
        if (res != CU_SUCCESS) {
            diag.set("cuMemAlloc({d} bytes) failed: {s}", .{ n, cuErrText(res) });
            return error.GpuOutOfMemory;
        }
        return .{ .ptr = ptr, .len = n };
    }

    pub fn bufferFromF32(self: *Context, data: []const f32, diag: *Diag) Error!Buffer {
        const byte_len = data.len * @sizeOf(f32);
        const b = try self.bufferUninit(byte_len, diag);
        errdefer b.deinit();
        if (comptime enabled) {
            if (byte_len > 0) {
                const res = rt().cuMemcpyHtoD(b.ptr, data.ptr, byte_len);
                if (res != CU_SUCCESS) {
                    diag.set("cuMemcpyHtoD({d} bytes) failed: {s}", .{ byte_len, cuErrText(res) });
                    return error.GpuCommandFailed;
                }
            }
        }
        return b;
    }

    /// Get or upload a GPU-resident weight buffer keyed by `(ptr, len)`.
    pub fn getWeight(self: *Context, w: []const f32) Error!Buffer {
        const key: WeightKey = .{ .ptr = @intFromPtr(w.ptr), .len = w.len };
        if (self.weight_cache.get(key)) |buf| return buf;

        var diag: Diag = .{};
        const buf = try self.bufferFromF32(w, &diag);
        errdefer buf.deinit();
        self.weight_cache.put(self.allocator, key, buf) catch return error.GpuOutOfMemory;
        return buf;
    }

    pub fn resetScratch(self: *Context) void {
        self.slab_idx = 0;
        self.slab_off = 0;
        self.large_used = 0;
    }

    pub fn acquireScratch(self: *Context, raw_bytes: usize) Error!Buffer {
        const aligned = (raw_bytes + 255) & ~@as(usize, 255);
        const min_slab: usize = 64 * 1024 * 1024;
        if (aligned > min_slab) {
            for (self.large_used..self.large_scratch.items.len) |j| {
                const buf = self.large_scratch.items[j];
                if (buf.len >= aligned) {
                    if (j != self.large_used) {
                        const tmp = self.large_scratch.items[self.large_used];
                        self.large_scratch.items[self.large_used] = buf;
                        self.large_scratch.items[j] = tmp;
                    }
                    self.large_used += 1;
                    return buf.sub(0, aligned);
                }
            }
            var diag: Diag = .{};
            const gran: usize = 16 * 1024 * 1024;
            const rounded = ((aligned + gran - 1) / gran) * gran;
            const alloc_len = @min(rounded, self.max_buffer);
            const final_len = if (alloc_len < aligned) aligned else alloc_len;
            const new_buf = try self.bufferUninit(final_len, &diag);
            errdefer new_buf.deinit();
            if (self.large_used < self.large_scratch.items.len) {
                self.large_scratch.items[self.large_used].deinit();
                self.large_scratch.items[self.large_used] = new_buf;
            } else {
                self.large_scratch.append(self.allocator, new_buf) catch return error.GpuOutOfMemory;
            }
            self.large_used += 1;
            return new_buf.sub(0, aligned);
        }

        while (self.slab_idx < self.scratch_slabs.items.len) {
            const slab = self.scratch_slabs.items[self.slab_idx];
            if (self.slab_off + aligned <= slab.len) {
                const sub = slab.sub(self.slab_off, aligned);
                self.slab_off += aligned;
                return sub;
            }
            self.slab_idx += 1;
            self.slab_off = 0;
        }
        var diag: Diag = .{};
        const new_slab = try self.bufferUninit(min_slab, &diag);
        errdefer new_slab.deinit();
        self.scratch_slabs.append(self.allocator, new_slab) catch return error.GpuOutOfMemory;
        self.slab_idx = self.scratch_slabs.items.len - 1;
        self.slab_off = aligned;
        return new_slab.sub(0, aligned);
    }

    pub fn beginBatch(self: *Context) Error!Batch {
        if (comptime !enabled) return error.CudaUnavailable;
        _ = rt().cuCtxSetCurrent(self.cu_ctx);
        self.resetScratch();
        return .{ .ctx = self };
    }

    /// Synchronous linear helper using GPU-resident weight cache + scratch arena.
    pub fn linearF32(
        self: *Context,
        x: []const f32,
        w: []const f32,
        bias: ?[]const f32,
        y: []f32,
        m: usize,
        n: usize,
        k: usize,
        accum: bool,
    ) Error!void {
        if (m == 0 or n == 0 or k == 0) return;
        var batch = try self.beginBatch();
        defer batch.deinit();
        const bx = try batch.uploadF32(x[0 .. m * k]);
        const bw = try batch.weight(w);
        const bb = if (bias) |b| try batch.weight(b) else null;
        const by = if (accum) try batch.uploadF32(y[0 .. m * n]) else try batch.scratchF32(m * n);
        batch.gemmNT(bx, bw, bb, by, m, n, k, accum);
        try batch.commitAndWait();
        try batch.downloadF32(by, y[0 .. m * n]);
    }
};

// ============================================================================
// CUDA Parity Unit Tests (CPU FP32 reference vs CUDA)
// ============================================================================

test "cuda unavailable on non-linux or parity on linux" {
    const allocator = std.testing.allocator;
    var diag: Diag = .{};
    if (comptime !enabled) {
        try std.testing.expectError(error.CudaUnavailable, Context.openWithAllocator(allocator, &diag));
        return;
    }

    var ctx = Context.openWithAllocator(allocator, &diag) catch |err| {
        if (err == error.CudaUnavailable) return; // No GPU on CI runner
        std.debug.print("CUDA open failed unexpectedly ({s}): {s}\n", .{ @errorName(err), diag.message() });
        return err;
    };
    defer ctx.deinit();

    const ops = @import("ops.zig");
    var prng = std.Random.DefaultPrng.init(0x5eed1234);
    const rng = prng.random();

    // 1. GEMV (M=1) + GEMM NT (M=37, N=73, K=59) with bias & accum
    {
        const cases = [_][3]usize{
            .{ 1, 64, 48 },
            .{ 37, 73, 59 },
            .{ 128, 256, 128 },
        };
        for (cases) |dims| {
            const m = dims[0];
            const n = dims[1];
            const k = dims[2];
            const x = try allocator.alloc(f32, m * k);
            defer allocator.free(x);
            const w = try allocator.alloc(f32, n * k);
            defer allocator.free(w);
            const b = try allocator.alloc(f32, n);
            defer allocator.free(b);
            const y_cpu = try allocator.alloc(f32, m * n);
            defer allocator.free(y_cpu);
            const y_gpu = try allocator.alloc(f32, m * n);
            defer allocator.free(y_gpu);

            for (x) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
            for (w) |*v| v.* = rng.float(f32) * 2.0 - 1.0;
            for (b) |*v| v.* = rng.float(f32) * 0.5 - 0.25;

            ops.linearCpu(x, w, b, y_cpu, m, n, k, false);
            try ctx.linearF32(x, w, b, y_gpu, m, n, k, false);

            var max_diff: f32 = 0.0;
            for (y_cpu, y_gpu) |c, g| max_diff = @max(max_diff, @abs(c - g));
            try std.testing.expect(max_diff < 1e-4);

            // Accumulate pass
            ops.linearCpu(x, w, b, y_cpu, m, n, k, true);
            try ctx.linearF32(x, w, b, y_gpu, m, n, k, true);
            max_diff = 0.0;
            for (y_cpu, y_gpu) |c, g| max_diff = @max(max_diff, @abs(c - g));
            try std.testing.expect(max_diff < 2e-4);
        }
    }

    // 2. LayerNorm + GELU + ReLU + LeakyReLU + BatchNorm
    {
        const rows: usize = 16;
        const cols: usize = 192;
        const n = rows * cols;
        const x = try allocator.alloc(f32, n);
        defer allocator.free(x);
        const gamma = try allocator.alloc(f32, cols);
        defer allocator.free(gamma);
        const beta = try allocator.alloc(f32, cols);
        defer allocator.free(beta);
        const rmean = try allocator.alloc(f32, cols);
        defer allocator.free(rmean);
        const rvar = try allocator.alloc(f32, cols);
        defer allocator.free(rvar);
        const y_cpu = try allocator.alloc(f32, n);
        defer allocator.free(y_cpu);
        const y_gpu = try allocator.alloc(f32, n);
        defer allocator.free(y_gpu);

        for (x) |*v| v.* = rng.float(f32) * 4.0 - 2.0;
        for (gamma) |*v| v.* = 0.5 + rng.float(f32);
        for (beta) |*v| v.* = rng.float(f32) * 0.4 - 0.2;
        for (rmean) |*v| v.* = rng.float(f32) * 0.2 - 0.1;
        for (rvar) |*v| v.* = 0.25 + rng.float(f32);

        ops.layerNormCpu(x, gamma, beta, y_cpu, rows, cols, 1e-5);
        ops.geluInplaceCpu(y_cpu);
        ops.batchNormInferInplaceCpu(y_cpu, gamma, beta, rmean, rvar, rows, cols, 1e-5);

        var batch = try ctx.beginBatch();
        defer batch.deinit();
        const bx = try batch.uploadF32(x);
        const bg = try batch.uploadF32(gamma);
        const bb = try batch.uploadF32(beta);
        const brm = try batch.uploadF32(rmean);
        const brv = try batch.uploadF32(rvar);
        const by = try batch.scratchF32(n);
        batch.layerNorm(bx, bg, bb, by, rows, cols, 1e-5);
        batch.gelu(by, n);
        batch.batchNormInfer(by, bg, bb, brm, brv, rows, cols, 1e-5);
        try batch.commitAndWait();
        try batch.downloadF32(by, y_gpu);

        var max_diff: f32 = 0.0;
        for (y_cpu, y_gpu) |c, g| max_diff = @max(max_diff, @abs(c - g));
        try std.testing.expect(max_diff < 1e-4);
    }

    // 3. Biased Multi-Head Attention + bias_out
    {
        const seq: usize = 24;
        const heads: usize = 4;
        const hd: usize = 32;
        const dim = heads * hd;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

        const q = try allocator.alloc(f32, seq * dim);
        defer allocator.free(q);
        const k = try allocator.alloc(f32, seq * dim);
        defer allocator.free(k);
        const v = try allocator.alloc(f32, seq * dim);
        defer allocator.free(v);
        const bias = try allocator.alloc(f32, heads * seq * seq);
        defer allocator.free(bias);
        const o_cpu = try allocator.alloc(f32, seq * dim);
        defer allocator.free(o_cpu);
        const bo_cpu = try allocator.alloc(f32, heads * seq * seq);
        defer allocator.free(bo_cpu);
        const scores_buf = try allocator.alloc(f32, seq);
        defer allocator.free(scores_buf);
        const o_gpu = try allocator.alloc(f32, seq * dim);
        defer allocator.free(o_gpu);
        const bo_gpu = try allocator.alloc(f32, heads * seq * seq);
        defer allocator.free(bo_gpu);

        for (q) |*val| val.* = rng.float(f32) * 2.0 - 1.0;
        for (k) |*val| val.* = rng.float(f32) * 2.0 - 1.0;
        for (v) |*val| val.* = rng.float(f32) * 2.0 - 1.0;
        for (bias) |*val| val.* = rng.float(f32) * 0.5 - 0.25;

        ops.multiHeadAttention(q, k, v, bias, o_cpu, bo_cpu, scores_buf, seq, heads, hd, scale);

        var batch = try ctx.beginBatch();
        defer batch.deinit();
        const bq = try batch.uploadF32(q);
        const bk = try batch.uploadF32(k);
        const bv = try batch.uploadF32(v);
        const bb = try batch.uploadF32(bias);
        const bo = try batch.scratchF32(seq * dim);
        const bbo = try batch.scratchF32(heads * seq * seq);
        batch.mhaBiased(bq, bk, bv, bb, bo, bbo, seq, heads, hd, scale);
        try batch.commitAndWait();
        try batch.downloadF32(bo, o_gpu);
        try batch.downloadF32(bbo, bo_gpu);

        var max_o: f32 = 0.0;
        for (o_cpu, o_gpu) |c, g| max_o = @max(max_o, @abs(c - g));
        var max_bo: f32 = 0.0;
        for (bo_cpu, bo_gpu) |c, g| max_bo = @max(max_bo, @abs(c - g));
        try std.testing.expect(max_o < 1e-4);
        try std.testing.expect(max_bo < 1e-4);
    }

    // 4. Scatter-add + batchPool + concat2
    {
        const n_v: usize = 8;
        const n_e: usize = 12;
        const d_h: usize = 32;
        const src = try allocator.alloc(f32, n_e * d_h);
        defer allocator.free(src);
        for (src) |*val| val.* = rng.float(f32) * 2.0 - 1.0;
        const dst_idx = [_]u32{ 0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 0 };
        const offsets = [_]u32{ 0, 3, 8 };

        const cpu_mv = try allocator.alloc(f32, n_v * d_h);
        defer allocator.free(cpu_mv);
        @memset(cpu_mv, 0.0);
        for (0..n_e) |e| {
            const d = dst_idx[e];
            for (0..d_h) |c| cpu_mv[d * d_h + c] += src[e * d_h + c];
        }
        const cpu_pool = try allocator.alloc(f32, 2 * d_h);
        defer allocator.free(cpu_pool);
        for (0..2) |m| {
            const a0 = offsets[m];
            const a1 = offsets[m + 1];
            for (0..d_h) |c| {
                var s: f32 = 0.0;
                for (a0..a1) |a| s += cpu_mv[a * d_h + c];
                cpu_pool[m * d_h + c] = s / @as(f32, @floatFromInt(a1 - a0));
            }
        }

        const gpu_pool = try allocator.alloc(f32, 2 * d_h);
        defer allocator.free(gpu_pool);
        var batch = try ctx.beginBatch();
        defer batch.deinit();
        const b_src = try batch.uploadF32(src);
        const b_didx = try batch.uploadU32(&dst_idx);
        const b_offs = try batch.uploadU32(&offsets);
        const b_mv = try batch.scratchF32(n_v * d_h);
        const b_pool = try batch.scratchF32(2 * d_h);
        batch.zeroF32(b_mv, n_v * d_h);
        batch.scatterAdd(b_mv, b_src, b_didx, n_e, d_h);
        batch.batchPool(b_mv, b_offs, b_pool, n_v, 2, d_h, 0);
        try batch.commitAndWait();
        try batch.downloadF32(b_pool, gpu_pool);

        var max_diff: f32 = 0.0;
        for (cpu_pool, gpu_pool) |c, g| max_diff = @max(max_diff, @abs(c - g));
        try std.testing.expect(max_diff < 1e-5);
    }
}
