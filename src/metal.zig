//! Self-contained Apple Metal compute layer via Objective-C runtime (`dlopen` +
//! `objc_msgSend`) with MSL 3.1 shaders compiled at runtime.
//!
//! Features:
//!   - GPU-resident weight cache (`MTLBuffer` reused across all forward passes;
//!     zero-copy `newBufferWithBytesNoCopy` for page-aligned mappings).
//!   - Bump-allocated reusable unified-memory scratch arena (zero per-call buffer allocs).
//!   - Single-command-buffer `Batch` encoder keeping tensors GPU-resident across
//!     entire forward passes and layers.
//!   - Apple7+ `simdgroup_float8x8` FP32 GEMM (`gemm_nt_sg_f32`) with fast-math disabled
//!     for strict `< 1e-4` numerical parity vs CPU / PyTorch.

const std = @import("std");
const builtin = @import("builtin");

pub const enabled = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;

pub const Error = error{
    MetalUnavailable,
    ShaderCompileFailed,
    PipelineFailed,
    GpuOutOfMemory,
    GpuCommandFailed,
};

pub const Diag = struct {
    buf: [512]u8 = undefined,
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

pub const Id = *anyopaque;
pub const Sel = *anyopaque;

const Runtime = struct {
    msg_send: *const anyopaque,
    sel_register: *const fn ([*:0]const u8) callconv(.c) ?Sel,
    get_class: *const fn ([*:0]const u8) callconv(.c) ?Id,
    pool_push: *const fn () callconv(.c) ?*anyopaque,
    pool_pop: *const fn (?*anyopaque) callconv(.c) void,
    create_device: *const fn () callconv(.c) ?Id,
};

var runtime: ?Runtime = null;
var runtime_once: std.atomic.Value(u8) = .init(0);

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

fn loadNow() ?Runtime {
    if (comptime !enabled) return null;
    const objc = std.c.dlopen("/usr/lib/libobjc.A.dylib", .{ .LAZY = true }) orelse return null;
    _ = std.c.dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", .{ .LAZY = true }) orelse return null;
    const mtl = std.c.dlopen("/System/Library/Frameworks/Metal.framework/Metal", .{ .LAZY = true }) orelse return null;
    return .{
        .msg_send = std.c.dlsym(objc, "objc_msgSend") orelse return null,
        .sel_register = @ptrCast(@alignCast(std.c.dlsym(objc, "sel_registerName") orelse return null)),
        .get_class = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_getClass") orelse return null)),
        .pool_push = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_autoreleasePoolPush") orelse return null)),
        .pool_pop = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_autoreleasePoolPop") orelse return null)),
        .create_device = @ptrCast(@alignCast(std.c.dlsym(mtl, "MTLCreateSystemDefaultDevice") orelse return null)),
    };
}

fn rt() *const Runtime {
    return &runtime.?;
}

inline fn send(comptime F: type) *const F {
    return @ptrCast(@alignCast(rt().msg_send));
}

fn sel(comptime name: [:0]const u8) Sel {
    const S = struct {
        const key = name;
        var cached: std.atomic.Value(?Sel) = .init(null);
    };
    comptime std.debug.assert(S.key.ptr == name.ptr);
    if (S.cached.load(.monotonic)) |s| return s;
    const s = rt().sel_register(name.ptr).?;
    S.cached.store(s, .monotonic);
    return s;
}

fn class(comptime name: [:0]const u8) ?Id {
    return rt().get_class(name.ptr);
}

fn release(obj: Id) void {
    if (comptime !enabled) return;
    send(fn (Id, Sel) callconv(.c) void)(obj, sel("release"));
}

fn nsText(s: ?Id) []const u8 {
    if (comptime !enabled) return "";
    const obj = s orelse return "";
    const p = send(fn (Id, Sel) callconv(.c) ?[*:0]const u8)(obj, sel("UTF8String")) orelse return "";
    return std.mem.span(p);
}

fn nsString(text: [*:0]const u8) ?Id {
    if (comptime !enabled) return null;
    const cls = class("NSString") orelse return null;
    return send(fn (Id, Sel, [*:0]const u8) callconv(.c) ?Id)(cls, sel("stringWithUTF8String:"), text);
}

fn errorText(err: ?Id) []const u8 {
    if (comptime !enabled) return "";
    const e = err orelse return "no error object";
    return nsText(send(fn (Id, Sel) callconv(.c) ?Id)(e, sel("localizedDescription")));
}

pub const AutoreleasePool = struct {
    token: ?*anyopaque,

    pub fn push() AutoreleasePool {
        if (comptime !enabled) return .{ .token = null };
        if (runtime_once.load(.acquire) != 2) return .{ .token = null };
        return .{ .token = rt().pool_push() };
    }

    pub fn pop(self: AutoreleasePool) void {
        if (comptime !enabled) return;
        if (self.token) |tok| rt().pool_pop(tok);
    }
};

pub const Buffer = struct {
    obj: Id,
    ptr: [*]u8,
    len: usize,
    base_off: usize = 0,
    is_sub: bool = false,

    pub fn deinit(self: Buffer) void {
        if (self.is_sub) return;
        if (comptime enabled) release(self.obj);
    }

    pub fn sub(self: Buffer, byte_off: usize, len: usize) Buffer {
        std.debug.assert(byte_off + len <= self.len);
        return .{
            .obj = self.obj,
            .ptr = self.ptr + byte_off,
            .len = len,
            .base_off = self.base_off + byte_off,
            .is_sub = true,
        };
    }

    pub fn slice(self: Buffer, comptime T: type) []T {
        const p: [*]T = @ptrCast(@alignCast(self.ptr));
        return p[0 .. self.len / @sizeOf(T)];
    }

    pub fn bytes(self: Buffer) []u8 {
        return self.ptr[0..self.len];
    }
};

pub const Pipeline = struct {
    obj: Id,
    max_threads: usize,
    simd_width: usize,

    pub fn deinit(self: Pipeline) void {
        if (comptime enabled) release(self.obj);
    }
};

pub const CommandBuffer = struct {
    obj: Id,

    pub const Status = enum(usize) { not_enqueued = 0, enqueued = 1, committed = 2, scheduled = 3, completed = 4, @"error" = 5, _ };

    pub fn encoder(self: CommandBuffer, diag: *Diag) Error!Encoder {
        const e = send(fn (Id, Sel) callconv(.c) ?Id)(self.obj, sel("computeCommandEncoder")) orelse {
            diag.set("cannot create Metal compute encoder", .{});
            return error.GpuCommandFailed;
        };
        return .{ .obj = e };
    }

    pub fn commit(self: CommandBuffer) void {
        send(fn (Id, Sel) callconv(.c) void)(self.obj, sel("commit"));
    }

    pub fn wait(self: CommandBuffer, diag: *Diag) Error!void {
        send(fn (Id, Sel) callconv(.c) void)(self.obj, sel("waitUntilCompleted"));
        const st: Status = @fromBackingInt(@intCast(send(fn (Id, Sel) callconv(.c) usize)(self.obj, sel("status"))));
        if (st == .completed) return;
        const err = send(fn (Id, Sel) callconv(.c) ?Id)(self.obj, sel("error"));
        diag.set("Metal command buffer failed (status {d}: {s})", .{ @backingInt(st), errorText(err) });
        return error.GpuCommandFailed;
    }
};

pub const Encoder = struct {
    obj: Id,

    pub fn setPipeline(self: Encoder, p: Pipeline) void {
        send(fn (Id, Sel, Id) callconv(.c) void)(self.obj, sel("setComputePipelineState:"), p.obj);
    }

    pub fn setBuffer(self: Encoder, b: Buffer, offset: usize, index: usize) void {
        std.debug.assert(offset <= b.len);
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(self.obj, sel("setBuffer:offset:atIndex:"), b.obj, b.base_off + offset, index);
    }

    pub fn setBytes(self: Encoder, raw: []const u8, index: usize) void {
        send(fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void)(self.obj, sel("setBytes:length:atIndex:"), raw.ptr, raw.len, index);
    }

    pub fn setValue(self: Encoder, val: anytype, index: usize) void {
        self.setBytes(std.mem.asBytes(&val), index);
    }

    pub fn dispatchGroups(self: Encoder, groups: Size, threads: Size) void {
        send(fn (Id, Sel, Size, Size) callconv(.c) void)(self.obj, sel("dispatchThreadgroups:threadsPerThreadgroup:"), groups, threads);
    }

    pub fn dispatchThreads(self: Encoder, n: Size, threads: Size) void {
        send(fn (Id, Sel, Size, Size) callconv(.c) void)(self.obj, sel("dispatchThreads:threadsPerThreadgroup:"), n, threads);
    }

    pub fn end(self: Encoder) void {
        send(fn (Id, Sel) callconv(.c) void)(self.obj, sel("endEncoding"));
    }
};

/// Shared MSL 3.1 kernels for all 8 Chemical Foundation Models.
/// Compiled with fast-math disabled for strict FP32 parity against CPU/PyTorch.
pub const msl_source: [:0]const u8 =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup_matrix>
    \\using namespace metal;
    \\
    \\struct GemmParams {
    \\    uint M;
    \\    uint N;
    \\    uint K;
    \\    uint has_bias;
    \\    uint accum;
    \\};
    \\
    \\// Fast Apple7+ simdgroup_float8x8 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (+ B[N]) (+ Y)
    \\// Threadgroup = 128 threads (4 simdgroups, 2x2 grid). Each TG computes a 32x32 output tile.
    \\kernel void gemm_nt_sg_f32(
    \\    device const float* X [[buffer(0)]],
    \\    device const float* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant GemmParams& p [[buffer(4)]],
    \\    uint2 gid [[threadgroup_position_in_grid]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]],
    \\    uint tid [[thread_index_in_threadgroup]])
    \\{
    \\    threadgroup float As[32][32];
    \\    threadgroup float Bs[32][32];
    \\    threadgroup float Cs[32][32];
    \\
    \\    uint m0 = gid.y * 32;
    \\    uint n0 = gid.x * 32;
    \\    uint sg_m = (sg_id >> 1) * 16;
    \\    uint sg_n = (sg_id & 1) * 16;
    \\
    \\    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    for (uint k0 = 0; k0 < p.K; k0 += 32) {
    \\        // Load 32x32 tile of X and W^T using 128 threads (8 floats per thread)
    \\        for (uint e = tid; e < 1024; e += 128) {
    \\            uint r = e >> 5;
    \\            uint c = e & 31;
    \\            uint gm = m0 + r;
    \\            uint gk = k0 + c;
    \\            As[r][c] = (gm < p.M && gk < p.K) ? X[gm * p.K + gk] : 0.0f;
    \\            // W is [N, K]; store Bs[k][n] = W[n0 + n, k0 + k]
    \\            uint gn = n0 + c;
    \\            uint gwk = k0 + r;
    \\            Bs[r][c] = (gn < p.N && gwk < p.K) ? W[gn * p.K + gwk] : 0.0f;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        for (uint kk = 0; kk < 32; kk += 8) {
    \\            simdgroup_float8x8 a0, a1, b0, b1;
    \\            simdgroup_load(a0, &As[sg_m][kk], 32);
    \\            simdgroup_load(a1, &As[sg_m + 8][kk], 32);
    \\            simdgroup_load(b0, &Bs[kk][sg_n], 32);
    \\            simdgroup_load(b1, &Bs[kk][sg_n + 8], 32);
    \\            simdgroup_multiply_accumulate(c00, a0, b0, c00);
    \\            simdgroup_multiply_accumulate(c01, a0, b1, c01);
    \\            simdgroup_multiply_accumulate(c10, a1, b0, c10);
    \\            simdgroup_multiply_accumulate(c11, a1, b1, c11);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    simdgroup_store(c00, &Cs[sg_m][sg_n], 32);
    \\    simdgroup_store(c01, &Cs[sg_m][sg_n + 8], 32);
    \\    simdgroup_store(c10, &Cs[sg_m + 8][sg_n], 32);
    \\    simdgroup_store(c11, &Cs[sg_m + 8][sg_n + 8], 32);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    for (uint e = tid; e < 1024; e += 128) {
    \\        uint r = e >> 5;
    \\        uint c = e & 31;
    \\        uint gm = m0 + r;
    \\        uint gn = n0 + c;
    \\        if (gm < p.M && gn < p.N) {
    \\            float v = Cs[r][c];
    \\            if (p.has_bias) v += B[gn];
    \\            if (p.accum) Y[gm * p.N + gn] += v;
    \\            else Y[gm * p.N + gn] = v;
    \\        }
    \\    }
    \\}
    \\
    \\// Tiled 16x16 GEMM for small M or non-aligned matrices
    \\kernel void gemm_nt_f32(
    \\    device const float* X [[buffer(0)]],
    \\    device const float* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant GemmParams& p [[buffer(4)]],
    \\    uint2 tid [[thread_position_in_threadgroup]],
    \\    uint2 gid [[threadgroup_position_in_grid]])
    \\{
    \\    threadgroup float As[16][16];
    \\    threadgroup float Bs[16][16];
    \\    uint row = gid.y * 16 + tid.y;
    \\    uint col = gid.x * 16 + tid.x;
    \\    float acc = 0.0f;
    \\    uint n_tiles = (p.K + 15) / 16;
    \\    for (uint t = 0; t < n_tiles; ++t) {
    \\        uint xk = t * 16 + tid.x;
    \\        As[tid.y][tid.x] = (row < p.M && xk < p.K) ? X[row * p.K + xk] : 0.0f;
    \\        uint w_col = gid.x * 16 + tid.x;
    \\        uint w_k = t * 16 + tid.y;
    \\        Bs[tid.y][tid.x] = (w_col < p.N && w_k < p.K) ? W[w_col * p.K + w_k] : 0.0f;
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        for (uint k = 0; k < 16; ++k) acc += As[tid.y][k] * Bs[k][tid.x];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    if (row < p.M && col < p.N) {
    \\        if (p.has_bias) acc += B[col];
    \\        if (p.accum) Y[row * p.N + col] += acc;
    \\        else Y[row * p.N + col] = acc;
    \\    }
    \\}
    \\
    \\// Fast GEMV: Y[N] = X[K] @ W[N, K]^T (+ B[N]) (+ Y), one simdgroup (32 threads) per output row
    \\kernel void gemv_nt_f32(
    \\    device const float* X [[buffer(0)]],
    \\    device const float* W [[buffer(1)]],
    \\    device const float* B [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant GemmParams& p [[buffer(4)]],
    \\    uint row [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_threadgroup]])
    \\{
    \\    if (row >= p.N) return;
    \\    device const float* wr = W + row * p.K;
    \\    float acc = 0.0f;
    \\    for (uint k = lane; k < p.K; k += 32) {
    \\        acc += X[k] * wr[k];
    \\    }
    \\    float sum = simd_sum(acc);
    \\    if (lane == 0) {
    \\        if (p.has_bias) sum += B[row];
    \\        if (p.accum) Y[row] += sum;
    \\        else Y[row] = sum;
    \\    }
    \\}
    \\
    \\// Y[M, N] = A[M, K] @ B[K, N] (+ Y if accum)
    \\kernel void gemm_nn_f32(
    \\    device const float* A [[buffer(0)]],
    \\    device const float* B [[buffer(1)]],
    \\    device float* Y [[buffer(2)]],
    \\    constant GemmParams& p [[buffer(3)]],
    \\    uint2 tid [[thread_position_in_threadgroup]],
    \\    uint2 gid [[threadgroup_position_in_grid]])
    \\{
    \\    threadgroup float As[16][16];
    \\    threadgroup float Bs[16][16];
    \\    uint row = gid.y * 16 + tid.y;
    \\    uint col = gid.x * 16 + tid.x;
    \\    float acc = 0.0f;
    \\    uint n_tiles = (p.K + 15) / 16;
    \\    for (uint t = 0; t < n_tiles; ++t) {
    \\        uint ak = t * 16 + tid.x;
    \\        As[tid.y][tid.x] = (row < p.M && ak < p.K) ? A[row * p.K + ak] : 0.0f;
    \\        uint bk = t * 16 + tid.y;
    \\        Bs[tid.y][tid.x] = (bk < p.K && col < p.N) ? B[bk * p.N + col] : 0.0f;
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        for (uint k = 0; k < 16; ++k) acc += As[tid.y][k] * Bs[k][tid.x];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    if (row < p.M && col < p.N) {
    \\        if (p.accum) Y[row * p.N + col] += acc;
    \\        else Y[row * p.N + col] = acc;
    \\    }
    \\}
    \\
    \\// Row-wise LayerNorm: out = (x - mean) * rsqrt(var + eps) * gamma + beta
    \\struct NormParams { uint rows; uint cols; float eps; };
    \\kernel void layer_norm_f32(
    \\    device const float* X [[buffer(0)]],
    \\    device const float* gamma [[buffer(1)]],
    \\    device const float* beta [[buffer(2)]],
    \\    device float* Y [[buffer(3)]],
    \\    constant NormParams& p [[buffer(4)]],
    \\    uint row [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint tg [[threads_per_threadgroup]])
    \\{
    \\    if (row >= p.rows) return;
    \\    device const float* xr = X + row * p.cols;
    \\    device float* yr = Y + row * p.cols;
    \\    threadgroup float scratch[256];
    \\    float sum = 0.0f;
    \\    for (uint j = tid; j < p.cols; j += tg) sum += xr[j];
    \\    scratch[tid] = sum;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint s = tg / 2; s > 0; s >>= 1) {
    \\        if (tid < s) scratch[tid] += scratch[tid + s];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float mean = scratch[0] / float(p.cols);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float vsum = 0.0f;
    \\    for (uint j = tid; j < p.cols; j += tg) {
    \\        float d = xr[j] - mean;
    \\        vsum += d * d;
    \\    }
    \\    scratch[tid] = vsum;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint s = tg / 2; s > 0; s >>= 1) {
    \\        if (tid < s) scratch[tid] += scratch[tid + s];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float inv = rsqrt(scratch[0] / float(p.cols) + p.eps);
    \\    for (uint j = tid; j < p.cols; j += tg) {
    \\        yr[j] = (xr[j] - mean) * inv * gamma[j] + beta[j];
    \\    }
    \\}
    \\
    \\kernel void gelu_f32(
    \\    device float* x [[buffer(0)]],
    \\    constant uint& n [[buffer(1)]],
    \\    uint i [[thread_position_in_grid]])
    \\{
    \\    if (i >= n) return;
    \\    float v = x[i];
    \\    float a = fabs(v) * 0.7071067811865475f;
    \\    float t = 1.0f / (1.0f + 0.3275911f * a);
    \\    float poly = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t);
    \\    float erf_a = 1.0f - poly * exp(-a * a);
    \\    float erf_v = (v < 0.0f) ? -erf_a : erf_a;
    \\    x[i] = 0.5f * v * (1.0f + erf_v);
    \\}
    \\
    \\struct LeakyParams { uint n; float slope; };
    \\kernel void leaky_relu_f32(
    \\    device float* x [[buffer(0)]],
    \\    constant LeakyParams& p [[buffer(1)]],
    \\    uint i [[thread_position_in_grid]])
    \\{
    \\    if (i >= p.n) return;
    \\    float v = x[i];
    \\    x[i] = (v > 0.0f) ? v : (v * p.slope);
    \\}
    \\
    \\kernel void relu_f32(
    \\    device float* x [[buffer(0)]],
    \\    constant uint& n [[buffer(1)]],
    \\    uint i [[thread_position_in_grid]])
    \\{
    \\    if (i >= n) return;
    \\    float v = x[i];
    \\    x[i] = (v > 0.0f) ? v : 0.0f;
    \\}
    \\
    \\kernel void sigmoid_mul_f32(
    \\    device float* dst [[buffer(0)]],
    \\    device const float* gate [[buffer(1)]],
    \\    constant uint& n [[buffer(2)]],
    \\    uint i [[thread_position_in_grid]])
    \\{
    \\    if (i >= n) return;
    \\    float g = gate[i];
    \\    float s = 1.0f / (1.0f + exp(-g));
    \\    dst[i] *= s;
    \\}
    \\
    \\struct BnParams { uint rows; uint cols; float eps; };
    \\kernel void batch_norm_infer_f32(
    \\    device float* X [[buffer(0)]],
    \\    device const float* gamma [[buffer(1)]],
    \\    device const float* beta [[buffer(2)]],
    \\    device const float* rmean [[buffer(3)]],
    \\    device const float* rvar [[buffer(4)]],
    \\    constant BnParams& p [[buffer(5)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint col = gid.x;
    \\    uint row = gid.y;
    \\    if (col >= p.cols || row >= p.rows) return;
    \\    float inv = rsqrt(rvar[col] + p.eps);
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
    \\    uint bias_mode; // 0=none, 1=read bias[h,i,j], 2=read bias + write raw scores to bias_out
    \\    uint has_pad;
    \\    uint pad_len;
    \\};
    \\kernel void mha_biased_f32(
    \\    device const float* Q [[buffer(0)]],
    \\    device const float* K [[buffer(1)]],
    \\    device const float* V [[buffer(2)]],
    \\    device const float* bias [[buffer(3)]],
    \\    device float* O [[buffer(4)]],
    \\    device float* bias_out [[buffer(5)]],
    \\    constant AttnParams& p [[buffer(6)]],
    \\    uint2 gid [[threadgroup_position_in_grid]],
    \\    uint2 tid2 [[thread_position_in_threadgroup]],
    \\    uint2 tg2 [[threads_per_threadgroup]])
    \\{
    \\    uint h = gid.x;
    \\    uint qi = gid.y;
    \\    uint tid = tid2.x;
    \\    uint tg = tg2.x;
    \\    if (h >= p.heads || qi >= p.seq) return;
    \\    uint dim = p.heads * p.head_dim;
    \\    device const float* qv = Q + qi * dim + h * p.head_dim;
    \\    uint valid = p.has_pad ? p.pad_len : p.seq;
    \\    float m_max = -1e30f;
    \\    threadgroup float scratch[256];
    \\    for (uint j = tid; j < p.seq; j += tg) {
    \\        float s = -1e30f;
    \\        if (j < valid) {
    \\            device const float* kv = K + j * dim + h * p.head_dim;
    \\            float dot = 0.0f;
    \\            for (uint d = 0; d < p.head_dim; ++d) dot += qv[d] * kv[d];
    \\            s = dot * p.scale;
    \\            if (p.has_bias) s += bias[(h * p.seq + qi) * p.seq + j];
    \\        }
    \\        if (p.bias_mode == 2) bias_out[(h * p.seq + qi) * p.seq + j] = s;
    \\        if (s > m_max) m_max = s;
    \\    }
    \\    scratch[tid] = m_max;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint s = tg / 2; s > 0; s >>= 1) {
    \\        if (tid < s) scratch[tid] = max(scratch[tid], scratch[tid + s]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float row_max = scratch[0];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float sum_e = 0.0f;
    \\    for (uint j = tid; j < valid; j += tg) {
    \\        float s;
    \\        if (p.bias_mode == 2) {
    \\            s = bias_out[(h * p.seq + qi) * p.seq + j];
    \\        } else {
    \\            device const float* kv = K + j * dim + h * p.head_dim;
    \\            float dot = 0.0f;
    \\            for (uint d = 0; d < p.head_dim; ++d) dot += qv[d] * kv[d];
    \\            s = dot * p.scale;
    \\            if (p.has_bias) s += bias[(h * p.seq + qi) * p.seq + j];
    \\        }
    \\        sum_e += exp(s - row_max);
    \\    }
    \\    scratch[tid] = sum_e;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint s = tg / 2; s > 0; s >>= 1) {
    \\        if (tid < s) scratch[tid] += scratch[tid + s];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float inv_sum = (scratch[0] > 0.0f) ? (1.0f / scratch[0]) : 0.0f;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint d = tid; d < p.head_dim; d += tg) {
    \\        float acc = 0.0f;
    \\        for (uint j = 0; j < valid; ++j) {
    \\            float s;
    \\            if (p.bias_mode == 2) {
    \\                s = bias_out[(h * p.seq + qi) * p.seq + j];
    \\            } else {
    \\                device const float* kv = K + j * dim + h * p.head_dim;
    \\                float dot = 0.0f;
    \\                for (uint dd = 0; dd < p.head_dim; ++dd) dot += qv[dd] * kv[dd];
    \\                s = dot * p.scale;
    \\                if (p.has_bias) s += bias[(h * p.seq + qi) * p.seq + j];
    \\            }
    \\            acc += (exp(s - row_max) * inv_sum) * V[j * dim + h * p.head_dim + d];
    \\        }
    \\        O[qi * dim + h * p.head_dim + d] = acc;
    \\    }
    \\}
    \\
    \\kernel void add_inplace_f32(
    \\    device float* dst [[buffer(0)]],
    \\    device const float* src [[buffer(1)]],
    \\    constant uint& n [[buffer(2)]],
    \\    uint i [[thread_position_in_grid]])
    \\{
    \\    if (i < n) dst[i] += src[i];
    \\}
    \\
    \\kernel void mul_inplace_f32(
    \\    device float* dst [[buffer(0)]],
    \\    device const float* src [[buffer(1)]],
    \\    constant uint& n [[buffer(2)]],
    \\    uint i [[thread_position_in_grid]])
    \\{
    \\    if (i < n) dst[i] *= src[i];
    \\}
    \\
    \\kernel void copy_f32(
    \\    device float* dst [[buffer(0)]],
    \\    device const float* src [[buffer(1)]],
    \\    constant uint& n [[buffer(2)]],
    \\    uint i [[thread_position_in_grid]])
    \\{
    \\    if (i < n) dst[i] = src[i];
    \\}
    \\
    \\kernel void zero_f32(
    \\    device float* dst [[buffer(0)]],
    \\    constant uint& n [[buffer(1)]],
    \\    uint i [[thread_position_in_grid]])
    \\{
    \\    if (i < n) dst[i] = 0.0f;
    \\}
    \\
    \\struct SplitQkvParams { uint seq; uint dim; };
    \\kernel void split_qkv_f32(
    \\    device const float* QKV [[buffer(0)]],
    \\    device float* Q [[buffer(1)]],
    \\    device float* K [[buffer(2)]],
    \\    device float* V [[buffer(3)]],
    \\    constant SplitQkvParams& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint c = gid.x;
    \\    uint r = gid.y;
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
    \\kernel void dmpnn_msg_f32(
    \\    device const float* m_v [[buffer(0)]],
    \\    device const float* h_cur [[buffer(1)]],
    \\    device const uint* src_idx [[buffer(2)]],
    \\    device const uint* rev_idx [[buffer(3)]],
    \\    device float* msg [[buffer(4)]],
    \\    constant EdgeOpParams& p [[buffer(5)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint c = gid.x;
    \\    uint e = gid.y;
    \\    if (c >= p.d_h || e >= p.n_edges) return;
    \\    uint s = src_idx[e];
    \\    uint rv = rev_idx[e];
    \\    msg[e * p.d_h + c] = m_v[s * p.d_h + c] - h_cur[rv * p.d_h + c];
    \\}
    \\
    \\kernel void dmpnn_h_update_f32(
    \\    device const float* h0 [[buffer(0)]],
    \\    device const float* wh [[buffer(1)]],
    \\    device float* h_cur [[buffer(2)]],
    \\    constant EdgeOpParams& p [[buffer(3)]],
    \\    uint i [[thread_position_in_grid]])
    \\{
    \\    uint n = p.n_edges * p.d_h;
    \\    if (i >= n) return;
    \\    float v = h0[i] + wh[i];
    \\    if (p.act_kind == 1) {
    \\        v = (v > 0.0f) ? v : 0.0f;
    \\    } else if (p.act_kind == 2) {
    \\        v = (v > 0.0f) ? v : (v * p.slope);
    \\    } else if (p.act_kind == 3) {
    \\        float a = fabs(v) * 0.7071067811865475f;
    \\        float t = 1.0f / (1.0f + 0.3275911f * a);
    \\        float poly = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t);
    \\        float erf_a = 1.0f - poly * exp(-a * a);
    \\        float erf_v = (v < 0.0f) ? -erf_a : erf_a;
    \\        v = 0.5f * v * (1.0f + erf_v);
    \\    }
    \\    h_cur[i] = v;
    \\}
    \\
    \\// Atomic float scatter-add: m_v[dst_idx[e], c] += h_cur[e, c]
    \\kernel void scatter_add_f32(
    \\    device atomic_float* dst [[buffer(0)]],
    \\    device const float* src [[buffer(1)]],
    \\    device const uint* dst_idx [[buffer(2)]],
    \\    constant EdgeOpParams& p [[buffer(3)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint c = gid.x;
    \\    uint e = gid.y;
    \\    if (c >= p.d_h || e >= p.n_edges) return;
    \\    uint d = dst_idx[e];
    \\    atomic_fetch_add_explicit(&dst[d * p.d_h + c], src[e * p.d_h + c], memory_order_relaxed);
    \\}
    \\
    \\// JK hop accumulation: dst[v, c] += src[v, c] * hop_w[c]
    \\struct ScaleAddParams { uint rows; uint cols; };
    \\kernel void scale_add_row_f32(
    \\    device float* dst [[buffer(0)]],
    \\    device const float* src [[buffer(1)]],
    \\    device const float* w [[buffer(2)]],
    \\    constant ScaleAddParams& p [[buffer(3)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint c = gid.x;
    \\    uint r = gid.y;
    \\    if (c >= p.cols || r >= p.rows) return;
    \\    uint idx = r * p.cols + c;
    \\    dst[idx] += src[idx] * w[c];
    \\}
    \\
    \\// MoLFormer fused RoPE + ReLU feature map + linear attention (one threadgroup per head)
    \\struct MfAttnParams { uint seq; uint heads; uint head_dim; uint rf; float eps; };
    \\kernel void molformer_linattn_f32(
    \\    device const float* Q [[buffer(0)]],
    \\    device const float* K [[buffer(1)]],
    \\    device const float* V [[buffer(2)]],
    \\    device const float* cos_tab [[buffer(3)]],
    \\    device const float* sin_tab [[buffer(4)]],
    \\    device const float* fm_w [[buffer(5)]],
    \\    device float* ctx [[buffer(6)]],
    \\    device float* phi_q_buf [[buffer(7)]],
    \\    device float* phi_k_buf [[buffer(8)]],
    \\    constant MfAttnParams& p [[buffer(9)]],
    \\    uint h [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint tg [[threads_per_threadgroup]])
    \\{
    \\    if (h >= p.heads) return;
    \\    uint d = p.heads * p.head_dim;
    \\    uint hd = p.head_dim;
    \\    uint half_hd = hd / 2;
    \\    uint rf = p.rf;
    \\    uint hoff = h * hd;
    \\
    \\    device float* phi_q = phi_q_buf + h * p.seq * rf;
    \\    device float* phi_k = phi_k_buf + h * p.seq * rf;
    \\
    \\    // Step 1: RoPE + phi = relu(rot @ fm_w)
    \\    for (uint pos = tid; pos < p.seq; pos += tg) {
    \\        float q_rot[64];
    \\        float k_rot[64];
    \\        device const float* cp = cos_tab + pos * hd;
    \\        device const float* sp = sin_tab + pos * hd;
    \\        device const float* qr = Q + pos * d + hoff;
    \\        device const float* kr = K + pos * d + hoff;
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
    \\    threadgroup_barrier(mem_flags::mem_device);
    \\
    \\    // Step 2: k_sum[rf] and kv[rf * hd] in threadgroup memory (rf<=32, hd<=64 -> 2048 floats = 8 KB)
    \\    threadgroup float k_sum[64];
    \\    threadgroup float kv[32 * 64];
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
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    // Step 3: output[pos, j] = (phi_q[pos] @ kv[:, j]) / max(phi_q[pos] . k_sum, eps)
    \\    for (uint pos = tid; pos < p.seq; pos += tg) {
    \\        float norm = 0.0f;
    \\        for (uint r = 0; r < rf; ++r) norm += phi_q[pos * rf + r] * k_sum[r];
    \\        if (norm < p.eps) norm = p.eps;
    \\        float inv_n = 1.0f / norm;
    \\        device float* out = ctx + pos * d + hoff;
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
    \\kernel void permute_nnh_to_hnn_f32(
    \\    device const float* src [[buffer(0)]],
    \\    device float* dst [[buffer(1)]],
    \\    constant PermuteParams& p [[buffer(2)]],
    \\    uint3 gid [[thread_position_in_grid]])
    \\{
    \\    uint h = gid.x, j = gid.y, i = gid.z;
    \\    if (h >= p.h || j >= p.n || i >= p.n) return;
    \\    dst[(h * p.n + i) * p.n + j] = src[(i * p.n + j) * p.h + h];
    \\}
    \\
    \\struct OpmParams { uint n; uint d_hid; float scale; float eps; };
    \\kernel void unimol2_opm_outer_f32(
    \\    device const float* ab [[buffer(0)]],
    \\    device float* out [[buffer(1)]],
    \\    constant OpmParams& p [[buffer(2)]],
    \\    uint3 gid [[thread_position_in_grid]])
    \\{
    \\    // ab: [n, 2 * d_hid]; out: [n * n, d_hid * d_hid]
    \\    uint d2 = gid.x; // 0..d_hid*d_hid
    \\    uint j = gid.y;
    \\    uint i = gid.z;
    \\    uint d2_tot = p.d_hid * p.d_hid;
    \\    if (d2 >= d2_tot || j >= p.n || i >= p.n) return;
    \\    uint da = d2 / p.d_hid;
    \\    uint db = d2 % p.d_hid;
    \\    float a = ab[i * 2 * p.d_hid + da] * p.scale;
    \\    float b = ab[j * 2 * p.d_hid + p.d_hid + db] * p.scale;
    \\    out[(i * p.n + j) * d2_tot + d2] = a * b;
    \\}
    \\
    \\kernel void unimol2_opm_norm_f32(
    \\    device float* x [[buffer(0)]],
    \\    constant OpmParams& p [[buffer(1)]],
    \\    uint i [[thread_position_in_grid]])
    \\{
    \\    // scale already folded into outer product: x *= 1 / (eps + scale^2)
    \\    uint total = p.n * p.n * p.d_hid;
    \\    if (i < total) x[i] *= p.scale;
    \\}
    \\
    \\kernel void unimol2_trimul_matmul_f32(
    \\    device const float* ab [[buffer(0)]],
    \\    device float* out [[buffer(1)]],
    \\    constant OpmParams& p [[buffer(2)]],
    \\    uint3 gid [[thread_position_in_grid]])
    \\{
    \\    // ab: [n, n, 2 * d_hid] -> a = first d_hid, b = second d_hid (already masked & gated)
    \\    // out[i, j, c] = sum_k (a[i, k, c] * b[j, k, c] + b[i, k, c] * a[j, k, c])
    \\    uint c = gid.x;
    \\    uint j = gid.y;
    \\    uint i = gid.z;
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
    \\kernel void mean_pool_f32(
    \\    device const float* X [[buffer(0)]],
    \\    device float* out [[buffer(1)]],
    \\    constant PoolParams& p [[buffer(2)]],
    \\    uint c [[thread_position_in_grid]])
    \\{
    \\    if (c >= p.cols) return;
    \\    float s = 0.0f;
    \\    for (uint r = 0; r < p.rows; ++r) s += X[r * p.cols + c];
    \\    out[c] = s / float(p.rows);
    \\}
    \\
    \\// Mean pool per molecule in a BatchGraph (atom_batch[i] in [0, n_mols))
    \\struct BatchPoolParams { uint n_atoms; uint n_mols; uint cols; uint mode; }; // 0=mean,1=sum,2=norm(100)
    \\kernel void batch_pool_f32(
    \\    device const float* X [[buffer(0)]],
    \\    device const uint* offsets [[buffer(1)]], // [n_mols + 1]
    \\    device float* out [[buffer(2)]],
    \\    constant BatchPoolParams& p [[buffer(3)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint c = gid.x;
    \\    uint m = gid.y;
    \\    if (c >= p.cols || m >= p.n_mols) return;
    \\    uint a0 = offsets[m];
    \\    uint a1 = offsets[m + 1];
    \\    float s = 0.0f;
    \\    for (uint a = a0; a < a1; ++a) s += X[a * p.cols + c];
    \\    if (p.mode == 0) s /= float(max(a1 - a0, 1u));
    \\    else if (p.mode == 2) s *= 0.01f;
    \\    out[m * p.cols + c] = s;
    \\}
    \\
    \\// Concat [A[rows, da], B[rows, db]] -> Out[rows, da + db]
    \\struct Concat2Params { uint rows; uint da; uint db; };
    \\kernel void concat2_f32(
    \\    device const float* A [[buffer(0)]],
    \\    device const float* B [[buffer(1)]],
    \\    device float* Out [[buffer(2)]],
    \\    constant Concat2Params& p [[buffer(3)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint c = gid.x;
    \\    uint r = gid.y;
    \\    uint tot = p.da + p.db;
    \\    if (c >= tot || r >= p.rows) return;
    \\    if (c < p.da) Out[r * tot + c] = A[r * p.da + c];
    \\    else Out[r * tot + c] = B[r * p.db + (c - p.da)];
    \\}
    \\
    \\struct Concat3Params { uint rows; uint da; uint db; uint dc; };
    \\kernel void concat3_f32(
    \\    device const float* A [[buffer(0)]],
    \\    device const float* B [[buffer(1)]],
    \\    device const float* C [[buffer(2)]],
    \\    device float* Out [[buffer(3)]],
    \\    constant Concat3Params& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint c = gid.x;
    \\    uint r = gid.y;
    \\    uint tot = p.da + p.db + p.dc;
    \\    if (c >= tot || r >= p.rows) return;
    \\    if (c < p.da) Out[r * tot + c] = A[r * p.da + c];
    \\    else if (c < p.da + p.db) Out[r * tot + c] = B[r * p.db + (c - p.da)];
    \\    else Out[r * tot + c] = C[r * p.dc + (c - p.da - p.db)];
    \\}
    \\
    \\struct ScaleParams { uint n; float s; };
    \\kernel void scale_inplace_f32(
    \\    device float* x [[buffer(0)]],
    \\    constant ScaleParams& p [[buffer(1)]],
    \\    uint i [[thread_position_in_grid]])
    \\{
    \\    if (i < p.n) x[i] *= p.s;
    \\}
    \\
    \\kernel void sigmoid_f32(
    \\    device float* x [[buffer(0)]],
    \\    constant uint& n [[buffer(1)]],
    \\    uint i [[thread_position_in_grid]])
    \\{
    \\    if (i < n) x[i] = 1.0f / (1.0f + exp(-x[i]));
    \\}
    \\
    \\struct UnscaleParams { uint rows; uint cols; };
    \\kernel void unscale_f32(
    \\    device float* X [[buffer(0)]],
    \\    device const float* scale [[buffer(1)]],
    \\    device const float* mean [[buffer(2)]],
    \\    constant UnscaleParams& p [[buffer(3)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint c = gid.x, r = gid.y;
    \\    if (c >= p.cols || r >= p.rows) return;
    \\    uint idx = r * p.cols + c;
    \\    X[idx] = X[idx] * scale[c] + mean[c];
    \\}
    \\
    \\// MiniMol batched GINE + VirtualNode(logsum) + global_max_pool
    \\struct GineParams { uint n_v; uint n_e; uint n_mols; uint d; float scale_self; };
    \\kernel void gine_self_scale_f32(
    \\    device const float* x [[buffer(0)]],
    \\    device float* agg [[buffer(1)]],
    \\    constant GineParams& p [[buffer(2)]],
    \\    uint i [[thread_position_in_grid]])
    \\{
    \\    uint n = p.n_v * p.d;
    \\    if (i < n) agg[i] = x[i] * p.scale_self;
    \\}
    \\
    \\kernel void gine_msg_add_f32(
    \\    device atomic_float* agg [[buffer(0)]],
    \\    device const float* x [[buffer(1)]],
    \\    device const float* e_proj [[buffer(2)]],
    \\    device const uint* src_idx [[buffer(3)]],
    \\    device const uint* dst_idx [[buffer(4)]],
    \\    constant GineParams& p [[buffer(5)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint c = gid.x, e = gid.y;
    \\    if (c >= p.d || e >= p.n_e) return;
    \\    uint s = src_idx[e], d = dst_idx[e];
    \\    float val = x[s * p.d + c] + e_proj[e * p.d + c];
    \\    if (val > 0.0f) {
    \\        atomic_fetch_add_explicit(&agg[d * p.d + c], val, memory_order_relaxed);
    \\    }
    \\}
    \\
    \\kernel void vn_logsum_pool_f32(
    \\    device const float* x [[buffer(0)]],
    \\    device const float* vn_feat [[buffer(1)]],
    \\    device const uint* offsets [[buffer(2)]],
    \\    device float* vn_pool [[buffer(3)]],
    \\    constant GineParams& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint c = gid.x, m = gid.y;
    \\    if (c >= p.d || m >= p.n_mols) return;
    \\    uint a0 = offsets[m], a1 = offsets[m + 1];
    \\    uint cnt = max(a1 - a0, 1u);
    \\    float s = 0.0f;
    \\    for (uint a = a0; a < a1; ++a) s += x[a * p.d + c];
    \\    float log_n = log(float(cnt));
    \\    vn_pool[m * p.d + c] = s * (log_n / float(cnt)) + vn_feat[m * p.d + c];
    \\}
    \\
    \\kernel void vn_broadcast_add_f32(
    \\    device float* x [[buffer(0)]],
    \\    device const float* vn_add [[buffer(1)]],
    \\    device const uint* batch_idx [[buffer(2)]],
    \\    constant GineParams& p [[buffer(3)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint c = gid.x, v = gid.y;
    \\    if (c >= p.d || v >= p.n_v) return;
    \\    uint m = batch_idx[v];
    \\    x[v * p.d + c] += vn_add[m * p.d + c];
    \\}
    \\
    \\kernel void max_pool_batch_f32(
    \\    device const float* x [[buffer(0)]],
    \\    device const uint* offsets [[buffer(1)]],
    \\    device float* out [[buffer(2)]],
    \\    constant GineParams& p [[buffer(3)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint c = gid.x, m = gid.y;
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
    \\// Batched padded MHA for ChemBERTa: Q,K,V,O are [B * max_seq, heads * head_dim]
    \\struct PadAttnParams { uint batch; uint max_seq; uint heads; uint head_dim; float scale; };
    \\kernel void mha_pad_batch_f32(
    \\    device const float* Q [[buffer(0)]],
    \\    device const float* K [[buffer(1)]],
    \\    device const float* V [[buffer(2)]],
    \\    device const uint* seq_lens [[buffer(3)]],
    \\    device float* O [[buffer(4)]],
    \\    constant PadAttnParams& p [[buffer(5)]],
    \\    uint3 gid [[threadgroup_position_in_grid]],
    \\    uint3 tid3 [[thread_position_in_threadgroup]],
    \\    uint3 tg3 [[threads_per_threadgroup]])
    \\{
    \\    uint tid = tid3.x;
    \\    uint tg = tg3.x;
    \\    uint h = gid.x, qi = gid.y, b = gid.z;
    \\    if (h >= p.heads || qi >= p.max_seq || b >= p.batch) return;
    \\    uint valid = seq_lens[b];
    \\    uint dim = p.heads * p.head_dim;
    \\    uint boff = b * p.max_seq * dim;
    \\    if (qi >= valid) {
    \\        for (uint d = tid; d < p.head_dim; d += tg) O[boff + qi * dim + h * p.head_dim + d] = 0.0f;
    \\        return;
    \\    }
    \\    device const float* qv = Q + boff + qi * dim + h * p.head_dim;
    \\    threadgroup float scratch[256];
    \\    float m_max = -1e30f;
    \\    for (uint j = tid; j < valid; j += tg) {
    \\        device const float* kv = K + boff + j * dim + h * p.head_dim;
    \\        float dot = 0.0f;
    \\        for (uint d = 0; d < p.head_dim; ++d) dot += qv[d] * kv[d];
    \\        float s = dot * p.scale;
    \\        if (s > m_max) m_max = s;
    \\    }
    \\    scratch[tid] = m_max;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint s = tg / 2; s > 0; s >>= 1) {
    \\        if (tid < s) scratch[tid] = max(scratch[tid], scratch[tid + s]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float row_max = scratch[0];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float sum_e = 0.0f;
    \\    for (uint j = tid; j < valid; j += tg) {
    \\        device const float* kv = K + boff + j * dim + h * p.head_dim;
    \\        float dot = 0.0f;
    \\        for (uint d = 0; d < p.head_dim; ++d) dot += qv[d] * kv[d];
    \\        sum_e += exp(dot * p.scale - row_max);
    \\    }
    \\    scratch[tid] = sum_e;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint s = tg / 2; s > 0; s >>= 1) {
    \\        if (tid < s) scratch[tid] += scratch[tid + s];
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float inv_sum = (scratch[0] > 0.0f) ? (1.0f / scratch[0]) : 0.0f;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint d = tid; d < p.head_dim; d += tg) {
    \\        float acc = 0.0f;
    \\        for (uint j = 0; j < valid; ++j) {
    \\            device const float* kv = K + boff + j * dim + h * p.head_dim;
    \\            float dot = 0.0f;
    \\            for (uint dd = 0; dd < p.head_dim; ++dd) dot += qv[dd] * kv[dd];
    \\            acc += (exp(dot * p.scale - row_max) * inv_sum) * V[boff + j * dim + h * p.head_dim + d];
    \\        }
    \\        O[boff + qi * dim + h * p.head_dim + d] = acc;
    \\    }
    \\}
    \\
    \\kernel void mean_pool_masked_batch_f32(
    \\    device const float* X [[buffer(0)]],
    \\    device const uint* seq_lens [[buffer(1)]],
    \\    device float* out [[buffer(2)]],
    \\    constant PadAttnParams& p [[buffer(3)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint dim = p.heads * p.head_dim;
    \\    uint c = gid.x, b = gid.y;
    \\    if (c >= dim || b >= p.batch) return;
    \\    uint valid = max(seq_lens[b], 1u);
    \\    uint boff = b * p.max_seq * dim;
    \\    float s = 0.0f;
    \\    for (uint t = 0; t < valid; ++t) s += X[boff + t * dim + c];
    \\    out[b * dim + c] = s / float(valid);
    \\}
    \\
    \\kernel void cls_pool_batch_f32(
    \\    device const float* X [[buffer(0)]],
    \\    device float* out [[buffer(1)]],
    \\    constant PadAttnParams& p [[buffer(2)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint dim = p.heads * p.head_dim;
    \\    uint c = gid.x, b = gid.y;
    \\    if (c >= dim || b >= p.batch) return;
    \\    out[b * dim + c] = X[b * p.max_seq * dim + c];
    \\}
    \\
    \\// Monroe GRIT batched sparse graph transformer kernels (zero atomics via CSR incoming edges)
    \\struct GritParams { uint n_tot; uint e_tot; uint n_mols; uint nh; uint hd; float scale; float clamp; };
    \\kernel void grit_edge_score_f32(
    \\    device const float* K [[buffer(0)]],
    \\    device const float* Q [[buffer(1)]],
    \\    device const float* e_proj [[buffer(2)]],
    \\    device const float* aw [[buffer(3)]],
    \\    device const float* rwpe_bias [[buffer(4)]],
    \\    device const uint* edge_src [[buffer(5)]],
    \\    device const uint* edge_dst [[buffer(6)]],
    \\    device float* w_e [[buffer(7)]],
    \\    device float* logits [[buffer(8)]],
    \\    constant GritParams& p [[buffer(9)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint h = gid.x, ei = gid.y;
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
    \\        float sc = clamp(sign_v * sqrt(fabs(raw) + 1e-9f), -p.clamp, p.clamp) + eb;
    \\        w_e[ei * d + c] = sc;
    \\        dot_aw += sc * aw[dd * p.nh + h];
    \\    }
    \\    logits[ei * p.nh + h] = clamp(dot_aw * p.scale + rwpe_bias[ei * p.nh + h], -p.clamp, p.clamp);
    \\}
    \\
    \\kernel void grit_agg_csr_f32(
    \\    device const float* logits [[buffer(0)]],
    \\    device const float* V [[buffer(1)]],
    \\    device const float* w_e [[buffer(2)]],
    \\    device const float* verow [[buffer(3)]],
    \\    device const float* deg_coef [[buffer(4)]],
    \\    device const float* log_deg [[buffer(5)]],
    \\    device const uint* in_row_ptr [[buffer(6)]],
    \\    device const uint* in_edge_ids [[buffer(7)]],
    \\    device const uint* edge_src [[buffer(8)]],
    \\    device float* w_v [[buffer(9)]],
    \\    constant GritParams& p [[buffer(10)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint h = gid.x, ni = gid.y;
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
    \\        sum_e += exp(logits[ei * p.nh + h] - mx);
    \\    }
    \\    float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    \\    float wv_loc[128];
    \\    float rv_loc[128];
    \\    for (uint dd = 0; dd < p.hd; ++dd) { wv_loc[dd] = 0.0f; rv_loc[dd] = 0.0f; }
    \\    for (uint ep = e0; ep < e1; ++ep) {
    \\        uint ei = in_edge_ids[ep];
    \\        uint su = edge_src[ei];
    \\        float a = exp(logits[ei * p.nh + h] - mx) * inv_s;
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
    \\kernel void grit_pool_batch_f32(
    \\    device const float* gate_scores [[buffer(0)]],
    \\    device const float* val [[buffer(1)]],
    \\    device const uint* offsets [[buffer(2)]],
    \\    device float* out [[buffer(3)]],
    \\    constant GritParams& p [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint h = gid.x, m = gid.y;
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
    \\    for (uint ni = n0; ni < n1; ++ni) sum_e += exp(gate_scores[ni * p.nh + h] - mx);
    \\    float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    \\    for (uint dd = 0; dd < p.hd; ++dd) {
    \\        float acc = 0.0f;
    \\        for (uint ni = n0; ni < n1; ++ni) {
    \\            float a = exp(gate_scores[ni * p.nh + h] - mx) * inv_s;
    \\            acc += val[ni * d + off + dd] * a;
    \\        }
    \\        out[m * d + off + dd] = acc;
    \\    }
    \\}
    \\
;

pub const WeightKey = struct {
    ptr: usize,
    len: usize,
};

pub const ActKind = enum(u32) {
    none = 0,
    relu = 1,
    leaky_relu = 2,
    gelu = 3,
};

pub const Batch = struct {
    ctx: *Context,
    cb: CommandBuffer,
    enc: Encoder,
    pool: AutoreleasePool,
    ended: bool = false,

    pub fn scratchBytes(self: *Batch, n_bytes: usize) Error!Buffer {
        return self.ctx.acquireScratch(n_bytes);
    }

    pub fn scratchF32(self: *Batch, n_elems: usize) Error!Buffer {
        return self.ctx.acquireScratch(@max(n_elems, 4) * @sizeOf(f32));
    }

    pub fn uploadF32(self: *Batch, data: []const f32) Error!Buffer {
        const b = try self.scratchF32(data.len);
        if (data.len > 0) @memcpy(b.slice(f32)[0..data.len], data);
        return b;
    }

    pub fn uploadU32(self: *Batch, data: []const u32) Error!Buffer {
        const b = try self.ctx.acquireScratch(@max(data.len, 4) * @sizeOf(u32));
        if (data.len > 0) @memcpy(b.slice(u32)[0..data.len], data);
        return b;
    }

    pub fn downloadF32(self: *Batch, src: Buffer, dst: []f32) Error!void {
        _ = self;
        if (dst.len > 0) @memcpy(dst, src.slice(f32)[0..dst.len]);
    }

    pub fn weight(self: *Batch, w: []const f32) Error!Buffer {
        return self.ctx.getWeight(w);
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
        const params: GemmParams = .{
            .M = @intCast(m),
            .N = @intCast(n),
            .K = @intCast(k),
            .has_bias = if (bias != null) 1 else 0,
            .accum = if (accum) 1 else 0,
        };
        const bb = bias orelse self.ctx.dummy_buf;
        if (m == 1) {
            self.enc.setPipeline(self.ctx.gemv_nt);
            self.enc.setBuffer(x, 0, 0);
            self.enc.setBuffer(w, 0, 1);
            self.enc.setBuffer(bb, 0, 2);
            self.enc.setBuffer(y, 0, 3);
            self.enc.setValue(params, 4);
            self.enc.dispatchGroups(.{ .width = n }, .{ .width = 32 });
        } else if (m >= 8 and n >= 16 and k >= 16) {
            self.enc.setPipeline(self.ctx.gemm_nt_sg);
            self.enc.setBuffer(x, 0, 0);
            self.enc.setBuffer(w, 0, 1);
            self.enc.setBuffer(bb, 0, 2);
            self.enc.setBuffer(y, 0, 3);
            self.enc.setValue(params, 4);
            self.enc.dispatchGroups(
                .{ .width = (n + 31) / 32, .height = (m + 31) / 32 },
                .{ .width = 128 },
            );
        } else {
            self.enc.setPipeline(self.ctx.gemm_nt);
            self.enc.setBuffer(x, 0, 0);
            self.enc.setBuffer(w, 0, 1);
            self.enc.setBuffer(bb, 0, 2);
            self.enc.setBuffer(y, 0, 3);
            self.enc.setValue(params, 4);
            self.enc.dispatchGroups(
                .{ .width = (n + 15) / 16, .height = (m + 15) / 16 },
                .{ .width = 16, .height = 16 },
            );
        }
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
        const GemmParams = extern struct { M: u32, N: u32, K: u32, has_bias: u32, accum: u32 };
        const params: GemmParams = .{
            .M = @intCast(m),
            .N = @intCast(n),
            .K = @intCast(k),
            .has_bias = 0,
            .accum = if (accum) 1 else 0,
        };
        self.enc.setPipeline(self.ctx.gemm_nn);
        self.enc.setBuffer(a, 0, 0);
        self.enc.setBuffer(b, 0, 1);
        self.enc.setBuffer(y, 0, 2);
        self.enc.setValue(params, 3);
        self.enc.dispatchGroups(
            .{ .width = (n + 15) / 16, .height = (m + 15) / 16 },
            .{ .width = 16, .height = 16 },
        );
    }

    pub fn layerNorm(self: *Batch, x: Buffer, gamma: Buffer, beta: Buffer, y: Buffer, rows: usize, cols: usize, eps: f32) void {
        const NormParams = extern struct { rows: u32, cols: u32, eps: f32 };
        const params: NormParams = .{ .rows = @intCast(rows), .cols = @intCast(cols), .eps = eps };
        self.enc.setPipeline(self.ctx.layer_norm);
        self.enc.setBuffer(x, 0, 0);
        self.enc.setBuffer(gamma, 0, 1);
        self.enc.setBuffer(beta, 0, 2);
        self.enc.setBuffer(y, 0, 3);
        self.enc.setValue(params, 4);
        const tg: usize = if (cols <= 64) 64 else if (cols <= 128) 128 else 256;
        self.enc.dispatchGroups(.{ .width = rows }, .{ .width = tg });
    }

    pub fn layerNormW(self: *Batch, x: Buffer, gamma_h: []const f32, beta_h: []const f32, y: Buffer, rows: usize, cols: usize, eps: f32) Error!void {
        const g = try self.ctx.getWeight(gamma_h);
        const b = try self.ctx.getWeight(beta_h);
        self.layerNorm(x, g, b, y, rows, cols, eps);
    }

    pub fn gelu(self: *Batch, x: Buffer, n: usize) void {
        const nu: u32 = @intCast(n);
        self.enc.setPipeline(self.ctx.gelu);
        self.enc.setBuffer(x, 0, 0);
        self.enc.setValue(nu, 1);
        self.enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn leakyRelu(self: *Batch, x: Buffer, n: usize, slope: f32) void {
        const P = extern struct { n: u32, slope: f32 };
        const p: P = .{ .n = @intCast(n), .slope = slope };
        self.enc.setPipeline(self.ctx.leaky_relu);
        self.enc.setBuffer(x, 0, 0);
        self.enc.setValue(p, 1);
        self.enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn relu(self: *Batch, x: Buffer, n: usize) void {
        const nu: u32 = @intCast(n);
        self.enc.setPipeline(self.ctx.relu);
        self.enc.setBuffer(x, 0, 0);
        self.enc.setValue(nu, 1);
        self.enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn sigmoidMul(self: *Batch, dst: Buffer, gate: Buffer, n: usize) void {
        const nu: u32 = @intCast(n);
        self.enc.setPipeline(self.ctx.sigmoid_mul);
        self.enc.setBuffer(dst, 0, 0);
        self.enc.setBuffer(gate, 0, 1);
        self.enc.setValue(nu, 2);
        self.enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn batchNormInfer(self: *Batch, x: Buffer, gamma: Buffer, beta: Buffer, rm: Buffer, rv: Buffer, rows: usize, cols: usize, eps: f32) void {
        const P = extern struct { rows: u32, cols: u32, eps: f32 };
        const p: P = .{ .rows = @intCast(rows), .cols = @intCast(cols), .eps = eps };
        self.enc.setPipeline(self.ctx.batch_norm);
        self.enc.setBuffer(x, 0, 0);
        self.enc.setBuffer(gamma, 0, 1);
        self.enc.setBuffer(beta, 0, 2);
        self.enc.setBuffer(rm, 0, 3);
        self.enc.setBuffer(rv, 0, 4);
        self.enc.setValue(p, 5);
        self.enc.dispatchThreads(.{ .width = cols, .height = rows }, .{ .width = @min(cols, 32), .height = @min(rows, 8) });
    }

    pub fn addInplace(self: *Batch, dst: Buffer, src: Buffer, n: usize) void {
        const nu: u32 = @intCast(n);
        self.enc.setPipeline(self.ctx.add_inplace);
        self.enc.setBuffer(dst, 0, 0);
        self.enc.setBuffer(src, 0, 1);
        self.enc.setValue(nu, 2);
        self.enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn mulInplace(self: *Batch, dst: Buffer, src: Buffer, n: usize) void {
        const nu: u32 = @intCast(n);
        self.enc.setPipeline(self.ctx.mul_inplace);
        self.enc.setBuffer(dst, 0, 0);
        self.enc.setBuffer(src, 0, 1);
        self.enc.setValue(nu, 2);
        self.enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn copyF32(self: *Batch, dst: Buffer, src: Buffer, n: usize) void {
        const nu: u32 = @intCast(n);
        self.enc.setPipeline(self.ctx.copy_f32);
        self.enc.setBuffer(dst, 0, 0);
        self.enc.setBuffer(src, 0, 1);
        self.enc.setValue(nu, 2);
        self.enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn zeroF32(self: *Batch, dst: Buffer, n: usize) void {
        const nu: u32 = @intCast(n);
        self.enc.setPipeline(self.ctx.zero_f32);
        self.enc.setBuffer(dst, 0, 0);
        self.enc.setValue(nu, 1);
        self.enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn scaleInplace(self: *Batch, x: Buffer, n: usize, s: f32) void {
        const P = extern struct { n: u32, s: f32 };
        const p: P = .{ .n = @intCast(n), .s = s };
        self.enc.setPipeline(self.ctx.scale_inplace);
        self.enc.setBuffer(x, 0, 0);
        self.enc.setValue(p, 1);
        self.enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn sigmoid(self: *Batch, x: Buffer, n: usize) void {
        const nu: u32 = @intCast(n);
        self.enc.setPipeline(self.ctx.sigmoid_k);
        self.enc.setBuffer(x, 0, 0);
        self.enc.setValue(nu, 1);
        self.enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn unscale(self: *Batch, x: Buffer, scale: Buffer, mean: Buffer, rows: usize, cols: usize) void {
        const P = extern struct { rows: u32, cols: u32 };
        const p: P = .{ .rows = @intCast(rows), .cols = @intCast(cols) };
        self.enc.setPipeline(self.ctx.unscale_k);
        self.enc.setBuffer(x, 0, 0);
        self.enc.setBuffer(scale, 0, 1);
        self.enc.setBuffer(mean, 0, 2);
        self.enc.setValue(p, 3);
        self.enc.dispatchThreads(.{ .width = cols, .height = rows }, .{ .width = @min(cols, 32), .height = @min(rows, 8) });
    }

    pub fn gineSelfScale(self: *Batch, x: Buffer, agg: Buffer, n_v: usize, d: usize, scale_self: f32) void {
        const P = extern struct { n_v: u32, n_e: u32, n_mols: u32, d: u32, scale_self: f32 };
        const p: P = .{ .n_v = @intCast(n_v), .n_e = 0, .n_mols = 0, .d = @intCast(d), .scale_self = scale_self };
        const n = n_v * d;
        self.enc.setPipeline(self.ctx.gine_self_scale);
        self.enc.setBuffer(x, 0, 0);
        self.enc.setBuffer(agg, 0, 1);
        self.enc.setValue(p, 2);
        self.enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn gineMsgAdd(self: *Batch, agg: Buffer, x: Buffer, e_proj: Buffer, src_idx: Buffer, dst_idx: Buffer, n_e: usize, d: usize) void {
        if (n_e == 0) return;
        const P = extern struct { n_v: u32, n_e: u32, n_mols: u32, d: u32, scale_self: f32 };
        const p: P = .{ .n_v = 0, .n_e = @intCast(n_e), .n_mols = 0, .d = @intCast(d), .scale_self = 0.0 };
        self.enc.setPipeline(self.ctx.gine_msg_add);
        self.enc.setBuffer(agg, 0, 0);
        self.enc.setBuffer(x, 0, 1);
        self.enc.setBuffer(e_proj, 0, 2);
        self.enc.setBuffer(src_idx, 0, 3);
        self.enc.setBuffer(dst_idx, 0, 4);
        self.enc.setValue(p, 5);
        self.enc.dispatchThreads(.{ .width = d, .height = n_e }, .{ .width = @min(d, 32), .height = @min(n_e, 8) });
    }

    pub fn vnLogsumPool(self: *Batch, x: Buffer, vn_feat: Buffer, offsets: Buffer, vn_pool: Buffer, n_mols: usize, d: usize) void {
        const P = extern struct { n_v: u32, n_e: u32, n_mols: u32, d: u32, scale_self: f32 };
        const p: P = .{ .n_v = 0, .n_e = 0, .n_mols = @intCast(n_mols), .d = @intCast(d), .scale_self = 0.0 };
        self.enc.setPipeline(self.ctx.vn_logsum_pool);
        self.enc.setBuffer(x, 0, 0);
        self.enc.setBuffer(vn_feat, 0, 1);
        self.enc.setBuffer(offsets, 0, 2);
        self.enc.setBuffer(vn_pool, 0, 3);
        self.enc.setValue(p, 4);
        self.enc.dispatchThreads(.{ .width = d, .height = n_mols }, .{ .width = @min(d, 32), .height = @min(n_mols, 8) });
    }

    pub fn vnBroadcastAdd(self: *Batch, x: Buffer, vn_add: Buffer, batch_idx: Buffer, n_v: usize, d: usize) void {
        const P = extern struct { n_v: u32, n_e: u32, n_mols: u32, d: u32, scale_self: f32 };
        const p: P = .{ .n_v = @intCast(n_v), .n_e = 0, .n_mols = 0, .d = @intCast(d), .scale_self = 0.0 };
        self.enc.setPipeline(self.ctx.vn_broadcast_add);
        self.enc.setBuffer(x, 0, 0);
        self.enc.setBuffer(vn_add, 0, 1);
        self.enc.setBuffer(batch_idx, 0, 2);
        self.enc.setValue(p, 3);
        self.enc.dispatchThreads(.{ .width = d, .height = n_v }, .{ .width = @min(d, 32), .height = @min(n_v, 8) });
    }

    pub fn maxPoolBatch(self: *Batch, x: Buffer, offsets: Buffer, out: Buffer, n_mols: usize, d: usize) void {
        const P = extern struct { n_v: u32, n_e: u32, n_mols: u32, d: u32, scale_self: f32 };
        const p: P = .{ .n_v = 0, .n_e = 0, .n_mols = @intCast(n_mols), .d = @intCast(d), .scale_self = 0.0 };
        self.enc.setPipeline(self.ctx.max_pool_batch);
        self.enc.setBuffer(x, 0, 0);
        self.enc.setBuffer(offsets, 0, 1);
        self.enc.setBuffer(out, 0, 2);
        self.enc.setValue(p, 3);
        self.enc.dispatchThreads(.{ .width = d, .height = n_mols }, .{ .width = @min(d, 32), .height = @min(n_mols, 8) });
    }

    pub fn mhaPadBatch(self: *Batch, q: Buffer, k: Buffer, v: Buffer, seq_lens: Buffer, out: Buffer, n_batch: usize, max_seq: usize, heads: usize, head_dim: usize, scale: f32) void {
        const P = extern struct { batch: u32, max_seq: u32, heads: u32, head_dim: u32, scale: f32 };
        const p: P = .{ .batch = @intCast(n_batch), .max_seq = @intCast(max_seq), .heads = @intCast(heads), .head_dim = @intCast(head_dim), .scale = scale };
        const tg: usize = if (max_seq <= 32) 32 else if (max_seq <= 64) 64 else if (max_seq <= 128) 128 else 256;
        self.enc.setPipeline(self.ctx.mha_pad_batch);
        self.enc.setBuffer(q, 0, 0);
        self.enc.setBuffer(k, 0, 1);
        self.enc.setBuffer(v, 0, 2);
        self.enc.setBuffer(seq_lens, 0, 3);
        self.enc.setBuffer(out, 0, 4);
        self.enc.setValue(p, 5);
        self.enc.dispatchGroups(.{ .width = heads, .height = max_seq, .depth = n_batch }, .{ .width = tg });
    }

    pub fn meanPoolMaskedBatch(self: *Batch, x: Buffer, seq_lens: Buffer, out: Buffer, n_batch: usize, max_seq: usize, heads: usize, head_dim: usize) void {
        const P = extern struct { batch: u32, max_seq: u32, heads: u32, head_dim: u32, scale: f32 };
        const p: P = .{ .batch = @intCast(n_batch), .max_seq = @intCast(max_seq), .heads = @intCast(heads), .head_dim = @intCast(head_dim), .scale = 0.0 };
        const dim = heads * head_dim;
        self.enc.setPipeline(self.ctx.mean_pool_masked_batch);
        self.enc.setBuffer(x, 0, 0);
        self.enc.setBuffer(seq_lens, 0, 1);
        self.enc.setBuffer(out, 0, 2);
        self.enc.setValue(p, 3);
        self.enc.dispatchThreads(.{ .width = dim, .height = n_batch }, .{ .width = @min(dim, 32), .height = @min(n_batch, 8) });
    }

    pub fn clsPoolBatch(self: *Batch, x: Buffer, out: Buffer, n_batch: usize, max_seq: usize, heads: usize, head_dim: usize) void {
        const P = extern struct { batch: u32, max_seq: u32, heads: u32, head_dim: u32, scale: f32 };
        const p: P = .{ .batch = @intCast(n_batch), .max_seq = @intCast(max_seq), .heads = @intCast(heads), .head_dim = @intCast(head_dim), .scale = 0.0 };
        const dim = heads * head_dim;
        self.enc.setPipeline(self.ctx.cls_pool_batch);
        self.enc.setBuffer(x, 0, 0);
        self.enc.setBuffer(out, 0, 1);
        self.enc.setValue(p, 2);
        self.enc.dispatchThreads(.{ .width = dim, .height = n_batch }, .{ .width = @min(dim, 32), .height = @min(n_batch, 8) });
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
        const P = extern struct { n_tot: u32, e_tot: u32, n_mols: u32, nh: u32, hd: u32, scale: f32, clamp: f32 };
        const p: P = .{ .n_tot = 0, .e_tot = @intCast(e_tot), .n_mols = 0, .nh = @intCast(nh), .hd = @intCast(hd), .scale = scale, .clamp = clamp_val };
        self.enc.setPipeline(self.ctx.grit_edge_score);
        self.enc.setBuffer(k, 0, 0);
        self.enc.setBuffer(q, 0, 1);
        self.enc.setBuffer(e_proj, 0, 2);
        self.enc.setBuffer(aw, 0, 3);
        self.enc.setBuffer(rwpe_bias, 0, 4);
        self.enc.setBuffer(edge_src, 0, 5);
        self.enc.setBuffer(edge_dst, 0, 6);
        self.enc.setBuffer(w_e, 0, 7);
        self.enc.setBuffer(logits, 0, 8);
        self.enc.setValue(p, 9);
        self.enc.dispatchThreads(.{ .width = nh, .height = e_tot }, .{ .width = @min(nh, 16), .height = @min(e_tot, 16) });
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
        const P = extern struct { n_tot: u32, e_tot: u32, n_mols: u32, nh: u32, hd: u32, scale: f32, clamp: f32 };
        const p: P = .{ .n_tot = @intCast(n_tot), .e_tot = 0, .n_mols = 0, .nh = @intCast(nh), .hd = @intCast(hd), .scale = 0.0, .clamp = 0.0 };
        self.enc.setPipeline(self.ctx.grit_agg_csr);
        self.enc.setBuffer(logits, 0, 0);
        self.enc.setBuffer(v, 0, 1);
        self.enc.setBuffer(w_e, 0, 2);
        self.enc.setBuffer(verow, 0, 3);
        self.enc.setBuffer(deg_coef, 0, 4);
        self.enc.setBuffer(log_deg, 0, 5);
        self.enc.setBuffer(in_row_ptr, 0, 6);
        self.enc.setBuffer(in_edge_ids, 0, 7);
        self.enc.setBuffer(edge_src, 0, 8);
        self.enc.setBuffer(w_v, 0, 9);
        self.enc.setValue(p, 10);
        self.enc.dispatchThreads(.{ .width = nh, .height = n_tot }, .{ .width = @min(nh, 16), .height = @min(n_tot, 16) });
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
        const P = extern struct { n_tot: u32, e_tot: u32, n_mols: u32, nh: u32, hd: u32, scale: f32, clamp: f32 };
        const p: P = .{ .n_tot = 0, .e_tot = 0, .n_mols = @intCast(n_mols), .nh = @intCast(nh), .hd = @intCast(hd), .scale = 0.0, .clamp = 0.0 };
        self.enc.setPipeline(self.ctx.grit_pool_batch);
        self.enc.setBuffer(gate_scores, 0, 0);
        self.enc.setBuffer(val, 0, 1);
        self.enc.setBuffer(offsets, 0, 2);
        self.enc.setBuffer(out, 0, 3);
        self.enc.setValue(p, 4);
        self.enc.dispatchThreads(.{ .width = nh, .height = n_mols }, .{ .width = @min(nh, 16), .height = @min(n_mols, 16) });
    }

    pub fn splitQkv(self: *Batch, qkv: Buffer, q: Buffer, k: Buffer, v: Buffer, seq: usize, dim: usize) void {
        const P = extern struct { seq: u32, dim: u32 };
        const p: P = .{ .seq = @intCast(seq), .dim = @intCast(dim) };
        self.enc.setPipeline(self.ctx.split_qkv);
        self.enc.setBuffer(qkv, 0, 0);
        self.enc.setBuffer(q, 0, 1);
        self.enc.setBuffer(k, 0, 2);
        self.enc.setBuffer(v, 0, 3);
        self.enc.setValue(p, 4);
        self.enc.dispatchThreads(.{ .width = dim, .height = seq }, .{ .width = @min(dim, 32), .height = @min(seq, 8) });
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
        const p: P = .{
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
        self.enc.setPipeline(self.ctx.mha_biased);
        self.enc.setBuffer(q, 0, 0);
        self.enc.setBuffer(k, 0, 1);
        self.enc.setBuffer(v, 0, 2);
        self.enc.setBuffer(bias orelse self.ctx.dummy_buf, 0, 3);
        self.enc.setBuffer(out, 0, 4);
        self.enc.setBuffer(bias_out orelse self.ctx.dummy_buf, 0, 5);
        self.enc.setValue(p, 6);
        self.enc.dispatchGroups(.{ .width = heads, .height = seq }, .{ .width = tg });
    }

    pub fn dmpnnMsg(self: *Batch, m_v: Buffer, h_cur: Buffer, src_idx: Buffer, rev_idx: Buffer, msg: Buffer, n_edges: usize, d_h: usize) void {
        const P = extern struct { n_edges: u32, d_h: u32, act_kind: u32, slope: f32 };
        const p: P = .{ .n_edges = @intCast(n_edges), .d_h = @intCast(d_h), .act_kind = 0, .slope = 0.1 };
        self.enc.setPipeline(self.ctx.dmpnn_msg);
        self.enc.setBuffer(m_v, 0, 0);
        self.enc.setBuffer(h_cur, 0, 1);
        self.enc.setBuffer(src_idx, 0, 2);
        self.enc.setBuffer(rev_idx, 0, 3);
        self.enc.setBuffer(msg, 0, 4);
        self.enc.setValue(p, 5);
        self.enc.dispatchThreads(.{ .width = d_h, .height = n_edges }, .{ .width = @min(d_h, 32), .height = @min(n_edges, 8) });
    }

    pub fn dmpnnHUpdate(self: *Batch, h0: Buffer, wh: Buffer, h_cur: Buffer, n_edges: usize, d_h: usize, act: ActKind, slope: f32) void {
        const P = extern struct { n_edges: u32, d_h: u32, act_kind: u32, slope: f32 };
        const p: P = .{ .n_edges = @intCast(n_edges), .d_h = @intCast(d_h), .act_kind = @backingInt(act), .slope = slope };
        const n = n_edges * d_h;
        self.enc.setPipeline(self.ctx.dmpnn_h_update);
        self.enc.setBuffer(h0, 0, 0);
        self.enc.setBuffer(wh, 0, 1);
        self.enc.setBuffer(h_cur, 0, 2);
        self.enc.setValue(p, 3);
        self.enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn scatterAdd(self: *Batch, dst: Buffer, src: Buffer, dst_idx: Buffer, n_edges: usize, d_h: usize) void {
        const P = extern struct { n_edges: u32, d_h: u32, act_kind: u32, slope: f32 };
        const p: P = .{ .n_edges = @intCast(n_edges), .d_h = @intCast(d_h), .act_kind = 0, .slope = 0.0 };
        self.enc.setPipeline(self.ctx.scatter_add);
        self.enc.setBuffer(dst, 0, 0);
        self.enc.setBuffer(src, 0, 1);
        self.enc.setBuffer(dst_idx, 0, 2);
        self.enc.setValue(p, 3);
        self.enc.dispatchThreads(.{ .width = d_h, .height = n_edges }, .{ .width = @min(d_h, 32), .height = @min(n_edges, 8) });
    }

    pub fn scaleAddRow(self: *Batch, dst: Buffer, src: Buffer, w_row: Buffer, rows: usize, cols: usize) void {
        const P = extern struct { rows: u32, cols: u32 };
        const p: P = .{ .rows = @intCast(rows), .cols = @intCast(cols) };
        self.enc.setPipeline(self.ctx.scale_add_row);
        self.enc.setBuffer(dst, 0, 0);
        self.enc.setBuffer(src, 0, 1);
        self.enc.setBuffer(w_row, 0, 2);
        self.enc.setValue(p, 3);
        self.enc.dispatchThreads(.{ .width = cols, .height = rows }, .{ .width = @min(cols, 32), .height = @min(rows, 8) });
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
        const P = extern struct { seq: u32, heads: u32, head_dim: u32, rf: u32, eps: f32 };
        const p: P = .{ .seq = @intCast(seq), .heads = @intCast(heads), .head_dim = @intCast(head_dim), .rf = @intCast(rf), .eps = eps };
        const tg: usize = @min(@max(seq, 32), 256);
        self.enc.setPipeline(self.ctx.molformer_linattn);
        self.enc.setBuffer(q, 0, 0);
        self.enc.setBuffer(k, 0, 1);
        self.enc.setBuffer(v, 0, 2);
        self.enc.setBuffer(cos_tab, 0, 3);
        self.enc.setBuffer(sin_tab, 0, 4);
        self.enc.setBuffer(fm_w, 0, 5);
        self.enc.setBuffer(ctx_out, 0, 6);
        self.enc.setBuffer(phi_q_buf, 0, 7);
        self.enc.setBuffer(phi_k_buf, 0, 8);
        self.enc.setValue(p, 9);
        self.enc.dispatchGroups(.{ .width = heads }, .{ .width = tg });
    }

    pub fn permuteNNHtoHNN(self: *Batch, src: Buffer, dst: Buffer, n: usize, h: usize) void {
        const P = extern struct { n: u32, h: u32 };
        const p: P = .{ .n = @intCast(n), .h = @intCast(h) };
        self.enc.setPipeline(self.ctx.permute_nnh_to_hnn);
        self.enc.setBuffer(src, 0, 0);
        self.enc.setBuffer(dst, 0, 1);
        self.enc.setValue(p, 2);
        self.enc.dispatchThreads(.{ .width = h, .height = n, .depth = n }, .{ .width = @min(h, 16), .height = @min(n, 4), .depth = @min(n, 4) });
    }

    pub fn unimol2OpmOuter(self: *Batch, ab: Buffer, out: Buffer, n: usize, d_hid: usize, scale: f32) void {
        const P = extern struct { n: u32, d_hid: u32, scale: f32, eps: f32 };
        const p: P = .{ .n = @intCast(n), .d_hid = @intCast(d_hid), .scale = scale, .eps = 1e-3 };
        const d2 = d_hid * d_hid;
        self.enc.setPipeline(self.ctx.unimol2_opm_outer);
        self.enc.setBuffer(ab, 0, 0);
        self.enc.setBuffer(out, 0, 1);
        self.enc.setValue(p, 2);
        self.enc.dispatchThreads(.{ .width = d2, .height = n, .depth = n }, .{ .width = 64, .height = 1, .depth = 1 });
    }

    pub fn unimol2TrimulMatmul(self: *Batch, ab: Buffer, out: Buffer, n: usize, d_hid: usize) void {
        const P = extern struct { n: u32, d_hid: u32, scale: f32, eps: f32 };
        const p: P = .{ .n = @intCast(n), .d_hid = @intCast(d_hid), .scale = 1.0, .eps = 0.0 };
        self.enc.setPipeline(self.ctx.unimol2_trimul_matmul);
        self.enc.setBuffer(ab, 0, 0);
        self.enc.setBuffer(out, 0, 1);
        self.enc.setValue(p, 2);
        self.enc.dispatchThreads(.{ .width = d_hid, .height = n, .depth = n }, .{ .width = @min(d_hid, 32), .height = @min(n, 4), .depth = @min(n, 2) });
    }

    pub fn meanPool(self: *Batch, x: Buffer, out: Buffer, rows: usize, cols: usize) void {
        const P = extern struct { rows: u32, cols: u32 };
        const p: P = .{ .rows = @intCast(rows), .cols = @intCast(cols) };
        self.enc.setPipeline(self.ctx.mean_pool);
        self.enc.setBuffer(x, 0, 0);
        self.enc.setBuffer(out, 0, 1);
        self.enc.setValue(p, 2);
        self.enc.dispatchThreads(.{ .width = cols }, .{ .width = @min(cols, 256) });
    }

    pub fn batchPool(self: *Batch, x: Buffer, offsets: Buffer, out: Buffer, n_atoms: usize, n_mols: usize, cols: usize, mode: u32) void {
        const P = extern struct { n_atoms: u32, n_mols: u32, cols: u32, mode: u32 };
        const p: P = .{ .n_atoms = @intCast(n_atoms), .n_mols = @intCast(n_mols), .cols = @intCast(cols), .mode = mode };
        self.enc.setPipeline(self.ctx.batch_pool);
        self.enc.setBuffer(x, 0, 0);
        self.enc.setBuffer(offsets, 0, 1);
        self.enc.setBuffer(out, 0, 2);
        self.enc.setValue(p, 3);
        self.enc.dispatchThreads(.{ .width = cols, .height = n_mols }, .{ .width = @min(cols, 32), .height = @min(n_mols, 8) });
    }

    pub fn concat2(self: *Batch, a: Buffer, b: Buffer, out: Buffer, rows: usize, da: usize, db: usize) void {
        const P = extern struct { rows: u32, da: u32, db: u32 };
        const p: P = .{ .rows = @intCast(rows), .da = @intCast(da), .db = @intCast(db) };
        self.enc.setPipeline(self.ctx.concat2);
        self.enc.setBuffer(a, 0, 0);
        self.enc.setBuffer(b, 0, 1);
        self.enc.setBuffer(out, 0, 2);
        self.enc.setValue(p, 3);
        const tot = da + db;
        self.enc.dispatchThreads(.{ .width = tot, .height = rows }, .{ .width = @min(tot, 32), .height = @min(rows, 8) });
    }

    pub fn concat3(self: *Batch, a: Buffer, b: Buffer, c: Buffer, out: Buffer, rows: usize, da: usize, db: usize, dc: usize) void {
        const P = extern struct { rows: u32, da: u32, db: u32, dc: u32 };
        const p: P = .{ .rows = @intCast(rows), .da = @intCast(da), .db = @intCast(db), .dc = @intCast(dc) };
        self.enc.setPipeline(self.ctx.concat3);
        self.enc.setBuffer(a, 0, 0);
        self.enc.setBuffer(b, 0, 1);
        self.enc.setBuffer(c, 0, 2);
        self.enc.setBuffer(out, 0, 3);
        self.enc.setValue(p, 4);
        const tot = da + db + dc;
        self.enc.dispatchThreads(.{ .width = tot, .height = rows }, .{ .width = @min(tot, 32), .height = @min(rows, 8) });
    }

    pub fn commitAndWait(self: *Batch) Error!void {
        if (self.ended) return;
        self.enc.end();
        self.cb.commit();
        var diag: Diag = .{};
        try self.cb.wait(&diag);
        self.ended = true;
    }

    pub fn deinit(self: *Batch) void {
        if (!self.ended) {
            self.enc.end();
            self.ended = true;
        }
        self.ctx.resetScratch();
        self.pool.pop();
    }
};

pub const Context = struct {
    allocator: std.mem.Allocator,
    obj: Id,
    queue: Id,
    library: Id,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,
    max_buffer: usize,

    // Pipelines
    gemm_nt_sg: Pipeline,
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
    dummy_buf: Buffer = undefined,

    pub fn open(diag: *Diag) Error!Context {
        return openWithAllocator(std.heap.smp_allocator, diag);
    }

    pub fn openWithAllocator(allocator: std.mem.Allocator, diag: *Diag) Error!Context {
        if (comptime !enabled) {
            diag.set("Metal requires Apple silicon macOS (aarch64-macos)", .{});
            return error.MetalUnavailable;
        }
        if (load() == null) {
            diag.set("cannot load Metal.framework or libobjc", .{});
            return error.MetalUnavailable;
        }
        const pool = AutoreleasePool.push();
        defer pool.pop();

        const dev = rt().create_device() orelse {
            diag.set("MTLCreateSystemDefaultDevice returned nil", .{});
            return error.MetalUnavailable;
        };
        errdefer release(dev);

        const queue = send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("newCommandQueue")) orelse {
            diag.set("cannot create Metal command queue", .{});
            return error.MetalUnavailable;
        };
        errdefer release(queue);

        const opts_cls = class("MTLCompileOptions") orelse return error.MetalUnavailable;
        const opts = send(fn (Id, Sel) callconv(.c) ?Id)(send(fn (Id, Sel) callconv(.c) ?Id)(opts_cls, sel("alloc")).?, sel("init")) orelse return error.MetalUnavailable;
        defer release(opts);
        // Disable fast-math for strict FP32 parity against PyTorch.
        send(fn (Id, Sel, bool) callconv(.c) void)(opts, sel("setFastMathEnabled:"), false);
        send(fn (Id, Sel, usize) callconv(.c) void)(opts, sel("setLanguageVersion:"), 0x30001);

        const src = nsString(msl_source.ptr) orelse {
            diag.set("cannot construct NSString for MSL source", .{});
            return error.ShaderCompileFailed;
        };
        var err: ?Id = null;
        const lib = send(fn (Id, Sel, Id, Id, *?Id) callconv(.c) ?Id)(dev, sel("newLibraryWithSource:options:error:"), src, opts, &err) orelse {
            diag.set("Metal shader compile failed: {s}", .{errorText(err)});
            return error.ShaderCompileFailed;
        };
        errdefer release(lib);

        var ctx: Context = .{
            .allocator = allocator,
            .obj = dev,
            .queue = queue,
            .library = lib,
            .max_buffer = send(fn (Id, Sel) callconv(.c) usize)(dev, sel("maxBufferLength")),
            .gemm_nt_sg = try makePipeline(dev, lib, "gemm_nt_sg_f32", diag),
            .gemm_nt = try makePipeline(dev, lib, "gemm_nt_f32", diag),
            .gemv_nt = try makePipeline(dev, lib, "gemv_nt_f32", diag),
            .gemm_nn = try makePipeline(dev, lib, "gemm_nn_f32", diag),
            .layer_norm = try makePipeline(dev, lib, "layer_norm_f32", diag),
            .gelu = try makePipeline(dev, lib, "gelu_f32", diag),
            .leaky_relu = try makePipeline(dev, lib, "leaky_relu_f32", diag),
            .relu = try makePipeline(dev, lib, "relu_f32", diag),
            .sigmoid_mul = try makePipeline(dev, lib, "sigmoid_mul_f32", diag),
            .batch_norm = try makePipeline(dev, lib, "batch_norm_infer_f32", diag),
            .mha_biased = try makePipeline(dev, lib, "mha_biased_f32", diag),
            .add_inplace = try makePipeline(dev, lib, "add_inplace_f32", diag),
            .mul_inplace = try makePipeline(dev, lib, "mul_inplace_f32", diag),
            .copy_f32 = try makePipeline(dev, lib, "copy_f32", diag),
            .zero_f32 = try makePipeline(dev, lib, "zero_f32", diag),
            .scale_inplace = try makePipeline(dev, lib, "scale_inplace_f32", diag),
            .split_qkv = try makePipeline(dev, lib, "split_qkv_f32", diag),
            .dmpnn_msg = try makePipeline(dev, lib, "dmpnn_msg_f32", diag),
            .dmpnn_h_update = try makePipeline(dev, lib, "dmpnn_h_update_f32", diag),
            .scatter_add = try makePipeline(dev, lib, "scatter_add_f32", diag),
            .scale_add_row = try makePipeline(dev, lib, "scale_add_row_f32", diag),
            .molformer_linattn = try makePipeline(dev, lib, "molformer_linattn_f32", diag),
            .permute_nnh_to_hnn = try makePipeline(dev, lib, "permute_nnh_to_hnn_f32", diag),
            .unimol2_opm_outer = try makePipeline(dev, lib, "unimol2_opm_outer_f32", diag),
            .unimol2_trimul_matmul = try makePipeline(dev, lib, "unimol2_trimul_matmul_f32", diag),
            .mean_pool = try makePipeline(dev, lib, "mean_pool_f32", diag),
            .batch_pool = try makePipeline(dev, lib, "batch_pool_f32", diag),
            .concat2 = try makePipeline(dev, lib, "concat2_f32", diag),
            .concat3 = try makePipeline(dev, lib, "concat3_f32", diag),
            .sigmoid_k = try makePipeline(dev, lib, "sigmoid_f32", diag),
            .unscale_k = try makePipeline(dev, lib, "unscale_f32", diag),
            .gine_self_scale = try makePipeline(dev, lib, "gine_self_scale_f32", diag),
            .gine_msg_add = try makePipeline(dev, lib, "gine_msg_add_f32", diag),
            .vn_logsum_pool = try makePipeline(dev, lib, "vn_logsum_pool_f32", diag),
            .vn_broadcast_add = try makePipeline(dev, lib, "vn_broadcast_add_f32", diag),
            .max_pool_batch = try makePipeline(dev, lib, "max_pool_batch_f32", diag),
            .mha_pad_batch = try makePipeline(dev, lib, "mha_pad_batch_f32", diag),
            .mean_pool_masked_batch = try makePipeline(dev, lib, "mean_pool_masked_batch_f32", diag),
            .cls_pool_batch = try makePipeline(dev, lib, "cls_pool_batch_f32", diag),
            .grit_edge_score = try makePipeline(dev, lib, "grit_edge_score_f32", diag),
            .grit_agg_csr = try makePipeline(dev, lib, "grit_agg_csr_f32", diag),
            .grit_pool_batch = try makePipeline(dev, lib, "grit_pool_batch_f32", diag),
        };
        const dev_name = nsText(send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("name")));
        ctx.name_len = @min(dev_name.len, ctx.name_buf.len);
        @memcpy(ctx.name_buf[0..ctx.name_len], dev_name[0..ctx.name_len]);
        ctx.dummy_buf = try ctx.bufferUninit(256, diag);
        @memset(ctx.dummy_buf.bytes(), 0);
        return ctx;
    }

    fn makePipeline(dev: Id, lib: Id, comptime kernel: [:0]const u8, diag: *Diag) Error!Pipeline {
        const fname = nsString(kernel.ptr) orelse return error.PipelineFailed;
        const func = send(fn (Id, Sel, Id) callconv(.c) ?Id)(lib, sel("newFunctionWithName:"), fname) orelse {
            diag.set("Metal kernel '{s}' not found", .{kernel});
            return error.PipelineFailed;
        };
        defer release(func);
        var err: ?Id = null;
        const p = send(fn (Id, Sel, Id, *?Id) callconv(.c) ?Id)(dev, sel("newComputePipelineStateWithFunction:error:"), func, &err) orelse {
            diag.set("cannot create pipeline '{s}': {s}", .{ kernel, errorText(err) });
            return error.PipelineFailed;
        };
        return .{
            .obj = p,
            .max_threads = send(fn (Id, Sel) callconv(.c) usize)(p, sel("maxTotalThreadsPerThreadgroup")),
            .simd_width = send(fn (Id, Sel) callconv(.c) usize)(p, sel("threadExecutionWidth")),
        };
    }

    pub fn deinit(self: *Context) void {
        if (comptime !enabled) return;
        self.clearWeightCache();
        for (self.scratch_slabs.items) |b| b.deinit();
        self.scratch_slabs.deinit(self.allocator);
        for (self.large_scratch.items) |b| b.deinit();
        self.large_scratch.deinit(self.allocator);
        self.dummy_buf.deinit();
        self.gemm_nt_sg.deinit();
        self.gemm_nt.deinit();
        self.gemv_nt.deinit();
        self.gemm_nn.deinit();
        self.layer_norm.deinit();
        self.gelu.deinit();
        self.leaky_relu.deinit();
        self.relu.deinit();
        self.sigmoid_mul.deinit();
        self.batch_norm.deinit();
        self.mha_biased.deinit();
        self.add_inplace.deinit();
        self.mul_inplace.deinit();
        self.copy_f32.deinit();
        self.zero_f32.deinit();
        self.scale_inplace.deinit();
        self.split_qkv.deinit();
        self.dmpnn_msg.deinit();
        self.dmpnn_h_update.deinit();
        self.scatter_add.deinit();
        self.scale_add_row.deinit();
        self.molformer_linattn.deinit();
        self.permute_nnh_to_hnn.deinit();
        self.unimol2_opm_outer.deinit();
        self.unimol2_trimul_matmul.deinit();
        self.mean_pool.deinit();
        self.batch_pool.deinit();
        self.concat2.deinit();
        self.concat3.deinit();
        self.sigmoid_k.deinit();
        self.unscale_k.deinit();
        self.gine_self_scale.deinit();
        self.gine_msg_add.deinit();
        self.vn_logsum_pool.deinit();
        self.vn_broadcast_add.deinit();
        self.max_pool_batch.deinit();
        self.mha_pad_batch.deinit();
        self.mean_pool_masked_batch.deinit();
        self.cls_pool_batch.deinit();
        self.grit_edge_score.deinit();
        self.grit_agg_csr.deinit();
        self.grit_pool_batch.deinit();
        release(self.library);
        release(self.queue);
        release(self.obj);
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

    pub fn bufferUninit(self: *Context, len: usize, diag: *Diag) Error!Buffer {
        const n = @max(len, 16);
        if (n > self.max_buffer) {
            diag.set("buffer of {d} bytes exceeds maxBufferLength ({d})", .{ n, self.max_buffer });
            return error.GpuOutOfMemory;
        }
        const obj = send(fn (Id, Sel, usize, usize) callconv(.c) ?Id)(self.obj, sel("newBufferWithLength:options:"), n, 0) orelse {
            diag.set("cannot allocate Metal buffer of {d} bytes", .{n});
            return error.GpuOutOfMemory;
        };
        const p = send(fn (Id, Sel) callconv(.c) ?[*]u8)(obj, sel("contents")) orelse {
            release(obj);
            return error.GpuOutOfMemory;
        };
        return .{ .obj = obj, .ptr = p, .len = n };
    }

    /// Wrap an existing page-aligned mapping as a zero-copy shared Metal buffer.
    pub fn bufferNoCopy(self: *Context, ptr: [*]align(std.heap.page_size_min) u8, len: usize, diag: *Diag) Error!Buffer {
        if (comptime !enabled) return error.MetalUnavailable;
        if (len == 0 or len > self.max_buffer) return error.GpuOutOfMemory;
        const obj = send(fn (Id, Sel, *anyopaque, usize, usize, ?*anyopaque) callconv(.c) ?Id)(
            self.obj,
            sel("newBufferWithBytesNoCopy:length:options:deallocator:"),
            @ptrCast(ptr),
            len,
            0,
            null,
        ) orelse {
            diag.set("newBufferWithBytesNoCopy failed for {d} bytes", .{len});
            return error.GpuOutOfMemory;
        };
        return .{ .obj = obj, .ptr = ptr, .len = len };
    }

    pub fn bufferFromF32(self: *Context, data: []const f32, diag: *Diag) Error!Buffer {
        const b = try self.bufferUninit(data.len * @sizeOf(f32), diag);
        if (data.len > 0) @memcpy(b.slice(f32)[0..data.len], data);
        return b;
    }

    /// Get or upload a GPU-resident weight buffer keyed by `(ptr, len)`.
    /// Uses zero-copy `newBufferWithBytesNoCopy` when page-aligned.
    pub fn getWeight(self: *Context, w: []const f32) Error!Buffer {
        const key: WeightKey = .{ .ptr = @intFromPtr(w.ptr), .len = w.len };
        if (self.weight_cache.get(key)) |buf| return buf;

        var diag: Diag = .{};
        const byte_len = w.len * @sizeOf(f32);
        const page = std.heap.page_size_min;
        const buf = if (byte_len > 0 and key.ptr % page == 0 and byte_len % page == 0)
            self.bufferNoCopy(@ptrCast(@alignCast(@constCast(w.ptr))), byte_len, &diag) catch
                try self.bufferFromF32(w, &diag)
        else
            try self.bufferFromF32(w, &diag);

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
            // Reuse an existing oversized buffer from a completed batch if one is large enough,
            // or replace an undersized slot in-place so oversized allocations never leak monotonically.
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

    pub fn commandBuffer(self: *Context, diag: *Diag) Error!CommandBuffer {
        const cb = send(fn (Id, Sel) callconv(.c) ?Id)(self.queue, sel("commandBufferWithUnretainedReferences")) orelse {
            diag.set("cannot create Metal command buffer", .{});
            return error.GpuCommandFailed;
        };
        return .{ .obj = cb };
    }

    pub fn beginBatch(self: *Context) Error!Batch {
        const pool = AutoreleasePool.push();
        errdefer pool.pop();
        self.resetScratch();
        var diag: Diag = .{};
        const cb = try self.commandBuffer(&diag);
        const enc = try cb.encoder(&diag);
        return .{
            .ctx = self,
            .cb = cb,
            .enc = enc,
            .pool = pool,
        };
    }

    /// Fallback synchronous linear helper using GPU-resident weight cache + scratch arena.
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
        @memcpy(y[0 .. m * n], by.slice(f32)[0 .. m * n]);
    }
};

test "metal scratch arena bounds slabs and oversized allocations across batches" {
    if (comptime !enabled) return;
    var diag: Diag = .{};
    var ctx = Context.openWithAllocator(std.testing.allocator, &diag) catch |err| {
        if (err == error.MetalUnavailable) return;
        return err;
    };
    defer ctx.deinit();

    // Repeated batches with regular + growing oversized allocations should keep
    // both `scratch_slabs` and `large_scratch` strictly bounded.
    for (0..8) |iter| {
        ctx.resetScratch();
        _ = try ctx.acquireScratch(1024 * 1024);
        _ = try ctx.acquireScratch((68 + iter * 4) * 1024 * 1024);
        _ = try ctx.acquireScratch((70 + iter * 4) * 1024 * 1024);
    }
    try std.testing.expectEqual(@as(usize, 1), ctx.scratch_slabs.items.len);
    try std.testing.expectEqual(@as(usize, 2), ctx.large_scratch.items.len);
}
