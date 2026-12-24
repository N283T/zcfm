//! Self-contained Apple Metal compute layer via Objective-C runtime (`dlopen` +
//! `objc_msgSend`) with MSL 3.1 shaders compiled at runtime. No Xcode SDK or
//! extra link flags required beyond libSystem.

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

    pub fn deinit(self: Buffer) void {
        if (comptime enabled) release(self.obj);
    }

    pub fn slice(self: Buffer, comptime T: type) []T {
        const p: [*]T = @ptrCast(@alignCast(self.ptr));
        return p[0 .. self.len / @sizeOf(T)];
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
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(self.obj, sel("setBuffer:offset:atIndex:"), b.obj, offset, index);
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

/// Shared MSL 3.1 kernels for all 5 Chemical Foundation Models.
pub const msl_source: [:0]const u8 =
    \\#include <metal_stdlib>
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
    \\// Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N]) (+ Y)
    \\// Tiled 16x16 threadgroup GEMM with K tile 16 (no fast-math for strict FP32 parity).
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
    \\        for (uint k = 0; k < 16; ++k) {
    \\            acc += As[tid.y][k] * Bs[k][tid.x];
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    if (row < p.M && col < p.N) {
    \\        if (p.has_bias) acc += B[col];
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
    \\    // Exact erf-based GELU matching PyTorch nn.GELU(approximate='none')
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
    \\// Biased Multi-Head Self-Attention: scores[h, i, j] = (q[i,h,:] . k[j,h,:]) * scale + bias[h, i, j]
    \\// One threadgroup per (head, query_row). Supports seq_len <= 1024.
    \\struct AttnParams {
    \\    uint seq;
    \\    uint heads;
    \\    uint head_dim;
    \\    float scale;
    \\    uint has_bias;
    \\    uint bias_strided_bhd; // 1 = bias[h, i, j], 0 = no bias
    \\    uint has_pad;
    \\    uint pad_len; // valid prefix length when has_pad=1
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
    \\    // Online softmax (exact max + sum) over j in [0, valid).
    \\    float m_max = -1e30f;
    \\    threadgroup float scratch[256];
    \\    // Pass 1: scores max
    \\    for (uint j = tid; j < p.seq; j += tg) {
    \\        float s = -1e30f;
    \\        if (j < valid) {
    \\            device const float* kv = K + j * dim + h * p.head_dim;
    \\            float dot = 0.0f;
    \\            for (uint d = 0; d < p.head_dim; ++d) dot += qv[d] * kv[d];
    \\            s = dot * p.scale;
    \\            if (p.has_bias) s += bias[(h * p.seq + qi) * p.seq + j];
    \\        }
    \\        if (p.bias_strided_bhd == 2) {
    \\            bias_out[(h * p.seq + qi) * p.seq + j] = s;
    \\        }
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
    \\    // Pass 2: sum exp
    \\    float sum_e = 0.0f;
    \\    for (uint j = tid; j < valid; j += tg) {
    \\        float s;
    \\        if (p.bias_strided_bhd == 2) {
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
    \\    // Pass 3: weighted sum over V (one thread per head_dim if head_dim <= tg)
    \\    for (uint d = tid; d < p.head_dim; d += tg) {
    \\        float acc = 0.0f;
    \\        for (uint j = 0; j < valid; ++j) {
    \\            float s;
    \\            if (p.bias_strided_bhd == 2) {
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
;

pub const Context = struct {
    obj: Id,
    queue: Id,
    library: Id,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,
    max_buffer: usize,
    gemm: Pipeline,
    layer_norm: Pipeline,
    gelu: Pipeline,
    leaky_relu: Pipeline,
    relu: Pipeline,
    batch_norm: Pipeline,
    mha_biased: Pipeline,
    add_inplace: Pipeline,

    pub fn open(diag: *Diag) Error!Context {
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
            .obj = dev,
            .queue = queue,
            .library = lib,
            .max_buffer = send(fn (Id, Sel) callconv(.c) usize)(dev, sel("maxBufferLength")),
            .gemm = try makePipeline(dev, lib, "gemm_nt_f32", diag),
            .layer_norm = try makePipeline(dev, lib, "layer_norm_f32", diag),
            .gelu = try makePipeline(dev, lib, "gelu_f32", diag),
            .leaky_relu = try makePipeline(dev, lib, "leaky_relu_f32", diag),
            .relu = try makePipeline(dev, lib, "relu_f32", diag),
            .batch_norm = try makePipeline(dev, lib, "batch_norm_infer_f32", diag),
            .mha_biased = try makePipeline(dev, lib, "mha_biased_f32", diag),
            .add_inplace = try makePipeline(dev, lib, "add_inplace_f32", diag),
        };
        const dev_name = nsText(send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("name")));
        ctx.name_len = @min(dev_name.len, ctx.name_buf.len);
        @memcpy(ctx.name_buf[0..ctx.name_len], dev_name[0..ctx.name_len]);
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
        self.gemm.deinit();
        self.layer_norm.deinit();
        self.gelu.deinit();
        self.leaky_relu.deinit();
        self.relu.deinit();
        self.batch_norm.deinit();
        self.mha_biased.deinit();
        self.add_inplace.deinit();
        release(self.library);
        release(self.queue);
        release(self.obj);
        self.* = undefined;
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

    pub fn bufferFromF32(self: *Context, data: []const f32, diag: *Diag) Error!Buffer {
        const b = try self.bufferUninit(data.len * @sizeOf(f32), diag);
        if (data.len > 0) @memcpy(b.slice(f32)[0..data.len], data);
        return b;
    }

    pub fn commandBuffer(self: *Context, diag: *Diag) Error!CommandBuffer {
        const cb = send(fn (Id, Sel) callconv(.c) ?Id)(self.queue, sel("commandBufferWithUnretainedReferences")) orelse {
            diag.set("cannot create Metal command buffer", .{});
            return error.GpuCommandFailed;
        };
        return .{ .obj = cb };
    }

    /// Synchronous Metal Linear: Y[M, N] = X[M, K] @ W[N, K]^T (+ bias)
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
        const pool = AutoreleasePool.push();
        defer pool.pop();
        var diag: Diag = .{};
        const bx = try self.bufferFromF32(x, &diag);
        defer bx.deinit();
        const bw = try self.bufferFromF32(w, &diag);
        defer bw.deinit();
        const bb = if (bias) |b| try self.bufferFromF32(b, &diag) else try self.bufferUninit(16, &diag);
        defer bb.deinit();
        const by = if (accum) try self.bufferFromF32(y, &diag) else try self.bufferUninit(m * n * @sizeOf(f32), &diag);
        defer by.deinit();

        const GemmParams = extern struct { M: u32, N: u32, K: u32, has_bias: u32, accum: u32 };
        const params: GemmParams = .{
            .M = @intCast(m),
            .N = @intCast(n),
            .K = @intCast(k),
            .has_bias = if (bias != null) 1 else 0,
            .accum = if (accum) 1 else 0,
        };

        const cb = try self.commandBuffer(&diag);
        const enc = try cb.encoder(&diag);
        enc.setPipeline(self.gemm);
        enc.setBuffer(bx, 0, 0);
        enc.setBuffer(bw, 0, 1);
        enc.setBuffer(bb, 0, 2);
        enc.setBuffer(by, 0, 3);
        enc.setValue(params, 4);
        enc.dispatchGroups(
            .{ .width = (n + 15) / 16, .height = (m + 15) / 16 },
            .{ .width = 16, .height = 16 },
        );
        enc.end();
        cb.commit();
        try cb.wait(&diag);
        @memcpy(y[0 .. m * n], by.slice(f32)[0 .. m * n]);
    }
};
