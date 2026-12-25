//! Multi-threaded SIMD CPU + Apple Metal + NVIDIA CUDA compute primitives for zcfm.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
pub const metal = @import("metal.zig");
pub const cuda = @import("cuda.zig");
pub const gpu = @import("gpu.zig");

pub const Vec8 = @Vector(8, f32);
pub const Vec4 = @Vector(4, f32);

pub const Backend = enum {
    auto,
    cpu,
    metal,
    cuda,
};

// ============================================================================
// Optional macOS Accelerate AMX (`cblas_sgemm`) dynamic loader
// ============================================================================

const CblasSgemmFn = *const fn (
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    b: [*]const f32,
    ldb: c_int,
    beta: f32,
    c: [*]f32,
    ldc: c_int,
) callconv(.c) void;

const CBLAS_ROW_MAJOR: c_int = 101;
const CBLAS_NO_TRANS: c_int = 111;
const CBLAS_TRANS: c_int = 112;

var accel_sgemm: ?CblasSgemmFn = null;
var accel_once: std.atomic.Value(u8) = .init(0);

fn getAccelerateSgemm() ?CblasSgemmFn {
    if (comptime builtin.os.tag != .macos) return null;
    switch (accel_once.load(.acquire)) {
        1 => return null,
        2 => return accel_sgemm,
        else => {},
    }
    const handle = std.c.dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", .{ .LAZY = true });
    const sym = if (handle) |h| std.c.dlsym(h, "cblas_sgemm") else null;
    if (sym) |s| {
        accel_sgemm = @ptrCast(@alignCast(s));
        accel_once.store(2, .release);
        return accel_sgemm;
    }
    accel_once.store(1, .release);
    return null;
}

// ============================================================================
// Engine (CPU thread pool + optional Metal/CUDA GPU context)
// ============================================================================

pub const Engine = struct {
    allocator: Allocator,
    backend: Backend,
    gpu_ctx: ?gpu.Context = null,
    n_threads: usize = 1,

    pub fn init(allocator: Allocator, backend: Backend) !Engine {
        var eng: Engine = .{
            .allocator = allocator,
            .backend = backend,
            .n_threads = @max(@as(usize, 1), @min(std.Thread.getCpuCount() catch 1, 16)),
        };
        switch (backend) {
            .cpu => {},
            .metal => {
                var diag: metal.Diag = .{};
                eng.gpu_ctx = try gpu.Context.openMetal(&diag);
            },
            .cuda => {
                var diag: cuda.Diag = .{};
                eng.gpu_ctx = try gpu.Context.openCuda(&diag);
            },
            .auto => {
                if (cuda.enabled) {
                    var diag: cuda.Diag = .{};
                    if (gpu.Context.openCuda(&diag)) |ctx| {
                        eng.gpu_ctx = ctx;
                        eng.backend = .cuda;
                    } else |_| {
                        eng.backend = .cpu;
                    }
                } else if (metal.enabled) {
                    var diag: metal.Diag = .{};
                    if (gpu.Context.openMetal(&diag)) |ctx| {
                        eng.gpu_ctx = ctx;
                        eng.backend = .metal;
                    } else |_| {
                        eng.backend = .cpu;
                    }
                } else {
                    eng.backend = .cpu;
                }
            },
        }
        return eng;
    }

    pub fn deinit(self: *Engine) void {
        if (self.gpu_ctx) |*ctx| ctx.deinit();
        self.* = undefined;
    }

    pub fn deviceName(self: *const Engine) []const u8 {
        if (self.gpu_ctx) |*ctx| return ctx.name();
        return switch (builtin.cpu.arch) {
            .aarch64 => "CPU (aarch64 NEON + Accelerate)",
            .x86_64 => "CPU (x86_64 SIMD)",
            else => "CPU",
        };
    }

    /// Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N]) (+ Y if accum)
    pub fn linear(
        self: *Engine,
        x: []const f32,
        w: []const f32,
        bias: ?[]const f32,
        y: []f32,
        m: usize,
        n: usize,
        k: usize,
        accum: bool,
    ) !void {
        if (m == 0 or n == 0 or k == 0) return;
        if (self.gpu_ctx) |*ctx| {
            return ctx.linearF32(x, w, bias, y, m, n, k, accum);
        }
        linearCpu(x, w, bias, y, m, n, k, accum);
    }

    /// Elementwise GELU (exact erf formula matching PyTorch nn.GELU()).
    pub fn geluInplace(self: *Engine, x: []f32) void {
        _ = self;
        geluInplaceCpu(x);
    }

    /// Elementwise LeakyReLU(slope).
    pub fn leakyReluInplace(self: *Engine, x: []f32, slope: f32) void {
        _ = self;
        leakyReluInplaceCpu(x, slope);
    }

    /// Elementwise ReLU.
    pub fn reluInplace(self: *Engine, x: []f32) void {
        _ = self;
        reluInplaceCpu(x);
    }

    /// Row-wise LayerNorm: out[r, c] = (x[r, c] - mean) * rsqrt(var + eps) * gamma[c] + beta[c].
    pub fn layerNorm(
        self: *Engine,
        x: []const f32,
        gamma: []const f32,
        beta: []const f32,
        out: []f32,
        rows: usize,
        cols: usize,
        eps: f32,
    ) void {
        _ = self;
        layerNormCpu(x, gamma, beta, out, rows, cols, eps);
    }

    /// Inference BatchNorm1d in-place on [rows, cols].
    pub fn batchNormInferInplace(
        self: *Engine,
        x: []f32,
        gamma: []const f32,
        beta: []const f32,
        running_mean: []const f32,
        running_var: []const f32,
        rows: usize,
        cols: usize,
        eps: f32,
    ) void {
        _ = self;
        batchNormInferInplaceCpu(x, gamma, beta, running_mean, running_var, rows, cols, eps);
    }
};

// ============================================================================
// Pure CPU SIMD Kernels
// ============================================================================

pub fn dotSimd(a: [*]const f32, b: [*]const f32, n: usize) f32 {
    var acc0: Vec8 = @splat(0.0);
    var acc1: Vec8 = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const a0: Vec8 = a[i..][0..8].*;
        const b0: Vec8 = b[i..][0..8].*;
        const a1: Vec8 = a[i + 8 ..][0..8].*;
        const b1: Vec8 = b[i + 8 ..][0..8].*;
        acc0 = @mulAdd(Vec8, a0, b0, acc0);
        acc1 = @mulAdd(Vec8, a1, b1, acc1);
    }
    var sum: f32 = @reduce(.Add, acc0 + acc1);
    while (i + 4 <= n) : (i += 4) {
        const a4: Vec4 = a[i..][0..4].*;
        const b4: Vec4 = b[i..][0..4].*;
        sum += @reduce(.Add, a4 * b4);
    }
    while (i < n) : (i += 1) {
        sum = @mulAdd(f32, a[i], b[i], sum);
    }
    return sum;
}

pub fn linearCpu(
    x: []const f32,
    w: []const f32,
    bias: ?[]const f32,
    y: []f32,
    m: usize,
    n: usize,
    k: usize,
    accum: bool,
) void {
    if (m == 0 or n == 0 or k == 0) return;

    // Use macOS Accelerate AMX (`cblas_sgemm`) for medium/large matrices.
    if (m * n * k >= 65536) {
        if (getAccelerateSgemm()) |sgemm| {
            const beta: f32 = if (accum) 1.0 else 0.0;
            sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                @intCast(m),
                @intCast(n),
                @intCast(k),
                1.0,
                x.ptr,
                @intCast(k),
                w.ptr,
                @intCast(k),
                beta,
                y.ptr,
                @intCast(n),
            );
            if (bias) |b| {
                for (0..m) |r| {
                    const yr = y[r * n ..][0..n];
                    var j: usize = 0;
                    while (j + 8 <= n) : (j += 8) {
                        const yv: Vec8 = yr[j..][0..8].*;
                        const bv: Vec8 = b[j..][0..8].*;
                        yr[j..][0..8].* = yv + bv;
                    }
                    while (j < n) : (j += 1) yr[j] += b[j];
                }
            }
            return;
        }
    }

    // Portable SIMD fallback with 4x4 blocking.
    var r: usize = 0;
    while (r + 4 <= m) : (r += 4) {
        var c: usize = 0;
        while (c + 4 <= n) : (c += 4) {
            const x0 = x.ptr + (r + 0) * k;
            const x1 = x.ptr + (r + 1) * k;
            const x2 = x.ptr + (r + 2) * k;
            const x3 = x.ptr + (r + 3) * k;
            const w0 = w.ptr + (c + 0) * k;
            const w1 = w.ptr + (c + 1) * k;
            const w2 = w.ptr + (c + 2) * k;
            const w3 = w.ptr + (c + 3) * k;
            var a00: Vec4 = @splat(0.0);
            var a01: Vec4 = @splat(0.0);
            var a02: Vec4 = @splat(0.0);
            var a03: Vec4 = @splat(0.0);
            var a10: Vec4 = @splat(0.0);
            var a11: Vec4 = @splat(0.0);
            var a12: Vec4 = @splat(0.0);
            var a13: Vec4 = @splat(0.0);
            var a20: Vec4 = @splat(0.0);
            var a21: Vec4 = @splat(0.0);
            var a22: Vec4 = @splat(0.0);
            var a23: Vec4 = @splat(0.0);
            var a30: Vec4 = @splat(0.0);
            var a31: Vec4 = @splat(0.0);
            var a32: Vec4 = @splat(0.0);
            var a33: Vec4 = @splat(0.0);
            var kk: usize = 0;
            while (kk + 4 <= k) : (kk += 4) {
                const vx0: Vec4 = x0[kk..][0..4].*;
                const vx1: Vec4 = x1[kk..][0..4].*;
                const vx2: Vec4 = x2[kk..][0..4].*;
                const vx3: Vec4 = x3[kk..][0..4].*;
                const vw0: Vec4 = w0[kk..][0..4].*;
                a00 = @mulAdd(Vec4, vx0, vw0, a00);
                a10 = @mulAdd(Vec4, vx1, vw0, a10);
                a20 = @mulAdd(Vec4, vx2, vw0, a20);
                a30 = @mulAdd(Vec4, vx3, vw0, a30);
                const vw1: Vec4 = w1[kk..][0..4].*;
                a01 = @mulAdd(Vec4, vx0, vw1, a01);
                a11 = @mulAdd(Vec4, vx1, vw1, a11);
                a21 = @mulAdd(Vec4, vx2, vw1, a21);
                a31 = @mulAdd(Vec4, vx3, vw1, a31);
                const vw2: Vec4 = w2[kk..][0..4].*;
                a02 = @mulAdd(Vec4, vx0, vw2, a02);
                a12 = @mulAdd(Vec4, vx1, vw2, a12);
                a22 = @mulAdd(Vec4, vx2, vw2, a22);
                a32 = @mulAdd(Vec4, vx3, vw2, a32);
                const vw3: Vec4 = w3[kk..][0..4].*;
                a03 = @mulAdd(Vec4, vx0, vw3, a03);
                a13 = @mulAdd(Vec4, vx1, vw3, a13);
                a23 = @mulAdd(Vec4, vx2, vw3, a23);
                a33 = @mulAdd(Vec4, vx3, vw3, a33);
            }
            var res = [4][4]f32{
                .{ @reduce(.Add, a00), @reduce(.Add, a01), @reduce(.Add, a02), @reduce(.Add, a03) },
                .{ @reduce(.Add, a10), @reduce(.Add, a11), @reduce(.Add, a12), @reduce(.Add, a13) },
                .{ @reduce(.Add, a20), @reduce(.Add, a21), @reduce(.Add, a22), @reduce(.Add, a23) },
                .{ @reduce(.Add, a30), @reduce(.Add, a31), @reduce(.Add, a32), @reduce(.Add, a33) },
            };
            while (kk < k) : (kk += 1) {
                const sx = [4]f32{ x0[kk], x1[kk], x2[kk], x3[kk] };
                const sw = [4]f32{ w0[kk], w1[kk], w2[kk], w3[kk] };
                inline for (0..4) |ri| {
                    inline for (0..4) |rj| res[ri][rj] = @mulAdd(f32, sx[ri], sw[rj], res[ri][rj]);
                }
            }
            inline for (0..4) |ri| {
                const yr = y.ptr + (r + ri) * n + c;
                inline for (0..4) |rj| {
                    var v = res[ri][rj];
                    if (bias) |b| v += b[c + rj];
                    if (accum) yr[rj] += v else yr[rj] = v;
                }
            }
        }
        while (c < n) : (c += 1) {
            const wc = w.ptr + c * k;
            const bv = if (bias) |b| b[c] else 0.0;
            for (0..4) |ri| {
                const v = dotSimd(x.ptr + (r + ri) * k, wc, k) + bv;
                const dst = &y[(r + ri) * n + c];
                if (accum) dst.* += v else dst.* = v;
            }
        }
    }
    while (r < m) : (r += 1) {
        const xr = x.ptr + r * k;
        const yr = y[r * n ..][0..n];
        for (0..n) |c| {
            var v = dotSimd(xr, w.ptr + c * k, k);
            if (bias) |b| v += b[c];
            if (accum) yr[c] += v else yr[c] = v;
        }
    }
}

/// High-accuracy `erf(x)` (Abramowitz & Stegun 7.1.26, max err < 1.5e-7).
pub inline fn erfF32(x: f32) f32 {
    const s: f32 = if (x < 0.0) -1.0 else 1.0;
    const a: f32 = @abs(x);
    const t: f32 = 1.0 / (1.0 + 0.3275911 * a);
    const poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t);
    return s * (1.0 - poly * @exp(-a * a));
}

pub inline fn geluF32(x: f32) f32 {
    return 0.5 * x * (1.0 + erfF32(x * 0.7071067811865475));
}

pub fn geluInplaceCpu(x: []f32) void {
    for (x) |*v| v.* = geluF32(v.*);
}

pub fn leakyReluInplaceCpu(x: []f32, slope: f32) void {
    for (x) |*v| {
        if (v.* < 0.0) v.* *= slope;
    }
}

pub fn reluInplaceCpu(x: []f32) void {
    for (x) |*v| {
        if (v.* < 0.0) v.* = 0.0;
    }
}

pub fn addInplace(dst: []f32, src: []const f32) void {
    var i: usize = 0;
    while (i + 8 <= dst.len) : (i += 8) {
        const a: Vec8 = dst[i..][0..8].*;
        const b: Vec8 = src[i..][0..8].*;
        dst[i..][0..8].* = a + b;
    }
    while (i < dst.len) : (i += 1) dst[i] += src[i];
}

pub fn layerNormCpu(
    x: []const f32,
    gamma: []const f32,
    beta: []const f32,
    out: []f32,
    rows: usize,
    cols: usize,
    eps: f32,
) void {
    const inv_c = 1.0 / @as(f64, @floatFromInt(cols));
    for (0..rows) |r| {
        const xr = x[r * cols ..][0..cols];
        const orow = out[r * cols ..][0..cols];
        var sum: f64 = 0.0;
        for (xr) |v| sum += @as(f64, v);
        const mean: f64 = sum * inv_c;
        var vsum: f64 = 0.0;
        for (xr) |v| {
            const d = @as(f64, v) - mean;
            vsum += d * d;
        }
        const inv_std: f32 = @floatCast(1.0 / @sqrt(vsum * inv_c + @as(f64, eps)));
        const mean_f: f32 = @floatCast(mean);
        for (0..cols) |c| {
            orow[c] = (xr[c] - mean_f) * inv_std * gamma[c] + beta[c];
        }
    }
}

pub fn batchNormInferInplaceCpu(
    x: []f32,
    gamma: []const f32,
    beta: []const f32,
    running_mean: []const f32,
    running_var: []const f32,
    rows: usize,
    cols: usize,
    eps: f32,
) void {
    for (0..rows) |r| {
        const xr = x[r * cols ..][0..cols];
        for (0..cols) |c| {
            const inv_std = 1.0 / @sqrt(running_var[c] + eps);
            xr[c] = (xr[c] - running_mean[c]) * inv_std * gamma[c] + beta[c];
        }
    }
}

pub fn softmaxInplace(x: []f32) void {
    if (x.len == 0) return;
    var m: f32 = x[0];
    for (x[1..]) |v| {
        if (v > m) m = v;
    }
    var sum: f32 = 0.0;
    for (x) |*v| {
        v.* = @exp(v.* - m);
        sum += v.*;
    }
    if (sum > 0.0) {
        const inv = 1.0 / sum;
        for (x) |*v| v.* *= inv;
    }
}

/// Multi-head self-attention for contiguous `[seq, dim]` Q, K, V matrices.
/// Optional `bias` has shape `[heads, seq, seq]` (row-major). If `bias_out` is
/// non-null, writes the raw `qk * scale + bias` tensor into it (used by Uni-Mol).
pub fn multiHeadAttention(
    q: []const f32,
    k: []const f32,
    v: []const f32,
    bias: ?[]const f32,
    out: []f32,
    bias_out: ?[]f32,
    scores_buf: []f32,
    seq: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
) void {
    const dim = heads * head_dim;
    @memset(out[0 .. seq * dim], 0.0);
    for (0..heads) |h| {
        const hoff = h * head_dim;
        const boff = h * seq * seq;
        for (0..seq) |i| {
            const qi = q[i * dim + hoff ..][0..head_dim];
            var max_s: f32 = -std.math.inf(f32);
            for (0..seq) |j| {
                const kj = k[j * dim + hoff ..][0..head_dim];
                var s = dotSimd(qi.ptr, kj.ptr, head_dim) * scale;
                if (bias) |b| s += b[boff + i * seq + j];
                if (bias_out) |bo| bo[boff + i * seq + j] = s;
                scores_buf[j] = s;
                if (s > max_s) max_s = s;
            }
            var sum_e: f32 = 0.0;
            for (0..seq) |j| {
                const e = @exp(scores_buf[j] - max_s);
                scores_buf[j] = e;
                sum_e += e;
            }
            const inv_s: f32 = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
            const oi = out[i * dim + hoff ..][0..head_dim];
            for (0..seq) |j| {
                const p = scores_buf[j] * inv_s;
                const vj = v[j * dim + hoff ..][0..head_dim];
                const pv: Vec8 = @splat(p);
                var d: usize = 0;
                while (d + 8 <= head_dim) : (d += 8) {
                    const ov: Vec8 = oi[d..][0..8].*;
                    const vv: Vec8 = vj[d..][0..8].*;
                    oi[d..][0..8].* = @mulAdd(Vec8, pv, vv, ov);
                }
                while (d < head_dim) : (d += 1) oi[d] = @mulAdd(f32, p, vj[d], oi[d]);
            }
        }
    }
}

test "linear and gelu sanity" {
    const x = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const w = [_]f32{ 1, 0, -1, 0, 1, 1 };
    const b = [_]f32{ 0.5, -0.5 };
    var y: [4]f32 = undefined;
    linearCpu(&x, &w, &b, &y, 2, 2, 3, false);
    try std.testing.expectApproxEqAbs(@as(f32, -1.5), y[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.5), y[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -1.5), y[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 10.5), y[3], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), geluF32(0.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8413447), geluF32(1.0), 1e-5);
}
