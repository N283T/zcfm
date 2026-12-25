//! Unified GPU compute facade dispatching between Apple Metal (`metal.zig`)
//! and NVIDIA CUDA (`cuda.zig`).

const std = @import("std");
pub const metal = @import("metal.zig");
pub const cuda = @import("cuda.zig");

pub const Error = error{
    MetalUnavailable,
    CudaUnavailable,
    GpuUnavailable,
    ShaderCompileFailed,
    PipelineFailed,
    GpuOutOfMemory,
    GpuCommandFailed,
};

pub const ActKind = enum(u32) {
    none = 0,
    relu = 1,
    leaky_relu = 2,
    gelu = 3,
};

pub const Buffer = union(enum) {
    metal: metal.Buffer,
    cuda: cuda.Buffer,

    pub fn sub(self: Buffer, byte_off: usize, len: usize) Buffer {
        return switch (self) {
            .metal => |b| .{ .metal = b.sub(byte_off, len) },
            .cuda => |b| .{ .cuda = b.sub(byte_off, len) },
        };
    }
};

pub const Batch = union(enum) {
    metal: metal.Batch,
    cuda: cuda.Batch,

    pub fn scratchBytes(self: *Batch, n_bytes: usize) Error!Buffer {
        return switch (self.*) {
            .metal => |*b| .{ .metal = try b.scratchBytes(n_bytes) },
            .cuda => |*b| .{ .cuda = try b.scratchBytes(n_bytes) },
        };
    }

    pub fn scratchF32(self: *Batch, n_elems: usize) Error!Buffer {
        return switch (self.*) {
            .metal => |*b| .{ .metal = try b.scratchF32(n_elems) },
            .cuda => |*b| .{ .cuda = try b.scratchF32(n_elems) },
        };
    }

    pub fn uploadF32(self: *Batch, data: []const f32) Error!Buffer {
        return switch (self.*) {
            .metal => |*b| .{ .metal = try b.uploadF32(data) },
            .cuda => |*b| .{ .cuda = try b.uploadF32(data) },
        };
    }

    pub fn uploadU32(self: *Batch, data: []const u32) Error!Buffer {
        return switch (self.*) {
            .metal => |*b| .{ .metal = try b.uploadU32(data) },
            .cuda => |*b| .{ .cuda = try b.uploadU32(data) },
        };
    }

    pub fn downloadF32(self: *Batch, src: Buffer, dst: []f32) Error!void {
        switch (self.*) {
            .metal => |*b| try b.downloadF32(src.metal, dst),
            .cuda => |*b| try b.downloadF32(src.cuda, dst),
        }
    }

    pub fn weight(self: *Batch, w: []const f32) Error!Buffer {
        return switch (self.*) {
            .metal => |*b| .{ .metal = try b.weight(w) },
            .cuda => |*b| .{ .cuda = try b.weight(w) },
        };
    }

    pub fn gemmNT(self: *Batch, x: Buffer, w: Buffer, bias: ?Buffer, y: Buffer, m: usize, n: usize, k: usize, accum: bool) void {
        switch (self.*) {
            .metal => |*b| b.gemmNT(x.metal, w.metal, if (bias) |bb| bb.metal else null, y.metal, m, n, k, accum),
            .cuda => |*b| b.gemmNT(x.cuda, w.cuda, if (bias) |bb| bb.cuda else null, y.cuda, m, n, k, accum),
        }
    }

    pub fn linearW(self: *Batch, x: Buffer, w_host: []const f32, b_host: ?[]const f32, y: Buffer, m: usize, n: usize, k: usize, accum: bool) Error!void {
        switch (self.*) {
            .metal => |*b| try b.linearW(x.metal, w_host, b_host, y.metal, m, n, k, accum),
            .cuda => |*b| try b.linearW(x.cuda, w_host, b_host, y.cuda, m, n, k, accum),
        }
    }

    pub fn gemmNN(self: *Batch, a: Buffer, b_mat: Buffer, y: Buffer, m: usize, n: usize, k: usize, accum: bool) void {
        switch (self.*) {
            .metal => |*b| b.gemmNN(a.metal, b_mat.metal, y.metal, m, n, k, accum),
            .cuda => |*b| b.gemmNN(a.cuda, b_mat.cuda, y.cuda, m, n, k, accum),
        }
    }

    pub fn layerNorm(self: *Batch, x: Buffer, gamma: Buffer, beta: Buffer, y: Buffer, rows: usize, cols: usize, eps: f32) void {
        switch (self.*) {
            .metal => |*b| b.layerNorm(x.metal, gamma.metal, beta.metal, y.metal, rows, cols, eps),
            .cuda => |*b| b.layerNorm(x.cuda, gamma.cuda, beta.cuda, y.cuda, rows, cols, eps),
        }
    }

    pub fn layerNormW(self: *Batch, x: Buffer, gamma_h: []const f32, beta_h: []const f32, y: Buffer, rows: usize, cols: usize, eps: f32) Error!void {
        switch (self.*) {
            .metal => |*b| try b.layerNormW(x.metal, gamma_h, beta_h, y.metal, rows, cols, eps),
            .cuda => |*b| try b.layerNormW(x.cuda, gamma_h, beta_h, y.cuda, rows, cols, eps),
        }
    }

    pub fn gelu(self: *Batch, x: Buffer, n: usize) void {
        switch (self.*) {
            .metal => |*b| b.gelu(x.metal, n),
            .cuda => |*b| b.gelu(x.cuda, n),
        }
    }

    pub fn leakyRelu(self: *Batch, x: Buffer, n: usize, slope: f32) void {
        switch (self.*) {
            .metal => |*b| b.leakyRelu(x.metal, n, slope),
            .cuda => |*b| b.leakyRelu(x.cuda, n, slope),
        }
    }

    pub fn relu(self: *Batch, x: Buffer, n: usize) void {
        switch (self.*) {
            .metal => |*b| b.relu(x.metal, n),
            .cuda => |*b| b.relu(x.cuda, n),
        }
    }

    pub fn sigmoidMul(self: *Batch, dst: Buffer, gate: Buffer, n: usize) void {
        switch (self.*) {
            .metal => |*b| b.sigmoidMul(dst.metal, gate.metal, n),
            .cuda => |*b| b.sigmoidMul(dst.cuda, gate.cuda, n),
        }
    }

    pub fn batchNormInfer(self: *Batch, x: Buffer, gamma: Buffer, beta: Buffer, rm: Buffer, rv: Buffer, rows: usize, cols: usize, eps: f32) void {
        switch (self.*) {
            .metal => |*b| b.batchNormInfer(x.metal, gamma.metal, beta.metal, rm.metal, rv.metal, rows, cols, eps),
            .cuda => |*b| b.batchNormInfer(x.cuda, gamma.cuda, beta.cuda, rm.cuda, rv.cuda, rows, cols, eps),
        }
    }

    pub fn addInplace(self: *Batch, dst: Buffer, src: Buffer, n: usize) void {
        switch (self.*) {
            .metal => |*b| b.addInplace(dst.metal, src.metal, n),
            .cuda => |*b| b.addInplace(dst.cuda, src.cuda, n),
        }
    }

    pub fn mulInplace(self: *Batch, dst: Buffer, src: Buffer, n: usize) void {
        switch (self.*) {
            .metal => |*b| b.mulInplace(dst.metal, src.metal, n),
            .cuda => |*b| b.mulInplace(dst.cuda, src.cuda, n),
        }
    }

    pub fn copyF32(self: *Batch, dst: Buffer, src: Buffer, n: usize) void {
        switch (self.*) {
            .metal => |*b| b.copyF32(dst.metal, src.metal, n),
            .cuda => |*b| b.copyF32(dst.cuda, src.cuda, n),
        }
    }

    pub fn zeroF32(self: *Batch, dst: Buffer, n: usize) void {
        switch (self.*) {
            .metal => |*b| b.zeroF32(dst.metal, n),
            .cuda => |*b| b.zeroF32(dst.cuda, n),
        }
    }

    pub fn scaleInplace(self: *Batch, x: Buffer, n: usize, s: f32) void {
        switch (self.*) {
            .metal => |*b| b.scaleInplace(x.metal, n, s),
            .cuda => |*b| b.scaleInplace(x.cuda, n, s),
        }
    }

    pub fn sigmoid(self: *Batch, x: Buffer, n: usize) void {
        switch (self.*) {
            .metal => |*b| b.sigmoid(x.metal, n),
            .cuda => |*b| b.sigmoid(x.cuda, n),
        }
    }

    pub fn unscale(self: *Batch, x: Buffer, scale: Buffer, mean: Buffer, rows: usize, cols: usize) void {
        switch (self.*) {
            .metal => |*b| b.unscale(x.metal, scale.metal, mean.metal, rows, cols),
            .cuda => |*b| b.unscale(x.cuda, scale.cuda, mean.cuda, rows, cols),
        }
    }

    pub fn gineSelfScale(self: *Batch, x: Buffer, agg: Buffer, n_v: usize, d: usize, scale_self: f32) void {
        switch (self.*) {
            .metal => |*b| b.gineSelfScale(x.metal, agg.metal, n_v, d, scale_self),
            .cuda => |*b| b.gineSelfScale(x.cuda, agg.cuda, n_v, d, scale_self),
        }
    }

    pub fn gineMsgAdd(self: *Batch, agg: Buffer, x: Buffer, e_proj: Buffer, src_idx: Buffer, dst_idx: Buffer, n_e: usize, d: usize) void {
        switch (self.*) {
            .metal => |*b| b.gineMsgAdd(agg.metal, x.metal, e_proj.metal, src_idx.metal, dst_idx.metal, n_e, d),
            .cuda => |*b| b.gineMsgAdd(agg.cuda, x.cuda, e_proj.cuda, src_idx.cuda, dst_idx.cuda, n_e, d),
        }
    }

    pub fn vnLogsumPool(self: *Batch, x: Buffer, vn_feat: Buffer, offsets: Buffer, vn_pool: Buffer, n_mols: usize, d: usize) void {
        switch (self.*) {
            .metal => |*b| b.vnLogsumPool(x.metal, vn_feat.metal, offsets.metal, vn_pool.metal, n_mols, d),
            .cuda => |*b| b.vnLogsumPool(x.cuda, vn_feat.cuda, offsets.cuda, vn_pool.cuda, n_mols, d),
        }
    }

    pub fn vnBroadcastAdd(self: *Batch, x: Buffer, vn_add: Buffer, batch_idx: Buffer, n_v: usize, d: usize) void {
        switch (self.*) {
            .metal => |*b| b.vnBroadcastAdd(x.metal, vn_add.metal, batch_idx.metal, n_v, d),
            .cuda => |*b| b.vnBroadcastAdd(x.cuda, vn_add.cuda, batch_idx.cuda, n_v, d),
        }
    }

    pub fn maxPoolBatch(self: *Batch, x: Buffer, offsets: Buffer, out: Buffer, n_mols: usize, d: usize) void {
        switch (self.*) {
            .metal => |*b| b.maxPoolBatch(x.metal, offsets.metal, out.metal, n_mols, d),
            .cuda => |*b| b.maxPoolBatch(x.cuda, offsets.cuda, out.cuda, n_mols, d),
        }
    }

    pub fn mhaPadBatch(self: *Batch, q: Buffer, k: Buffer, v: Buffer, seq_lens: Buffer, out: Buffer, n_batch: usize, max_seq: usize, heads: usize, head_dim: usize, scale: f32) void {
        switch (self.*) {
            .metal => |*b| b.mhaPadBatch(q.metal, k.metal, v.metal, seq_lens.metal, out.metal, n_batch, max_seq, heads, head_dim, scale),
            .cuda => |*b| b.mhaPadBatch(q.cuda, k.cuda, v.cuda, seq_lens.cuda, out.cuda, n_batch, max_seq, heads, head_dim, scale),
        }
    }

    pub fn meanPoolMaskedBatch(self: *Batch, x: Buffer, seq_lens: Buffer, out: Buffer, n_batch: usize, max_seq: usize, heads: usize, head_dim: usize) void {
        switch (self.*) {
            .metal => |*b| b.meanPoolMaskedBatch(x.metal, seq_lens.metal, out.metal, n_batch, max_seq, heads, head_dim),
            .cuda => |*b| b.meanPoolMaskedBatch(x.cuda, seq_lens.cuda, out.cuda, n_batch, max_seq, heads, head_dim),
        }
    }

    pub fn clsPoolBatch(self: *Batch, x: Buffer, out: Buffer, n_batch: usize, max_seq: usize, heads: usize, head_dim: usize) void {
        switch (self.*) {
            .metal => |*b| b.clsPoolBatch(x.metal, out.metal, n_batch, max_seq, heads, head_dim),
            .cuda => |*b| b.clsPoolBatch(x.cuda, out.cuda, n_batch, max_seq, heads, head_dim),
        }
    }

    pub fn gritEdgeScore(self: *Batch, k: Buffer, q: Buffer, e_proj: Buffer, aw: Buffer, rwpe_bias: Buffer, edge_src: Buffer, edge_dst: Buffer, w_e: Buffer, logits: Buffer, e_tot: usize, nh: usize, hd: usize, scale: f32, clamp_val: f32) void {
        switch (self.*) {
            .metal => |*b| b.gritEdgeScore(k.metal, q.metal, e_proj.metal, aw.metal, rwpe_bias.metal, edge_src.metal, edge_dst.metal, w_e.metal, logits.metal, e_tot, nh, hd, scale, clamp_val),
            .cuda => |*b| b.gritEdgeScore(k.cuda, q.cuda, e_proj.cuda, aw.cuda, rwpe_bias.cuda, edge_src.cuda, edge_dst.cuda, w_e.cuda, logits.cuda, e_tot, nh, hd, scale, clamp_val),
        }
    }

    pub fn gritAggCsr(self: *Batch, logits: Buffer, v: Buffer, w_e: Buffer, verow: Buffer, deg_coef: Buffer, log_deg: Buffer, in_row_ptr: Buffer, in_edge_ids: Buffer, edge_src: Buffer, w_v: Buffer, n_tot: usize, nh: usize, hd: usize) void {
        switch (self.*) {
            .metal => |*b| b.gritAggCsr(logits.metal, v.metal, w_e.metal, verow.metal, deg_coef.metal, log_deg.metal, in_row_ptr.metal, in_edge_ids.metal, edge_src.metal, w_v.metal, n_tot, nh, hd),
            .cuda => |*b| b.gritAggCsr(logits.cuda, v.cuda, w_e.cuda, verow.cuda, deg_coef.cuda, log_deg.cuda, in_row_ptr.cuda, in_edge_ids.cuda, edge_src.cuda, w_v.cuda, n_tot, nh, hd),
        }
    }

    pub fn gritPoolBatch(self: *Batch, gate_scores: Buffer, val: Buffer, offsets: Buffer, out: Buffer, n_mols: usize, nh: usize, hd: usize) void {
        switch (self.*) {
            .metal => |*b| b.gritPoolBatch(gate_scores.metal, val.metal, offsets.metal, out.metal, n_mols, nh, hd),
            .cuda => |*b| b.gritPoolBatch(gate_scores.cuda, val.cuda, offsets.cuda, out.cuda, n_mols, nh, hd),
        }
    }

    pub fn splitQkv(self: *Batch, qkv: Buffer, q: Buffer, k: Buffer, v: Buffer, seq: usize, dim: usize) void {
        switch (self.*) {
            .metal => |*b| b.splitQkv(qkv.metal, q.metal, k.metal, v.metal, seq, dim),
            .cuda => |*b| b.splitQkv(qkv.cuda, q.cuda, k.cuda, v.cuda, seq, dim),
        }
    }

    pub fn mhaBiased(self: *Batch, q: Buffer, k: Buffer, v: Buffer, bias: ?Buffer, out: Buffer, bias_out: ?Buffer, seq: usize, heads: usize, head_dim: usize, scale: f32) void {
        switch (self.*) {
            .metal => |*b| b.mhaBiased(q.metal, k.metal, v.metal, if (bias) |bb| bb.metal else null, out.metal, if (bias_out) |bo| bo.metal else null, seq, heads, head_dim, scale),
            .cuda => |*b| b.mhaBiased(q.cuda, k.cuda, v.cuda, if (bias) |bb| bb.cuda else null, out.cuda, if (bias_out) |bo| bo.cuda else null, seq, heads, head_dim, scale),
        }
    }

    pub fn dmpnnMsg(self: *Batch, m_v: Buffer, h_cur: Buffer, src_idx: Buffer, rev_idx: Buffer, msg: Buffer, n_edges: usize, d_h: usize) void {
        switch (self.*) {
            .metal => |*b| b.dmpnnMsg(m_v.metal, h_cur.metal, src_idx.metal, rev_idx.metal, msg.metal, n_edges, d_h),
            .cuda => |*b| b.dmpnnMsg(m_v.cuda, h_cur.cuda, src_idx.cuda, rev_idx.cuda, msg.cuda, n_edges, d_h),
        }
    }

    pub fn dmpnnHUpdate(self: *Batch, h0: Buffer, wh: Buffer, h_cur: Buffer, n_edges: usize, d_h: usize, act: ActKind, slope: f32) void {
        switch (self.*) {
            .metal => |*b| b.dmpnnHUpdate(h0.metal, wh.metal, h_cur.metal, n_edges, d_h, @fromBackingInt(@intCast(@backingInt(act))), slope),
            .cuda => |*b| b.dmpnnHUpdate(h0.cuda, wh.cuda, h_cur.cuda, n_edges, d_h, @fromBackingInt(@intCast(@backingInt(act))), slope),
        }
    }

    pub fn scatterAdd(self: *Batch, dst: Buffer, src: Buffer, dst_idx: Buffer, n_edges: usize, d_h: usize) void {
        switch (self.*) {
            .metal => |*b| b.scatterAdd(dst.metal, src.metal, dst_idx.metal, n_edges, d_h),
            .cuda => |*b| b.scatterAdd(dst.cuda, src.cuda, dst_idx.cuda, n_edges, d_h),
        }
    }

    pub fn scaleAddRow(self: *Batch, dst: Buffer, src: Buffer, w_row: Buffer, rows: usize, cols: usize) void {
        switch (self.*) {
            .metal => |*b| b.scaleAddRow(dst.metal, src.metal, w_row.metal, rows, cols),
            .cuda => |*b| b.scaleAddRow(dst.cuda, src.cuda, w_row.cuda, rows, cols),
        }
    }

    pub fn molformerLinAttn(self: *Batch, q: Buffer, k: Buffer, v: Buffer, cos_tab: Buffer, sin_tab: Buffer, fm_w: Buffer, ctx_out: Buffer, phi_q_buf: Buffer, phi_k_buf: Buffer, seq: usize, heads: usize, head_dim: usize, rf: usize, eps: f32) void {
        switch (self.*) {
            .metal => |*b| b.molformerLinAttn(q.metal, k.metal, v.metal, cos_tab.metal, sin_tab.metal, fm_w.metal, ctx_out.metal, phi_q_buf.metal, phi_k_buf.metal, seq, heads, head_dim, rf, eps),
            .cuda => |*b| b.molformerLinAttn(q.cuda, k.cuda, v.cuda, cos_tab.cuda, sin_tab.cuda, fm_w.cuda, ctx_out.cuda, phi_q_buf.cuda, phi_k_buf.cuda, seq, heads, head_dim, rf, eps),
        }
    }

    pub fn permuteNNHtoHNN(self: *Batch, src: Buffer, dst: Buffer, n: usize, h: usize) void {
        switch (self.*) {
            .metal => |*b| b.permuteNNHtoHNN(src.metal, dst.metal, n, h),
            .cuda => |*b| b.permuteNNHtoHNN(src.cuda, dst.cuda, n, h),
        }
    }

    pub fn unimol2OpmOuter(self: *Batch, ab: Buffer, out: Buffer, n: usize, d_hid: usize, scale: f32) void {
        switch (self.*) {
            .metal => |*b| b.unimol2OpmOuter(ab.metal, out.metal, n, d_hid, scale),
            .cuda => |*b| b.unimol2OpmOuter(ab.cuda, out.cuda, n, d_hid, scale),
        }
    }

    pub fn unimol2TrimulMatmul(self: *Batch, ab: Buffer, out: Buffer, n: usize, d_hid: usize) void {
        switch (self.*) {
            .metal => |*b| b.unimol2TrimulMatmul(ab.metal, out.metal, n, d_hid),
            .cuda => |*b| b.unimol2TrimulMatmul(ab.cuda, out.cuda, n, d_hid),
        }
    }

    pub fn meanPool(self: *Batch, x: Buffer, out: Buffer, rows: usize, cols: usize) void {
        switch (self.*) {
            .metal => |*b| b.meanPool(x.metal, out.metal, rows, cols),
            .cuda => |*b| b.meanPool(x.cuda, out.cuda, rows, cols),
        }
    }

    pub fn batchPool(self: *Batch, x: Buffer, offsets: Buffer, out: Buffer, n_atoms: usize, n_mols: usize, cols: usize, mode: u32) void {
        switch (self.*) {
            .metal => |*b| b.batchPool(x.metal, offsets.metal, out.metal, n_atoms, n_mols, cols, mode),
            .cuda => |*b| b.batchPool(x.cuda, offsets.cuda, out.cuda, n_atoms, n_mols, cols, mode),
        }
    }

    pub fn concat2(self: *Batch, a: Buffer, b_mat: Buffer, out: Buffer, rows: usize, da: usize, db: usize) void {
        switch (self.*) {
            .metal => |*b| b.concat2(a.metal, b_mat.metal, out.metal, rows, da, db),
            .cuda => |*b| b.concat2(a.cuda, b_mat.cuda, out.cuda, rows, da, db),
        }
    }

    pub fn concat3(self: *Batch, a: Buffer, b_mat: Buffer, c: Buffer, out: Buffer, rows: usize, da: usize, db: usize, dc: usize) void {
        switch (self.*) {
            .metal => |*b| b.concat3(a.metal, b_mat.metal, c.metal, out.metal, rows, da, db, dc),
            .cuda => |*b| b.concat3(a.cuda, b_mat.cuda, c.cuda, out.cuda, rows, da, db, dc),
        }
    }

    pub fn commitAndWait(self: *Batch) Error!void {
        switch (self.*) {
            .metal => |*b| try b.commitAndWait(),
            .cuda => |*b| try b.commitAndWait(),
        }
    }

    pub fn deinit(self: *Batch) void {
        switch (self.*) {
            .metal => |*b| b.deinit(),
            .cuda => |*b| b.deinit(),
        }
    }
};

pub const Context = union(enum) {
    metal: metal.Context,
    cuda: cuda.Context,

    pub fn openMetal(diag: *metal.Diag) Error!Context {
        return .{ .metal = try metal.Context.open(diag) };
    }

    pub fn openCuda(diag: *cuda.Diag) Error!Context {
        return .{ .cuda = try cuda.Context.open(diag) };
    }

    pub fn deinit(self: *Context) void {
        switch (self.*) {
            .metal => |*c| c.deinit(),
            .cuda => |*c| c.deinit(),
        }
    }

    pub fn name(self: *const Context) []const u8 {
        return switch (self.*) {
            .metal => |*c| c.name(),
            .cuda => |*c| c.name(),
        };
    }

    pub fn beginBatch(self: *Context) Error!Batch {
        return switch (self.*) {
            .metal => |*c| .{ .metal = try c.beginBatch() },
            .cuda => |*c| .{ .cuda = try c.beginBatch() },
        };
    }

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
        switch (self.*) {
            .metal => |*c| try c.linearF32(x, w, bias, y, m, n, k, accum),
            .cuda => |*c| try c.linearF32(x, w, bias, y, m, n, k, accum),
        }
    }
};
