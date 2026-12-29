//! Baby-CheMeleon / Baby-Omni pure-Zig encoder (JK-DMPNN + PNA-Log / DMPNN + Sum/Mean/Norm).
//!
//! Matches `baby_chemeleon.arch` and Chemprop v2 (`CheMeleon`) exactly:
//!   - Chemprop v2 featurizer (`d_v = 72`, `d_e = 14`)
//!   - `jk_dmpnn`: 6-hop directed-bond MPNN with learned per-channel softmax `hop_logits`,
//!     pre-readout atom state `H = W_o(cat[V, M_local, M_jk]) + b_o`
//!   - `dmpnn`: stock Chemprop v2 `BondMessagePassing`,
//!     pre-readout atom state `H = act(W_o(cat[V, M_last]) + b_o)`
//!   - `pna_log`: `[LN_mu(mu), LN_mu(mu) * log1p(N)/log(26), LN_max(max), LN_std(std)] -> Linear(4d -> d)`
//!   - `pna_sum`: `[mu, sum/20, max, std] -> Linear(4d -> d)`
//!   - `mean`, `sum`, `norm`
//!   - Matryoshka prefix slicing `dim` (e.g. 64, 128, 256, 512)
//!   - Pre-readout contextualized atom-level embedding export (`encodeAtomsBatch`)

const std = @import("std");
const Allocator = std.mem.Allocator;
const st = @import("safetensors.zig");
const ops = @import("ops.zig");
const featurize = @import("featurize.zig");

/// Cap total estimated working-set scratch per sub-batch so large batches or
/// large molecules stay strictly bounded on GPU and CPU RAM.
const MAX_SUBBATCH_SCRATCH_BYTES: usize = 256 * 1024 * 1024;
/// Keep individual GPU scratch tensors within the standard 64 MiB arena slab
/// whenever a sub-batch contains multiple molecules.
const MAX_SINGLE_SLAB_BYTES: usize = 64 * 1024 * 1024;

pub const MpType = enum {
    jk_dmpnn,
    dmpnn,
};

pub const AggType = enum {
    pna_log,
    pna_sum,
    mean,
    sum,
    norm,
};

pub const Activation = enum {
    leakyrelu,
    relu,
    gelu,
};

/// Result of `BabyOmni.encodeAtomsBatch`: row-major `[n_atoms, dim]` pre-readout
/// atom embeddings plus CSR offsets `[n_mols + 1]`.
pub const AtomBatchResult = struct {
    embeddings: []f32,
    offsets: []u32,
    n_atoms: usize,
    dim: usize,

    pub fn deinit(self: *AtomBatchResult, allocator: Allocator) void {
        allocator.free(self.embeddings);
        allocator.free(self.offsets);
        self.* = undefined;
    }
};

pub const BabyOmni = struct {
    allocator: Allocator,
    d_v: usize,
    d_e: usize,
    d_h: usize,
    depth: usize,
    mp_type: MpType,
    agg_type: AggType,
    act: Activation,

    w_i: []f32, // [d_h, d_v + d_e]
    w_h: []f32, // [d_h, d_h]
    w_o: []f32, // [d_h, d_v + (2 if jk else 1) * d_h]
    b_o: []f32, // [d_h]
    hop_weights: ?[]f32 = null, // [depth, d_h], already softmax'd along depth

    ln_mean_w: ?[]f32 = null,
    ln_mean_b: ?[]f32 = null,
    ln_max_w: ?[]f32 = null,
    ln_max_b: ?[]f32 = null,
    ln_std_w: ?[]f32 = null,
    ln_std_b: ?[]f32 = null,
    proj_w: ?[]f32 = null, // [d_h, 4 * d_h]
    proj_b: ?[]f32 = null, // [d_h]

    pub fn load(allocator: Allocator, path: []const u8) !BabyOmni {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();

        const d_v = try parseMetaUsize(&store, "d_v", 72);
        const d_e = try parseMetaUsize(&store, "d_e", 14);
        const d_h = try parseMetaUsize(&store, "d_h", 512);
        const depth = try parseMetaUsize(&store, "depth", 6);

        const mp_str = store.getMeta("mp_type") orelse if (store.get("mp.hop_logits") != null) "jk_dmpnn" else "dmpnn";
        const mp_type: MpType = if (std.mem.eql(u8, mp_str, "jk_dmpnn")) .jk_dmpnn else .dmpnn;

        const agg_str = store.getMeta("agg_type") orelse if (store.get("agg.ln_mean.weight") != null) "pna_log" else "sum";
        const agg_type: AggType = if (std.mem.eql(u8, agg_str, "pna_log"))
            .pna_log
        else if (std.mem.eql(u8, agg_str, "pna_sum"))
            .pna_sum
        else if (std.mem.eql(u8, agg_str, "mean"))
            .mean
        else if (std.mem.eql(u8, agg_str, "norm"))
            .norm
        else
            .sum;

        const act_str = store.getMeta("activation") orelse "leakyrelu";
        const act: Activation = if (std.mem.eql(u8, act_str, "relu"))
            .relu
        else if (std.mem.eql(u8, act_str, "gelu"))
            .gelu
        else
            .leakyrelu;

        var self: BabyOmni = .{
            .allocator = allocator,
            .d_v = d_v,
            .d_e = d_e,
            .d_h = d_h,
            .depth = depth,
            .mp_type = mp_type,
            .agg_type = agg_type,
            .act = act,
            .w_i = try store.allocF32(allocator, "mp.W_i.weight"),
            .w_h = try store.allocF32(allocator, "mp.W_h.weight"),
            .w_o = try store.allocF32(allocator, "mp.W_o.weight"),
            .b_o = try store.allocF32(allocator, "mp.W_o.bias"),
        };
        errdefer self.deinit();

        if (mp_type == .jk_dmpnn) {
            const logits = try store.allocF32(allocator, "mp.hop_logits");
            // Precompute softmax along dim=0 (depth) for each channel c in [0, d_h).
            for (0..d_h) |c| {
                var mx: f32 = logits[c];
                for (1..depth) |t| {
                    const v = logits[t * d_h + c];
                    if (v > mx) mx = v;
                }
                var sum: f32 = 0.0;
                for (0..depth) |t| {
                    const e = @exp(logits[t * d_h + c] - mx);
                    logits[t * d_h + c] = e;
                    sum += e;
                }
                const inv = 1.0 / sum;
                for (0..depth) |t| logits[t * d_h + c] *= inv;
            }
            self.hop_weights = logits;
        }

        if (agg_type == .pna_log) {
            self.ln_mean_w = try store.allocF32(allocator, "agg.ln_mean.weight");
            self.ln_mean_b = try store.allocF32(allocator, "agg.ln_mean.bias");
            self.ln_max_w = try store.allocF32(allocator, "agg.ln_max.weight");
            self.ln_max_b = try store.allocF32(allocator, "agg.ln_max.bias");
            self.ln_std_w = try store.allocF32(allocator, "agg.ln_std.weight");
            self.ln_std_b = try store.allocF32(allocator, "agg.ln_std.bias");
        }
        if (agg_type == .pna_log or agg_type == .pna_sum) {
            self.proj_w = try store.allocF32(allocator, "agg.proj.weight");
            self.proj_b = try store.allocF32(allocator, "agg.proj.bias");
        }

        return self;
    }

    pub fn deinit(self: *BabyOmni) void {
        self.allocator.free(self.w_i);
        self.allocator.free(self.w_h);
        self.allocator.free(self.w_o);
        self.allocator.free(self.b_o);
        if (self.hop_weights) |x| self.allocator.free(x);
        if (self.ln_mean_w) |x| self.allocator.free(x);
        if (self.ln_mean_b) |x| self.allocator.free(x);
        if (self.ln_max_w) |x| self.allocator.free(x);
        if (self.ln_max_b) |x| self.allocator.free(x);
        if (self.ln_std_w) |x| self.allocator.free(x);
        if (self.ln_std_b) |x| self.allocator.free(x);
        if (self.proj_w) |x| self.allocator.free(x);
        if (self.proj_b) |x| self.allocator.free(x);
        self.* = undefined;
    }

    fn applyAct(self: *const BabyOmni, eng: *ops.Engine, x: []f32) void {
        switch (self.act) {
            .leakyrelu => eng.leakyReluInplace(x, 0.1),
            .relu => eng.reluInplace(x),
            .gelu => eng.geluInplace(x),
        }
    }

    fn estimateScratchBytes(self: *const BabyOmni, n_v: usize, n_e: usize) usize {
        const d_v = self.d_v;
        const d_e = self.d_e;
        const d_h = self.d_h;
        const wo_in_dim = if (self.mp_type == .jk_dmpnn) (d_v + 2 * d_h) else (d_v + d_h);
        const v_hidden_bufs: usize = if (self.mp_type == .jk_dmpnn) 4 else 2; // m_v (+ m_local, m_jk) + hv
        const v_bytes = n_v * (d_v + v_hidden_bufs * d_h + wo_in_dim) * @sizeOf(f32);
        const e_bytes = n_e * ((d_v + d_e + 4 * d_h) * @sizeOf(f32) + 3 * @sizeOf(u32));
        return v_bytes + e_bytes;
    }

    fn maxSingleTensorBytes(self: *const BabyOmni, n_v: usize, n_e: usize) usize {
        const d_h = self.d_h;
        const wo_in_dim = if (self.mp_type == .jk_dmpnn) (self.d_v + 2 * d_h) else (self.d_v + d_h);
        return @max(n_e * d_h * @sizeOf(f32), n_v * wo_in_dim * @sizeOf(f32));
    }

    fn exceedsSubBatchBudget(self: *const BabyOmni, next_v: usize, next_e: usize) bool {
        return self.estimateScratchBytes(next_v, next_e) > MAX_SUBBATCH_SCRATCH_BYTES or
            self.maxSingleTensorBytes(next_v, next_e) > MAX_SINGLE_SLAB_BYTES;
    }

    /// Encode a single SMILES string into `out` (length `out_dim <= d_h`).
    pub fn encodeOne(
        self: *const BabyOmni,
        eng: *ops.Engine,
        allocator: Allocator,
        smiles: []const u8,
        out: []f32,
    ) !void {
        if (out.len == 0 or out.len > self.d_h) return error.InvalidDim;
        const smi_list = [_][]const u8{smiles};
        try self.encodeBatch(eng, allocator, &smi_list, out, out.len);
    }

    /// Encode a batch of SMILES strings into molecule-level embeddings `out`
    /// (shape `[smiles_list.len, out_dim]`). Automatically splits large batches into
    /// memory-bounded sub-batches so GPU scratch slabs and CPU RAM stay flat.
    pub fn encodeBatch(
        self: *const BabyOmni,
        eng: *ops.Engine,
        allocator: Allocator,
        smiles_list: []const []const u8,
        out: []f32,
        out_dim: usize,
    ) !void {
        if (out_dim == 0 or out_dim > self.d_h) return error.InvalidDim;
        const n_mols = smiles_list.len;
        if (n_mols == 0) return;

        var bg = featurize.BatchGraph.init(self.d_v, self.d_e);
        defer bg.deinit(allocator);
        var sub_offsets: std.ArrayList(u32) = .empty;
        defer sub_offsets.deinit(allocator);
        try sub_offsets.append(allocator, 0);

        var sub_start: usize = 0;
        for (smiles_list, 0..) |smi, mi| {
            var g = try featurize.fromSmiles(allocator, smi, .v2, .{}, null);
            defer g.deinit(allocator);

            if (bg.n_mols > 0 and self.exceedsSubBatchBudget(bg.numAtoms() + g.n_atoms, bg.numEdges() + g.n_edges)) {
                try self.runMolSubBatch(
                    eng,
                    allocator,
                    &bg,
                    sub_offsets.items,
                    out[sub_start * out_dim .. mi * out_dim],
                    out_dim,
                );
                bg.clear();
                sub_offsets.clearRetainingCapacity();
                try sub_offsets.append(allocator, 0);
                sub_start = mi;
            }

            try bg.append(allocator, &g);
            try sub_offsets.append(allocator, @intCast(bg.numAtoms()));
        }

        if (bg.n_mols > 0) {
            try self.runMolSubBatch(
                eng,
                allocator,
                &bg,
                sub_offsets.items,
                out[sub_start * out_dim .. n_mols * out_dim],
                out_dim,
            );
        }
    }

    /// Encode a batch of SMILES strings into pre-readout contextualized atom-level
    /// embeddings (`[total_atoms, out_dim]`) plus CSR offsets (`[smiles_list.len + 1]`).
    ///
    /// - For `jk_dmpnn` (`baby-omni`): returns `W_o(cat[V, M_local, M_jk]) + b_o` right
    ///   before `PNAReadout`.
    /// - For `dmpnn` (`chemeleon`): returns `act(W_o(cat[V, M_last]) + b_o)` right
    ///   before `MeanAggregation`.
    ///
    /// Atom index `a` in molecule `i` (`embeddings[(offsets[i] + a) * out_dim ..]`)
    /// matches RDKit / `zchem` canonical atom order from `smiles_list[i]`.
    pub fn encodeAtomsBatch(
        self: *const BabyOmni,
        eng: *ops.Engine,
        allocator: Allocator,
        smiles_list: []const []const u8,
        out_dim: usize,
    ) !AtomBatchResult {
        if (out_dim == 0 or out_dim > self.d_h) return error.InvalidDim;
        const n_mols = smiles_list.len;

        const offsets = try allocator.alloc(u32, n_mols + 1);
        errdefer allocator.free(offsets);
        offsets[0] = 0;

        if (n_mols == 0) {
            const empty_emb = try allocator.alloc(f32, 0);
            return .{
                .embeddings = empty_emb,
                .offsets = offsets,
                .n_atoms = 0,
                .dim = out_dim,
            };
        }

        var emb_list: std.ArrayList(f32) = .empty;
        errdefer emb_list.deinit(allocator);

        var bg = featurize.BatchGraph.init(self.d_v, self.d_e);
        defer bg.deinit(allocator);

        var total_atoms: usize = 0;
        for (smiles_list, 0..) |smi, mi| {
            var g = try featurize.fromSmiles(allocator, smi, .v2, .{}, null);
            defer g.deinit(allocator);

            if (bg.n_mols > 0 and self.exceedsSubBatchBudget(bg.numAtoms() + g.n_atoms, bg.numEdges() + g.n_edges)) {
                try self.runAtomSubBatch(eng, allocator, &bg, &emb_list, out_dim);
                bg.clear();
            }

            try bg.append(allocator, &g);
            total_atoms += g.n_atoms;
            offsets[mi + 1] = @intCast(total_atoms);
        }

        if (bg.n_mols > 0) {
            try self.runAtomSubBatch(eng, allocator, &bg, &emb_list, out_dim);
        }

        const owned = try emb_list.toOwnedSlice(allocator);
        return .{
            .embeddings = owned,
            .offsets = offsets,
            .n_atoms = total_atoms,
            .dim = out_dim,
        };
    }

    fn runMolSubBatch(
        self: *const BabyOmni,
        eng: *ops.Engine,
        allocator: Allocator,
        bg: *const featurize.BatchGraph,
        offsets: []const u32,
        out: []f32,
        out_dim: usize,
    ) !void {
        const n_mols = bg.n_mols;
        const n_v = bg.numAtoms();
        const n_e = bg.numEdges();
        if (n_mols == 0) return;

        if (eng.gpu_ctx) |*ctx| {
            return self.encodeMolSubBatchGpu(ctx, allocator, bg, offsets, n_mols, n_v, n_e, out, out_dim);
        }

        const hv = try allocator.alloc(f32, n_v * self.d_h);
        defer allocator.free(hv);
        try self.computeHvCpu(eng, allocator, bg, hv);
        try self.aggregateBatch(allocator, hv, offsets, n_mols, out, out_dim);
    }

    fn runAtomSubBatch(
        self: *const BabyOmni,
        eng: *ops.Engine,
        allocator: Allocator,
        bg: *const featurize.BatchGraph,
        emb_list: *std.ArrayList(f32),
        out_dim: usize,
    ) !void {
        const n_v = bg.numAtoms();
        const n_e = bg.numEdges();
        if (n_v == 0) return;

        const base_len = emb_list.items.len;
        try emb_list.resize(allocator, base_len + n_v * out_dim);
        const dst = emb_list.items[base_len..];

        if (eng.gpu_ctx) |*ctx| {
            return self.encodeAtomSubBatchGpu(ctx, allocator, bg, n_v, n_e, dst, out_dim);
        }

        if (out_dim == self.d_h) {
            try self.computeHvCpu(eng, allocator, bg, dst);
        } else {
            const hv = try allocator.alloc(f32, n_v * self.d_h);
            defer allocator.free(hv);
            try self.computeHvCpu(eng, allocator, bg, hv);
            for (0..n_v) |v| {
                @memcpy(dst[v * out_dim ..][0..out_dim], hv[v * self.d_h ..][0..out_dim]);
            }
        }
    }

    fn computeHvCpu(
        self: *const BabyOmni,
        eng: *ops.Engine,
        allocator: Allocator,
        bg: *const featurize.BatchGraph,
        hv: []f32,
    ) !void {
        const n_v = bg.numAtoms();
        const n_e = bg.numEdges();
        const d_v = self.d_v;
        const d_e = self.d_e;
        const d_h = self.d_h;

        const m_v = try allocator.alloc(f32, n_v * d_h);
        defer allocator.free(m_v);
        @memset(m_v, 0.0);

        const m_local: ?[]f32 = if (self.mp_type == .jk_dmpnn) blk: {
            const buf = try allocator.alloc(f32, n_v * d_h);
            @memset(buf, 0.0);
            break :blk buf;
        } else null;
        defer if (m_local) |b| allocator.free(b);

        const m_jk: ?[]f32 = if (self.mp_type == .jk_dmpnn) blk: {
            const buf = try allocator.alloc(f32, n_v * d_h);
            @memset(buf, 0.0);
            break :blk buf;
        } else null;
        defer if (m_jk) |b| allocator.free(b);

        if (n_e > 0) {
            const ve = try allocator.alloc(f32, n_e * (d_v + d_e));
            defer allocator.free(ve);
            for (0..n_e) |e| {
                const s = bg.src.items[e];
                @memcpy(ve[e * (d_v + d_e) ..][0..d_v], bg.V.items[s * d_v ..][0..d_v]);
                @memcpy(ve[e * (d_v + d_e) + d_v ..][0..d_e], bg.E.items[e * d_e ..][0..d_e]);
            }

            const h0 = try allocator.alloc(f32, n_e * d_h);
            defer allocator.free(h0);
            try eng.linear(ve, self.w_i, null, h0, n_e, d_h, d_v + d_e, false);

            const h_cur = try allocator.alloc(f32, n_e * d_h);
            defer allocator.free(h_cur);
            @memcpy(h_cur, h0);
            self.applyAct(eng, h_cur);

            const msg = try allocator.alloc(f32, n_e * d_h);
            defer allocator.free(msg);
            const wh_msg = try allocator.alloc(f32, n_e * d_h);
            defer allocator.free(wh_msg);

            for (0..n_e) |e| {
                ops.addInplace(m_v[bg.dst.items[e] * d_h ..][0..d_h], h_cur[e * d_h ..][0..d_h]);
            }
            if (m_local) |ml| @memcpy(ml, m_v);
            if (m_jk) |mjk| {
                if (self.hop_weights) |hw| {
                    for (0..n_v) |v| {
                        for (0..d_h) |c| {
                            mjk[v * d_h + c] += m_v[v * d_h + c] * hw[0 * d_h + c];
                        }
                    }
                }
            }

            for (1..self.depth) |t| {
                for (0..n_e) |e| {
                    const src_row = m_v[bg.src.items[e] * d_h ..][0..d_h];
                    const rev_row = h_cur[bg.rev.items[e] * d_h ..][0..d_h];
                    const dst_row = msg[e * d_h ..][0..d_h];
                    for (0..d_h) |c| dst_row[c] = src_row[c] - rev_row[c];
                }
                try eng.linear(msg, self.w_h, null, wh_msg, n_e, d_h, d_h, false);
                for (0..n_e * d_h) |idx| h_cur[idx] = h0[idx] + wh_msg[idx];
                self.applyAct(eng, h_cur);

                @memset(m_v, 0.0);
                for (0..n_e) |e| {
                    ops.addInplace(m_v[bg.dst.items[e] * d_h ..][0..d_h], h_cur[e * d_h ..][0..d_h]);
                }
                if (m_jk) |mjk| {
                    if (self.hop_weights) |hw| {
                        for (0..n_v) |v| {
                            for (0..d_h) |c| {
                                mjk[v * d_h + c] += m_v[v * d_h + c] * hw[t * d_h + c];
                            }
                        }
                    }
                }
            }
        }

        const wo_in_dim = if (self.mp_type == .jk_dmpnn) (d_v + 2 * d_h) else (d_v + d_h);
        const wo_in = try allocator.alloc(f32, n_v * wo_in_dim);
        defer allocator.free(wo_in);
        for (0..n_v) |v| {
            const row = wo_in[v * wo_in_dim ..][0..wo_in_dim];
            @memcpy(row[0..d_v], bg.V.items[v * d_v ..][0..d_v]);
            if (self.mp_type == .jk_dmpnn) {
                @memcpy(row[d_v..][0..d_h], m_local.?[v * d_h ..][0..d_h]);
                @memcpy(row[d_v + d_h ..][0..d_h], m_jk.?[v * d_h ..][0..d_h]);
            } else {
                @memcpy(row[d_v..][0..d_h], m_v[v * d_h ..][0..d_h]);
            }
        }

        try eng.linear(wo_in, self.w_o, self.b_o, hv, n_v, d_h, wo_in_dim, false);
        if (self.mp_type == .dmpnn) {
            self.applyAct(eng, hv);
        }
    }

    /// Encode message passing on GPU into a scratch buffer `b_hv` (`[n_v, d_h]`).
    fn encodeHvOnBatch(
        self: *const BabyOmni,
        batch: *ops.gpu.Batch,
        allocator: Allocator,
        bg: *const featurize.BatchGraph,
        n_v: usize,
        n_e: usize,
    ) !ops.gpu.Buffer {
        const d_v = self.d_v;
        const d_e = self.d_e;
        const d_h = self.d_h;
        const act_kind: ops.gpu.ActKind = switch (self.act) {
            .relu => .relu,
            .leakyrelu => .leaky_relu,
            .gelu => .gelu,
        };

        const ve_host = if (n_e > 0) blk: {
            const buf = try allocator.alloc(f32, n_e * (d_v + d_e));
            for (0..n_e) |e| {
                const s = bg.src.items[e];
                @memcpy(buf[e * (d_v + d_e) ..][0..d_v], bg.V.items[s * d_v ..][0..d_v]);
                @memcpy(buf[e * (d_v + d_e) + d_v ..][0..d_e], bg.E.items[e * d_e ..][0..d_e]);
            }
            break :blk buf;
        } else null;
        defer if (ve_host) |b| allocator.free(b);

        const b_v = try batch.uploadF32(bg.V.items);
        const b_m_v = try batch.scratchF32(n_v * d_h);
        batch.zeroF32(b_m_v, n_v * d_h);

        const b_m_local: ?ops.gpu.Buffer = if (self.mp_type == .jk_dmpnn) blk: {
            const b = try batch.scratchF32(n_v * d_h);
            batch.zeroF32(b, n_v * d_h);
            break :blk b;
        } else null;
        const b_m_jk: ?ops.gpu.Buffer = if (self.mp_type == .jk_dmpnn) blk: {
            const b = try batch.scratchF32(n_v * d_h);
            batch.zeroF32(b, n_v * d_h);
            break :blk b;
        } else null;

        if (n_e > 0) {
            const b_ve = try batch.uploadF32(ve_host.?);
            const b_src = try batch.uploadU32(bg.src.items);
            const b_dst = try batch.uploadU32(bg.dst.items);
            const b_rev = try batch.uploadU32(bg.rev.items);
            const b_h0 = try batch.scratchF32(n_e * d_h);
            const b_h_cur = try batch.scratchF32(n_e * d_h);
            const b_msg = try batch.scratchF32(n_e * d_h);
            const b_wh = try batch.scratchF32(n_e * d_h);

            try batch.linearW(b_ve, self.w_i, null, b_h0, n_e, d_h, d_v + d_e, false);
            batch.copyF32(b_h_cur, b_h0, n_e * d_h);
            switch (self.act) {
                .relu => batch.relu(b_h_cur, n_e * d_h),
                .leakyrelu => batch.leakyRelu(b_h_cur, n_e * d_h, 0.1),
                .gelu => batch.gelu(b_h_cur, n_e * d_h),
            }
            batch.scatterAdd(b_m_v, b_h_cur, b_dst, n_e, d_h);
            if (self.mp_type == .jk_dmpnn) {
                batch.copyF32(b_m_local.?, b_m_v, n_v * d_h);
                if (self.hop_weights) |hw| {
                    const b_hw = try batch.weight(hw);
                    batch.scaleAddRow(b_m_jk.?, b_m_v, b_hw.sub(0, d_h * @sizeOf(f32)), n_v, d_h);
                }
            }
            for (1..self.depth) |t| {
                batch.dmpnnMsg(b_m_v, b_h_cur, b_src, b_rev, b_msg, n_e, d_h);
                try batch.linearW(b_msg, self.w_h, null, b_wh, n_e, d_h, d_h, false);
                batch.dmpnnHUpdate(b_h0, b_wh, b_h_cur, n_e, d_h, act_kind, 0.1);
                batch.zeroF32(b_m_v, n_v * d_h);
                batch.scatterAdd(b_m_v, b_h_cur, b_dst, n_e, d_h);
                if (self.mp_type == .jk_dmpnn) {
                    if (self.hop_weights) |hw| {
                        const b_hw = try batch.weight(hw);
                        batch.scaleAddRow(b_m_jk.?, b_m_v, b_hw.sub(t * d_h * @sizeOf(f32), d_h * @sizeOf(f32)), n_v, d_h);
                    }
                }
            }
        }

        const wo_in_dim = if (self.mp_type == .jk_dmpnn) (d_v + 2 * d_h) else (d_v + d_h);
        const b_wo_in = try batch.scratchF32(n_v * wo_in_dim);
        if (self.mp_type == .jk_dmpnn) {
            batch.concat3(b_v, b_m_local.?, b_m_jk.?, b_wo_in, n_v, d_v, d_h, d_h);
        } else {
            batch.concat2(b_v, b_m_v, b_wo_in, n_v, d_v, d_h);
        }

        const b_hv = try batch.scratchF32(n_v * d_h);
        try batch.linearW(b_wo_in, self.w_o, self.b_o, b_hv, n_v, d_h, wo_in_dim, false);
        if (self.mp_type == .dmpnn) {
            switch (self.act) {
                .relu => batch.relu(b_hv, n_v * d_h),
                .leakyrelu => batch.leakyRelu(b_hv, n_v * d_h, 0.1),
                .gelu => batch.gelu(b_hv, n_v * d_h),
            }
        }
        return b_hv;
    }

    fn encodeAtomSubBatchGpu(
        self: *const BabyOmni,
        ctx: *ops.gpu.Context,
        allocator: Allocator,
        bg: *const featurize.BatchGraph,
        n_v: usize,
        n_e: usize,
        out: []f32,
        out_dim: usize,
    ) !void {
        const d_h = self.d_h;
        var batch = try ctx.beginBatch();
        defer batch.deinit();

        const b_hv = try self.encodeHvOnBatch(&batch, allocator, bg, n_v, n_e);
        try batch.commitAndWait();

        if (out_dim == d_h) {
            try batch.downloadF32(b_hv, out[0 .. n_v * d_h]);
        } else {
            const hv_slice = try allocator.alloc(f32, n_v * d_h);
            defer allocator.free(hv_slice);
            try batch.downloadF32(b_hv, hv_slice);
            for (0..n_v) |v| {
                @memcpy(out[v * out_dim ..][0..out_dim], hv_slice[v * d_h ..][0..out_dim]);
            }
        }
    }

    fn encodeMolSubBatchGpu(
        self: *const BabyOmni,
        ctx: *ops.gpu.Context,
        allocator: Allocator,
        bg: *const featurize.BatchGraph,
        offsets: []const u32,
        n_mols: usize,
        n_v: usize,
        n_e: usize,
        out: []f32,
        out_dim: usize,
    ) !void {
        const d_h = self.d_h;
        var batch = try ctx.beginBatch();
        defer batch.deinit();

        const b_hv = try self.encodeHvOnBatch(&batch, allocator, bg, n_v, n_e);

        const pool_mode: ?u32 = switch (self.agg_type) {
            .mean => 0,
            .sum => 1,
            .norm => 2,
            else => null,
        };
        if (pool_mode) |pm| {
            const b_offs = try batch.uploadU32(offsets);
            const b_out = try batch.scratchF32(n_mols * d_h);
            batch.batchPool(b_hv, b_offs, b_out, n_v, n_mols, d_h, pm);
            try batch.commitAndWait();
            if (out_dim == d_h) {
                try batch.downloadF32(b_out, out[0 .. n_mols * d_h]);
            } else {
                const pooled = try allocator.alloc(f32, n_mols * d_h);
                defer allocator.free(pooled);
                try batch.downloadF32(b_out, pooled);
                for (0..n_mols) |mi| {
                    @memcpy(out[mi * out_dim ..][0..out_dim], pooled[mi * d_h ..][0..out_dim]);
                }
            }
            return;
        }

        try batch.commitAndWait();
        const hv_slice = try allocator.alloc(f32, n_v * d_h);
        defer allocator.free(hv_slice);
        try batch.downloadF32(b_hv, hv_slice);
        try self.aggregateBatch(allocator, hv_slice, offsets, n_mols, out, out_dim);
    }

    fn aggregateBatch(
        self: *const BabyOmni,
        allocator: Allocator,
        hv: []const f32,
        offsets: []const u32,
        n_mols: usize,
        out: []f32,
        out_dim: usize,
    ) !void {
        const d_h = self.d_h;
        switch (self.agg_type) {
            .sum, .mean, .norm => {
                const z_full = try allocator.alloc(f32, d_h);
                defer allocator.free(z_full);
                for (0..n_mols) |mi| {
                    const a0: usize = offsets[mi];
                    const a1: usize = offsets[mi + 1];
                    const n_v = a1 - a0;
                    @memset(z_full, 0.0);
                    for (a0..a1) |v| ops.addInplace(z_full, hv[v * d_h ..][0..d_h]);
                    if (self.agg_type == .mean) {
                        const inv = 1.0 / @as(f32, @floatFromInt(@max(n_v, 1)));
                        for (z_full) |*x| x.* *= inv;
                    } else if (self.agg_type == .norm) {
                        const inv = 1.0 / 100.0;
                        for (z_full) |*x| x.* *= inv;
                    }
                    @memcpy(out[mi * out_dim ..][0..out_dim], z_full[0..out_dim]);
                }
            },
            .pna_log, .pna_sum => {
                const mean = try allocator.alloc(f32, d_h);
                defer allocator.free(mean);
                const sum_v = try allocator.alloc(f32, d_h);
                defer allocator.free(sum_v);
                const mx = try allocator.alloc(f32, d_h);
                defer allocator.free(mx);
                const sd = try allocator.alloc(f32, d_h);
                defer allocator.free(sd);

                const feats = try allocator.alloc(f32, n_mols * 4 * d_h);
                defer allocator.free(feats);

                for (0..n_mols) |mi| {
                    const a0: usize = offsets[mi];
                    const a1: usize = offsets[mi + 1];
                    const n_v = a1 - a0;
                    const mol_hv = hv[a0 * d_h .. a1 * d_h];

                    @memset(sum_v, 0.0);
                    if (n_v > 0) {
                        @memcpy(mx, mol_hv[0..d_h]);
                        for (0..n_v) |v| {
                            const row = mol_hv[v * d_h ..][0..d_h];
                            for (0..d_h) |c| {
                                sum_v[c] += row[c];
                                if (row[c] > mx[c]) mx[c] = row[c];
                            }
                        }
                    } else {
                        @memset(mx, 0.0);
                    }
                    const cnt: f32 = @floatFromInt(@max(n_v, 1));
                    for (0..d_h) |c| mean[c] = sum_v[c] / cnt;
                    @memset(sd, 0.0);
                    for (0..n_v) |v| {
                        const row = mol_hv[v * d_h ..][0..d_h];
                        for (0..d_h) |c| {
                            const d = row[c] - mean[c];
                            sd[c] += d * d;
                        }
                    }
                    for (0..d_h) |c| sd[c] = @sqrt(sd[c] / cnt + 1e-5);

                    const feat = feats[mi * 4 * d_h ..][0 .. 4 * d_h];
                    if (self.agg_type == .pna_log) {
                        const m_n = feat[0..d_h];
                        const ext = feat[d_h .. 2 * d_h];
                        const mx_n = feat[2 * d_h .. 3 * d_h];
                        const sd_n = feat[3 * d_h .. 4 * d_h];
                        ops.layerNormCpu(mean, self.ln_mean_w.?, self.ln_mean_b.?, m_n, 1, d_h, 1e-5);
                        ops.layerNormCpu(mx, self.ln_max_w.?, self.ln_max_b.?, mx_n, 1, d_h, 1e-5);
                        ops.layerNormCpu(sd, self.ln_std_w.?, self.ln_std_b.?, sd_n, 1, d_h, 1e-5);
                        const scale: f32 = @floatCast(std.math.log1p(@as(f64, @floatFromInt(@max(n_v, 1)))) / @log(26.0));
                        for (0..d_h) |c| ext[c] = m_n[c] * scale;
                    } else {
                        @memcpy(feat[0..d_h], mean);
                        for (0..d_h) |c| feat[d_h + c] = sum_v[c] / 20.0;
                        @memcpy(feat[2 * d_h .. 3 * d_h], mx);
                        @memcpy(feat[3 * d_h .. 4 * d_h], sd);
                    }
                }

                if (out_dim == d_h) {
                    ops.linearCpu(feats, self.proj_w.?, self.proj_b.?, out[0 .. n_mols * d_h], n_mols, d_h, 4 * d_h, false);
                } else {
                    const z_batch = try allocator.alloc(f32, n_mols * d_h);
                    defer allocator.free(z_batch);
                    ops.linearCpu(feats, self.proj_w.?, self.proj_b.?, z_batch, n_mols, d_h, 4 * d_h, false);
                    for (0..n_mols) |mi| {
                        @memcpy(out[mi * out_dim ..][0..out_dim], z_batch[mi * d_h ..][0..out_dim]);
                    }
                }
            },
        }
    }
};

fn parseMetaUsize(store: *const st.Store, key: []const u8, default_val: usize) !usize {
    const s = store.getMeta(key) orelse return default_val;
    return std.fmt.parseInt(usize, s, 10);
}

fn makeSyntheticModel(allocator: Allocator, mp_type: MpType, agg_type: AggType, d_h: usize, depth: usize) !BabyOmni {
    const d_v: usize = 72;
    const d_e: usize = 14;
    const wo_in_dim = if (mp_type == .jk_dmpnn) (d_v + 2 * d_h) else (d_v + d_h);

    var prng = std.Random.DefaultPrng.init(0xC0FFEE42);
    const rng = prng.random();

    const fill = struct {
        fn allocInit(alloc: Allocator, len: usize, r: std.Random, scale: f32) ![]f32 {
            const buf = try alloc.alloc(f32, len);
            for (buf) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale;
            return buf;
        }
    }.allocInit;

    var self: BabyOmni = .{
        .allocator = allocator,
        .d_v = d_v,
        .d_e = d_e,
        .d_h = d_h,
        .depth = depth,
        .mp_type = mp_type,
        .agg_type = agg_type,
        .act = if (mp_type == .jk_dmpnn) .leakyrelu else .relu,
        .w_i = try fill(allocator, d_h * (d_v + d_e), rng, 0.15),
        .w_h = try fill(allocator, d_h * d_h, rng, 0.15),
        .w_o = try fill(allocator, d_h * wo_in_dim, rng, 0.15),
        .b_o = try fill(allocator, d_h, rng, 0.1),
    };
    errdefer self.deinit();

    if (mp_type == .jk_dmpnn) {
        const hw = try allocator.alloc(f32, depth * d_h);
        const inv = 1.0 / @as(f32, @floatFromInt(depth));
        @memset(hw, inv);
        self.hop_weights = hw;
    }
    if (agg_type == .pna_log) {
        self.ln_mean_w = try fill(allocator, d_h, rng, 0.5);
        self.ln_mean_b = try fill(allocator, d_h, rng, 0.1);
        self.ln_max_w = try fill(allocator, d_h, rng, 0.5);
        self.ln_max_b = try fill(allocator, d_h, rng, 0.1);
        self.ln_std_w = try fill(allocator, d_h, rng, 0.5);
        self.ln_std_b = try fill(allocator, d_h, rng, 0.1);
    }
    if (agg_type == .pna_log or agg_type == .pna_sum) {
        self.proj_w = try fill(allocator, d_h * 4 * d_h, rng, 0.1);
        self.proj_b = try fill(allocator, d_h, rng, 0.1);
    }
    return self;
}

test "BabyOmni encodeAtomsBatch CPU and GPU parity (jk_dmpnn and dmpnn, incl. zero-bond mols)" {
    const allocator = std.testing.allocator;
    const smiles = [_][]const u8{
        "CCO",
        "c1ccccc1",
        "C",
        "[Na+]",
        "CC(=O)O.[Na+]",
        "CC(C)Cc1ccc(cc1)[C@H](C)C(=O)O",
    };
    const expected_counts = [_]u32{ 3, 6, 1, 1, 5, 15 };

    var cpu_eng = try ops.Engine.init(allocator, .cpu);
    defer cpu_eng.deinit();

    var gpu_eng: ?ops.Engine = if (ops.metal.enabled)
        ops.Engine.init(allocator, .metal) catch null
    else if (ops.cuda.enabled)
        ops.Engine.init(allocator, .cuda) catch null
    else
        null;
    defer if (gpu_eng) |*g| g.deinit();

    const configs = [_]struct { mp: MpType, agg: AggType }{
        .{ .mp = .jk_dmpnn, .agg = .pna_log },
        .{ .mp = .dmpnn, .agg = .mean },
    };

    for (configs) |cfg| {
        const d_h: usize = 32;
        var model = try makeSyntheticModel(allocator, cfg.mp, cfg.agg, d_h, 3);
        defer model.deinit();

        var cpu_atoms = try model.encodeAtomsBatch(&cpu_eng, allocator, &smiles, d_h);
        defer cpu_atoms.deinit(allocator);

        try std.testing.expectEqual(smiles.len + 1, cpu_atoms.offsets.len);
        try std.testing.expectEqual(@as(u32, 0), cpu_atoms.offsets[0]);
        var running: u32 = 0;
        for (expected_counts, 0..) |cnt, idx| {
            running += cnt;
            try std.testing.expectEqual(running, cpu_atoms.offsets[idx + 1]);
        }
        try std.testing.expectEqual(@as(usize, running), cpu_atoms.n_atoms);
        try std.testing.expectEqual(@as(usize, running) * d_h, cpu_atoms.embeddings.len);

        // Verify dmpnn MeanAggregation equals exact mean of pre-readout atom embeddings
        if (cfg.agg == .mean) {
            const mol_emb = try allocator.alloc(f32, smiles.len * d_h);
            defer allocator.free(mol_emb);
            try model.encodeBatch(&cpu_eng, allocator, &smiles, mol_emb, d_h);
            for (0..smiles.len) |mi| {
                const a0 = cpu_atoms.offsets[mi];
                const a1 = cpu_atoms.offsets[mi + 1];
                const inv = 1.0 / @as(f32, @floatFromInt(a1 - a0));
                for (0..d_h) |c| {
                    var sum: f32 = 0.0;
                    for (a0..a1) |a| sum += cpu_atoms.embeddings[a * d_h + c];
                    try std.testing.expectApproxEqAbs(sum * inv, mol_emb[mi * d_h + c], 1e-5);
                }
            }
        }

        // Prefix slicing check
        var sliced = try model.encodeAtomsBatch(&cpu_eng, allocator, &smiles, 16);
        defer sliced.deinit(allocator);
        for (0..cpu_atoms.n_atoms) |a| {
            for (0..16) |c| {
                try std.testing.expectApproxEqAbs(cpu_atoms.embeddings[a * d_h + c], sliced.embeddings[a * 16 + c], 1e-6);
            }
        }

        // Empty batch check
        var empty_res = try model.encodeAtomsBatch(&cpu_eng, allocator, &.{}, d_h);
        defer empty_res.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 0), empty_res.n_atoms);
        try std.testing.expectEqualSlices(u32, &.{0}, empty_res.offsets);

        // GPU parity check (Metal/CUDA when available)
        if (gpu_eng) |*geng| {
            var gpu_atoms = try model.encodeAtomsBatch(geng, allocator, &smiles, d_h);
            defer gpu_atoms.deinit(allocator);
            try std.testing.expectEqualSlices(u32, cpu_atoms.offsets, gpu_atoms.offsets);
            var max_diff: f32 = 0.0;
            for (cpu_atoms.embeddings, gpu_atoms.embeddings) |c, g| {
                max_diff = @max(max_diff, @abs(c - g));
            }
            try std.testing.expect(max_diff < 1e-5);

            const mol_cpu = try allocator.alloc(f32, smiles.len * d_h);
            defer allocator.free(mol_cpu);
            const mol_gpu = try allocator.alloc(f32, smiles.len * d_h);
            defer allocator.free(mol_gpu);
            try model.encodeBatch(&cpu_eng, allocator, &smiles, mol_cpu, d_h);
            try model.encodeBatch(geng, allocator, &smiles, mol_gpu, d_h);
            var max_mol_diff: f32 = 0.0;
            for (mol_cpu, mol_gpu) |c, g| max_mol_diff = @max(max_mol_diff, @abs(c - g));
            try std.testing.expect(max_mol_diff < 1e-5);
        }
    }
}
