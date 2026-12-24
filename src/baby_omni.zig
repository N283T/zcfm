//! Baby-CheMeleon / Baby-Omni pure-Zig encoder (JK-DMPNN + PNA-Log / DMPNN + Sum/Mean/Norm).
//!
//! Matches `baby_chemeleon.arch` exactly:
//!   - Chemprop v2 featurizer (`d_v = 72`, `d_e = 14`)
//!   - `jk_dmpnn`: 6-hop directed-bond MPNN with learned per-channel softmax `hop_logits`,
//!     `W_o(cat[V, M_local, M_jk])`
//!   - `dmpnn`: stock Chemprop v2 `BondMessagePassing`, `W_o(cat[V, M_last])`
//!   - `pna_log`: `[LN_mu(mu), LN_mu(mu) * log1p(N)/log(26), LN_max(max), LN_std(std)] -> Linear(4d -> d)`
//!   - `pna_sum`: `[mu, sum/20, max, std] -> Linear(4d -> d)`
//!   - `mean`, `sum`, `norm`
//!   - Matryoshka prefix slicing `dim` (e.g. 64, 128, 256, 512)

const std = @import("std");
const Allocator = std.mem.Allocator;
const st = @import("safetensors.zig");
const ops = @import("ops.zig");
const featurize = @import("featurize.zig");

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

    /// Encode a single SMILES string into `out` (length `out_dim <= d_h`).
    pub fn encodeOne(
        self: *const BabyOmni,
        eng: *ops.Engine,
        allocator: Allocator,
        smiles: []const u8,
        out: []f32,
    ) !void {
        if (out.len == 0 or out.len > self.d_h) return error.InvalidDim;
        var g = try featurize.fromSmiles(allocator, smiles, .v2, .{}, null);
        defer g.deinit(allocator);

        const n_v = g.n_atoms;
        const n_e = g.n_edges;
        const d_v = self.d_v;
        const d_e = self.d_e;
        const d_h = self.d_h;

        const m_local = try allocator.alloc(f32, n_v * d_h);
        defer allocator.free(m_local);
        @memset(m_local, 0.0);

        const m_jk = try allocator.alloc(f32, n_v * d_h);
        defer allocator.free(m_jk);
        @memset(m_jk, 0.0);

        const m_last = try allocator.alloc(f32, n_v * d_h);
        defer allocator.free(m_last);
        @memset(m_last, 0.0);

        if (n_e > 0) {
            // H_0 = W_i(cat[V[src], E])
            const ve = try allocator.alloc(f32, n_e * (d_v + d_e));
            defer allocator.free(ve);
            for (0..n_e) |e| {
                const s = g.src[e];
                @memcpy(ve[e * (d_v + d_e) ..][0..d_v], g.V[s * d_v ..][0..d_v]);
                @memcpy(ve[e * (d_v + d_e) + d_v ..][0..d_e], g.E[e * d_e ..][0..d_e]);
            }

            const h0 = try allocator.alloc(f32, n_e * d_h);
            defer allocator.free(h0);
            try eng.linear(ve, self.w_i, null, h0, n_e, d_h, d_v + d_e, false);

            const h_cur = try allocator.alloc(f32, n_e * d_h);
            defer allocator.free(h_cur);
            @memcpy(h_cur, h0);
            self.applyAct(eng, h_cur);

            const m_v = try allocator.alloc(f32, n_v * d_h);
            defer allocator.free(m_v);
            const msg = try allocator.alloc(f32, n_e * d_h);
            defer allocator.free(msg);
            const wh_msg = try allocator.alloc(f32, n_e * d_h);
            defer allocator.free(wh_msg);

            // Hop 0 aggregate to atoms
            @memset(m_v, 0.0);
            for (0..n_e) |e| {
                ops.addInplace(m_v[g.dst[e] * d_h ..][0..d_h], h_cur[e * d_h ..][0..d_h]);
            }
            @memcpy(m_local, m_v);
            if (self.hop_weights) |hw| {
                for (0..n_v) |v| {
                    for (0..d_h) |c| {
                        m_jk[v * d_h + c] += m_v[v * d_h + c] * hw[0 * d_h + c];
                    }
                }
            }

            for (1..self.depth) |t| {
                // Non-backtracking directed-bond message: M[e] = M_v[src[e]] - H[rev[e]]
                for (0..n_e) |e| {
                    const src_row = m_v[g.src[e] * d_h ..][0..d_h];
                    const rev_row = h_cur[g.rev[e] * d_h ..][0..d_h];
                    const dst_row = msg[e * d_h ..][0..d_h];
                    for (0..d_h) |c| dst_row[c] = src_row[c] - rev_row[c];
                }
                try eng.linear(msg, self.w_h, null, wh_msg, n_e, d_h, d_h, false);
                for (0..n_e * d_h) |idx| h_cur[idx] = h0[idx] + wh_msg[idx];
                self.applyAct(eng, h_cur);

                @memset(m_v, 0.0);
                for (0..n_e) |e| {
                    ops.addInplace(m_v[g.dst[e] * d_h ..][0..d_h], h_cur[e * d_h ..][0..d_h]);
                }
                if (self.hop_weights) |hw| {
                    for (0..n_v) |v| {
                        for (0..d_h) |c| {
                            m_jk[v * d_h + c] += m_v[v * d_h + c] * hw[t * d_h + c];
                        }
                    }
                }
            }
            @memcpy(m_last, m_v);
        }

        // Readout atom hidden states H_v = W_o(cat[...])
        const wo_in_dim = if (self.mp_type == .jk_dmpnn) (d_v + 2 * d_h) else (d_v + d_h);
        const wo_in = try allocator.alloc(f32, n_v * wo_in_dim);
        defer allocator.free(wo_in);
        for (0..n_v) |v| {
            const row = wo_in[v * wo_in_dim ..][0..wo_in_dim];
            @memcpy(row[0..d_v], g.V[v * d_v ..][0..d_v]);
            if (self.mp_type == .jk_dmpnn) {
                @memcpy(row[d_v..][0..d_h], m_local[v * d_h ..][0..d_h]);
                @memcpy(row[d_v + d_h ..][0..d_h], m_jk[v * d_h ..][0..d_h]);
            } else {
                @memcpy(row[d_v..][0..d_h], m_last[v * d_h ..][0..d_h]);
            }
        }

        const hv = try allocator.alloc(f32, n_v * d_h);
        defer allocator.free(hv);
        try eng.linear(wo_in, self.w_o, self.b_o, hv, n_v, d_h, wo_in_dim, false);
        if (self.mp_type == .dmpnn) {
            // Stock Chemprop v2 BondMessagePassing applies tau after W_o!
            self.applyAct(eng, hv);
        }

        const z_full = try allocator.alloc(f32, d_h);
        defer allocator.free(z_full);
        try self.aggregate(eng, allocator, hv, n_v, z_full);
        @memcpy(out, z_full[0..out.len]);
    }

    fn aggregate(
        self: *const BabyOmni,
        eng: *ops.Engine,
        allocator: Allocator,
        hv: []const f32,
        n_v: usize,
        out: []f32,
    ) !void {
        const d_h = self.d_h;
        switch (self.agg_type) {
            .sum => {
                @memset(out, 0.0);
                for (0..n_v) |v| ops.addInplace(out, hv[v * d_h ..][0..d_h]);
            },
            .mean => {
                @memset(out, 0.0);
                for (0..n_v) |v| ops.addInplace(out, hv[v * d_h ..][0..d_h]);
                const inv = 1.0 / @as(f32, @floatFromInt(@max(n_v, 1)));
                for (out) |*x| x.* *= inv;
            },
            .norm => {
                @memset(out, 0.0);
                for (0..n_v) |v| ops.addInplace(out, hv[v * d_h ..][0..d_h]);
                const inv = 1.0 / 100.0;
                for (out) |*x| x.* *= inv;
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

                @memset(sum_v, 0.0);
                @memcpy(mx, hv[0..d_h]);
                for (0..n_v) |v| {
                    const row = hv[v * d_h ..][0..d_h];
                    for (0..d_h) |c| {
                        sum_v[c] += row[c];
                        if (row[c] > mx[c]) mx[c] = row[c];
                    }
                }
                const cnt: f32 = @floatFromInt(@max(n_v, 1));
                for (0..d_h) |c| mean[c] = sum_v[c] / cnt;
                @memset(sd, 0.0);
                for (0..n_v) |v| {
                    const row = hv[v * d_h ..][0..d_h];
                    for (0..d_h) |c| {
                        const d = row[c] - mean[c];
                        sd[c] += d * d;
                    }
                }
                for (0..d_h) |c| sd[c] = @sqrt(sd[c] / cnt + 1e-5);

                const feat = try allocator.alloc(f32, 4 * d_h);
                defer allocator.free(feat);
                if (self.agg_type == .pna_log) {
                    const m_n = feat[0..d_h];
                    const ext = feat[d_h .. 2 * d_h];
                    const mx_n = feat[2 * d_h .. 3 * d_h];
                    const sd_n = feat[3 * d_h .. 4 * d_h];
                    eng.layerNorm(mean, self.ln_mean_w.?, self.ln_mean_b.?, m_n, 1, d_h, 1e-5);
                    eng.layerNorm(mx, self.ln_max_w.?, self.ln_max_b.?, mx_n, 1, d_h, 1e-5);
                    eng.layerNorm(sd, self.ln_std_w.?, self.ln_std_b.?, sd_n, 1, d_h, 1e-5);
                    const scale: f32 = @floatCast(std.math.log1p(@as(f64, @floatFromInt(@max(n_v, 1)))) / @log(26.0));
                    for (0..d_h) |c| ext[c] = m_n[c] * scale;
                } else {
                    @memcpy(feat[0..d_h], mean);
                    for (0..d_h) |c| feat[d_h + c] = sum_v[c] / 20.0;
                    @memcpy(feat[2 * d_h .. 3 * d_h], mx);
                    @memcpy(feat[3 * d_h .. 4 * d_h], sd);
                }
                try eng.linear(feat, self.proj_w.?, self.proj_b.?, out, 1, d_h, 4 * d_h, false);
            },
        }
    }
};

fn parseMetaUsize(store: *const st.Store, key: []const u8, default_val: usize) !usize {
    const s = store.getMeta(key) orelse return default_val;
    return std.fmt.parseInt(usize, s, 10);
}
