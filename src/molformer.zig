//! Pure-Zig MoLFormer-XL-both-10pct encoder.
//!
//! Architecture (`ibm-research/MoLFormer-XL-both-10pct`):
//!   - 12 layers, `hidden=768, heads=12, head_dim=64, intermediate=768, max_pos=202`
//!   - `layer_norm_eps=1e-12`, `linear_attention_eps=1e-6`, `num_random_features=32`
//!   - Rotary Position Embeddings (RoPE, base=10000, half-split `rotate_half`)
//!   - Deterministic `MolformerFeatureMap`: `phi(x) = relu(x @ W_rf)` where `W_rf [64, 32]`
//!     is exported from the checkpoint (note: upstream HF config defaults `deterministic_eval=false`!).
//!   - Linear attention: `ctx = (phi(Q) @ (phi(K)^T @ V)) / clamp(phi(Q) @ sum(phi(K)), min=1e-6)`
//!   - Final `molformer.LayerNorm` + masked mean pooling (or `[CLS]` / `<bos>` at index 0).

const std = @import("std");
const Allocator = std.mem.Allocator;
const st = @import("safetensors.zig");
const ops = @import("ops.zig");
const tok = @import("tokenizer.zig");

pub const PoolMode = enum { mean, cls };

const Layer = struct {
    q_w: []f32,
    q_b: []f32,
    k_w: []f32,
    k_b: []f32,
    v_w: []f32,
    v_b: []f32,
    fm_w: []f32, // [head_dim, num_rf]
    attn_out_w: []f32,
    attn_out_b: []f32,
    attn_ln_w: []f32,
    attn_ln_b: []f32,
    ffn_in_w: []f32,
    ffn_in_b: []f32,
    ffn_out_w: []f32,
    ffn_out_b: []f32,
    out_ln_w: []f32,
    out_ln_b: []f32,

    fn deinit(self: *Layer, allocator: Allocator) void {
        allocator.free(self.q_w);
        allocator.free(self.q_b);
        allocator.free(self.k_w);
        allocator.free(self.k_b);
        allocator.free(self.v_w);
        allocator.free(self.v_b);
        allocator.free(self.fm_w);
        allocator.free(self.attn_out_w);
        allocator.free(self.attn_out_b);
        allocator.free(self.attn_ln_w);
        allocator.free(self.attn_ln_b);
        allocator.free(self.ffn_in_w);
        allocator.free(self.ffn_in_b);
        allocator.free(self.ffn_out_w);
        allocator.free(self.ffn_out_b);
        allocator.free(self.out_ln_w);
        allocator.free(self.out_ln_b);
    }
};

pub const Molformer = struct {
    allocator: Allocator,
    hidden_size: usize,
    num_layers: usize,
    num_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    max_pos: usize,
    num_rf: usize,
    ln_eps: f32,
    lin_attn_eps: f32,
    vocab: tok.Vocab,

    word_emb: []f32,
    final_ln_w: []f32,
    final_ln_b: []f32,
    layers: []Layer,

    pub fn load(allocator: Allocator, path: []const u8) !Molformer {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();

        const hidden_size = try parseMetaUsize(&store, "hidden_size", 768);
        const num_layers = try parseMetaUsize(&store, "num_hidden_layers", 12);
        const num_heads = try parseMetaUsize(&store, "num_attention_heads", 12);
        const intermediate_size = try parseMetaUsize(&store, "intermediate_size", 768);
        const max_pos = try parseMetaUsize(&store, "max_position_embeddings", 202);
        const num_rf = try parseMetaUsize(&store, "num_random_features", 32);
        const bos_id = try parseMetaUsize(&store, "bos_token_id", 0);
        const eos_id = try parseMetaUsize(&store, "eos_token_id", 1);
        const unk_id = try parseMetaUsize(&store, "unk_token_id", 2361);
        const ln_eps: f32 = if (store.getMeta("layer_norm_eps")) |s| try std.fmt.parseFloat(f32, s) else 1e-12;
        const lin_attn_eps: f32 = if (store.getMeta("linear_attention_eps")) |s| try std.fmt.parseFloat(f32, s) else 1e-6;
        const vocab_json = store.getMeta("vocab_json") orelse return error.MissingVocabMetadata;

        var vocab = try tok.Vocab.fromJsonArray(allocator, vocab_json, @intCast(bos_id), @intCast(eos_id), @intCast(unk_id));
        errdefer vocab.deinit(allocator);

        const layers = try allocator.alloc(Layer, num_layers);
        errdefer allocator.free(layers);
        var loaded_layers: usize = 0;
        errdefer {
            for (layers[0..loaded_layers]) |*l| l.deinit(allocator);
        }

        var key_buf: [128]u8 = undefined;
        for (0..num_layers) |li| {
            layers[li] = .{
                .q_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "molformer.encoder.layer.{d}.attention.self.query.weight", .{li})),
                .q_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "molformer.encoder.layer.{d}.attention.self.query.bias", .{li})),
                .k_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "molformer.encoder.layer.{d}.attention.self.key.weight", .{li})),
                .k_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "molformer.encoder.layer.{d}.attention.self.key.bias", .{li})),
                .v_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "molformer.encoder.layer.{d}.attention.self.value.weight", .{li})),
                .v_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "molformer.encoder.layer.{d}.attention.self.value.bias", .{li})),
                .fm_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "molformer.encoder.layer.{d}.attention.self.feature_map.weight", .{li})),
                .attn_out_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "molformer.encoder.layer.{d}.attention.output.dense.weight", .{li})),
                .attn_out_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "molformer.encoder.layer.{d}.attention.output.dense.bias", .{li})),
                .attn_ln_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "molformer.encoder.layer.{d}.attention.output.LayerNorm.weight", .{li})),
                .attn_ln_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "molformer.encoder.layer.{d}.attention.output.LayerNorm.bias", .{li})),
                .ffn_in_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "molformer.encoder.layer.{d}.intermediate.dense.weight", .{li})),
                .ffn_in_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "molformer.encoder.layer.{d}.intermediate.dense.bias", .{li})),
                .ffn_out_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "molformer.encoder.layer.{d}.output.dense.weight", .{li})),
                .ffn_out_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "molformer.encoder.layer.{d}.output.dense.bias", .{li})),
                .out_ln_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "molformer.encoder.layer.{d}.output.LayerNorm.weight", .{li})),
                .out_ln_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "molformer.encoder.layer.{d}.output.LayerNorm.bias", .{li})),
            };
            loaded_layers += 1;
        }

        const word_emb = try store.allocF32(allocator, "molformer.embeddings.word_embeddings.weight");
        errdefer allocator.free(word_emb);
        const final_ln_w = try store.allocF32(allocator, "molformer.LayerNorm.weight");
        errdefer allocator.free(final_ln_w);
        const final_ln_b = try store.allocF32(allocator, "molformer.LayerNorm.bias");
        errdefer allocator.free(final_ln_b);

        return .{
            .allocator = allocator,
            .hidden_size = hidden_size,
            .num_layers = num_layers,
            .num_heads = num_heads,
            .head_dim = hidden_size / num_heads,
            .intermediate_size = intermediate_size,
            .max_pos = max_pos,
            .num_rf = num_rf,
            .ln_eps = ln_eps,
            .lin_attn_eps = lin_attn_eps,
            .vocab = vocab,
            .word_emb = word_emb,
            .final_ln_w = final_ln_w,
            .final_ln_b = final_ln_b,
            .layers = layers,
        };
    }

    pub fn deinit(self: *Molformer) void {
        self.vocab.deinit(self.allocator);
        self.allocator.free(self.word_emb);
        self.allocator.free(self.final_ln_w);
        self.allocator.free(self.final_ln_b);
        for (self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.* = undefined;
    }

    pub fn encodeOne(
        self: *const Molformer,
        eng: *ops.Engine,
        allocator: Allocator,
        smiles: []const u8,
        pool: PoolMode,
        out: []f32,
    ) !void {
        if (out.len != self.hidden_size) return error.InvalidDim;
        const ids = try tok.tokenizeMolformer(allocator, &self.vocab, smiles, self.max_pos);
        defer allocator.free(ids);
        return self.encodeIds(eng, allocator, ids, pool, out);
    }

    pub fn encodeIds(
        self: *const Molformer,
        eng: *ops.Engine,
        allocator: Allocator,
        ids: []const u32,
        pool: PoolMode,
        out: []f32,
    ) !void {
        const seq = ids.len;
        const d = self.hidden_size;
        const nh = self.num_heads;
        const hd = self.head_dim;
        const half = hd / 2;
        const rf = self.num_rf;
        const ffn = self.intermediate_size;

        // Precompute RoPE cos/sin for positions [0, seq)
        const cos_tab = try allocator.alloc(f32, seq * hd);
        defer allocator.free(cos_tab);
        const sin_tab = try allocator.alloc(f32, seq * hd);
        defer allocator.free(sin_tab);
        for (0..half) |j| {
            const inv_freq: f64 = 1.0 / std.math.pow(f64, 10000.0, @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(hd)));
            for (0..seq) |p| {
                const ang: f64 = @as(f64, @floatFromInt(p)) * inv_freq;
                const c: f32 = @floatCast(@cos(ang));
                const s: f32 = @floatCast(@sin(ang));
                cos_tab[p * hd + j] = c;
                cos_tab[p * hd + half + j] = c;
                sin_tab[p * hd + j] = s;
                sin_tab[p * hd + half + j] = s;
            }
        }

        if (eng.gpu_ctx) |*mctx| {
            return self.encodeIdsMetal(mctx, allocator, ids, cos_tab, sin_tab, pool, out);
        }

        const x = try allocator.alloc(f32, seq * d);
        defer allocator.free(x);
        const tmp = try allocator.alloc(f32, seq * d);
        defer allocator.free(tmp);

        for (ids, 0..) |id, i| {
            @memcpy(x[i * d ..][0..d], self.word_emb[@as(usize, id) * d ..][0..d]);
        }

        const q = try allocator.alloc(f32, seq * d);
        defer allocator.free(q);
        const k = try allocator.alloc(f32, seq * d);
        defer allocator.free(k);
        const v = try allocator.alloc(f32, seq * d);
        defer allocator.free(v);
        const ctx = try allocator.alloc(f32, seq * d);
        defer allocator.free(ctx);
        const inter = try allocator.alloc(f32, seq * ffn);
        defer allocator.free(inter);

        const phi_q = try allocator.alloc(f32, seq * rf);
        defer allocator.free(phi_q);
        const phi_k = try allocator.alloc(f32, seq * rf);
        defer allocator.free(phi_k);
        const k_sum = try allocator.alloc(f32, rf);
        defer allocator.free(k_sum);
        const kv = try allocator.alloc(f32, rf * hd);
        defer allocator.free(kv);

        for (self.layers) |l| {
            try eng.linear(x, l.q_w, l.q_b, q, seq, d, d, false);
            try eng.linear(x, l.k_w, l.k_b, k, seq, d, d, false);
            try eng.linear(x, l.v_w, l.v_b, v, seq, d, d, false);

            // Apply RoPE + FeatureMap + ReLU + Linear Attention per head.
            for (0..nh) |h| {
                const hoff = h * hd;
                // RoPE + phi(x) = relu(x @ fm_w) where fm_w is [hd, rf]
                @memset(k_sum, 0.0);
                for (0..seq) |p| {
                    const cp = cos_tab[p * hd ..][0..hd];
                    const sp = sin_tab[p * hd ..][0..hd];
                    const qrow = q[p * d + hoff ..][0..hd];
                    const krow = k[p * d + hoff ..][0..hd];
                    // rotate_half in place
                    var q_rot: [64]f32 = undefined;
                    var k_rot: [64]f32 = undefined;
                    for (0..half) |j| {
                        const q1 = qrow[j];
                        const q2 = qrow[half + j];
                        q_rot[j] = q1 * cp[j] + (-q2) * sp[j];
                        q_rot[half + j] = q2 * cp[half + j] + q1 * sp[half + j];

                        const k1 = krow[j];
                        const k2 = krow[half + j];
                        k_rot[j] = k1 * cp[j] + (-k2) * sp[j];
                        k_rot[half + j] = k2 * cp[half + j] + k1 * sp[half + j];
                    }
                    const pq = phi_q[p * rf ..][0..rf];
                    const pk = phi_k[p * rf ..][0..rf];
                    for (0..rf) |r| {
                        var sq: f32 = 0.0;
                        var sk: f32 = 0.0;
                        for (0..hd) |j| {
                            const w = l.fm_w[j * rf + r];
                            sq = @mulAdd(f32, q_rot[j], w, sq);
                            sk = @mulAdd(f32, k_rot[j], w, sk);
                        }
                        pq[r] = if (sq > 0.0) sq else 0.0;
                        const kv_r = if (sk > 0.0) sk else 0.0;
                        pk[r] = kv_r;
                        k_sum[r] += kv_r;
                    }
                }

                // KV = phi_k^T @ V_h   [rf, hd]
                @memset(kv, 0.0);
                for (0..seq) |p| {
                    const pk = phi_k[p * rf ..][0..rf];
                    const vh = v[p * d + hoff ..][0..hd];
                    for (0..rf) |r| {
                        const c_r = pk[r];
                        if (c_r == 0.0) continue;
                        const dst = kv[r * hd ..][0..hd];
                        for (0..hd) |j| dst[j] = @mulAdd(f32, c_r, vh[j], dst[j]);
                    }
                }

                // O_h = (phi_q @ KV) / max(phi_q @ k_sum, eps)
                for (0..seq) |p| {
                    const pq = phi_q[p * rf ..][0..rf];
                    var norm: f32 = 0.0;
                    for (0..rf) |r| norm = @mulAdd(f32, pq[r], k_sum[r], norm);
                    if (norm < self.lin_attn_eps) norm = self.lin_attn_eps;
                    const inv_norm = 1.0 / norm;
                    const oh = ctx[p * d + hoff ..][0..hd];
                    @memset(oh, 0.0);
                    for (0..rf) |r| {
                        const c_r = pq[r];
                        if (c_r == 0.0) continue;
                        const src = kv[r * hd ..][0..hd];
                        for (0..hd) |j| oh[j] = @mulAdd(f32, c_r, src[j], oh[j]);
                    }
                    for (oh) |*val| val.* *= inv_norm;
                }
            }

            try eng.linear(ctx, l.attn_out_w, l.attn_out_b, tmp, seq, d, d, false);
            ops.addInplace(tmp, x);
            eng.layerNorm(tmp, l.attn_ln_w, l.attn_ln_b, x, seq, d, self.ln_eps);

            try eng.linear(x, l.ffn_in_w, l.ffn_in_b, inter, seq, ffn, d, false);
            eng.geluInplace(inter);
            try eng.linear(inter, l.ffn_out_w, l.ffn_out_b, tmp, seq, d, ffn, false);
            ops.addInplace(tmp, x);
            eng.layerNorm(tmp, l.out_ln_w, l.out_ln_b, x, seq, d, self.ln_eps);
        }

        // Final MolformerModel LayerNorm before pooling!
        eng.layerNorm(x, self.final_ln_w, self.final_ln_b, tmp, seq, d, self.ln_eps);

        switch (pool) {
            .cls => @memcpy(out, tmp[0..d]),
            .mean => {
                @memset(out, 0.0);
                for (0..seq) |i| ops.addInplace(out, tmp[i * d ..][0..d]);
                const inv = 1.0 / @as(f32, @floatFromInt(seq));
                for (out) |*val| val.* *= inv;
            },
        }
    }

    fn encodeIdsMetal(
        self: *const Molformer,
        mctx: *ops.gpu.Context,
        allocator: Allocator,
        ids: []const u32,
        cos_tab: []const f32,
        sin_tab: []const f32,
        pool: PoolMode,
        out: []f32,
    ) !void {
        const seq = ids.len;
        const d = self.hidden_size;
        const nh = self.num_heads;
        const hd = self.head_dim;
        const rf = self.num_rf;
        const ffn = self.intermediate_size;

        const emb_host = try allocator.alloc(f32, seq * d);
        defer allocator.free(emb_host);
        for (ids, 0..) |id, i| {
            @memcpy(emb_host[i * d ..][0..d], self.word_emb[@as(usize, id) * d ..][0..d]);
        }

        var batch = try mctx.beginBatch();
        defer batch.deinit();

        const b_x = try batch.uploadF32(emb_host);
        const b_cos = try batch.uploadF32(cos_tab);
        const b_sin = try batch.uploadF32(sin_tab);
        const b_tmp = try batch.scratchF32(seq * d);
        const b_q = try batch.scratchF32(seq * d);
        const b_k = try batch.scratchF32(seq * d);
        const b_v = try batch.scratchF32(seq * d);
        const b_ctx = try batch.scratchF32(seq * d);
        const b_inter = try batch.scratchF32(seq * ffn);
        const b_phi_q = try batch.scratchF32(nh * seq * rf);
        const b_phi_k = try batch.scratchF32(nh * seq * rf);

        for (self.layers) |l| {
            try batch.linearW(b_x, l.q_w, l.q_b, b_q, seq, d, d, false);
            try batch.linearW(b_x, l.k_w, l.k_b, b_k, seq, d, d, false);
            try batch.linearW(b_x, l.v_w, l.v_b, b_v, seq, d, d, false);
            const b_fm = try batch.weight(l.fm_w);
            batch.molformerLinAttn(b_q, b_k, b_v, b_cos, b_sin, b_fm, b_ctx, b_phi_q, b_phi_k, seq, nh, hd, rf, self.lin_attn_eps);
            try batch.linearW(b_ctx, l.attn_out_w, l.attn_out_b, b_tmp, seq, d, d, false);
            batch.addInplace(b_tmp, b_x, seq * d);
            try batch.layerNormW(b_tmp, l.attn_ln_w, l.attn_ln_b, b_x, seq, d, self.ln_eps);
            try batch.linearW(b_x, l.ffn_in_w, l.ffn_in_b, b_inter, seq, ffn, d, false);
            batch.gelu(b_inter, seq * ffn);
            try batch.linearW(b_inter, l.ffn_out_w, l.ffn_out_b, b_tmp, seq, d, ffn, false);
            batch.addInplace(b_tmp, b_x, seq * d);
            try batch.layerNormW(b_tmp, l.out_ln_w, l.out_ln_b, b_x, seq, d, self.ln_eps);
        }

        try batch.layerNormW(b_x, self.final_ln_w, self.final_ln_b, b_tmp, seq, d, self.ln_eps);
        if (pool == .mean) {
            const b_out = try batch.scratchF32(d);
            batch.meanPool(b_tmp, b_out, seq, d);
            try batch.commitAndWait();
            try batch.downloadF32(b_out, out[0..d]);
        } else {
            try batch.commitAndWait();
            try batch.downloadF32(b_tmp, out[0..d]);
        }
    }
};

fn parseMetaUsize(store: *const st.Store, key: []const u8, default_val: usize) !usize {
    const s = store.getMeta(key) orelse return default_val;
    return std.fmt.parseInt(usize, s, 10);
}
