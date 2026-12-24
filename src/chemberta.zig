//! Pure-Zig ChemBERTa-77M-MTR encoder (RoBERTa architecture).
//!
//! Architecture (`DeepChem/ChemBERTa-77M-MTR`):
//!   - Vocab 600, `hidden=384, layers=3, heads=12, intermediate=464, max_pos=515`
//!   - `layer_norm_eps=1e-12`, `pad_token_id=1`, `hidden_act=gelu` (exact erf)
//!   - RoBERTa position offset: token `i` uses `position_id = pad_token_id + 1 + i` (= `2 + i`)
//!   - Mean pooling across all non-pad tokens, or `[CLS]` pooling (index 0).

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

pub const Chemberta = struct {
    allocator: Allocator,
    hidden_size: usize,
    num_layers: usize,
    num_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    max_pos: usize,
    pad_token_id: usize,
    ln_eps: f32,
    vocab: tok.Vocab,

    word_emb: []f32,
    pos_emb: []f32,
    type_emb: []f32,
    emb_ln_w: []f32,
    emb_ln_b: []f32,
    layers: []Layer,

    // Optional MTR 199-task regression head (ChemBERTa-77M-MTR)
    num_mtr_tasks: usize = 0,
    reg_dense_w: ?[]f32 = null,
    reg_dense_b: ?[]f32 = null,
    reg_out_w: ?[]f32 = null,
    reg_out_b: ?[]f32 = null,
    norm_mean: ?[]f32 = null,
    norm_std: ?[]f32 = null,

    pub fn load(allocator: Allocator, path: []const u8) !Chemberta {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();

        const hidden_size = try parseMetaUsize(&store, "hidden_size", 384);
        const num_layers = try parseMetaUsize(&store, "num_hidden_layers", 3);
        const num_heads = try parseMetaUsize(&store, "num_attention_heads", 12);
        const intermediate_size = try parseMetaUsize(&store, "intermediate_size", 464);
        const max_pos = try parseMetaUsize(&store, "max_position_embeddings", 515);
        const pad_token_id = try parseMetaUsize(&store, "pad_token_id", 1);
        const cls_id = try parseMetaUsize(&store, "cls_token_id", 12);
        const sep_id = try parseMetaUsize(&store, "sep_token_id", 13);
        const ln_eps: f32 = if (store.getMeta("layer_norm_eps")) |s| try std.fmt.parseFloat(f32, s) else 1e-12;
        const vocab_json = store.getMeta("vocab_json") orelse return error.MissingVocabMetadata;

        var vocab = try tok.Vocab.fromJsonArray(allocator, vocab_json, @intCast(cls_id), @intCast(sep_id), null);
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
                .q_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "roberta.encoder.layer.{d}.attention.self.query.weight", .{li})),
                .q_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "roberta.encoder.layer.{d}.attention.self.query.bias", .{li})),
                .k_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "roberta.encoder.layer.{d}.attention.self.key.weight", .{li})),
                .k_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "roberta.encoder.layer.{d}.attention.self.key.bias", .{li})),
                .v_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "roberta.encoder.layer.{d}.attention.self.value.weight", .{li})),
                .v_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "roberta.encoder.layer.{d}.attention.self.value.bias", .{li})),
                .attn_out_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "roberta.encoder.layer.{d}.attention.output.dense.weight", .{li})),
                .attn_out_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "roberta.encoder.layer.{d}.attention.output.dense.bias", .{li})),
                .attn_ln_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "roberta.encoder.layer.{d}.attention.output.LayerNorm.weight", .{li})),
                .attn_ln_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "roberta.encoder.layer.{d}.attention.output.LayerNorm.bias", .{li})),
                .ffn_in_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "roberta.encoder.layer.{d}.intermediate.dense.weight", .{li})),
                .ffn_in_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "roberta.encoder.layer.{d}.intermediate.dense.bias", .{li})),
                .ffn_out_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "roberta.encoder.layer.{d}.output.dense.weight", .{li})),
                .ffn_out_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "roberta.encoder.layer.{d}.output.dense.bias", .{li})),
                .out_ln_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "roberta.encoder.layer.{d}.output.LayerNorm.weight", .{li})),
                .out_ln_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "roberta.encoder.layer.{d}.output.LayerNorm.bias", .{li})),
            };
            loaded_layers += 1;
        }

        const word_emb = try store.allocF32(allocator, "roberta.embeddings.word_embeddings.weight");
        errdefer allocator.free(word_emb);
        const pos_emb = try store.allocF32(allocator, "roberta.embeddings.position_embeddings.weight");
        errdefer allocator.free(pos_emb);
        const type_emb = try store.allocF32(allocator, "roberta.embeddings.token_type_embeddings.weight");
        errdefer allocator.free(type_emb);
        const emb_ln_w = try store.allocF32(allocator, "roberta.embeddings.LayerNorm.weight");
        errdefer allocator.free(emb_ln_w);
        const emb_ln_b = try store.allocF32(allocator, "roberta.embeddings.LayerNorm.bias");
        errdefer allocator.free(emb_ln_b);

        const num_mtr_tasks = try parseMetaUsize(&store, "num_mtr_tasks", 0);
        const has_reg = store.get("regression.dense.weight") != null and store.get("norm_mean") != null;

        return .{
            .allocator = allocator,
            .hidden_size = hidden_size,
            .num_layers = num_layers,
            .num_heads = num_heads,
            .head_dim = hidden_size / num_heads,
            .intermediate_size = intermediate_size,
            .max_pos = max_pos,
            .pad_token_id = pad_token_id,
            .ln_eps = ln_eps,
            .vocab = vocab,
            .word_emb = word_emb,
            .pos_emb = pos_emb,
            .type_emb = type_emb,
            .emb_ln_w = emb_ln_w,
            .emb_ln_b = emb_ln_b,
            .layers = layers,
            .num_mtr_tasks = if (has_reg) (if (num_mtr_tasks > 0) num_mtr_tasks else store.get("norm_mean").?.numel()) else 0,
            .reg_dense_w = if (has_reg) try store.allocF32(allocator, "regression.dense.weight") else null,
            .reg_dense_b = if (has_reg) try store.allocF32(allocator, "regression.dense.bias") else null,
            .reg_out_w = if (has_reg) try store.allocF32(allocator, "regression.out_proj.weight") else null,
            .reg_out_b = if (has_reg) try store.allocF32(allocator, "regression.out_proj.bias") else null,
            .norm_mean = if (has_reg) try store.allocF32(allocator, "norm_mean") else null,
            .norm_std = if (has_reg) try store.allocF32(allocator, "norm_std") else null,
        };
    }

    pub fn deinit(self: *Chemberta) void {
        self.vocab.deinit(self.allocator);
        self.allocator.free(self.word_emb);
        self.allocator.free(self.pos_emb);
        self.allocator.free(self.type_emb);
        self.allocator.free(self.emb_ln_w);
        self.allocator.free(self.emb_ln_b);
        if (self.reg_dense_w) |x| self.allocator.free(x);
        if (self.reg_dense_b) |x| self.allocator.free(x);
        if (self.reg_out_w) |x| self.allocator.free(x);
        if (self.reg_out_b) |x| self.allocator.free(x);
        if (self.norm_mean) |x| self.allocator.free(x);
        if (self.norm_std) |x| self.allocator.free(x);
        for (self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.* = undefined;
    }

    /// Encode a batch of SMILES strings into `out` (`[smiles_list.len, hidden_size]`).
    /// On Metal, packs all padded sequences into a single `MTLCommandBuffer`.
    pub fn encodeBatch(
        self: *const Chemberta,
        eng: *ops.Engine,
        allocator: Allocator,
        smiles_list: []const []const u8,
        pool: PoolMode,
        out: []f32,
    ) !void {
        const n_b = smiles_list.len;
        if (n_b == 0) return;
        const d = self.hidden_size;

        if (eng.metal_ctx) |*mctx| {
            return self.encodeBatchMetal(mctx, allocator, smiles_list, pool, out);
        }
        for (smiles_list, 0..) |smi, bi| {
            try self.encodeOne(eng, allocator, smi, pool, out[bi * d ..][0..d]);
        }
    }

    fn encodeBatchMetal(
        self: *const Chemberta,
        mctx: *ops.metal.Context,
        allocator: Allocator,
        smiles_list: []const []const u8,
        pool: PoolMode,
        out: []f32,
    ) !void {
        const n_b = smiles_list.len;
        const d = self.hidden_size;
        const ffn = self.intermediate_size;
        const max_seq_lim = @min(self.max_pos - self.pad_token_id - 1, 512);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));

        const all_ids = try allocator.alloc([]u32, n_b);
        defer {
            for (all_ids) |ids| allocator.free(ids);
            allocator.free(all_ids);
        }
        const seq_lens = try allocator.alloc(u32, n_b);
        defer allocator.free(seq_lens);
        var max_seq: usize = 0;
        for (smiles_list, 0..) |smi, bi| {
            const ids = try tok.tokenizeChemberta(allocator, &self.vocab, smi, max_seq_lim);
            all_ids[bi] = ids;
            seq_lens[bi] = @intCast(ids.len);
            if (ids.len > max_seq) max_seq = ids.len;
        }
        const rows = n_b * max_seq;
        const emb_host = try allocator.alloc(f32, rows * d);
        defer allocator.free(emb_host);
        @memset(emb_host, 0.0);
        for (all_ids, 0..) |ids, bi| {
            for (ids, 0..) |id, i| {
                const pos_idx = self.pad_token_id + 1 + i;
                const wr = self.word_emb[@as(usize, id) * d ..][0..d];
                const pr = self.pos_emb[pos_idx * d ..][0..d];
                const tr = self.type_emb[0..d];
                const xr = emb_host[(bi * max_seq + i) * d ..][0..d];
                for (0..d) |c| xr[c] = wr[c] + pr[c] + tr[c];
            }
        }

        var batch = try mctx.beginBatch();
        defer batch.deinit();

        const b_tmp = try batch.uploadF32(emb_host);
        const b_lens = try batch.uploadU32(seq_lens);
        const b_x = try batch.scratchF32(rows * d);
        const b_q = try batch.scratchF32(rows * d);
        const b_k = try batch.scratchF32(rows * d);
        const b_v = try batch.scratchF32(rows * d);
        const b_ctx = try batch.scratchF32(rows * d);
        const b_inter = try batch.scratchF32(rows * ffn);
        const b_out = try batch.scratchF32(n_b * d);

        try batch.layerNormW(b_tmp, self.emb_ln_w, self.emb_ln_b, b_x, rows, d, self.ln_eps);

        for (self.layers) |l| {
            try batch.linearW(b_x, l.q_w, l.q_b, b_q, rows, d, d, false);
            try batch.linearW(b_x, l.k_w, l.k_b, b_k, rows, d, d, false);
            try batch.linearW(b_x, l.v_w, l.v_b, b_v, rows, d, d, false);
            batch.mhaPadBatch(b_q, b_k, b_v, b_lens, b_ctx, n_b, max_seq, self.num_heads, self.head_dim, scale);
            try batch.linearW(b_ctx, l.attn_out_w, l.attn_out_b, b_tmp, rows, d, d, false);
            batch.addInplace(b_tmp, b_x, rows * d);
            try batch.layerNormW(b_tmp, l.attn_ln_w, l.attn_ln_b, b_x, rows, d, self.ln_eps);
            try batch.linearW(b_x, l.ffn_in_w, l.ffn_in_b, b_inter, rows, ffn, d, false);
            batch.gelu(b_inter, rows * ffn);
            try batch.linearW(b_inter, l.ffn_out_w, l.ffn_out_b, b_tmp, rows, d, ffn, false);
            batch.addInplace(b_tmp, b_x, rows * d);
            try batch.layerNormW(b_tmp, l.out_ln_w, l.out_ln_b, b_x, rows, d, self.ln_eps);
        }

        if (pool == .mean) {
            batch.meanPoolMaskedBatch(b_x, b_lens, b_out, n_b, max_seq, self.num_heads, self.head_dim);
        } else {
            batch.clsPoolBatch(b_x, b_out, n_b, max_seq, self.num_heads, self.head_dim);
        }
        try batch.commitAndWait();
        @memcpy(out[0 .. n_b * d], b_out.slice(f32)[0 .. n_b * d]);
    }

    /// Run ChemBERTa-77M-MTR 199-task regression head (uses `[CLS]` -> dense -> ReLU -> out_proj -> unscale).
    pub fn predictMtrBatch(
        self: *const Chemberta,
        eng: *ops.Engine,
        allocator: Allocator,
        smiles_list: []const []const u8,
        out: []f32,
    ) !void {
        if (self.num_mtr_tasks == 0 or self.reg_dense_w == null) return error.MissingRegressionHead;
        const n_b = smiles_list.len;
        if (n_b == 0) return;
        const d = self.hidden_size;
        const n_t = self.num_mtr_tasks;

        const cls_buf = try allocator.alloc(f32, n_b * d);
        defer allocator.free(cls_buf);
        try self.encodeBatch(eng, allocator, smiles_list, .cls, cls_buf);

        const hid = try allocator.alloc(f32, n_b * d);
        defer allocator.free(hid);
        try eng.linear(cls_buf, self.reg_dense_w.?, self.reg_dense_b.?, hid, n_b, d, d, false);
        eng.reluInplace(hid);
        try eng.linear(hid, self.reg_out_w.?, self.reg_out_b.?, out[0 .. n_b * n_t], n_b, n_t, d, false);
        const nm = self.norm_mean.?;
        const ns = self.norm_std.?;
        for (0..n_b) |bi| {
            const row = out[bi * n_t ..][0..n_t];
            for (0..n_t) |ti| row[ti] = row[ti] * ns[ti] + nm[ti];
        }
    }

    pub fn encodeOne(
        self: *const Chemberta,
        eng: *ops.Engine,
        allocator: Allocator,
        smiles: []const u8,
        pool: PoolMode,
        out: []f32,
    ) !void {
        if (out.len != self.hidden_size) return error.InvalidDim;
        const max_seq = self.max_pos - self.pad_token_id - 1;
        const ids = try tok.tokenizeChemberta(allocator, &self.vocab, smiles, @min(max_seq, 512));
        defer allocator.free(ids);
        return self.encodeIds(eng, allocator, ids, pool, out);
    }

    pub fn encodeIds(
        self: *const Chemberta,
        eng: *ops.Engine,
        allocator: Allocator,
        ids: []const u32,
        pool: PoolMode,
        out: []f32,
    ) !void {
        const seq = ids.len;
        const d = self.hidden_size;
        const ffn = self.intermediate_size;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));

        if (eng.metal_ctx) |*mctx| {
            return self.encodeIdsMetal(mctx, allocator, ids, pool, out, scale);
        }

        const x = try allocator.alloc(f32, seq * d);
        defer allocator.free(x);
        const tmp = try allocator.alloc(f32, seq * d);
        defer allocator.free(tmp);

        // Embeddings: word_emb[id] + type_emb[0] + pos_emb[pad_token_id + 1 + i]
        for (ids, 0..) |id, i| {
            const pos_idx = self.pad_token_id + 1 + i;
            if (pos_idx >= self.max_pos) return error.SequenceTooLong;
            const wr = self.word_emb[@as(usize, id) * d ..][0..d];
            const pr = self.pos_emb[pos_idx * d ..][0..d];
            const tr = self.type_emb[0..d];
            const xr = tmp[i * d ..][0..d];
            for (0..d) |c| xr[c] = wr[c] + pr[c] + tr[c];
        }
        eng.layerNorm(tmp, self.emb_ln_w, self.emb_ln_b, x, seq, d, self.ln_eps);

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
        const scores = try allocator.alloc(f32, seq);
        defer allocator.free(scores);

        for (self.layers) |l| {
            try eng.linear(x, l.q_w, l.q_b, q, seq, d, d, false);
            try eng.linear(x, l.k_w, l.k_b, k, seq, d, d, false);
            try eng.linear(x, l.v_w, l.v_b, v, seq, d, d, false);

            ops.multiHeadAttention(q, k, v, null, ctx, null, scores, seq, self.num_heads, self.head_dim, scale);

            try eng.linear(ctx, l.attn_out_w, l.attn_out_b, tmp, seq, d, d, false);
            ops.addInplace(tmp, x);
            eng.layerNorm(tmp, l.attn_ln_w, l.attn_ln_b, x, seq, d, self.ln_eps);

            try eng.linear(x, l.ffn_in_w, l.ffn_in_b, inter, seq, ffn, d, false);
            eng.geluInplace(inter);
            try eng.linear(inter, l.ffn_out_w, l.ffn_out_b, tmp, seq, d, ffn, false);
            ops.addInplace(tmp, x);
            eng.layerNorm(tmp, l.out_ln_w, l.out_ln_b, x, seq, d, self.ln_eps);
        }

        switch (pool) {
            .cls => @memcpy(out, x[0..d]),
            .mean => {
                @memset(out, 0.0);
                for (0..seq) |i| ops.addInplace(out, x[i * d ..][0..d]);
                const inv = 1.0 / @as(f32, @floatFromInt(seq));
                for (out) |*val| val.* *= inv;
            },
        }
    }

    fn encodeIdsMetal(
        self: *const Chemberta,
        mctx: *ops.metal.Context,
        allocator: Allocator,
        ids: []const u32,
        pool: PoolMode,
        out: []f32,
        scale: f32,
    ) !void {
        const seq = ids.len;
        const d = self.hidden_size;
        const ffn = self.intermediate_size;

        const emb_host = try allocator.alloc(f32, seq * d);
        defer allocator.free(emb_host);
        for (ids, 0..) |id, i| {
            const pos_idx = self.pad_token_id + 1 + i;
            if (pos_idx >= self.max_pos) return error.SequenceTooLong;
            const wr = self.word_emb[@as(usize, id) * d ..][0..d];
            const pr = self.pos_emb[pos_idx * d ..][0..d];
            const tr = self.type_emb[0..d];
            const xr = emb_host[i * d ..][0..d];
            for (0..d) |c| xr[c] = wr[c] + pr[c] + tr[c];
        }

        var batch = try mctx.beginBatch();
        defer batch.deinit();

        const b_tmp = try batch.uploadF32(emb_host);
        const b_x = try batch.scratchF32(seq * d);
        const b_q = try batch.scratchF32(seq * d);
        const b_k = try batch.scratchF32(seq * d);
        const b_v = try batch.scratchF32(seq * d);
        const b_ctx = try batch.scratchF32(seq * d);
        const b_inter = try batch.scratchF32(seq * ffn);

        try batch.layerNormW(b_tmp, self.emb_ln_w, self.emb_ln_b, b_x, seq, d, self.ln_eps);

        for (self.layers) |l| {
            try batch.linearW(b_x, l.q_w, l.q_b, b_q, seq, d, d, false);
            try batch.linearW(b_x, l.k_w, l.k_b, b_k, seq, d, d, false);
            try batch.linearW(b_x, l.v_w, l.v_b, b_v, seq, d, d, false);
            batch.mhaBiased(b_q, b_k, b_v, null, b_ctx, null, seq, self.num_heads, self.head_dim, scale);
            try batch.linearW(b_ctx, l.attn_out_w, l.attn_out_b, b_tmp, seq, d, d, false);
            batch.addInplace(b_tmp, b_x, seq * d);
            try batch.layerNormW(b_tmp, l.attn_ln_w, l.attn_ln_b, b_x, seq, d, self.ln_eps);
            try batch.linearW(b_x, l.ffn_in_w, l.ffn_in_b, b_inter, seq, ffn, d, false);
            batch.gelu(b_inter, seq * ffn);
            try batch.linearW(b_inter, l.ffn_out_w, l.ffn_out_b, b_tmp, seq, d, ffn, false);
            batch.addInplace(b_tmp, b_x, seq * d);
            try batch.layerNormW(b_tmp, l.out_ln_w, l.out_ln_b, b_x, seq, d, self.ln_eps);
        }

        if (pool == .mean) {
            const b_out = try batch.scratchF32(d);
            batch.meanPool(b_x, b_out, seq, d);
            try batch.commitAndWait();
            @memcpy(out, b_out.slice(f32)[0..d]);
        } else {
            try batch.commitAndWait();
            @memcpy(out, b_x.slice(f32)[0..d]);
        }
    }
};

fn parseMetaUsize(store: *const st.Store, key: []const u8, default_val: usize) !usize {
    const s = store.getMeta(key) orelse return default_val;
    return std.fmt.parseInt(usize, s, 10);
}
