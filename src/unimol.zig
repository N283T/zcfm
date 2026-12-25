//! Pure-Zig Uni-Mol (`mol_pre_no_h_220816`) 3D molecular encoder.
//!
//! Matches `deepmodeling/Uni-Mol` (`UniMolModel` + `TransformerEncoderWithPair`):
//!   - 15 pre-LN transformer layers (`embed_dim=512, ffn=2048, heads=64, head_dim=8`)
//!   - 128-kernel `GaussianLayer` on pairwise Euclidean distances with per-edge-type
//!     affine transform `(mul * dist + bias)` -> `NonLinearHead(128 -> 128 -> 64)`
//!   - Pair bias propagation: `attn_weights = (Q * scale) @ K^T + attn_bias` feeds directly
//!     into the next layer as `attn_bias`.
//!   - Token sequence: `[CLS]` (1) + atoms (mapped via `mol.dict.txt`, fallback `[UNK]`=3) + `[SEP]` (2),
//!     with `[CLS]`/`[SEP]` coordinates at `(0, 0, 0)` after centering atom coordinates.
//!   - Pooling: `[CLS]` (index 0, Uni-Mol standard) or mean over all tokens.

const std = @import("std");
const Allocator = std.mem.Allocator;
const st = @import("safetensors.zig");
const ops = @import("ops.zig");
const conformer = @import("conformer.zig");
const zchem = @import("zchem");

pub const PoolMode = enum { cls, mean };

const Layer = struct {
    in_proj_w: []f32, // [3d, d]
    in_proj_b: []f32, // [3d]
    out_proj_w: []f32, // [d, d]
    out_proj_b: []f32, // [d]
    attn_ln_w: []f32, // [d]
    attn_ln_b: []f32, // [d]
    fc1_w: []f32, // [ffn, d]
    fc1_b: []f32, // [ffn]
    fc2_w: []f32, // [d, ffn]
    fc2_b: []f32, // [d]
    final_ln_w: []f32, // [d]
    final_ln_b: []f32, // [d]

    fn deinit(self: *Layer, allocator: Allocator) void {
        allocator.free(self.in_proj_w);
        allocator.free(self.in_proj_b);
        allocator.free(self.out_proj_w);
        allocator.free(self.out_proj_b);
        allocator.free(self.attn_ln_w);
        allocator.free(self.attn_ln_b);
        allocator.free(self.fc1_w);
        allocator.free(self.fc1_b);
        allocator.free(self.fc2_w);
        allocator.free(self.fc2_b);
        allocator.free(self.final_ln_w);
        allocator.free(self.final_ln_b);
    }
};

pub const UniMol = struct {
    allocator: Allocator,
    embed_dim: usize,
    ffn_dim: usize,
    num_layers: usize,
    num_heads: usize,
    head_dim: usize,
    num_kernels: usize,
    vocab_size: usize,
    pad_idx: u32,
    cls_idx: u32,
    sep_idx: u32,
    unk_idx: u32,

    dict_arena: std.heap.ArenaAllocator,
    dict_map: std.StringHashMapUnmanaged(u32) = .empty,

    embed_tokens: []f32, // [vocab_size, d]
    emb_ln_w: []f32,
    emb_ln_b: []f32,
    final_ln_w: []f32,
    final_ln_b: []f32,

    gbf_means: []f32, // [K]
    gbf_stds: []f32, // [K] (precomputed abs + 1e-5)
    gbf_mul: []f32, // [V*V]
    gbf_bias: []f32, // [V*V]
    gbf_proj1_w: []f32, // [K, K]
    gbf_proj1_b: []f32, // [K]
    gbf_proj2_w: []f32, // [heads, K]
    gbf_proj2_b: []f32, // [heads]

    layers: []Layer,

    pub fn load(allocator: Allocator, path: []const u8) !UniMol {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();

        const embed_dim = try parseMetaUsize(&store, "embed_dim", 512);
        const ffn_dim = try parseMetaUsize(&store, "ffn_embed_dim", 2048);
        const num_layers = try parseMetaUsize(&store, "num_layers", 15);
        const num_heads = try parseMetaUsize(&store, "num_heads", 64);
        const num_kernels = try parseMetaUsize(&store, "num_kernels", 128);
        const vocab_size = try parseMetaUsize(&store, "vocab_size", 31);
        const pad_idx: u32 = @intCast(try parseMetaUsize(&store, "pad_idx", 0));
        const cls_idx: u32 = @intCast(try parseMetaUsize(&store, "cls_idx", 1));
        const sep_idx: u32 = @intCast(try parseMetaUsize(&store, "sep_idx", 2));
        const unk_idx: u32 = @intCast(try parseMetaUsize(&store, "unk_idx", 3));
        const dict_json = store.getMeta("dict_json") orelse return error.MissingDictMetadata;

        var dict_arena = std.heap.ArenaAllocator.init(allocator);
        errdefer dict_arena.deinit();
        var dict_map: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer dict_map.deinit(allocator);
        {
            var parsed = try std.json.parseFromSlice(std.json.Value, allocator, dict_json, .{});
            defer parsed.deinit();
            for (parsed.value.array.items, 0..) |item, i| {
                const s = try dict_arena.allocator().dupe(u8, item.string);
                try dict_map.put(allocator, s, @intCast(i));
            }
        }

        const layers = try allocator.alloc(Layer, num_layers);
        errdefer allocator.free(layers);
        var loaded_layers: usize = 0;
        errdefer {
            for (layers[0..loaded_layers]) |*l| l.deinit(allocator);
        }
        var key_buf: [128]u8 = undefined;
        for (0..num_layers) |li| {
            layers[li] = .{
                .in_proj_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.layers.{d}.self_attn.in_proj.weight", .{li})),
                .in_proj_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.layers.{d}.self_attn.in_proj.bias", .{li})),
                .out_proj_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.layers.{d}.self_attn.out_proj.weight", .{li})),
                .out_proj_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.layers.{d}.self_attn.out_proj.bias", .{li})),
                .attn_ln_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.layers.{d}.self_attn_layer_norm.weight", .{li})),
                .attn_ln_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.layers.{d}.self_attn_layer_norm.bias", .{li})),
                .fc1_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.layers.{d}.fc1.weight", .{li})),
                .fc1_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.layers.{d}.fc1.bias", .{li})),
                .fc2_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.layers.{d}.fc2.weight", .{li})),
                .fc2_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.layers.{d}.fc2.bias", .{li})),
                .final_ln_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.layers.{d}.final_layer_norm.weight", .{li})),
                .final_ln_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.layers.{d}.final_layer_norm.bias", .{li})),
            };
            loaded_layers += 1;
        }

        const gbf_stds = try store.allocF32(allocator, "gbf.stds.weight");
        for (gbf_stds) |*s| s.* = @abs(s.*) + 1e-5;

        return .{
            .allocator = allocator,
            .embed_dim = embed_dim,
            .ffn_dim = ffn_dim,
            .num_layers = num_layers,
            .num_heads = num_heads,
            .head_dim = embed_dim / num_heads,
            .num_kernels = num_kernels,
            .vocab_size = vocab_size,
            .pad_idx = pad_idx,
            .cls_idx = cls_idx,
            .sep_idx = sep_idx,
            .unk_idx = unk_idx,
            .dict_arena = dict_arena,
            .dict_map = dict_map,
            .embed_tokens = try store.allocF32(allocator, "embed_tokens.weight"),
            .emb_ln_w = try store.allocF32(allocator, "encoder.emb_layer_norm.weight"),
            .emb_ln_b = try store.allocF32(allocator, "encoder.emb_layer_norm.bias"),
            .final_ln_w = try store.allocF32(allocator, "encoder.final_layer_norm.weight"),
            .final_ln_b = try store.allocF32(allocator, "encoder.final_layer_norm.bias"),
            .gbf_means = try store.allocF32(allocator, "gbf.means.weight"),
            .gbf_stds = gbf_stds,
            .gbf_mul = try store.allocF32(allocator, "gbf.mul.weight"),
            .gbf_bias = try store.allocF32(allocator, "gbf.bias.weight"),
            .gbf_proj1_w = try store.allocF32(allocator, "gbf_proj.linear1.weight"),
            .gbf_proj1_b = try store.allocF32(allocator, "gbf_proj.linear1.bias"),
            .gbf_proj2_w = try store.allocF32(allocator, "gbf_proj.linear2.weight"),
            .gbf_proj2_b = try store.allocF32(allocator, "gbf_proj.linear2.bias"),
            .layers = layers,
        };
    }

    pub fn deinit(self: *UniMol) void {
        self.dict_map.deinit(self.allocator);
        self.dict_arena.deinit();
        self.allocator.free(self.embed_tokens);
        self.allocator.free(self.emb_ln_w);
        self.allocator.free(self.emb_ln_b);
        self.allocator.free(self.final_ln_w);
        self.allocator.free(self.final_ln_b);
        self.allocator.free(self.gbf_means);
        self.allocator.free(self.gbf_stds);
        self.allocator.free(self.gbf_mul);
        self.allocator.free(self.gbf_bias);
        self.allocator.free(self.gbf_proj1_w);
        self.allocator.free(self.gbf_proj1_b);
        self.allocator.free(self.gbf_proj2_w);
        self.allocator.free(self.gbf_proj2_b);
        for (self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.* = undefined;
    }

    pub fn atomTokenId(self: *const UniMol, symbol: []const u8) u32 {
        return self.dict_map.get(symbol) orelse self.unk_idx;
    }

    pub fn encodeMol3D(
        self: *const UniMol,
        eng: *ops.Engine,
        allocator: Allocator,
        m3d: *const conformer.Mol3D,
        pool: PoolMode,
        out: []f32,
    ) !void {
        const n_atoms = m3d.mol.numAtoms();
        const tokens = try allocator.alloc(u32, n_atoms);
        defer allocator.free(tokens);
        for (m3d.mol.atoms.items, 0..) |a, i| {
            const sym = zchem.element.symbol(a.atomic_num);
            tokens[i] = self.atomTokenId(sym);
        }
        return self.encodeAtoms(eng, allocator, tokens, m3d.coords, pool, out);
    }

    /// Encode heavy atoms + 3D coordinates into `out` (`embed_dim`).
    /// Prepends `[CLS]` and appends `[SEP]` with coordinate `(0,0,0)` after centering.
    pub fn encodeAtoms(
        self: *const UniMol,
        eng: *ops.Engine,
        allocator: Allocator,
        atom_tokens: []const u32,
        atom_coords: []const [3]f32,
        pool: PoolMode,
        out: []f32,
    ) !void {
        if (out.len != self.embed_dim) return error.InvalidDim;
        const n_atoms = atom_tokens.len;
        const seq = n_atoms + 2; // [CLS] + atoms + [SEP]
        const d = self.embed_dim;
        const nh = self.num_heads;
        const hd = self.head_dim;
        const k_gbf = self.num_kernels;
        const ffn = self.ffn_dim;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

        const tokens = try allocator.alloc(u32, seq);
        defer allocator.free(tokens);
        tokens[0] = self.cls_idx;
        @memcpy(tokens[1 .. 1 + n_atoms], atom_tokens);
        tokens[seq - 1] = self.sep_idx;

        const coords = try allocator.alloc([3]f32, seq);
        defer allocator.free(coords);
        var cx: f64 = 0.0;
        var cy: f64 = 0.0;
        var cz: f64 = 0.0;
        for (atom_coords) |c| {
            cx += c[0];
            cy += c[1];
            cz += c[2];
        }
        if (n_atoms > 0) {
            const inv = 1.0 / @as(f64, @floatFromInt(n_atoms));
            cx *= inv;
            cy *= inv;
            cz *= inv;
        }
        coords[0] = .{ 0.0, 0.0, 0.0 };
        for (atom_coords, 0..) |c, i| {
            coords[1 + i] = .{
                @floatCast(@as(f64, c[0]) - cx),
                @floatCast(@as(f64, c[1]) - cy),
                @floatCast(@as(f64, c[2]) - cz),
            };
        }
        coords[seq - 1] = .{ 0.0, 0.0, 0.0 };

        // 1. GaussianLayer + gbf_proj -> attn_bias [heads, seq, seq]
        const n_pairs = seq * seq;
        const gbf_feat = try allocator.alloc(f32, n_pairs * k_gbf);
        defer allocator.free(gbf_feat);

        const inv_sqrt_2pi: f32 = 1.0 / @sqrt(2.0 * 3.14159);
        const inv_std = try allocator.alloc(f32, k_gbf);
        defer allocator.free(inv_std);
        const norm_c = try allocator.alloc(f32, k_gbf);
        defer allocator.free(norm_c);
        for (0..k_gbf) |kk| {
            inv_std[kk] = 1.0 / self.gbf_stds[kk];
            norm_c[kk] = inv_sqrt_2pi * inv_std[kk];
        }

        for (0..seq) |i| {
            for (0..seq) |j| {
                const dx = coords[i][0] - coords[j][0];
                const dy = coords[i][1] - coords[j][1];
                const dz = coords[i][2] - coords[j][2];
                const dist: f32 = @sqrt(dx * dx + dy * dy + dz * dz);
                const et = @as(usize, tokens[i]) * self.vocab_size + @as(usize, tokens[j]);
                const x_aff = self.gbf_mul[et] * dist + self.gbf_bias[et];
                const dst = gbf_feat[(i * seq + j) * k_gbf ..][0..k_gbf];
                for (0..k_gbf) |kk| {
                    const z = (x_aff - self.gbf_means[kk]) * inv_std[kk];
                    dst[kk] = @exp(-0.5 * z * z) * norm_c[kk];
                }
            }
        }

        if (eng.gpu_ctx) |*mctx| {
            return self.encodeAtomsMetal(mctx, allocator, tokens, gbf_feat, seq, pool, out, scale);
        }

        const gbf_h = try allocator.alloc(f32, n_pairs * k_gbf);
        defer allocator.free(gbf_h);
        try eng.linear(gbf_feat, self.gbf_proj1_w, self.gbf_proj1_b, gbf_h, n_pairs, k_gbf, k_gbf, false);
        eng.geluInplace(gbf_h);

        const gbf_out = try allocator.alloc(f32, n_pairs * nh);
        defer allocator.free(gbf_out);
        try eng.linear(gbf_h, self.gbf_proj2_w, self.gbf_proj2_b, gbf_out, n_pairs, nh, k_gbf, false);

        // Permute [seq, seq, heads] -> [heads, seq, seq]
        const attn_bias = try allocator.alloc(f32, nh * n_pairs);
        defer allocator.free(attn_bias);
        const attn_bias_next = try allocator.alloc(f32, nh * n_pairs);
        defer allocator.free(attn_bias_next);
        for (0..seq) |i| {
            for (0..seq) |j| {
                const src = gbf_out[(i * seq + j) * nh ..][0..nh];
                for (0..nh) |h| attn_bias[(h * seq + i) * seq + j] = src[h];
            }
        }

        // 2. Token embeddings + emb_layer_norm
        const x = try allocator.alloc(f32, seq * d);
        defer allocator.free(x);
        const x_norm = try allocator.alloc(f32, seq * d);
        defer allocator.free(x_norm);
        for (tokens, 0..) |tid, i| {
            @memcpy(x_norm[i * d ..][0..d], self.embed_tokens[@as(usize, tid) * d ..][0..d]);
        }
        eng.layerNorm(x_norm, self.emb_ln_w, self.emb_ln_b, x, seq, d, 1e-5);

        const qkv = try allocator.alloc(f32, seq * 3 * d);
        defer allocator.free(qkv);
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

        var cur_bias = attn_bias;
        var nxt_bias = attn_bias_next;

        // 3. 15 pre-LN TransformerEncoderWithPair layers
        for (self.layers) |l| {
            eng.layerNorm(x, l.attn_ln_w, l.attn_ln_b, x_norm, seq, d, 1e-5);
            try eng.linear(x_norm, l.in_proj_w, l.in_proj_b, qkv, seq, 3 * d, d, false);
            for (0..seq) |i| {
                const row = qkv[i * 3 * d ..][0 .. 3 * d];
                @memcpy(q[i * d ..][0..d], row[0..d]);
                @memcpy(k[i * d ..][0..d], row[d .. 2 * d]);
                @memcpy(v[i * d ..][0..d], row[2 * d .. 3 * d]);
            }

            ops.multiHeadAttention(q, k, v, cur_bias, ctx, nxt_bias, scores, seq, nh, hd, scale);
            const tmp_b = cur_bias;
            cur_bias = nxt_bias;
            nxt_bias = tmp_b;

            try eng.linear(ctx, l.out_proj_w, l.out_proj_b, x_norm, seq, d, d, false);
            ops.addInplace(x, x_norm);

            eng.layerNorm(x, l.final_ln_w, l.final_ln_b, x_norm, seq, d, 1e-5);
            try eng.linear(x_norm, l.fc1_w, l.fc1_b, inter, seq, ffn, d, false);
            eng.geluInplace(inter);
            try eng.linear(inter, l.fc2_w, l.fc2_b, x_norm, seq, d, ffn, false);
            ops.addInplace(x, x_norm);
        }

        // 4. Final LayerNorm
        eng.layerNorm(x, self.final_ln_w, self.final_ln_b, x_norm, seq, d, 1e-5);

        switch (pool) {
            .cls => @memcpy(out, x_norm[0..d]),
            .mean => {
                @memset(out, 0.0);
                for (0..seq) |i| ops.addInplace(out, x_norm[i * d ..][0..d]);
                const inv = 1.0 / @as(f32, @floatFromInt(seq));
                for (out) |*val| val.* *= inv;
            },
        }
    }

    fn encodeAtomsMetal(
        self: *const UniMol,
        mctx: *ops.gpu.Context,
        allocator: Allocator,
        tokens: []const u32,
        gbf_feat: []const f32,
        seq: usize,
        pool: PoolMode,
        out: []f32,
        scale: f32,
    ) !void {
        const d = self.embed_dim;
        const nh = self.num_heads;
        const hd = self.head_dim;
        const k_gbf = self.num_kernels;
        const ffn = self.ffn_dim;
        const n_pairs = seq * seq;

        const emb_host = try allocator.alloc(f32, seq * d);
        defer allocator.free(emb_host);
        for (tokens, 0..) |tid, i| {
            @memcpy(emb_host[i * d ..][0..d], self.embed_tokens[@as(usize, tid) * d ..][0..d]);
        }

        var batch = try mctx.beginBatch();
        defer batch.deinit();

        const b_gbf_in = try batch.uploadF32(gbf_feat);
        const b_gbf_h = try batch.scratchF32(n_pairs * k_gbf);
        const b_gbf_out = try batch.scratchF32(n_pairs * nh);
        var b_cur_bias = try batch.scratchF32(nh * n_pairs);
        var b_nxt_bias = try batch.scratchF32(nh * n_pairs);

        try batch.linearW(b_gbf_in, self.gbf_proj1_w, self.gbf_proj1_b, b_gbf_h, n_pairs, k_gbf, k_gbf, false);
        batch.gelu(b_gbf_h, n_pairs * k_gbf);
        try batch.linearW(b_gbf_h, self.gbf_proj2_w, self.gbf_proj2_b, b_gbf_out, n_pairs, nh, k_gbf, false);
        batch.permuteNNHtoHNN(b_gbf_out, b_cur_bias, seq, nh);

        const b_x_norm = try batch.uploadF32(emb_host);
        const b_x = try batch.scratchF32(seq * d);
        try batch.layerNormW(b_x_norm, self.emb_ln_w, self.emb_ln_b, b_x, seq, d, 1e-5);

        const b_qkv = try batch.scratchF32(seq * 3 * d);
        const b_q = try batch.scratchF32(seq * d);
        const b_k = try batch.scratchF32(seq * d);
        const b_v = try batch.scratchF32(seq * d);
        const b_ctx = try batch.scratchF32(seq * d);
        const b_inter = try batch.scratchF32(seq * ffn);

        for (self.layers) |l| {
            try batch.layerNormW(b_x, l.attn_ln_w, l.attn_ln_b, b_x_norm, seq, d, 1e-5);
            try batch.linearW(b_x_norm, l.in_proj_w, l.in_proj_b, b_qkv, seq, 3 * d, d, false);
            batch.splitQkv(b_qkv, b_q, b_k, b_v, seq, d);
            batch.mhaBiased(b_q, b_k, b_v, b_cur_bias, b_ctx, b_nxt_bias, seq, nh, hd, scale);
            const tmp_b = b_cur_bias;
            b_cur_bias = b_nxt_bias;
            b_nxt_bias = tmp_b;

            try batch.linearW(b_ctx, l.out_proj_w, l.out_proj_b, b_x_norm, seq, d, d, false);
            batch.addInplace(b_x, b_x_norm, seq * d);

            try batch.layerNormW(b_x, l.final_ln_w, l.final_ln_b, b_x_norm, seq, d, 1e-5);
            try batch.linearW(b_x_norm, l.fc1_w, l.fc1_b, b_inter, seq, ffn, d, false);
            batch.gelu(b_inter, seq * ffn);
            try batch.linearW(b_inter, l.fc2_w, l.fc2_b, b_x_norm, seq, d, ffn, false);
            batch.addInplace(b_x, b_x_norm, seq * d);
        }

        try batch.layerNormW(b_x, self.final_ln_w, self.final_ln_b, b_x_norm, seq, d, 1e-5);
        if (pool == .mean) {
            const b_out = try batch.scratchF32(d);
            batch.meanPool(b_x_norm, b_out, seq, d);
            try batch.commitAndWait();
            try batch.downloadF32(b_out, out[0..d]);
        } else {
            try batch.commitAndWait();
            try batch.downloadF32(b_x_norm, out[0..d]);
        }
    }
};

fn parseMetaUsize(store: *const st.Store, key: []const u8, default_val: usize) !usize {
    const s = store.getMeta(key) orelse return default_val;
    return std.fmt.parseInt(usize, s, 10);
}
