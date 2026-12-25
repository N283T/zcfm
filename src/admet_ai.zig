//! Pure-Zig ADMET-AI v2 (`swansonk14/admet_ai`) 41-endpoint ensemble predictor.
//!
//! Architecture:
//!   - 5 classification Chemprop v2 models (`d_v=72, d_e=14, d_h=300, depth=3, ReLU, NormAggregation(100)`)
//!     + FFN `Linear(300->300) -> ReLU -> Linear(300->31) -> sigmoid`
//!   - 5 regression Chemprop v2 models (same backbone)
//!     + FFN `Linear(300->300) -> ReLU -> Linear(300->10) -> * scale + mean`
//!   - Predictions are averaged across each 5-model ensemble (31 clf probs + 10 reg values = 41 cols).
//!   - Runs all 10 models on a shared `featurize.BatchGraph` (single `MTLCommandBuffer` on Metal!).

const std = @import("std");
const Allocator = std.mem.Allocator;
const st = @import("safetensors.zig");
const ops = @import("ops.zig");
const featurize = @import("featurize.zig");

const SubModel = struct {
    w_i: []f32, // [d_h, d_v + d_e]
    w_h: []f32, // [d_h, d_h]
    w_o: []f32, // [d_h, d_v + d_h]
    b_o: []f32, // [d_h]
    ffn0_w: []f32, // [d_h, d_h]
    ffn0_b: []f32, // [d_h]
    ffn1_w: []f32, // [n_tasks, d_h]
    ffn1_b: []f32, // [n_tasks]
    mean: ?[]f32 = null,
    scale: ?[]f32 = null,

    fn deinit(self: *SubModel, a: Allocator) void {
        a.free(self.w_i);
        a.free(self.w_h);
        a.free(self.w_o);
        a.free(self.b_o);
        a.free(self.ffn0_w);
        a.free(self.ffn0_b);
        a.free(self.ffn1_w);
        a.free(self.ffn1_b);
        if (self.mean) |x| a.free(x);
        if (self.scale) |x| a.free(x);
    }
};

pub const AdmetAi = struct {
    allocator: Allocator,
    arena: std.heap.ArenaAllocator,
    d_v: usize,
    d_e: usize,
    d_h: usize,
    depth: usize,
    n_clf_tasks: usize,
    n_reg_tasks: usize,
    clf_models: []SubModel,
    reg_models: []SubModel,
    task_names: [][]const u8, // len = n_clf_tasks + n_reg_tasks

    pub fn load(allocator: Allocator, path: []const u8) !AdmetAi {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();

        const d_v = try parseMetaUsize(&store, "d_v", 72);
        const d_e = try parseMetaUsize(&store, "d_e", 14);
        const d_h = try parseMetaUsize(&store, "d_h", 300);
        const depth = try parseMetaUsize(&store, "depth", 3);
        const n_clf_m = try parseMetaUsize(&store, "n_clf_models", 5);
        const n_reg_m = try parseMetaUsize(&store, "n_reg_models", 5);
        const n_clf_t = try parseMetaUsize(&store, "n_clf_tasks", 31);
        const n_reg_t = try parseMetaUsize(&store, "n_reg_tasks", 10);

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();

        var task_names_list: std.ArrayList([]const u8) = .empty;
        errdefer task_names_list.deinit(allocator);
        for ([_][]const u8{ "clf_cols_json", "reg_cols_json" }) |key| {
            const raw = store.getMeta(key) orelse return error.MissingMetadata;
            var parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
            defer parsed.deinit();
            for (parsed.value.array.items) |it| {
                const s = try arena.allocator().dupe(u8, it.string);
                try task_names_list.append(allocator, s);
            }
        }
        const task_names = try task_names_list.toOwnedSlice(allocator);
        errdefer allocator.free(task_names);

        const clf_models = try loadGroup(&store, allocator, "clf", n_clf_m, false);
        errdefer {
            for (clf_models) |*m| m.deinit(allocator);
            allocator.free(clf_models);
        }
        const reg_models = try loadGroup(&store, allocator, "reg", n_reg_m, true);
        errdefer {
            for (reg_models) |*m| m.deinit(allocator);
            allocator.free(reg_models);
        }

        return .{
            .allocator = allocator,
            .arena = arena,
            .d_v = d_v,
            .d_e = d_e,
            .d_h = d_h,
            .depth = depth,
            .n_clf_tasks = n_clf_t,
            .n_reg_tasks = n_reg_t,
            .clf_models = clf_models,
            .reg_models = reg_models,
            .task_names = task_names,
        };
    }

    fn loadGroup(store: *const st.Store, allocator: Allocator, prefix: []const u8, count: usize, is_reg: bool) ![]SubModel {
        const list = try allocator.alloc(SubModel, count);
        errdefer allocator.free(list);
        var loaded: usize = 0;
        errdefer for (list[0..loaded]) |*m| m.deinit(allocator);
        var kb: [96]u8 = undefined;
        for (0..count) |k| {
            list[k] = .{
                .w_i = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "{s}.{d}.W_i.weight", .{ prefix, k })),
                .w_h = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "{s}.{d}.W_h.weight", .{ prefix, k })),
                .w_o = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "{s}.{d}.W_o.weight", .{ prefix, k })),
                .b_o = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "{s}.{d}.W_o.bias", .{ prefix, k })),
                .ffn0_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "{s}.{d}.ffn0.weight", .{ prefix, k })),
                .ffn0_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "{s}.{d}.ffn0.bias", .{ prefix, k })),
                .ffn1_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "{s}.{d}.ffn1.weight", .{ prefix, k })),
                .ffn1_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "{s}.{d}.ffn1.bias", .{ prefix, k })),
                .mean = if (is_reg) try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "{s}.{d}.mean", .{ prefix, k })) else null,
                .scale = if (is_reg) try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "{s}.{d}.scale", .{ prefix, k })) else null,
            };
            loaded += 1;
        }
        return list;
    }

    pub fn deinit(self: *AdmetAi) void {
        for (self.clf_models) |*m| m.deinit(self.allocator);
        self.allocator.free(self.clf_models);
        for (self.reg_models) |*m| m.deinit(self.allocator);
        self.allocator.free(self.reg_models);
        self.allocator.free(self.task_names);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn totalTasks(self: *const AdmetAi) usize {
        return self.n_clf_tasks + self.n_reg_tasks;
    }

    /// Predict all 41 ADMET endpoints into `out` (`[smiles_list.len, 41]`).
    pub fn predictBatch(
        self: *const AdmetAi,
        eng: *ops.Engine,
        allocator: Allocator,
        smiles_list: []const []const u8,
        out: []f32,
    ) !void {
        const n_mols = smiles_list.len;
        if (n_mols == 0) return;
        const n_tot = self.totalTasks();
        @memset(out[0 .. n_mols * n_tot], 0.0);

        var bg = featurize.BatchGraph.init(self.d_v, self.d_e);
        defer bg.deinit(allocator);
        const offsets = try allocator.alloc(u32, n_mols + 1);
        defer allocator.free(offsets);
        offsets[0] = 0;

        for (smiles_list, 0..) |smi, mi| {
            var g = try featurize.fromSmiles(allocator, smi, .v2, .{}, null);
            defer g.deinit(allocator);
            try bg.append(allocator, &g);
            offsets[mi + 1] = @intCast(bg.numAtoms());
        }

        const n_v = bg.numAtoms();
        const n_e = bg.numEdges();
        const d_v = self.d_v;
        const d_e = self.d_e;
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

        if (eng.gpu_ctx) |*mctx| {
            return self.predictBatchMetal(mctx, allocator, &bg, ve_host, offsets, n_mols, n_v, n_e, out);
        }

        const d_h = self.d_h;
        const m_v = try allocator.alloc(f32, n_v * d_h);
        defer allocator.free(m_v);
        const h0 = try allocator.alloc(f32, @max(n_e, 1) * d_h);
        defer allocator.free(h0);
        const h_cur = try allocator.alloc(f32, @max(n_e, 1) * d_h);
        defer allocator.free(h_cur);
        const msg = try allocator.alloc(f32, @max(n_e, 1) * d_h);
        defer allocator.free(msg);
        const wh = try allocator.alloc(f32, @max(n_e, 1) * d_h);
        defer allocator.free(wh);
        const wo_in = try allocator.alloc(f32, n_v * (d_v + d_h));
        defer allocator.free(wo_in);
        const hv = try allocator.alloc(f32, n_v * d_h);
        defer allocator.free(hv);
        const pooled = try allocator.alloc(f32, n_mols * d_h);
        defer allocator.free(pooled);
        const ffn_h = try allocator.alloc(f32, n_mols * d_h);
        defer allocator.free(ffn_h);
        const max_t = @max(self.n_clf_tasks, self.n_reg_tasks);
        const pred = try allocator.alloc(f32, n_mols * max_t);
        defer allocator.free(pred);

        const inv_clf: f32 = 1.0 / @as(f32, @floatFromInt(self.clf_models.len));
        const inv_reg: f32 = 1.0 / @as(f32, @floatFromInt(self.reg_models.len));

        for ([_]struct { models: []const SubModel, n_t: usize, col_off: usize, is_reg: bool, inv: f32 }{
            .{ .models = self.clf_models, .n_t = self.n_clf_tasks, .col_off = 0, .is_reg = false, .inv = inv_clf },
            .{ .models = self.reg_models, .n_t = self.n_reg_tasks, .col_off = self.n_clf_tasks, .is_reg = true, .inv = inv_reg },
        }) |grp| {
            for (grp.models) |m| {
                @memset(m_v, 0.0);
                if (n_e > 0) {
                    try eng.linear(ve_host.?, m.w_i, null, h0[0 .. n_e * d_h], n_e, d_h, d_v + d_e, false);
                    @memcpy(h_cur[0 .. n_e * d_h], h0[0 .. n_e * d_h]);
                    eng.reluInplace(h_cur[0 .. n_e * d_h]);
                    for (0..n_e) |e| ops.addInplace(m_v[bg.dst.items[e] * d_h ..][0..d_h], h_cur[e * d_h ..][0..d_h]);
                    for (1..self.depth) |_| {
                        for (0..n_e) |e| {
                            const sr = m_v[bg.src.items[e] * d_h ..][0..d_h];
                            const rr = h_cur[bg.rev.items[e] * d_h ..][0..d_h];
                            const dr = msg[e * d_h ..][0..d_h];
                            for (0..d_h) |c| dr[c] = sr[c] - rr[c];
                        }
                        try eng.linear(msg[0 .. n_e * d_h], m.w_h, null, wh[0 .. n_e * d_h], n_e, d_h, d_h, false);
                        for (0..n_e * d_h) |idx| h_cur[idx] = h0[idx] + wh[idx];
                        eng.reluInplace(h_cur[0 .. n_e * d_h]);
                        @memset(m_v, 0.0);
                        for (0..n_e) |e| ops.addInplace(m_v[bg.dst.items[e] * d_h ..][0..d_h], h_cur[e * d_h ..][0..d_h]);
                    }
                }
                for (0..n_v) |v| {
                    @memcpy(wo_in[v * (d_v + d_h) ..][0..d_v], bg.V.items[v * d_v ..][0..d_v]);
                    @memcpy(wo_in[v * (d_v + d_h) + d_v ..][0..d_h], m_v[v * d_h ..][0..d_h]);
                }
                try eng.linear(wo_in, m.w_o, m.b_o, hv, n_v, d_h, d_v + d_h, false);
                eng.reluInplace(hv);
                @memset(pooled, 0.0);
                for (0..n_mols) |mi| {
                    const pr = pooled[mi * d_h ..][0..d_h];
                    for (offsets[mi]..offsets[mi + 1]) |v| ops.addInplace(pr, hv[v * d_h ..][0..d_h]);
                    for (pr) |*val| val.* *= 0.01;
                }
                try eng.linear(pooled, m.ffn0_w, m.ffn0_b, ffn_h, n_mols, d_h, d_h, false);
                eng.reluInplace(ffn_h);
                const p_slice = pred[0 .. n_mols * grp.n_t];
                try eng.linear(ffn_h, m.ffn1_w, m.ffn1_b, p_slice, n_mols, grp.n_t, d_h, false);
                for (0..n_mols) |mi| {
                    for (0..grp.n_t) |ti| {
                        var v = p_slice[mi * grp.n_t + ti];
                        if (grp.is_reg) {
                            v = v * m.scale.?[ti] + m.mean.?[ti];
                        } else {
                            v = 1.0 / (1.0 + @exp(-v));
                        }
                        out[mi * n_tot + grp.col_off + ti] += v * grp.inv;
                    }
                }
            }
        }
    }

    fn predictBatchMetal(
        self: *const AdmetAi,
        mctx: *ops.gpu.Context,
        allocator: Allocator,
        bg: *const featurize.BatchGraph,
        ve_host: ?[]const f32,
        offsets: []const u32,
        n_mols: usize,
        n_v: usize,
        n_e: usize,
        out: []f32,
    ) !void {
        const d_v = self.d_v;
        const d_e = self.d_e;
        const d_h = self.d_h;
        const n_tot = self.totalTasks();

        var batch = try mctx.beginBatch();
        defer batch.deinit();

        const b_v = try batch.uploadF32(bg.V.items);
        const b_offs = try batch.uploadU32(offsets);
        const b_ve = if (n_e > 0) try batch.uploadF32(ve_host.?) else undefined;
        const b_src = if (n_e > 0) try batch.uploadU32(bg.src.items) else undefined;
        const b_dst = if (n_e > 0) try batch.uploadU32(bg.dst.items) else undefined;
        const b_rev = if (n_e > 0) try batch.uploadU32(bg.rev.items) else undefined;

        const b_m_v = try batch.scratchF32(n_v * d_h);
        const b_h0 = try batch.scratchF32(@max(n_e, 1) * d_h);
        const b_h_cur = try batch.scratchF32(@max(n_e, 1) * d_h);
        const b_msg = try batch.scratchF32(@max(n_e, 1) * d_h);
        const b_wh = try batch.scratchF32(@max(n_e, 1) * d_h);
        const b_wo_in = try batch.scratchF32(n_v * (d_v + d_h));
        const b_hv = try batch.scratchF32(n_v * d_h);
        const b_pooled = try batch.scratchF32(n_mols * d_h);
        const b_ffn_h = try batch.scratchF32(n_mols * d_h);

        var clf_bufs: [5]ops.gpu.Buffer = undefined;
        for (self.clf_models, 0..) |m, k| {
            clf_bufs[k] = try batch.scratchF32(n_mols * self.n_clf_tasks);
            batch.zeroF32(b_m_v, n_v * d_h);
            if (n_e > 0) {
                try batch.linearW(b_ve, m.w_i, null, b_h0, n_e, d_h, d_v + d_e, false);
                batch.copyF32(b_h_cur, b_h0, n_e * d_h);
                batch.relu(b_h_cur, n_e * d_h);
                batch.scatterAdd(b_m_v, b_h_cur, b_dst, n_e, d_h);
                for (1..self.depth) |_| {
                    batch.dmpnnMsg(b_m_v, b_h_cur, b_src, b_rev, b_msg, n_e, d_h);
                    try batch.linearW(b_msg, m.w_h, null, b_wh, n_e, d_h, d_h, false);
                    batch.dmpnnHUpdate(b_h0, b_wh, b_h_cur, n_e, d_h, .relu, 0.0);
                    batch.zeroF32(b_m_v, n_v * d_h);
                    batch.scatterAdd(b_m_v, b_h_cur, b_dst, n_e, d_h);
                }
            }
            batch.concat2(b_v, b_m_v, b_wo_in, n_v, d_v, d_h);
            try batch.linearW(b_wo_in, m.w_o, m.b_o, b_hv, n_v, d_h, d_v + d_h, false);
            batch.relu(b_hv, n_v * d_h);
            batch.batchPool(b_hv, b_offs, b_pooled, n_v, n_mols, d_h, 2); // norm=100
            try batch.linearW(b_pooled, m.ffn0_w, m.ffn0_b, b_ffn_h, n_mols, d_h, d_h, false);
            batch.relu(b_ffn_h, n_mols * d_h);
            try batch.linearW(b_ffn_h, m.ffn1_w, m.ffn1_b, clf_bufs[k], n_mols, self.n_clf_tasks, d_h, false);
            batch.sigmoid(clf_bufs[k], n_mols * self.n_clf_tasks);
        }

        var reg_bufs: [5]ops.gpu.Buffer = undefined;
        for (self.reg_models, 0..) |m, k| {
            reg_bufs[k] = try batch.scratchF32(n_mols * self.n_reg_tasks);
            batch.zeroF32(b_m_v, n_v * d_h);
            if (n_e > 0) {
                try batch.linearW(b_ve, m.w_i, null, b_h0, n_e, d_h, d_v + d_e, false);
                batch.copyF32(b_h_cur, b_h0, n_e * d_h);
                batch.relu(b_h_cur, n_e * d_h);
                batch.scatterAdd(b_m_v, b_h_cur, b_dst, n_e, d_h);
                for (1..self.depth) |_| {
                    batch.dmpnnMsg(b_m_v, b_h_cur, b_src, b_rev, b_msg, n_e, d_h);
                    try batch.linearW(b_msg, m.w_h, null, b_wh, n_e, d_h, d_h, false);
                    batch.dmpnnHUpdate(b_h0, b_wh, b_h_cur, n_e, d_h, .relu, 0.0);
                    batch.zeroF32(b_m_v, n_v * d_h);
                    batch.scatterAdd(b_m_v, b_h_cur, b_dst, n_e, d_h);
                }
            }
            batch.concat2(b_v, b_m_v, b_wo_in, n_v, d_v, d_h);
            try batch.linearW(b_wo_in, m.w_o, m.b_o, b_hv, n_v, d_h, d_v + d_h, false);
            batch.relu(b_hv, n_v * d_h);
            batch.batchPool(b_hv, b_offs, b_pooled, n_v, n_mols, d_h, 2);
            try batch.linearW(b_pooled, m.ffn0_w, m.ffn0_b, b_ffn_h, n_mols, d_h, d_h, false);
            batch.relu(b_ffn_h, n_mols * d_h);
            try batch.linearW(b_ffn_h, m.ffn1_w, m.ffn1_b, reg_bufs[k], n_mols, self.n_reg_tasks, d_h, false);
            const b_sc = try batch.weight(m.scale.?);
            const b_mn = try batch.weight(m.mean.?);
            batch.unscale(reg_bufs[k], b_sc, b_mn, n_mols, self.n_reg_tasks);
        }

        try batch.commitAndWait();

        const inv_clf: f32 = 1.0 / @as(f32, @floatFromInt(self.clf_models.len));
        const inv_reg: f32 = 1.0 / @as(f32, @floatFromInt(self.reg_models.len));
        const clf_tmp = try allocator.alloc(f32, n_mols * self.n_clf_tasks);
        defer allocator.free(clf_tmp);
        for (0..self.clf_models.len) |k| {
            try batch.downloadF32(clf_bufs[k], clf_tmp);
            for (0..n_mols) |mi| {
                for (0..self.n_clf_tasks) |ti| {
                    out[mi * n_tot + ti] += clf_tmp[mi * self.n_clf_tasks + ti] * inv_clf;
                }
            }
        }
        const reg_tmp = try allocator.alloc(f32, n_mols * self.n_reg_tasks);
        defer allocator.free(reg_tmp);
        for (0..self.reg_models.len) |k| {
            try batch.downloadF32(reg_bufs[k], reg_tmp);
            for (0..n_mols) |mi| {
                for (0..self.n_reg_tasks) |ti| {
                    out[mi * n_tot + self.n_clf_tasks + ti] += reg_tmp[mi * self.n_reg_tasks + ti] * inv_reg;
                }
            }
        }
    }
};

fn parseMetaUsize(store: *const st.Store, key: []const u8, default_val: usize) !usize {
    const s = store.getMeta(key) orelse return default_val;
    return std.fmt.parseInt(usize, s, 10);
}
