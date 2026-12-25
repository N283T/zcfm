//! Pure-Zig MiniMol (`graphcore-research/minimol`) 512-d Graphium GINE encoder.
//!
//! Architecture:
//!   - Node features (85-d): one-hot `[atomic_number(44), group(20), period(8), total_valence(8)]`
//!     + float `[total_degree-2, formal_charge, radical_electrons, aromatic, in_ring]`
//!   - Edge features (13-d): one-hot `[bond_type(5), bond_stereo(7)]` + `[in_ring]`
//!   - Positional Encodings (32-d, sum-pooled):
//!     - `la_pos`: Laplacian eigenpairs (`num_pos=8`) via pure-Zig symmetric Jacobi eigensolver -> DeepSet MLP
//!     - `rw_pos`: Random-walk return probabilities (`ksteps=16`) -> LayerNorm + 2-layer MLP
//!   - `pre_nn`: 117 -> 256 -> 128 (ReLU + LayerNorm)
//!   - `pre_nn_edges`: 13 -> 128 -> 168 (ReLU + LayerNorm)
//!   - 16-layer `GINEConv` (LayerNorm + GELU, simple residual, `VirtualNode(logsum)` on layers 0..14)
//!     with MuReadout `width_mult=2.0` baked into exported weights.
//!   - Final readout at `gnn:15` with `global_max_pool` -> 512-d embedding.

const std = @import("std");
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const st = @import("safetensors.zig");
const ops = @import("ops.zig");
const mt = @import("minimol_tables.zig");

const atom_symbols = [_][]const u8{
    "C",  "N",  "O",  "S",  "F",  "Si", "P",  "Cl", "Br", "Mg", "Na", "Ca", "Fe", "As", "Al",
    "I",  "B",  "V",  "K",  "Tl", "Yb", "Sb", "Sn", "Ag", "Pd", "Co", "Se", "Ti", "Zn", "H",
    "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn", "Zr", "Cr", "Pt", "Hg", "Pb",
};

const LinearLN = struct {
    w: []f32,
    b: []f32,
    ln_w: ?[]f32 = null,
    ln_b: ?[]f32 = null,

    fn deinit(self: *LinearLN, a: Allocator) void {
        a.free(self.w);
        a.free(self.b);
        if (self.ln_w) |x| a.free(x);
        if (self.ln_b) |x| a.free(x);
    }
};

const GineLayer = struct {
    eps: f32,
    edge_lin_w: []f32,
    edge_lin_b: []f32,
    fc0: LinearLN,
    fc1_w: []f32,
    fc1_b: []f32,
    norm_w: []f32,
    norm_b: []f32,

    vn_fc: ?LinearLN = null,
    vn_proj_w: ?[]f32 = null,
    vn_proj_b: ?[]f32 = null,

    fn deinit(self: *GineLayer, a: Allocator) void {
        a.free(self.edge_lin_w);
        a.free(self.edge_lin_b);
        self.fc0.deinit(a);
        a.free(self.fc1_w);
        a.free(self.fc1_b);
        a.free(self.norm_w);
        a.free(self.norm_b);
        if (self.vn_fc) |*v| v.deinit(a);
        if (self.vn_proj_w) |x| a.free(x);
        if (self.vn_proj_b) |x| a.free(x);
    }
};

pub const MiniMol = struct {
    allocator: Allocator,
    num_layers: usize,
    node_in_dim: usize,
    edge_in_dim: usize,
    pe_dim: usize,
    node_hid_dim: usize,
    edge_hid_dim: usize,
    out_dim: usize,
    lap_num_pos: usize,
    rw_ksteps: usize,

    // LapPE DeepSet
    la_in_w: []f32,
    la_in_b: []f32,
    la_fc0_w: []f32,
    la_fc0_b: []f32,
    la_fc1_w: []f32,
    la_fc1_b: []f32,
    la_post_w: []f32,
    la_post_b: []f32,

    // RWSE MLP
    rw_first_ln_w: []f32,
    rw_first_ln_b: []f32,
    rw_fc0: LinearLN,
    rw_fc1: LinearLN,

    // Pre-NN node & edge
    pre_n0: LinearLN,
    pre_n1: LinearLN,
    pre_e0: LinearLN,
    pre_e1: LinearLN,

    // 16 GINE layers
    layers: []GineLayer,

    pub fn load(allocator: Allocator, path: []const u8) !MiniMol {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();

        const num_layers = try parseMetaUsize(&store, "num_layers", 16);
        const layers = try allocator.alloc(GineLayer, num_layers);
        errdefer allocator.free(layers);
        var loaded: usize = 0;
        errdefer {
            for (layers[0..loaded]) |*l| l.deinit(allocator);
        }

        var kb: [160]u8 = undefined;
        for (0..num_layers) |li| {
            const eps_arr = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "gnn.layers.{d}.model.eps", .{li}));
            defer allocator.free(eps_arr);

            var gl: GineLayer = .{
                .eps = eps_arr[0],
                .edge_lin_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "gnn.layers.{d}.model.lin.weight", .{li})),
                .edge_lin_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "gnn.layers.{d}.model.lin.bias", .{li})),
                .fc0 = .{
                    .w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "gnn.layers.{d}.model.nn.fully_connected.0.linear.weight", .{li})),
                    .b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "gnn.layers.{d}.model.nn.fully_connected.0.linear.bias", .{li})),
                    .ln_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "gnn.layers.{d}.model.nn.fully_connected.0.normalization.weight", .{li})),
                    .ln_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "gnn.layers.{d}.model.nn.fully_connected.0.normalization.bias", .{li})),
                },
                .fc1_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "gnn.layers.{d}.model.nn.fully_connected.1.linear.weight", .{li})),
                .fc1_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "gnn.layers.{d}.model.nn.fully_connected.1.linear.bias", .{li})),
                .norm_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "gnn.layers.{d}.norm_layer.weight", .{li})),
                .norm_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "gnn.layers.{d}.norm_layer.bias", .{li})),
            };
            if (li < num_layers - 1) {
                gl.vn_fc = .{
                    .w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "gnn.virtual_node_layers.{d}.fc_layer.linear.weight", .{li})),
                    .b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "gnn.virtual_node_layers.{d}.fc_layer.linear.bias", .{li})),
                    .ln_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "gnn.virtual_node_layers.{d}.fc_layer.normalization.weight", .{li})),
                    .ln_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "gnn.virtual_node_layers.{d}.fc_layer.normalization.bias", .{li})),
                };
                gl.vn_proj_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "gnn.virtual_node_layers.{d}.node_projection.weight", .{li}));
                gl.vn_proj_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "gnn.virtual_node_layers.{d}.node_projection.bias", .{li}));
            }
            layers[li] = gl;
            loaded += 1;
        }

        return .{
            .allocator = allocator,
            .num_layers = num_layers,
            .node_in_dim = try parseMetaUsize(&store, "node_in_dim", 117),
            .edge_in_dim = try parseMetaUsize(&store, "edge_in_dim", 13),
            .pe_dim = try parseMetaUsize(&store, "pe_dim", 32),
            .node_hid_dim = try parseMetaUsize(&store, "node_hid_dim", 336),
            .edge_hid_dim = try parseMetaUsize(&store, "edge_hid_dim", 168),
            .out_dim = try parseMetaUsize(&store, "out_dim", 512),
            .lap_num_pos = try parseMetaUsize(&store, "lap_num_pos", 8),
            .rw_ksteps = try parseMetaUsize(&store, "rw_ksteps", 16),

            .la_in_w = try store.allocF32(allocator, "encoder_manager.pe_encoders.la_pos.linear_in.linear.weight"),
            .la_in_b = try store.allocF32(allocator, "encoder_manager.pe_encoders.la_pos.linear_in.linear.bias"),
            .la_fc0_w = try store.allocF32(allocator, "encoder_manager.pe_encoders.la_pos.pe_encoder.fully_connected.0.linear.weight"),
            .la_fc0_b = try store.allocF32(allocator, "encoder_manager.pe_encoders.la_pos.pe_encoder.fully_connected.0.linear.bias"),
            .la_fc1_w = try store.allocF32(allocator, "encoder_manager.pe_encoders.la_pos.pe_encoder.fully_connected.1.linear.weight"),
            .la_fc1_b = try store.allocF32(allocator, "encoder_manager.pe_encoders.la_pos.pe_encoder.fully_connected.1.linear.bias"),
            .la_post_w = try store.allocF32(allocator, "encoder_manager.pe_encoders.la_pos.post_mlp.fully_connected.0.linear.weight"),
            .la_post_b = try store.allocF32(allocator, "encoder_manager.pe_encoders.la_pos.post_mlp.fully_connected.0.linear.bias"),

            .rw_first_ln_w = try store.allocF32(allocator, "encoder_manager.pe_encoders.rw_pos.pe_encoder.first_normalization.weight"),
            .rw_first_ln_b = try store.allocF32(allocator, "encoder_manager.pe_encoders.rw_pos.pe_encoder.first_normalization.bias"),
            .rw_fc0 = .{
                .w = try store.allocF32(allocator, "encoder_manager.pe_encoders.rw_pos.pe_encoder.fully_connected.0.linear.weight"),
                .b = try store.allocF32(allocator, "encoder_manager.pe_encoders.rw_pos.pe_encoder.fully_connected.0.linear.bias"),
                .ln_w = try store.allocF32(allocator, "encoder_manager.pe_encoders.rw_pos.pe_encoder.fully_connected.0.normalization.weight"),
                .ln_b = try store.allocF32(allocator, "encoder_manager.pe_encoders.rw_pos.pe_encoder.fully_connected.0.normalization.bias"),
            },
            .rw_fc1 = .{
                .w = try store.allocF32(allocator, "encoder_manager.pe_encoders.rw_pos.pe_encoder.fully_connected.1.linear.weight"),
                .b = try store.allocF32(allocator, "encoder_manager.pe_encoders.rw_pos.pe_encoder.fully_connected.1.linear.bias"),
                .ln_w = try store.allocF32(allocator, "encoder_manager.pe_encoders.rw_pos.pe_encoder.fully_connected.1.normalization.weight"),
                .ln_b = try store.allocF32(allocator, "encoder_manager.pe_encoders.rw_pos.pe_encoder.fully_connected.1.normalization.bias"),
            },

            .pre_n0 = .{
                .w = try store.allocF32(allocator, "pre_nn.layers.0.linear.weight"),
                .b = try store.allocF32(allocator, "pre_nn.layers.0.linear.bias"),
                .ln_w = try store.allocF32(allocator, "pre_nn.layers.0.normalization.weight"),
                .ln_b = try store.allocF32(allocator, "pre_nn.layers.0.normalization.bias"),
            },
            .pre_n1 = .{
                .w = try store.allocF32(allocator, "pre_nn.layers.1.linear.weight"),
                .b = try store.allocF32(allocator, "pre_nn.layers.1.linear.bias"),
                .ln_w = try store.allocF32(allocator, "pre_nn.layers.1.normalization.weight"),
                .ln_b = try store.allocF32(allocator, "pre_nn.layers.1.normalization.bias"),
            },
            .pre_e0 = .{
                .w = try store.allocF32(allocator, "pre_nn_edges.layers.0.linear.weight"),
                .b = try store.allocF32(allocator, "pre_nn_edges.layers.0.linear.bias"),
                .ln_w = try store.allocF32(allocator, "pre_nn_edges.layers.0.normalization.weight"),
                .ln_b = try store.allocF32(allocator, "pre_nn_edges.layers.0.normalization.bias"),
            },
            .pre_e1 = .{
                .w = try store.allocF32(allocator, "pre_nn_edges.layers.1.linear.weight"),
                .b = try store.allocF32(allocator, "pre_nn_edges.layers.1.linear.bias"),
                .ln_w = try store.allocF32(allocator, "pre_nn_edges.layers.1.normalization.weight"),
                .ln_b = try store.allocF32(allocator, "pre_nn_edges.layers.1.normalization.bias"),
            },

            .layers = layers,
        };
    }

    pub fn deinit(self: *MiniMol) void {
        self.allocator.free(self.la_in_w);
        self.allocator.free(self.la_in_b);
        self.allocator.free(self.la_fc0_w);
        self.allocator.free(self.la_fc0_b);
        self.allocator.free(self.la_fc1_w);
        self.allocator.free(self.la_fc1_b);
        self.allocator.free(self.la_post_w);
        self.allocator.free(self.la_post_b);
        self.allocator.free(self.rw_first_ln_w);
        self.allocator.free(self.rw_first_ln_b);
        self.rw_fc0.deinit(self.allocator);
        self.rw_fc1.deinit(self.allocator);
        self.pre_n0.deinit(self.allocator);
        self.pre_n1.deinit(self.allocator);
        self.pre_e0.deinit(self.allocator);
        self.pre_e1.deinit(self.allocator);
        for (self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.* = undefined;
    }

    pub fn encodeBatch(
        self: *const MiniMol,
        eng: *ops.Engine,
        allocator: Allocator,
        smiles_list: []const []const u8,
        out: []f32,
    ) !void {
        const n_mols = smiles_list.len;
        if (n_mols == 0) return;

        if (eng.gpu_ctx) |*mctx| {
            return self.encodeBatchMetal(mctx, allocator, smiles_list, out);
        }
        for (smiles_list, 0..) |smi, mi| {
            try self.encodeOne(eng, allocator, smi, out[mi * self.out_dim ..][0..self.out_dim]);
        }
    }

    const Feats = struct {
        n_v: usize,
        n_e: usize,
        node_raw: []f32,
        edge_raw: []f32,
        edge_src: []u32,
        edge_dst: []u32,
        eigvals: []f32,
        eigvecs: []f32,
        rwse: []f32,

        fn deinit(self: *Feats, a: Allocator) void {
            a.free(self.node_raw);
            a.free(self.edge_raw);
            a.free(self.edge_src);
            a.free(self.edge_dst);
            a.free(self.eigvals);
            a.free(self.eigvecs);
            a.free(self.rwse);
        }
    };

    fn featurizeOne(self: *const MiniMol, allocator: Allocator, smiles: []const u8) !Feats {
        var mol = try zchem.parseSmiles(allocator, smiles, .{
            .smiles_dialect = .rdkit,
            .remove_hs = true,
        });
        defer mol.deinit();

        const n_v = mol.numAtoms();
        const n_bonds = mol.numBonds();
        const n_e = 2 * n_bonds;
        const raw_node_dim = self.node_in_dim - self.pe_dim; // 85

        const node_raw = try allocator.alloc(f32, n_v * raw_node_dim);
        errdefer allocator.free(node_raw);
        @memset(node_raw, 0.0);

        const ring_info = try mol.ringInfo();
        for (0..n_v) |i| {
            const idx: zchem.AtomIdx = @intCast(i);
            const a = mol.atoms.items[i];
            const sym = zchem.element.symbol(a.atomic_num);
            const row = node_raw[i * raw_node_dim ..][0..raw_node_dim];
            var off: usize = 0;

            var a_idx: usize = atom_symbols.len;
            for (atom_symbols, 0..) |s, si| {
                if (std.mem.eql(u8, s, sym)) {
                    a_idx = si;
                    break;
                }
            }
            row[off + a_idx] = 1.0;
            off += atom_symbols.len + 1;

            const zi: usize = if (a.atomic_num >= 1 and a.atomic_num <= mt.group.len) a.atomic_num - 1 else 0;
            const gval = mt.group[zi];
            var g_idx: usize = mt.group_set.len;
            for (mt.group_set, 0..) |gs, si| {
                if (gs == gval) {
                    g_idx = si;
                    break;
                }
            }
            row[off + g_idx] = 1.0;
            off += mt.group_set.len + 1;

            const pval = mt.period[zi];
            var p_idx: usize = mt.period_set.len;
            for (mt.period_set, 0..) |ps, si| {
                if (ps == pval) {
                    p_idx = si;
                    break;
                }
            }
            row[off + p_idx] = 1.0;
            off += mt.period_set.len + 1;

            const v_imp: i32 = @max(@as(i32, a.implicit_hs), 0);
            const v_exp: i32 = if (a.explicit_valence >= 0)
                @as(i32, a.explicit_valence)
            else
                @as(i32, try zchem.valence.calcExplicit(&mol, idx, false));
            const tv: i32 = v_imp + v_exp;
            const tv_idx: usize = if (tv >= 0 and tv <= 6) @intCast(tv) else 7;
            row[off + tv_idx] = 1.0;
            off += 8;

            const deg: f32 = @floatFromInt(zchem.rdkit_props.totalDegree(&mol, idx));
            row[off + 0] = deg - 2.0;
            row[off + 1] = @floatFromInt(a.formal_charge);
            row[off + 2] = @floatFromInt(a.radical_electrons);
            row[off + 3] = if (mol.isAromaticAtom(idx)) 1.0 else 0.0;
            row[off + 4] = if (ring_info.isAtomInRing(idx)) 1.0 else 0.0;
        }

        const edge_src = try allocator.alloc(u32, n_e);
        errdefer allocator.free(edge_src);
        const edge_dst = try allocator.alloc(u32, n_e);
        errdefer allocator.free(edge_dst);
        const edge_raw = try allocator.alloc(f32, n_e * self.edge_in_dim);
        errdefer allocator.free(edge_raw);
        @memset(edge_raw, 0.0);

        const bstereo = try zchem.rdkit_props.bondStereo(allocator, &mol);
        defer allocator.free(bstereo);
        const adj = try allocator.alloc(f64, n_v * n_v);
        defer allocator.free(adj);
        @memset(adj, 0.0);

        for (mol.bonds.items, 0..) |b, bi| {
            const u: usize = b.begin;
            const v: usize = b.end;
            adj[u * n_v + v] = 1.0;
            adj[v * n_v + u] = 1.0;

            const bt_idx: usize = switch (zchem.rdkit_props.bondType(&mol, @intCast(bi))) {
                .single => 0,
                .double => 1,
                .triple => 2,
                .aromatic => 3,
                else => 4,
            };
            const st_idx: usize = switch (bstereo[bi]) {
                .none => 0,
                .any => 1,
                .z => 2,
                .e => 3,
                .cis => 4,
                .trans => 5,
                else => 6,
            };
            const in_ring: f32 = if (ring_info.isBondInRing(@intCast(bi))) 1.0 else 0.0;
            inline for (0..2) |dir| {
                const ei = 2 * bi + dir;
                edge_src[ei] = @intCast(if (dir == 0) u else v);
                edge_dst[ei] = @intCast(if (dir == 0) v else u);
                const row = edge_raw[ei * self.edge_in_dim ..][0..self.edge_in_dim];
                row[bt_idx] = 1.0;
                row[5 + st_idx] = 1.0;
                row[12] = in_ring;
            }
        }

        const rwse = try allocator.alloc(f32, n_v * self.rw_ksteps);
        errdefer allocator.free(rwse);
        try computeRwse(allocator, adj, n_v, self.rw_ksteps, rwse);

        const eigvals = try allocator.alloc(f32, n_v * self.lap_num_pos);
        errdefer allocator.free(eigvals);
        const eigvecs = try allocator.alloc(f32, n_v * self.lap_num_pos);
        errdefer allocator.free(eigvecs);
        try computeLapPe(allocator, adj, n_v, self.lap_num_pos, eigvals, eigvecs);

        return .{
            .n_v = n_v,
            .n_e = n_e,
            .node_raw = node_raw,
            .edge_raw = edge_raw,
            .edge_src = edge_src,
            .edge_dst = edge_dst,
            .eigvals = eigvals,
            .eigvecs = eigvecs,
            .rwse = rwse,
        };
    }

    fn encodeBatchMetal(
        self: *const MiniMol,
        mctx: *ops.gpu.Context,
        allocator: Allocator,
        smiles_list: []const []const u8,
        out: []f32,
    ) !void {
        const n_mols = smiles_list.len;
        const raw_node_dim = self.node_in_dim - self.pe_dim;
        const pe_dim = self.pe_dim;
        const num_pos = self.lap_num_pos;
        const hid = self.node_hid_dim;

        // Build super-graph on host once
        const offsets = try allocator.alloc(u32, n_mols + 1);
        defer allocator.free(offsets);
        offsets[0] = 0;
        var batch_idx: std.ArrayList(u32) = .empty;
        defer batch_idx.deinit(allocator);
        var node_raw_all: std.ArrayList(f32) = .empty;
        defer node_raw_all.deinit(allocator);
        var edge_raw_all: std.ArrayList(f32) = .empty;
        defer edge_raw_all.deinit(allocator);
        var edge_src_all: std.ArrayList(u32) = .empty;
        defer edge_src_all.deinit(allocator);
        var edge_dst_all: std.ArrayList(u32) = .empty;
        defer edge_dst_all.deinit(allocator);
        var eigvals_all: std.ArrayList(f32) = .empty;
        defer eigvals_all.deinit(allocator);
        var eigvecs_all: std.ArrayList(f32) = .empty;
        defer eigvecs_all.deinit(allocator);
        var rwse_all: std.ArrayList(f32) = .empty;
        defer rwse_all.deinit(allocator);

        for (smiles_list, 0..) |smi, mi| {
            var f = try self.featurizeOne(allocator, smi);
            defer f.deinit(allocator);
            const v_off: u32 = @intCast(batch_idx.items.len);
            try node_raw_all.appendSlice(allocator, f.node_raw);
            try edge_raw_all.appendSlice(allocator, f.edge_raw);
            for (f.edge_src) |s| try edge_src_all.append(allocator, s + v_off);
            for (f.edge_dst) |d| try edge_dst_all.append(allocator, d + v_off);
            try eigvals_all.appendSlice(allocator, f.eigvals);
            try eigvecs_all.appendSlice(allocator, f.eigvecs);
            try rwse_all.appendSlice(allocator, f.rwse);
            try batch_idx.appendNTimes(allocator, @intCast(mi), f.n_v);
            offsets[mi + 1] = @intCast(batch_idx.items.len);
        }

        const n_v = batch_idx.items.len;
        const n_e = edge_src_all.items.len;

        // Compute PE (LapPE DeepSet + RWSE MLP) on CPU once (tiny matrices, avoids extra CB)
        var cpu_eng = try ops.Engine.init(allocator, .cpu);
        defer cpu_eng.deinit();
        const node_in = try self.computeNodeIn(&cpu_eng, allocator, node_raw_all.items, eigvals_all.items, eigvecs_all.items, rwse_all.items, n_v);
        defer allocator.free(node_in);

        // Run pre_nn + pre_nn_edges + ALL 16 GINE layers + VirtualNode(logsum) + max_pool in ONE single MTLCommandBuffer!
        var batch = try mctx.beginBatch();
        defer batch.deinit();

        const b_node_in = try batch.uploadF32(node_in);
        const b_offs = try batch.uploadU32(offsets);
        const b_bidx = try batch.uploadU32(batch_idx.items);
        const b_src = if (n_e > 0) try batch.uploadU32(edge_src_all.items) else undefined;
        const b_dst = if (n_e > 0) try batch.uploadU32(edge_dst_all.items) else undefined;

        const b_nh0 = try batch.scratchF32(n_v * 256);
        const b_feat_a = try batch.scratchF32(n_v * @max(self.out_dim, hid));
        const b_feat_b = try batch.scratchF32(n_v * @max(self.out_dim, hid));
        const b_prev = try batch.scratchF32(n_v * @max(self.out_dim, hid));
        const b_agg = try batch.scratchF32(n_v * @max(self.out_dim, hid));
        const b_mid = try batch.scratchF32(n_v * @max(self.out_dim, hid));
        const b_e_feat = try batch.scratchF32(@max(n_e, 1) * self.edge_hid_dim);
        const b_e_proj = try batch.scratchF32(@max(n_e, 1) * hid);

        const b_vn_feat = try batch.scratchF32(n_mols * hid);
        const b_vn_pool = try batch.scratchF32(n_mols * hid);
        const b_vn_h = try batch.scratchF32(n_mols * hid);
        const b_vn_add = try batch.scratchF32(n_mols * hid);
        batch.zeroF32(b_vn_feat, n_mols * hid);

        try batch.linearW(b_node_in, self.pre_n0.w, self.pre_n0.b, b_nh0, n_v, 256, self.node_in_dim, false);
        try batch.layerNormW(b_nh0, self.pre_n0.ln_w.?, self.pre_n0.ln_b.?, b_nh0, n_v, 256, 1e-5);
        batch.relu(b_nh0, n_v * 256);
        try batch.linearW(b_nh0, self.pre_n1.w, self.pre_n1.b, b_feat_a, n_v, 128, 256, false);
        try batch.layerNormW(b_feat_a, self.pre_n1.ln_w.?, self.pre_n1.ln_b.?, b_feat_a, n_v, 128, 1e-5);

        if (n_e > 0) {
            const b_eraw = try batch.uploadF32(edge_raw_all.items);
            const b_eh0 = try batch.scratchF32(n_e * 128);
            try batch.linearW(b_eraw, self.pre_e0.w, self.pre_e0.b, b_eh0, n_e, 128, self.edge_in_dim, false);
            try batch.layerNormW(b_eh0, self.pre_e0.ln_w.?, self.pre_e0.ln_b.?, b_eh0, n_e, 128, 1e-5);
            batch.relu(b_eh0, n_e * 128);
            try batch.linearW(b_eh0, self.pre_e1.w, self.pre_e1.b, b_e_feat, n_e, self.edge_hid_dim, 128, false);
            try batch.layerNormW(b_e_feat, self.pre_e1.ln_w.?, self.pre_e1.ln_b.?, b_e_feat, n_e, self.edge_hid_dim, 1e-5);
        }

        _ = raw_node_dim;
        _ = pe_dim;
        _ = num_pos;
        var feat_cur = b_feat_a;
        var feat_nxt = b_feat_b;
        var has_prev = false;

        for (self.layers, 0..) |l, li| {
            const d_in: usize = if (li == 0) 128 else hid;
            const d_out: usize = if (li == self.num_layers - 1) self.out_dim else hid;

            batch.gineSelfScale(feat_cur, b_agg, n_v, d_in, 1.0 + l.eps);
            if (n_e > 0) {
                try batch.linearW(b_e_feat, l.edge_lin_w, l.edge_lin_b, b_e_proj, n_e, d_in, self.edge_hid_dim, false);
                batch.gineMsgAdd(b_agg, feat_cur, b_e_proj, b_src, b_dst, n_e, d_in);
            }
            try batch.linearW(b_agg, l.fc0.w, l.fc0.b, b_mid, n_v, d_in, d_in, false);
            try batch.layerNormW(b_mid, l.fc0.ln_w.?, l.fc0.ln_b.?, b_mid, n_v, d_in, 1e-5);
            batch.gelu(b_mid, n_v * d_in);
            try batch.linearW(b_mid, l.fc1_w, l.fc1_b, feat_nxt, n_v, d_out, d_in, false);
            try batch.layerNormW(feat_nxt, l.norm_w, l.norm_b, feat_nxt, n_v, d_out, 1e-5);
            if (li < self.num_layers - 1) {
                batch.gelu(feat_nxt, n_v * d_out);
                if (has_prev) {
                    batch.addInplace(feat_nxt, b_prev, n_v * d_out);
                }
                batch.copyF32(b_prev, feat_nxt, n_v * d_out);
                has_prev = true;

                // VirtualNode(logsum) fully on GPU
                batch.vnLogsumPool(feat_nxt, b_vn_feat, b_offs, b_vn_pool, n_mols, d_out);
                const vfc = l.vn_fc.?;
                try batch.linearW(b_vn_pool, vfc.w, vfc.b, b_vn_h, n_mols, d_out, d_out, false);
                try batch.layerNormW(b_vn_h, vfc.ln_w.?, vfc.ln_b.?, b_vn_h, n_mols, d_out, 1e-5);
                batch.gelu(b_vn_h, n_mols * d_out);
                batch.addInplace(b_vn_feat, b_vn_h, n_mols * d_out);
                try batch.linearW(b_vn_feat, l.vn_proj_w.?, l.vn_proj_b.?, b_vn_add, n_mols, d_out, d_out, false);
                batch.vnBroadcastAdd(feat_nxt, b_vn_add, b_bidx, n_v, d_out);
            }
            const tmp = feat_cur;
            feat_cur = feat_nxt;
            feat_nxt = tmp;
        }

        const b_out = try batch.scratchF32(n_mols * self.out_dim);
        batch.maxPoolBatch(feat_cur, b_offs, b_out, n_mols, self.out_dim);
        try batch.commitAndWait();
        try batch.downloadF32(b_out, out[0 .. n_mols * self.out_dim]);
    }

    fn computeNodeIn(
        self: *const MiniMol,
        eng: *ops.Engine,
        allocator: Allocator,
        node_raw: []const f32,
        eigvals: []const f32,
        eigvecs: []const f32,
        rwse: []const f32,
        n_v: usize,
    ) ![]f32 {
        const raw_node_dim = self.node_in_dim - self.pe_dim;
        const pe_dim = self.pe_dim;
        const num_pos = self.lap_num_pos;

        const la_in = try allocator.alloc(f32, n_v * num_pos * 2);
        defer allocator.free(la_in);
        for (0..n_v * num_pos) |i| {
            const ev = eigvecs[i];
            const ea = eigvals[i];
            la_in[2 * i + 0] = if (std.math.isFinite(ev)) ev else 0.0;
            la_in[2 * i + 1] = if (std.math.isFinite(ea)) ea else 0.0;
        }
        const la_h0 = try allocator.alloc(f32, n_v * num_pos * 64);
        defer allocator.free(la_h0);
        const la_h1 = try allocator.alloc(f32, n_v * num_pos * 64);
        defer allocator.free(la_h1);
        try eng.linear(la_in, self.la_in_w, self.la_in_b, la_h0, n_v * num_pos, 64, 2, false);
        try eng.linear(la_h0, self.la_fc0_w, self.la_fc0_b, la_h1, n_v * num_pos, 64, 64, false);
        eng.reluInplace(la_h1);
        try eng.linear(la_h1, self.la_fc1_w, self.la_fc1_b, la_h0, n_v * num_pos, 64, 64, false);

        const la_sum = try allocator.alloc(f32, n_v * 64);
        defer allocator.free(la_sum);
        @memset(la_sum, 0.0);
        for (0..n_v) |v| {
            for (0..num_pos) |k| {
                if (!std.math.isFinite(eigvecs[v * num_pos + k]) or !std.math.isFinite(eigvals[v * num_pos + k])) continue;
                ops.addInplace(la_sum[v * 64 ..][0..64], la_h0[(v * num_pos + k) * 64 ..][0..64]);
            }
        }
        const la_out = try allocator.alloc(f32, n_v * pe_dim);
        defer allocator.free(la_out);
        try eng.linear(la_sum, self.la_post_w, self.la_post_b, la_out, n_v, pe_dim, 64, false);

        const rw_n = try allocator.alloc(f32, n_v * self.rw_ksteps);
        defer allocator.free(rw_n);
        eng.layerNorm(rwse, self.rw_first_ln_w, self.rw_first_ln_b, rw_n, n_v, self.rw_ksteps, 1e-5);
        const rw_h = try allocator.alloc(f32, n_v * 64);
        defer allocator.free(rw_h);
        try eng.linear(rw_n, self.rw_fc0.w, self.rw_fc0.b, rw_h, n_v, 64, self.rw_ksteps, false);
        eng.layerNorm(rw_h, self.rw_fc0.ln_w.?, self.rw_fc0.ln_b.?, rw_h, n_v, 64, 1e-5);
        eng.reluInplace(rw_h);
        const rw_out = try allocator.alloc(f32, n_v * pe_dim);
        defer allocator.free(rw_out);
        try eng.linear(rw_h, self.rw_fc1.w, self.rw_fc1.b, rw_out, n_v, pe_dim, 64, false);
        eng.layerNorm(rw_out, self.rw_fc1.ln_w.?, self.rw_fc1.ln_b.?, rw_out, n_v, pe_dim, 1e-5);
        eng.reluInplace(rw_out);

        const node_in = try allocator.alloc(f32, n_v * self.node_in_dim);
        for (0..n_v) |v| {
            const dst = node_in[v * self.node_in_dim ..][0..self.node_in_dim];
            for (0..pe_dim) |c| dst[c] = la_out[v * pe_dim + c] + rw_out[v * pe_dim + c];
            @memcpy(dst[pe_dim..][0..raw_node_dim], node_raw[v * raw_node_dim ..][0..raw_node_dim]);
        }
        return node_in;
    }

    pub fn encodeOne(
        self: *const MiniMol,
        eng: *ops.Engine,
        allocator: Allocator,
        smiles: []const u8,
        out: []f32,
    ) !void {
        if (out.len != self.out_dim) return error.InvalidDim;
        var f = try self.featurizeOne(allocator, smiles);
        defer f.deinit(allocator);
        return self.encodeFeatures(eng, allocator, f.node_raw, f.edge_raw, f.edge_src, f.edge_dst, f.eigvals, f.eigvecs, f.rwse, f.n_v, f.n_e, out);
    }

    /// Encode precomputed MiniMol features (also used by oracle parity check against SciPy eigvecs).
    pub fn encodeFeatures(
        self: *const MiniMol,
        eng: *ops.Engine,
        allocator: Allocator,
        node_raw: []const f32,
        edge_raw: []const f32,
        edge_src: []const u32,
        edge_dst: []const u32,
        eigvals: []const f32,
        eigvecs: []const f32,
        rwse: []const f32,
        n_v: usize,
        n_e: usize,
        out: []f32,
    ) !void {
        const raw_node_dim = self.node_in_dim - self.pe_dim; // 85
        const pe_dim = self.pe_dim; // 32
        const num_pos = self.lap_num_pos; // 8

        // 1. LapPE DeepSet: input [n_v * num_pos, 2] = (eigvec, eigval)
        const la_in = try allocator.alloc(f32, n_v * num_pos * 2);
        defer allocator.free(la_in);
        for (0..n_v * num_pos) |i| {
            const ev = eigvecs[i];
            const ea = eigvals[i];
            la_in[2 * i + 0] = if (std.math.isFinite(ev)) ev else 0.0;
            la_in[2 * i + 1] = if (std.math.isFinite(ea)) ea else 0.0;
        }
        const la_h0 = try allocator.alloc(f32, n_v * num_pos * 64);
        defer allocator.free(la_h0);
        const la_h1 = try allocator.alloc(f32, n_v * num_pos * 64);
        defer allocator.free(la_h1);
        try eng.linear(la_in, self.la_in_w, self.la_in_b, la_h0, n_v * num_pos, 64, 2, false);
        try eng.linear(la_h0, self.la_fc0_w, self.la_fc0_b, la_h1, n_v * num_pos, 64, 64, false);
        eng.reluInplace(la_h1);
        try eng.linear(la_h1, self.la_fc1_w, self.la_fc1_b, la_h0, n_v * num_pos, 64, 64, false);

        const la_sum = try allocator.alloc(f32, n_v * 64);
        defer allocator.free(la_sum);
        @memset(la_sum, 0.0);
        for (0..n_v) |v| {
            for (0..num_pos) |k| {
                // Mask NaN/empty entries (graphium sets pos_enc[empty_mask]=0 after pe_encoder)
                if (!std.math.isFinite(eigvecs[v * num_pos + k]) or !std.math.isFinite(eigvals[v * num_pos + k])) continue;
                ops.addInplace(la_sum[v * 64 ..][0..64], la_h0[(v * num_pos + k) * 64 ..][0..64]);
            }
        }
        const la_out = try allocator.alloc(f32, n_v * pe_dim);
        defer allocator.free(la_out);
        try eng.linear(la_sum, self.la_post_w, self.la_post_b, la_out, n_v, pe_dim, 64, false);

        // 2. RWSE MLP: LayerNorm(16) -> Linear(16->64)->LN->ReLU -> Linear(64->32)->LN->ReLU
        const rw_n = try allocator.alloc(f32, n_v * self.rw_ksteps);
        defer allocator.free(rw_n);
        eng.layerNorm(rwse, self.rw_first_ln_w, self.rw_first_ln_b, rw_n, n_v, self.rw_ksteps, 1e-5);
        const rw_h = try allocator.alloc(f32, n_v * 64);
        defer allocator.free(rw_h);
        try eng.linear(rw_n, self.rw_fc0.w, self.rw_fc0.b, rw_h, n_v, 64, self.rw_ksteps, false);
        eng.layerNorm(rw_h, self.rw_fc0.ln_w.?, self.rw_fc0.ln_b.?, rw_h, n_v, 64, 1e-5);
        eng.reluInplace(rw_h);
        const rw_out = try allocator.alloc(f32, n_v * pe_dim);
        defer allocator.free(rw_out);
        try eng.linear(rw_h, self.rw_fc1.w, self.rw_fc1.b, rw_out, n_v, pe_dim, 64, false);
        eng.layerNorm(rw_out, self.rw_fc1.ln_w.?, self.rw_fc1.ln_b.?, rw_out, n_v, pe_dim, 1e-5);
        eng.reluInplace(rw_out);

        // Combine PE (sum) and prepend to node_raw -> [n_v, 117]
        const node_in = try allocator.alloc(f32, n_v * self.node_in_dim);
        defer allocator.free(node_in);
        for (0..n_v) |v| {
            const dst = node_in[v * self.node_in_dim ..][0..self.node_in_dim];
            for (0..pe_dim) |c| dst[c] = la_out[v * pe_dim + c] + rw_out[v * pe_dim + c];
            @memcpy(dst[pe_dim..][0..raw_node_dim], node_raw[v * raw_node_dim ..][0..raw_node_dim]);
        }

        // Dispatch full pre_nn + 16 GINE layers + virtual node on Metal if active
        if (eng.gpu_ctx) |*mctx| {
            return self.encodeGnnMetal(mctx, allocator, node_in, edge_raw, edge_src, edge_dst, n_v, n_e, out);
        }

        // 3. pre_nn & pre_nn_edges
        const n_h0 = try allocator.alloc(f32, n_v * 256);
        defer allocator.free(n_h0);
        try eng.linear(node_in, self.pre_n0.w, self.pre_n0.b, n_h0, n_v, 256, self.node_in_dim, false);
        eng.layerNorm(n_h0, self.pre_n0.ln_w.?, self.pre_n0.ln_b.?, n_h0, n_v, 256, 1e-5);
        eng.reluInplace(n_h0);

        const feat = try allocator.alloc(f32, n_v * 128);
        defer allocator.free(feat);
        try eng.linear(n_h0, self.pre_n1.w, self.pre_n1.b, feat, n_v, 128, 256, false);
        eng.layerNorm(feat, self.pre_n1.ln_w.?, self.pre_n1.ln_b.?, feat, n_v, 128, 1e-5);

        const e_h0 = try allocator.alloc(f32, @max(n_e, 1) * 128);
        defer allocator.free(e_h0);
        const e_feat = try allocator.alloc(f32, @max(n_e, 1) * self.edge_hid_dim);
        defer allocator.free(e_feat);
        if (n_e > 0) {
            try eng.linear(edge_raw, self.pre_e0.w, self.pre_e0.b, e_h0, n_e, 128, self.edge_in_dim, false);
            eng.layerNorm(e_h0, self.pre_e0.ln_w.?, self.pre_e0.ln_b.?, e_h0, n_e, 128, 1e-5);
            eng.reluInplace(e_h0);
            try eng.linear(e_h0, self.pre_e1.w, self.pre_e1.b, e_feat, n_e, self.edge_hid_dim, 128, false);
            eng.layerNorm(e_feat, self.pre_e1.ln_w.?, self.pre_e1.ln_b.?, e_feat, n_e, self.edge_hid_dim, 1e-5);
        }

        // 4. 16-layer GINE + VirtualNode(logsum)
        const hid = self.node_hid_dim; // 336
        const max_d = @max(self.out_dim, hid);
        var feat_cur = try allocator.alloc(f32, n_v * max_d);
        defer allocator.free(feat_cur);
        var feat_prev = try allocator.alloc(f32, n_v * max_d);
        defer allocator.free(feat_prev);
        var has_prev = false;
        @memcpy(feat_cur[0 .. n_v * 128], feat);

        const vn_feat = try allocator.alloc(f32, hid);
        defer allocator.free(vn_feat);
        @memset(vn_feat, 0.0);
        const vn_pool = try allocator.alloc(f32, hid);
        defer allocator.free(vn_pool);
        const vn_h = try allocator.alloc(f32, hid);
        defer allocator.free(vn_h);
        const vn_add = try allocator.alloc(f32, hid);
        defer allocator.free(vn_add);

        const agg = try allocator.alloc(f32, n_v * hid);
        defer allocator.free(agg);
        const mid = try allocator.alloc(f32, n_v * hid);
        defer allocator.free(mid);
        const e_proj = try allocator.alloc(f32, @max(n_e, 1) * hid);
        defer allocator.free(e_proj);
        const log_n: f32 = @log(@as(f32, @floatFromInt(@max(n_v, 1))));

        for (self.layers, 0..) |l, li| {
            const d_in: usize = if (li == 0) 128 else hid;
            const d_out: usize = if (li == self.num_layers - 1) self.out_dim else hid;

            // (1 + eps) * x[i] + sum_{j->i} relu(x[j] + lin(e[j->i]))
            const scale_self = 1.0 + l.eps;
            for (0..n_v * d_in) |idx| agg[idx] = feat_cur[idx] * scale_self;
            if (n_e > 0) {
                try eng.linear(e_feat, l.edge_lin_w, l.edge_lin_b, e_proj[0 .. n_e * d_in], n_e, d_in, self.edge_hid_dim, false);
                for (0..n_e) |ei| {
                    const s = edge_src[ei];
                    const d = edge_dst[ei];
                    const xj = feat_cur[s * d_in ..][0..d_in];
                    const ep = e_proj[ei * d_in ..][0..d_in];
                    const dst = agg[d * d_in ..][0..d_in];
                    for (0..d_in) |c| {
                        const val = xj[c] + ep[c];
                        if (val > 0.0) dst[c] += val;
                    }
                }
            }

            // GINE MLP: Linear(d_in->d_in) -> LN -> GELU -> Linear(d_in->d_out)
            try eng.linear(agg[0 .. n_v * d_in], l.fc0.w, l.fc0.b, mid[0 .. n_v * d_in], n_v, d_in, d_in, false);
            eng.layerNorm(mid[0 .. n_v * d_in], l.fc0.ln_w.?, l.fc0.ln_b.?, mid[0 .. n_v * d_in], n_v, d_in, 1e-5);
            eng.geluInplace(mid[0 .. n_v * d_in]);
            try eng.linear(mid[0 .. n_v * d_in], l.fc1_w, l.fc1_b, feat_cur[0 .. n_v * d_out], n_v, d_out, d_in, false);

            // BaseGraphModule norm + activation (layer 15 has last_activation = none!)
            eng.layerNorm(feat_cur[0 .. n_v * d_out], l.norm_w, l.norm_b, feat_cur[0 .. n_v * d_out], n_v, d_out, 1e-5);
            if (li < self.num_layers - 1) {
                eng.geluInplace(feat_cur[0 .. n_v * d_out]);
                // Simple residual
                if (has_prev) {
                    ops.addInplace(feat_cur[0 .. n_v * d_out], feat_prev[0 .. n_v * d_out]);
                }
                @memcpy(feat_prev[0 .. n_v * d_out], feat_cur[0 .. n_v * d_out]);
                has_prev = true;

                // Virtual node (logsum)
                @memset(vn_pool, 0.0);
                for (0..n_v) |v| ops.addInplace(vn_pool, feat_cur[v * d_out ..][0..d_out]);
                const inv_n = log_n / @as(f32, @floatFromInt(@max(n_v, 1)));
                for (0..d_out) |c| vn_pool[c] = vn_pool[c] * inv_n + vn_feat[c];

                const vfc = l.vn_fc.?;
                try eng.linear(vn_pool, vfc.w, vfc.b, vn_h, 1, d_out, d_out, false);
                eng.layerNorm(vn_h, vfc.ln_w.?, vfc.ln_b.?, vn_h, 1, d_out, 1e-5);
                eng.geluInplace(vn_h);
                ops.addInplace(vn_feat, vn_h);

                try eng.linear(vn_feat, l.vn_proj_w.?, l.vn_proj_b.?, vn_add, 1, d_out, d_out, false);
                for (0..n_v) |v| ops.addInplace(feat_cur[v * d_out ..][0..d_out], vn_add);
            }
        }

        // global_max_pool
        @memcpy(out, feat_cur[0..self.out_dim]);
        for (1..n_v) |v| {
            const row = feat_cur[v * self.out_dim ..][0..self.out_dim];
            for (0..self.out_dim) |c| {
                if (row[c] > out[c]) out[c] = row[c];
            }
        }
    }

    fn encodeGnnMetal(
        self: *const MiniMol,
        mctx: *ops.gpu.Context,
        allocator: Allocator,
        node_in: []const f32,
        edge_raw: []const f32,
        edge_src: []const u32,
        edge_dst: []const u32,
        n_v: usize,
        n_e: usize,
        out: []f32,
    ) !void {
        // Run pre_nn + all 16 GINE layers with GPU-resident weights via Metal batch for linear/LN/act.
        var cpu_eng = try ops.Engine.init(allocator, .cpu);
        defer cpu_eng.deinit();

        const hid = self.node_hid_dim;
        var batch = try mctx.beginBatch();
        defer batch.deinit();

        const b_node_in = try batch.uploadF32(node_in);
        const b_nh0 = try batch.scratchF32(n_v * 256);
        const b_feat = try batch.scratchF32(n_v * 128);
        try batch.linearW(b_node_in, self.pre_n0.w, self.pre_n0.b, b_nh0, n_v, 256, self.node_in_dim, false);
        try batch.layerNormW(b_nh0, self.pre_n0.ln_w.?, self.pre_n0.ln_b.?, b_nh0, n_v, 256, 1e-5);
        batch.relu(b_nh0, n_v * 256);
        try batch.linearW(b_nh0, self.pre_n1.w, self.pre_n1.b, b_feat, n_v, 128, 256, false);
        try batch.layerNormW(b_feat, self.pre_n1.ln_w.?, self.pre_n1.ln_b.?, b_feat, n_v, 128, 1e-5);

        const b_e_feat = try batch.scratchF32(@max(n_e, 1) * self.edge_hid_dim);
        if (n_e > 0) {
            const b_eraw = try batch.uploadF32(edge_raw);
            const b_eh0 = try batch.scratchF32(n_e * 128);
            try batch.linearW(b_eraw, self.pre_e0.w, self.pre_e0.b, b_eh0, n_e, 128, self.edge_in_dim, false);
            try batch.layerNormW(b_eh0, self.pre_e0.ln_w.?, self.pre_e0.ln_b.?, b_eh0, n_e, 128, 1e-5);
            batch.relu(b_eh0, n_e * 128);
            try batch.linearW(b_eh0, self.pre_e1.w, self.pre_e1.b, b_e_feat, n_e, self.edge_hid_dim, 128, false);
            try batch.layerNormW(b_e_feat, self.pre_e1.ln_w.?, self.pre_e1.ln_b.?, b_e_feat, n_e, self.edge_hid_dim, 1e-5);
        }

        // Precompute all edge projections for all layers on GPU in one shot!
        var b_e_projs: [16]ops.gpu.Buffer = undefined;
        if (n_e > 0) {
            for (self.layers, 0..) |l, li| {
                const d_in: usize = if (li == 0) 128 else hid;
                b_e_projs[li] = try batch.scratchF32(n_e * d_in);
                try batch.linearW(b_e_feat, l.edge_lin_w, l.edge_lin_b, b_e_projs[li], n_e, d_in, self.edge_hid_dim, false);
            }
        }
        try batch.commitAndWait();

        const max_d = @max(self.out_dim, hid);
        const feat_cur = try allocator.alloc(f32, n_v * max_d);
        defer allocator.free(feat_cur);
        const feat_prev = try allocator.alloc(f32, n_v * max_d);
        defer allocator.free(feat_prev);
        try batch.downloadF32(b_feat, feat_cur[0 .. n_v * 128]);
        var host_e_projs: [16][]f32 = @splat(&.{});
        defer for (0..self.layers.len) |li| {
            if (host_e_projs[li].len > 0) allocator.free(host_e_projs[li]);
        };
        if (n_e > 0) {
            for (0..self.layers.len) |li| {
                const d_in: usize = if (li == 0) 128 else hid;
                host_e_projs[li] = try allocator.alloc(f32, n_e * d_in);
                try batch.downloadF32(b_e_projs[li], host_e_projs[li]);
            }
        }
        var has_prev = false;

        const vn_feat = try allocator.alloc(f32, hid);
        defer allocator.free(vn_feat);
        @memset(vn_feat, 0.0);
        const vn_pool = try allocator.alloc(f32, hid);
        defer allocator.free(vn_pool);
        const vn_h = try allocator.alloc(f32, hid);
        defer allocator.free(vn_h);
        const vn_add = try allocator.alloc(f32, hid);
        defer allocator.free(vn_add);
        const agg = try allocator.alloc(f32, n_v * hid);
        defer allocator.free(agg);
        const log_n: f32 = @log(@as(f32, @floatFromInt(@max(n_v, 1))));

        for (self.layers, 0..) |l, li| {
            const d_in: usize = if (li == 0) 128 else hid;
            const d_out: usize = if (li == self.num_layers - 1) self.out_dim else hid;
            const scale_self = 1.0 + l.eps;
            for (0..n_v * d_in) |idx| agg[idx] = feat_cur[idx] * scale_self;
            if (n_e > 0) {
                const ep_all = host_e_projs[li];
                for (0..n_e) |ei| {
                    const s = edge_src[ei];
                    const d = edge_dst[ei];
                    const xj = feat_cur[s * d_in ..][0..d_in];
                    const ep = ep_all[ei * d_in ..][0..d_in];
                    const dst = agg[d * d_in ..][0..d_in];
                    for (0..d_in) |c| {
                        const val = xj[c] + ep[c];
                        if (val > 0.0) dst[c] += val;
                    }
                }
            }

            // Encode layer MLP + LN + GELU + VN in ONE GPU command buffer
            var lb = try mctx.beginBatch();
            defer lb.deinit();
            const b_agg = try lb.uploadF32(agg[0 .. n_v * d_in]);
            const b_mid = try lb.scratchF32(n_v * d_in);
            const b_out = try lb.scratchF32(n_v * d_out);
            try lb.linearW(b_agg, l.fc0.w, l.fc0.b, b_mid, n_v, d_in, d_in, false);
            try lb.layerNormW(b_mid, l.fc0.ln_w.?, l.fc0.ln_b.?, b_mid, n_v, d_in, 1e-5);
            lb.gelu(b_mid, n_v * d_in);
            try lb.linearW(b_mid, l.fc1_w, l.fc1_b, b_out, n_v, d_out, d_in, false);
            try lb.layerNormW(b_out, l.norm_w, l.norm_b, b_out, n_v, d_out, 1e-5);
            if (li < self.num_layers - 1) lb.gelu(b_out, n_v * d_out);
            try lb.commitAndWait();
            try lb.downloadF32(b_out, feat_cur[0 .. n_v * d_out]);

            if (li < self.num_layers - 1) {
                if (has_prev) ops.addInplace(feat_cur[0 .. n_v * d_out], feat_prev[0 .. n_v * d_out]);
                @memcpy(feat_prev[0 .. n_v * d_out], feat_cur[0 .. n_v * d_out]);
                has_prev = true;

                @memset(vn_pool, 0.0);
                for (0..n_v) |v| ops.addInplace(vn_pool, feat_cur[v * d_out ..][0..d_out]);
                const inv_n = log_n / @as(f32, @floatFromInt(@max(n_v, 1)));
                for (0..d_out) |c| vn_pool[c] = vn_pool[c] * inv_n + vn_feat[c];

                const vfc = l.vn_fc.?;
                try cpu_eng.linear(vn_pool, vfc.w, vfc.b, vn_h, 1, d_out, d_out, false);
                cpu_eng.layerNorm(vn_h, vfc.ln_w.?, vfc.ln_b.?, vn_h, 1, d_out, 1e-5);
                cpu_eng.geluInplace(vn_h);
                ops.addInplace(vn_feat, vn_h);

                try cpu_eng.linear(vn_feat, l.vn_proj_w.?, l.vn_proj_b.?, vn_add, 1, d_out, d_out, false);
                for (0..n_v) |v| ops.addInplace(feat_cur[v * d_out ..][0..d_out], vn_add);
            }
        }

        @memcpy(out, feat_cur[0..self.out_dim]);
        for (1..n_v) |v| {
            const row = feat_cur[v * self.out_dim ..][0..self.out_dim];
            for (0..self.out_dim) |c| {
                if (row[c] > out[c]) out[c] = row[c];
            }
        }
    }
};

fn computeRwse(allocator: Allocator, adj: []const f64, n: usize, ksteps: usize, out: []f32) !void {
    if (n == 1) {
        @memset(out[0..ksteps], 1.0);
        return;
    }
    const p_mat = try allocator.alloc(f64, n * n);
    defer allocator.free(p_mat);
    const pk = try allocator.alloc(f64, n * n);
    defer allocator.free(pk);
    const tmp = try allocator.alloc(f64, n * n);
    defer allocator.free(tmp);

    for (0..n) |i| {
        var deg: f64 = 0.0;
        for (0..n) |j| deg += adj[i * n + j];
        const inv = if (deg > 0.0) 1.0 / deg else 0.0;
        for (0..n) |j| {
            p_mat[i * n + j] = adj[i * n + j] * inv;
            pk[i * n + j] = p_mat[i * n + j];
        }
    }
    for (0..ksteps) |ks| {
        for (0..n) |i| out[i * ksteps + ks] = @floatCast(pk[i * n + i]);
        if (ks + 1 < ksteps) {
            @memset(tmp, 0.0);
            for (0..n) |i| {
                for (0..n) |k| {
                    const a = pk[i * n + k];
                    if (a == 0.0) continue;
                    for (0..n) |j| tmp[i * n + j] += a * p_mat[k * n + j];
                }
            }
            @memcpy(pk, tmp);
        }
    }
}

/// Pure-Zig symmetric Jacobi eigendecomposition of graph Laplacian (per connected component).
/// Missing eigenvectors when `comp_size < num_pos` are filled with NaN so the encoder masks them out.
fn computeLapPe(
    allocator: Allocator,
    adj: []const f64,
    n: usize,
    num_pos: usize,
    eigvals_out: []f32,
    eigvecs_out: []f32,
) !void {
    @memset(eigvals_out, std.math.nan(f32));
    @memset(eigvecs_out, std.math.nan(f32));

    // Find connected components via BFS
    const visited = try allocator.alloc(bool, n);
    defer allocator.free(visited);
    @memset(visited, false);
    const queue = try allocator.alloc(usize, n);
    defer allocator.free(queue);
    const comp = try allocator.alloc(usize, n);
    defer allocator.free(comp);

    for (0..n) |start| {
        if (visited[start]) continue;
        var qh: usize = 0;
        var qt: usize = 0;
        visited[start] = true;
        queue[qt] = start;
        qt += 1;
        while (qh < qt) {
            const u = queue[qh];
            qh += 1;
            for (0..n) |v| {
                if (!visited[v] and adj[u * n + v] > 0.0) {
                    visited[v] = true;
                    queue[qt] = v;
                    qt += 1;
                }
            }
        }
        const m = qt;
        @memcpy(comp[0..m], queue[0..m]);
        std.mem.sort(usize, comp[0..m], {}, comptime std.sort.asc(usize));

        const lmat = try allocator.alloc(f64, m * m);
        defer allocator.free(lmat);
        const vmat = try allocator.alloc(f64, m * m);
        defer allocator.free(vmat);
        @memset(lmat, 0.0);
        @memset(vmat, 0.0);
        for (0..m) |i| {
            vmat[i * m + i] = 1.0;
            var deg: f64 = 0.0;
            for (0..m) |j| {
                if (i != j and adj[comp[i] * n + comp[j]] > 0.0) {
                    lmat[i * m + j] = -1.0;
                    deg += 1.0;
                }
            }
            lmat[i * m + i] = deg;
        }

        // Cyclic Jacobi eigensolver for symmetric m x m matrix
        const max_sweeps: usize = 60;
        for (0..max_sweeps) |_| {
            var max_off: f64 = 0.0;
            for (0..m) |p| {
                for (p + 1..m) |q| {
                    const apq = lmat[p * m + q];
                    if (@abs(apq) > max_off) max_off = @abs(apq);
                    if (@abs(apq) < 1e-13) continue;
                    const app = lmat[p * m + p];
                    const aqq = lmat[q * m + q];
                    const tau = (aqq - app) / (2.0 * apq);
                    const t = if (tau >= 0.0)
                        1.0 / (tau + @sqrt(1.0 + tau * tau))
                    else
                        -1.0 / (-tau + @sqrt(1.0 + tau * tau));
                    const c = 1.0 / @sqrt(1.0 + t * t);
                    const s = t * c;
                    lmat[p * m + p] = app - t * apq;
                    lmat[q * m + q] = aqq + t * apq;
                    lmat[p * m + q] = 0.0;
                    lmat[q * m + p] = 0.0;
                    for (0..m) |r| {
                        if (r != p and r != q) {
                            const arp = lmat[r * m + p];
                            const arq = lmat[r * m + q];
                            lmat[r * m + p] = c * arp - s * arq;
                            lmat[p * m + r] = lmat[r * m + p];
                            lmat[r * m + q] = s * arp + c * arq;
                            lmat[q * m + r] = lmat[r * m + q];
                        }
                        const vrp = vmat[r * m + p];
                        const vrq = vmat[r * m + q];
                        vmat[r * m + p] = c * vrp - s * vrq;
                        vmat[r * m + q] = s * vrp + c * vrq;
                    }
                }
            }
            if (max_off < 1e-12) break;
        }

        // Sort eigenvalues ascending
        const order = try allocator.alloc(usize, m);
        defer allocator.free(order);
        for (0..m) |i| order[i] = i;
        for (0..m) |i| {
            var best = i;
            for (i + 1..m) |j| {
                if (lmat[order[j] * m + order[j]] < lmat[order[best] * m + order[best]]) best = j;
            }
            std.mem.swap(usize, &order[i], &order[best]);
        }

        const keep = @min(m, num_pos);
        for (0..keep) |k| {
            const col = order[k];
            const eval = lmat[col * m + col];
            var nrm2: f64 = 0.0;
            for (0..m) |i| nrm2 += vmat[i * m + col] * vmat[i * m + col];
            const inv_n = 1.0 / @max(@sqrt(nrm2), 1e-4);
            for (0..m) |i| {
                const node = comp[i];
                eigvals_out[node * num_pos + k] = @floatCast(eval);
                eigvecs_out[node * num_pos + k] = @floatCast(vmat[i * m + col] * inv_n);
            }
        }
        // Pad remaining slots (< num_pos) with 0.0 (graphium sets inf -> 0 and zeros eigvecs)
        for (keep..num_pos) |k| {
            for (0..m) |i| {
                const node = comp[i];
                eigvals_out[node * num_pos + k] = 0.0;
                eigvecs_out[node * num_pos + k] = 0.0;
            }
        }
    }
}

fn parseMetaUsize(store: *const st.Store, key: []const u8, default_val: usize) !usize {
    const s = store.getMeta(key) orelse return default_val;
    return std.fmt.parseInt(usize, s, 10);
}
