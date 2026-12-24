//! Pure-Zig Monroe (`blazejba/Monroe`) GRIT 3D + stereochemistry graph transformer.
//!
//! Matches `monroe/model/grit.py` and `monroe/model/featurizer.py` exactly:
//!   - 10 GRIT layers, `hidden=720, heads=10, head_dim=72, emb_dim=128, walk_len=16, rbf_dim=32`
//!   - Real-bond RRWP transition matrix (self-looped undirected) -> node/edge walk probs + `log(deg + 1)`
//!   - Stereo virtual edges (`E/Z` double-bond cross links + `R/S` `chi_star`/`chi_circle` edges)
//!   - Virtual node connected bidirectionally to all real nodes (OOV codes, zero RRWP/float RBF)
//!   - Learned `missing_fill` for zero periodic table sentinels (electronegativity, first ionization, melting point)
//!   - Per-feature Gaussian RBF on 8 node floats + edge distance RBF (`d_min=0.5, d_max=5.0`)
//!   - Multi-head gated attention pooling -> 720-d embedding.

const std = @import("std");
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const st = @import("safetensors.zig");
const ops = @import("ops.zig");
const tables = @import("monroe_tables.zig");
const conformer = @import("conformer.zig");

const node_feat_keys = [_][]const u8{
    "valence_implicit",
    "valence_total",
    "hybridization",
    "atomic_number",
    "total_num_hs",
    "is_aromatic",
    "is_in_ring",
    "chirality",
    "period",
    "degree",
    "group",
};

const edge_feat_keys = [_][]const u8{
    "conjugation",
    "is_in_ring",
    "bond_type",
    "stereo",
};

pub const GraphInput = struct {
    n_nodes: usize, // real nodes only (before virtual node)
    node_codes: [][11]u8,
    node_float: [][8]f32,
    pos: [][3]f32,
    edge_src: []u32,
    edge_dst: []u32,
    edge_codes: [][4]u8,

    pub fn deinit(self: *GraphInput, allocator: Allocator) void {
        allocator.free(self.node_codes);
        allocator.free(self.node_float);
        allocator.free(self.pos);
        allocator.free(self.edge_src);
        allocator.free(self.edge_dst);
        allocator.free(self.edge_codes);
        self.* = undefined;
    }
};

fn encodeU8(val: u8, list: []const u8) u8 {
    for (list, 0..) |x, i| {
        if (x == val) return @intCast(i);
    }
    return @intCast(list.len);
}

fn encodeRange(val: i32, lo: i32, hi_excl: i32) u8 {
    if (val >= lo and val < hi_excl) return @intCast(val - lo);
    return @intCast(hi_excl - lo);
}

/// Build Monroe graph features (with explicit Hs, stereo virtual edges, and symmetrized bonds)
/// from a `conformer.Mol3D`.
pub fn buildGraphFromMol3D(
    allocator: Allocator,
    m3d: *const conformer.Mol3D,
    stereo_augmentation: bool,
) !GraphInput {
    const mol: *zchem.Mol = @constCast(&m3d.mol);
    const n_nodes = mol.numAtoms();

    const node_codes = try allocator.alloc([11]u8, n_nodes);
    errdefer allocator.free(node_codes);
    const node_float = try allocator.alloc([8]f32, n_nodes);
    errdefer allocator.free(node_float);
    const pos = try allocator.alloc([3]f32, n_nodes);
    errdefer allocator.free(pos);
    @memcpy(pos, m3d.coords);

    const conjugated = try zchem.rdkit_props.conjugatedBonds(allocator, mol);
    defer allocator.free(conjugated);
    const bond_stereo = try zchem.rdkit_props.bondStereo(allocator, mol);
    defer allocator.free(bond_stereo);
    const ring_info = try mol.ringInfo();

    // Compute legacy CIP codes (R/S, E/Z) and canonical graph ranks via zchem.
    var cip_info = try zchem.legacy_cip.assign(allocator, mol);
    defer cip_info.deinit();
    const atom_ranks = try allocator.alloc(u64, n_nodes);
    defer allocator.free(atom_ranks);
    computeApproxCipRanks(mol, atom_ranks);

    for (0..n_nodes) |i| {
        const idx: zchem.AtomIdx = @intCast(i);
        const a = mol.atoms.items[i];
        const z: usize = if (a.atomic_num >= 1 and a.atomic_num <= 118) a.atomic_num else 1;
        const zi = z - 1;

        node_float[i] = .{
            @floatFromInt(a.radical_electrons),
            tables.electronegativity[zi],
            tables.first_ionization[zi],
            tables.covalent_radius[zi],
            tables.melting_point[zi],
            @floatFromInt(a.formal_charge),
            tables.vdw_radius[zi],
            @floatCast(zchem.rdkit_props.mass(a)),
        };

        const v_imp: i32 = @max(@as(i32, a.implicit_hs), 0);
        const v_exp: i32 = if (a.explicit_valence >= 0)
            @as(i32, a.explicit_valence)
        else
            @as(i32, try zchem.valence.calcExplicit(mol, idx, false));
        const v_tot: i32 = v_imp + v_exp;
        const hyb: u8 = @backingInt(zchem.rdkit_props.hybridization(mol, conjugated, idx));
        const deg: i32 = @intCast(mol.degree(idx));
        const tot_hs: i32 = a.totalHs();
        const is_arom: u8 = if (mol.isAromaticAtom(idx)) 0 else 1; // [1] -> 0 if 1 else OOV(1)
        const is_ring: u8 = if (ring_info.isAtomInRing(idx)) 0 else 1;
        const chi_code: u8 = switch (cip_info.atoms[i]) {
            .r => 0,
            .s => 1,
            .none => 2,
        };

        node_codes[i] = .{
            encodeRange(v_imp, 0, 13),
            encodeRange(v_tot, 0, 13),
            encodeU8(hyb, &tables.hybridization_list),
            encodeU8(@intCast(z), &tables.atom_list_z),
            encodeRange(tot_hs, 0, 9),
            is_arom,
            is_ring,
            chi_code,
            encodeU8(tables.period[zi], &tables.period_set),
            encodeRange(deg, 0, 13),
            encodeU8(tables.group[zi], &tables.group_set),
        };
    }

    var src_list: std.ArrayList(u32) = .empty;
    errdefer src_list.deinit(allocator);
    var dst_list: std.ArrayList(u32) = .empty;
    errdefer dst_list.deinit(allocator);
    var code_list: std.ArrayList([4]u8) = .empty;
    errdefer code_list.deinit(allocator);

    const n_bonds = mol.numBonds();
    for (0..n_bonds) |bi| {
        const b = mol.bonds.items[bi];
        const bt: u8 = switch (zchem.rdkit_props.bondType(mol, @intCast(bi))) {
            .single => 0,
            .double => 1,
            .triple => 2,
            .aromatic => 3,
            else => 4,
        };
        const st_code: u8 = switch (bond_stereo[bi]) {
            .none => 0,
            .any => 1,
            .z => 2,
            .e => 3,
            .cis => 4,
            .trans => 5,
            else => 8,
        };
        const code = [4]u8{
            if (conjugated[bi]) 0 else 1,
            if (ring_info.isBondInRing(@intCast(bi))) 0 else 1,
            bt,
            st_code,
        };
        // Symmetrized: both directions
        try src_list.append(allocator, b.begin);
        try dst_list.append(allocator, b.end);
        try code_list.append(allocator, code);
        try src_list.append(allocator, b.end);
        try dst_list.append(allocator, b.begin);
        try code_list.append(allocator, code);
    }

    if (stereo_augmentation) {
        // Stereo virtual edges (match monroe/model/featurizer.py:get_stereo_virtual_edges).
        const addVirtual = struct {
            fn f(
                alloc: Allocator,
                m: *const zchem.Mol,
                sl: *std.ArrayList(u32),
                dl: *std.ArrayList(u32),
                cl: *std.ArrayList([4]u8),
                u: u32,
                v: u32,
                stereo_code: u8,
                bidir: bool,
            ) !void {
                if (m.bondBetween(u, v) != null) return;
                // Deduplicate (u, v, stereo_code)
                for (sl.items, dl.items, cl.items) |su, dv, cc| {
                    if (su == u and dv == v and cc[2] == 4 and cc[3] == stereo_code) return;
                }
                const row = [4]u8{ 1, 1, 4, stereo_code };
                try sl.append(alloc, u);
                try dl.append(alloc, v);
                try cl.append(alloc, row);
                if (bidir) {
                    try sl.append(alloc, v);
                    try dl.append(alloc, u);
                    try cl.append(alloc, row);
                }
            }
        }.f;

        // E/Z virtual edges around double bonds
        for (0..n_bonds) |bi| {
            const b = mol.bonds.items[bi];
            if (b.is_aromatic or b.order != .double) continue;
            const st_v = bond_stereo[bi];
            if (st_v != .e and st_v != .z) continue;
            const sc: u8 = if (st_v == .z) 2 else 3;
            const inv: u8 = if (st_v == .z) 3 else 2;
            const sa = b.stereo_atoms;
            const idx3: u32 = sa[0];
            const idx4: u32 = sa[1];
            if (idx3 == idx4) continue;
            var idx5: ?u32 = null;
            for (mol.bondsOf(b.begin)) |nbi| {
                const nb = mol.neighbor(b.begin, nbi);
                if (nb != b.end and nb != idx3) {
                    idx5 = nb;
                    break;
                }
            }
            var idx6: ?u32 = null;
            for (mol.bondsOf(b.end)) |nbi| {
                const nb = mol.neighbor(b.end, nbi);
                if (nb != b.begin and nb != idx4) {
                    idx6 = nb;
                    break;
                }
            }
            try addVirtual(allocator, mol, &src_list, &dst_list, &code_list, idx3, idx4, sc, true);
            if (idx5) |n5| try addVirtual(allocator, mol, &src_list, &dst_list, &code_list, n5, idx4, inv, true);
            if (idx6) |n6| try addVirtual(allocator, mol, &src_list, &dst_list, &code_list, idx3, n6, inv, true);
            if (idx5) |n5| if (idx6) |n6| try addVirtual(allocator, mol, &src_list, &dst_list, &code_list, n5, n6, sc, true);
        }

        // R/S local orientation edges (chi_star=6, chi_circle=7)
        for (0..n_nodes) |i| {
            const lbl = cip_info.atoms[i];
            if (lbl != .r and lbl != .s) continue;
            const ibs = mol.bondsOf(@intCast(i));
            if (ibs.len < 4) continue;
            var sorted: [8]u32 = undefined;
            const cnt = @min(ibs.len, 8);
            for (0..cnt) |j| sorted[j] = mol.neighbor(@intCast(i), ibs[j]);
            // Sort descending by approximate CIP rank.
            for (0..cnt) |a_i| {
                for (a_i + 1..cnt) |b_i| {
                    if (atom_ranks[sorted[b_i]] > atom_ranks[sorted[a_i]]) {
                        const tmp = sorted[a_i];
                        sorted[a_i] = sorted[b_i];
                        sorted[b_i] = tmp;
                    }
                }
            }
            var a0 = sorted[0];
            const b0 = sorted[1];
            var c0 = sorted[2];
            if (lbl == .s) {
                const tmp = a0;
                a0 = c0;
                c0 = tmp;
            }
            const d0 = sorted[3];
            try addVirtual(allocator, mol, &src_list, &dst_list, &code_list, a0, d0, 6, true);
            try addVirtual(allocator, mol, &src_list, &dst_list, &code_list, b0, d0, 6, true);
            try addVirtual(allocator, mol, &src_list, &dst_list, &code_list, c0, d0, 6, true);
            try addVirtual(allocator, mol, &src_list, &dst_list, &code_list, b0, a0, 7, false);
            try addVirtual(allocator, mol, &src_list, &dst_list, &code_list, c0, b0, 7, false);
            try addVirtual(allocator, mol, &src_list, &dst_list, &code_list, a0, c0, 7, false);
        }
    }

    return .{
        .n_nodes = n_nodes,
        .node_codes = node_codes,
        .node_float = node_float,
        .pos = pos,
        .edge_src = try src_list.toOwnedSlice(allocator),
        .edge_dst = try dst_list.toOwnedSlice(allocator),
        .edge_codes = try code_list.toOwnedSlice(allocator),
    };
}

fn computeApproxCipRanks(mol: *const zchem.Mol, ranks: []u64) void {
    const n = mol.numAtoms();
    for (0..n) |i| {
        const a = mol.atoms.items[i];
        var h: u64 = (@as(u64, a.atomic_num) << 40) | (@as(u64, a.isotope) << 32);
        var max1: u64 = 0;
        var sum1: u64 = 0;
        for (mol.bondsOf(@intCast(i))) |bi| {
            const nb = mol.neighbor(@intCast(i), bi);
            const z: u64 = mol.atoms.items[nb].atomic_num;
            if (z > max1) max1 = z;
            sum1 += z;
        }
        h |= (max1 << 16) | (sum1 & 0xFFFF);
        ranks[i] = h;
    }
}

const BnParams = struct {
    w: []f32,
    b: []f32,
    rm: []f32,
    rv: []f32,

    fn deinit(self: *BnParams, allocator: Allocator) void {
        allocator.free(self.w);
        allocator.free(self.b);
        allocator.free(self.rm);
        allocator.free(self.rv);
    }
};

const GritLayer = struct {
    q_w: []f32,
    q_b: []f32,
    k_w: []f32,
    k_b: []f32,
    v_w: []f32,
    v_b: []f32,
    e_w: []f32, // [2*d, d]
    e_b: []f32, // [2*d]
    aw: []f32, // [head_dim, heads]
    verow: []f32, // [head_dim, heads, head_dim]
    o_h_w: []f32,
    o_h_b: []f32,
    o_e_w: []f32,
    o_e_b: []f32,
    deg_coef: []f32, // [d, 2]
    bn1_h: BnParams,
    bn1_e: BnParams,
    bn2_h: BnParams,
    ffn1_w: []f32,
    ffn1_b: []f32,
    ffn2_w: []f32,
    ffn2_b: []f32,

    fn deinit(self: *GritLayer, allocator: Allocator) void {
        allocator.free(self.q_w);
        allocator.free(self.q_b);
        allocator.free(self.k_w);
        allocator.free(self.k_b);
        allocator.free(self.v_w);
        allocator.free(self.v_b);
        allocator.free(self.e_w);
        allocator.free(self.e_b);
        allocator.free(self.aw);
        allocator.free(self.verow);
        allocator.free(self.o_h_w);
        allocator.free(self.o_h_b);
        allocator.free(self.o_e_w);
        allocator.free(self.o_e_b);
        allocator.free(self.deg_coef);
        self.bn1_h.deinit(allocator);
        self.bn1_e.deinit(allocator);
        allocator.free(self.ffn1_w);
        allocator.free(self.ffn1_b);
        allocator.free(self.ffn2_w);
        allocator.free(self.ffn2_b);
    }
};

pub const Monroe = struct {
    allocator: Allocator,
    hidden_dim: usize,
    num_layers: usize,
    num_heads: usize,
    head_dim: usize,
    emb_dim: usize,
    walk_len: usize,
    rbf_dim: usize,
    use_stereo_edges: bool,
    zero_vn_edge_rbf: bool,
    clamp: f32,
    bn_eps: f32,

    missing_fill: []f32, // [3]
    edge_rbf_centers: []f32, // [rbf_dim]
    edge_rbf_gamma: f32,
    node_rbf_centers: []f32, // [8, rbf_dim]
    node_rbf_gammas: []f32, // [8]

    node_oh: [11][]f32,
    node_oh_n: [11]usize,
    edge_oh: [4][]f32,
    edge_oh_n: [4]usize,

    node_proj_w: []f32,
    node_proj_b: []f32,
    edge_proj_w: []f32,
    edge_proj_b: []f32,
    rwpe_bias_w: []f32, // [heads, walk_len]

    layers: []GritLayer,

    pool_gate_w: []f32, // [heads, d]
    pool_gate_b: []f32, // [heads]
    pool_val_w: []f32, // [d, d]

    pub fn load(allocator: Allocator, path: []const u8) !Monroe {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();

        const hidden_dim = try parseMetaUsize(&store, "hidden_dim", 720);
        const num_layers = try parseMetaUsize(&store, "num_layers", 10);
        const num_heads = try parseMetaUsize(&store, "num_heads", 10);
        const emb_dim = try parseMetaUsize(&store, "emb_dim", 128);
        const walk_len = try parseMetaUsize(&store, "walk_len", 16);
        const rbf_dim = try parseMetaUsize(&store, "rbf_dim", 32);
        const use_stereo = std.mem.eql(u8, store.getMeta("use_stereo_edges") orelse "true", "true");
        const zero_vn_rbf = std.mem.eql(u8, store.getMeta("zero_vn_edge_rbf") orelse "false", "true");
        const clamp: f32 = if (store.getMeta("clamp")) |s| try std.fmt.parseFloat(f32, s) else 5.0;
        const bn_eps: f32 = if (store.getMeta("bn_eps")) |s| try std.fmt.parseFloat(f32, s) else 1e-5;

        var key_buf: [128]u8 = undefined;
        var node_oh: [11][]f32 = undefined;
        var node_oh_n: [11]usize = undefined;
        for (node_feat_keys, 0..) |k, idx| {
            const name = try std.fmt.bufPrint(&key_buf, "encoder.node_oh.{s}.weight", .{k});
            const info = store.get(name) orelse return error.MissingTensor;
            node_oh_n[idx] = info.shape[0];
            node_oh[idx] = try store.allocF32(allocator, name);
        }
        var edge_oh: [4][]f32 = undefined;
        var edge_oh_n: [4]usize = undefined;
        for (edge_feat_keys, 0..) |k, idx| {
            const name = try std.fmt.bufPrint(&key_buf, "encoder.edge_oh.{s}.weight", .{k});
            const info = store.get(name) orelse return error.MissingTensor;
            edge_oh_n[idx] = info.shape[0];
            edge_oh[idx] = try store.allocF32(allocator, name);
        }

        const edge_gamma_arr = try store.allocF32(allocator, "encoder.edge_rbf.gamma");
        defer allocator.free(edge_gamma_arr);

        const layers = try allocator.alloc(GritLayer, num_layers);
        errdefer allocator.free(layers);
        var loaded_layers: usize = 0;
        errdefer {
            for (layers[0..loaded_layers]) |*l| l.deinit(allocator);
        }
        for (0..num_layers) |li| {
            layers[li] = .{
                .q_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.attention.Q.weight", .{li})),
                .q_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.attention.Q.bias", .{li})),
                .k_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.attention.K.weight", .{li})),
                .k_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.attention.K.bias", .{li})),
                .v_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.attention.V.weight", .{li})),
                .v_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.attention.V.bias", .{li})),
                .e_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.attention.E.weight", .{li})),
                .e_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.attention.E.bias", .{li})),
                .aw = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.attention.Aw", .{li})),
                .verow = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.attention.VeRow", .{li})),
                .o_h_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.O_h.weight", .{li})),
                .o_h_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.O_h.bias", .{li})),
                .o_e_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.O_e.weight", .{li})),
                .o_e_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.O_e.bias", .{li})),
                .deg_coef = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.deg_coef", .{li})),
                .bn1_h = try loadBn(allocator, &store, li, "batch_norm1_h"),
                .bn1_e = try loadBn(allocator, &store, li, "batch_norm1_e"),
                .bn2_h = try loadBn(allocator, &store, li, "batch_norm2_h"),
                .ffn1_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.FFN_h_layer1.weight", .{li})),
                .ffn1_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.FFN_h_layer1.bias", .{li})),
                .ffn2_w = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.FFN_h_layer2.weight", .{li})),
                .ffn2_b = try store.allocF32(allocator, try std.fmt.bufPrint(&key_buf, "encoder.grit_layers.{d}.FFN_h_layer2.bias", .{li})),
            };
            loaded_layers += 1;
        }

        return .{
            .allocator = allocator,
            .hidden_dim = hidden_dim,
            .num_layers = num_layers,
            .num_heads = num_heads,
            .head_dim = hidden_dim / num_heads,
            .emb_dim = emb_dim,
            .walk_len = walk_len,
            .rbf_dim = rbf_dim,
            .use_stereo_edges = use_stereo,
            .zero_vn_edge_rbf = zero_vn_rbf,
            .clamp = clamp,
            .bn_eps = bn_eps,
            .missing_fill = try store.allocF32(allocator, "encoder.missing_fill"),
            .edge_rbf_centers = try store.allocF32(allocator, "encoder.edge_rbf.centers"),
            .edge_rbf_gamma = edge_gamma_arr[0],
            .node_rbf_centers = try store.allocF32(allocator, "encoder.node_float_rbf.centers"),
            .node_rbf_gammas = try store.allocF32(allocator, "encoder.node_float_rbf.gammas"),
            .node_oh = node_oh,
            .node_oh_n = node_oh_n,
            .edge_oh = edge_oh,
            .edge_oh_n = edge_oh_n,
            .node_proj_w = try store.allocF32(allocator, "encoder.node_proj.weight"),
            .node_proj_b = try store.allocF32(allocator, "encoder.node_proj.bias"),
            .edge_proj_w = try store.allocF32(allocator, "encoder.edge_proj.weight"),
            .edge_proj_b = try store.allocF32(allocator, "encoder.edge_proj.bias"),
            .rwpe_bias_w = try store.allocF32(allocator, "encoder.rwpe_attn_bias.weight"),
            .layers = layers,
            .pool_gate_w = try store.allocF32(allocator, "encoder.pooling.gate.weight"),
            .pool_gate_b = try store.allocF32(allocator, "encoder.pooling.gate.bias"),
            .pool_val_w = try store.allocF32(allocator, "encoder.pooling.value_proj.weight"),
        };
    }

    fn loadBn(allocator: Allocator, store: *const st.Store, li: usize, bn_name: []const u8) !BnParams {
        var buf: [128]u8 = undefined;
        return .{
            .w = try store.allocF32(allocator, try std.fmt.bufPrint(&buf, "encoder.grit_layers.{d}.{s}.weight", .{ li, bn_name })),
            .b = try store.allocF32(allocator, try std.fmt.bufPrint(&buf, "encoder.grit_layers.{d}.{s}.bias", .{ li, bn_name })),
            .rm = try store.allocF32(allocator, try std.fmt.bufPrint(&buf, "encoder.grit_layers.{d}.{s}.running_mean", .{ li, bn_name })),
            .rv = try store.allocF32(allocator, try std.fmt.bufPrint(&buf, "encoder.grit_layers.{d}.{s}.running_var", .{ li, bn_name })),
        };
    }

    pub fn deinit(self: *Monroe) void {
        self.allocator.free(self.missing_fill);
        self.allocator.free(self.edge_rbf_centers);
        self.allocator.free(self.node_rbf_centers);
        self.allocator.free(self.node_rbf_gammas);
        for (self.node_oh) |x| self.allocator.free(x);
        for (self.edge_oh) |x| self.allocator.free(x);
        self.allocator.free(self.node_proj_w);
        self.allocator.free(self.node_proj_b);
        self.allocator.free(self.edge_proj_w);
        self.allocator.free(self.edge_proj_b);
        self.allocator.free(self.rwpe_bias_w);
        for (self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.allocator.free(self.pool_gate_w);
        self.allocator.free(self.pool_gate_b);
        self.allocator.free(self.pool_val_w);
        self.* = undefined;
    }

    /// Encode a batch of `GraphInput`s into `out` (`[graphs.len, hidden_dim]`).
    /// On Metal, builds a single super-graph with CSR incoming edges and executes
    /// ALL 10 GRIT layers + BatchNorm1d + gated attention pooling in one `MTLCommandBuffer`.
    pub fn encodeGraphsBatch(
        self: *const Monroe,
        eng: *ops.Engine,
        allocator: Allocator,
        graphs: []const GraphInput,
        out: []f32,
    ) !void {
        const n_mols = graphs.len;
        if (n_mols == 0) return;
        const d = self.hidden_dim;
        if (eng.metal_ctx) |*mctx| {
            return self.encodeGraphsBatchMetal(mctx, allocator, graphs, out);
        }
        for (graphs, 0..) |*g, mi| {
            try self.encodeGraph(eng, allocator, g, out[mi * d ..][0..d]);
        }
    }

    const BuiltGraph = struct {
        n_tot: usize,
        e_tot: usize,
        log_deg: []f32,
        rrwp_edge: []f32,
        edge_src: []u32,
        edge_dst: []u32,
        x_cat: []f32,
        e_cat: []f32,

        fn deinit(self: *BuiltGraph, a: Allocator) void {
            a.free(self.log_deg);
            a.free(self.rrwp_edge);
            a.free(self.edge_src);
            a.free(self.edge_dst);
            a.free(self.x_cat);
            a.free(self.e_cat);
        }
    };

    fn buildInputs(self: *const Monroe, allocator: Allocator, g: *const GraphInput) !BuiltGraph {
        const n_real = g.n_nodes;
        const e_real = g.edge_src.len;
        const n_tot = n_real + 1;
        const e_tot = e_real + 2 * n_real;
        const emb_d = self.emb_dim;
        const wl = self.walk_len;
        const rbf_d = self.rbf_dim;

        const adj = try allocator.alloc(f32, n_real * n_real);
        defer allocator.free(adj);
        @memset(adj, 0.0);
        for (0..n_real) |i| adj[i * n_real + i] = 1.0;
        for (0..e_real) |ei| {
            if (g.edge_codes[ei][2] == 4) continue;
            const u = g.edge_src[ei];
            const v = g.edge_dst[ei];
            adj[u * n_real + v] = 1.0;
            adj[v * n_real + u] = 1.0;
        }
        const log_deg = try allocator.alloc(f32, n_tot);
        errdefer allocator.free(log_deg);
        const trans = try allocator.alloc(f32, n_real * n_real);
        defer allocator.free(trans);
        for (0..n_real) |i| {
            var deg: f32 = 0.0;
            for (0..n_real) |j| deg += adj[i * n_real + j];
            log_deg[i] = @log(deg + 1.0);
            const inv = 1.0 / deg;
            for (0..n_real) |j| trans[i * n_real + j] = adj[i * n_real + j] * inv;
        }
        log_deg[n_real] = 0.0;

        const rrwp_node = try allocator.alloc(f32, n_tot * wl);
        defer allocator.free(rrwp_node);
        @memset(rrwp_node, 0.0);
        const rrwp_edge = try allocator.alloc(f32, e_tot * wl);
        errdefer allocator.free(rrwp_edge);
        @memset(rrwp_edge, 0.0);

        const cur = try allocator.alloc(f32, n_real * n_real);
        defer allocator.free(cur);
        const nxt = try allocator.alloc(f32, n_real * n_real);
        defer allocator.free(nxt);
        @memcpy(cur, trans);
        for (0..wl) |w| {
            for (0..n_real) |i| rrwp_node[i * wl + w] = cur[i * n_real + i];
            for (0..e_real) |ei| {
                const u = g.edge_src[ei];
                const v = g.edge_dst[ei];
                rrwp_edge[ei * wl + w] = 0.5 * (cur[u * n_real + v] + cur[v * n_real + u]);
            }
            if (w + 1 < wl) {
                for (0..n_real) |i| {
                    for (0..n_real) |j| {
                        var acc: f32 = 0.0;
                        for (0..n_real) |kk| acc = @mulAdd(f32, cur[i * n_real + kk], trans[kk * n_real + j], acc);
                        nxt[i * n_real + j] = acc;
                    }
                }
                @memcpy(cur, nxt);
            }
        }

        const edge_src = try allocator.alloc(u32, e_tot);
        errdefer allocator.free(edge_src);
        const edge_dst = try allocator.alloc(u32, e_tot);
        errdefer allocator.free(edge_dst);
        @memcpy(edge_src[0..e_real], g.edge_src);
        @memcpy(edge_dst[0..e_real], g.edge_dst);
        for (0..n_real) |i| {
            edge_src[e_real + i] = @intCast(i);
            edge_dst[e_real + i] = @intCast(n_real);
            edge_src[e_real + n_real + i] = @intCast(n_real);
            edge_dst[e_real + n_real + i] = @intCast(i);
        }

        const node_in_dim = emb_d + 8 * rbf_d + wl;
        const x_cat = try allocator.alloc(f32, n_tot * node_in_dim);
        errdefer allocator.free(x_cat);
        @memset(x_cat, 0.0);
        const missing_cols = [_]usize{ 1, 2, 4 };
        for (0..n_real) |i| {
            const row = x_cat[i * node_in_dim ..][0..node_in_dim];
            for (0..11) |fi| {
                const code = @as(usize, g.node_codes[i][fi]);
                ops.addInplace(row[0..emb_d], self.node_oh[fi][code * emb_d ..][0..emb_d]);
            }
            var nf = g.node_float[i];
            for (missing_cols, 0..) |col, mi| {
                if (nf[col] == 0.0) nf[col] = self.missing_fill[mi];
            }
            for (0..8) |fi| {
                const val = nf[fi];
                const gamma = self.node_rbf_gammas[fi];
                const centers = self.node_rbf_centers[fi * rbf_d ..][0..rbf_d];
                const dst = row[emb_d + fi * rbf_d ..][0..rbf_d];
                for (0..rbf_d) |r| {
                    const diff = val - centers[r];
                    dst[r] = @exp(-gamma * diff * diff);
                }
            }
            @memcpy(row[emb_d + 8 * rbf_d ..][0..wl], rrwp_node[i * wl ..][0..wl]);
        }
        {
            const vn_row = x_cat[n_real * node_in_dim ..][0..node_in_dim];
            for (0..11) |fi| {
                const oov = self.node_oh_n[fi] - 1;
                ops.addInplace(vn_row[0..emb_d], self.node_oh[fi][oov * emb_d ..][0..emb_d]);
            }
        }

        const edge_in_dim = emb_d + rbf_d + wl;
        const e_cat = try allocator.alloc(f32, e_tot * edge_in_dim);
        errdefer allocator.free(e_cat);
        @memset(e_cat, 0.0);
        for (0..e_tot) |ei| {
            const row = e_cat[ei * edge_in_dim ..][0..edge_in_dim];
            if (ei < e_real) {
                for (0..4) |fi| {
                    const code = @as(usize, g.edge_codes[ei][fi]);
                    ops.addInplace(row[0..emb_d], self.edge_oh[fi][code * emb_d ..][0..emb_d]);
                }
            } else {
                for (0..4) |fi| {
                    const oov = self.edge_oh_n[fi] - 1;
                    ops.addInplace(row[0..emb_d], self.edge_oh[fi][oov * emb_d ..][0..emb_d]);
                }
            }
            if (!(self.zero_vn_edge_rbf and ei >= e_real)) {
                const su = edge_src[ei];
                const dv = edge_dst[ei];
                const pu: [3]f32 = if (su < n_real) g.pos[su] else .{ 0, 0, 0 };
                const pv: [3]f32 = if (dv < n_real) g.pos[dv] else .{ 0, 0, 0 };
                const dx = pu[0] - pv[0];
                const dy = pu[1] - pv[1];
                const dz = pu[2] - pv[2];
                const dist = @sqrt(dx * dx + dy * dy + dz * dz);
                const dst = row[emb_d .. emb_d + rbf_d];
                for (0..rbf_d) |r| {
                    const diff = dist - self.edge_rbf_centers[r];
                    dst[r] = @exp(-self.edge_rbf_gamma * diff * diff);
                }
            }
            @memcpy(row[emb_d + rbf_d ..][0..wl], rrwp_edge[ei * wl ..][0..wl]);
        }

        return .{
            .n_tot = n_tot,
            .e_tot = e_tot,
            .log_deg = log_deg,
            .rrwp_edge = rrwp_edge,
            .edge_src = edge_src,
            .edge_dst = edge_dst,
            .x_cat = x_cat,
            .e_cat = e_cat,
        };
    }

    fn encodeGraphsBatchMetal(
        self: *const Monroe,
        mctx: *ops.metal.Context,
        allocator: Allocator,
        graphs: []const GraphInput,
        out: []f32,
    ) !void {
        const n_mols = graphs.len;
        const d = self.hidden_dim;
        const nh = self.num_heads;
        const hd = self.head_dim;
        const emb_d = self.emb_dim;
        const wl = self.walk_len;
        const rbf_d = self.rbf_dim;
        const node_in_dim = emb_d + 8 * rbf_d + wl;
        const edge_in_dim = emb_d + rbf_d + wl;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

        const offsets = try allocator.alloc(u32, n_mols + 1);
        defer allocator.free(offsets);
        offsets[0] = 0;

        var x_cat_all: std.ArrayList(f32) = .empty;
        defer x_cat_all.deinit(allocator);
        var e_cat_all: std.ArrayList(f32) = .empty;
        defer e_cat_all.deinit(allocator);
        var rrwp_all: std.ArrayList(f32) = .empty;
        defer rrwp_all.deinit(allocator);
        var log_deg_all: std.ArrayList(f32) = .empty;
        defer log_deg_all.deinit(allocator);
        var edge_src_all: std.ArrayList(u32) = .empty;
        defer edge_src_all.deinit(allocator);
        var edge_dst_all: std.ArrayList(u32) = .empty;
        defer edge_dst_all.deinit(allocator);

        for (graphs, 0..) |*g, mi| {
            var bg = try self.buildInputs(allocator, g);
            defer bg.deinit(allocator);
            const n_off: u32 = @intCast(log_deg_all.items.len);
            try x_cat_all.appendSlice(allocator, bg.x_cat);
            try e_cat_all.appendSlice(allocator, bg.e_cat);
            try rrwp_all.appendSlice(allocator, bg.rrwp_edge);
            try log_deg_all.appendSlice(allocator, bg.log_deg);
            for (bg.edge_src) |s| try edge_src_all.append(allocator, s + n_off);
            for (bg.edge_dst) |dst| try edge_dst_all.append(allocator, dst + n_off);
            offsets[mi + 1] = @intCast(log_deg_all.items.len);
        }

        const n_tot = log_deg_all.items.len;
        const e_tot = edge_src_all.items.len;

        // Build CSR incoming-edge index per destination node (deterministic, zero-atomic!)
        const counts = try allocator.alloc(u32, n_tot);
        defer allocator.free(counts);
        @memset(counts, 0);
        for (edge_dst_all.items) |dv| counts[dv] += 1;

        const in_row_ptr = try allocator.alloc(u32, n_tot + 1);
        defer allocator.free(in_row_ptr);
        in_row_ptr[0] = 0;
        for (0..n_tot) |ni| in_row_ptr[ni + 1] = in_row_ptr[ni] + counts[ni];

        const cursor = try allocator.alloc(u32, n_tot);
        defer allocator.free(cursor);
        @memcpy(cursor, in_row_ptr[0..n_tot]);
        const in_edge_ids = try allocator.alloc(u32, e_tot);
        defer allocator.free(in_edge_ids);
        for (edge_dst_all.items, 0..) |dv, ei| {
            in_edge_ids[cursor[dv]] = @intCast(ei);
            cursor[dv] += 1;
        }

        // Single MTLCommandBuffer for ALL molecules and ALL 10 GRIT layers!
        var batch = try mctx.beginBatch();
        defer batch.deinit();

        const b_x_cat = try batch.uploadF32(x_cat_all.items);
        const b_e_cat = try batch.uploadF32(e_cat_all.items);
        const b_rrwp = try batch.uploadF32(rrwp_all.items);
        const b_log_deg = try batch.uploadF32(log_deg_all.items);
        const b_edge_src = try batch.uploadU32(edge_src_all.items);
        const b_edge_dst = try batch.uploadU32(edge_dst_all.items);
        const b_in_ptr = try batch.uploadU32(in_row_ptr);
        const b_in_eids = try batch.uploadU32(in_edge_ids);
        const b_offs = try batch.uploadU32(offsets);

        const b_x = try batch.scratchF32(n_tot * d);
        const b_e = try batch.scratchF32(e_tot * d);
        const b_rwpe_bias = try batch.scratchF32(e_tot * nh);
        const b_q = try batch.scratchF32(n_tot * d);
        const b_k = try batch.scratchF32(n_tot * d);
        const b_v = try batch.scratchF32(n_tot * d);
        const b_e_proj = try batch.scratchF32(e_tot * 2 * d);
        const b_w_e = try batch.scratchF32(e_tot * d);
        const b_logits = try batch.scratchF32(e_tot * nh);
        const b_w_v = try batch.scratchF32(n_tot * d);
        const b_h_tmp = try batch.scratchF32(n_tot * d);
        const b_e_tmp = try batch.scratchF32(e_tot * d);
        const b_ffn_h = try batch.scratchF32(n_tot * 2 * d);

        try batch.linearW(b_x_cat, self.node_proj_w, self.node_proj_b, b_x, n_tot, d, node_in_dim, false);
        try batch.linearW(b_e_cat, self.edge_proj_w, self.edge_proj_b, b_e, e_tot, d, edge_in_dim, false);
        try batch.linearW(b_rrwp, self.rwpe_bias_w, null, b_rwpe_bias, e_tot, nh, wl, false);

        for (self.layers) |l| {
            try batch.linearW(b_x, l.q_w, l.q_b, b_q, n_tot, d, d, false);
            try batch.linearW(b_x, l.k_w, l.k_b, b_k, n_tot, d, d, false);
            try batch.linearW(b_x, l.v_w, l.v_b, b_v, n_tot, d, d, false);
            try batch.linearW(b_e, l.e_w, l.e_b, b_e_proj, e_tot, 2 * d, d, false);

            const b_aw = try batch.weight(l.aw);
            const b_verow = try batch.weight(l.verow);
            const b_deg = try batch.weight(l.deg_coef);
            batch.gritEdgeScore(b_k, b_q, b_e_proj, b_aw, b_rwpe_bias, b_edge_src, b_edge_dst, b_w_e, b_logits, e_tot, nh, hd, scale, self.clamp);
            batch.gritAggCsr(b_logits, b_v, b_w_e, b_verow, b_deg, b_log_deg, b_in_ptr, b_in_eids, b_edge_src, b_w_v, n_tot, nh, hd);

            try batch.linearW(b_w_v, l.o_h_w, l.o_h_b, b_h_tmp, n_tot, d, d, false);
            batch.addInplace(b_x, b_h_tmp, n_tot * d);
            batch.batchNormInfer(b_x, try batch.weight(l.bn1_h.w), try batch.weight(l.bn1_h.b), try batch.weight(l.bn1_h.rm), try batch.weight(l.bn1_h.rv), n_tot, d, self.bn_eps);

            try batch.linearW(b_w_e, l.o_e_w, l.o_e_b, b_e_tmp, e_tot, d, d, false);
            batch.addInplace(b_e, b_e_tmp, e_tot * d);
            batch.batchNormInfer(b_e, try batch.weight(l.bn1_e.w), try batch.weight(l.bn1_e.b), try batch.weight(l.bn1_e.rm), try batch.weight(l.bn1_e.rv), e_tot, d, self.bn_eps);

            try batch.linearW(b_x, l.ffn1_w, l.ffn1_b, b_ffn_h, n_tot, 2 * d, d, false);
            batch.relu(b_ffn_h, n_tot * 2 * d);
            try batch.linearW(b_ffn_h, l.ffn2_w, l.ffn2_b, b_h_tmp, n_tot, d, 2 * d, false);
            batch.addInplace(b_x, b_h_tmp, n_tot * d);
            batch.batchNormInfer(b_x, try batch.weight(l.bn2_h.w), try batch.weight(l.bn2_h.b), try batch.weight(l.bn2_h.rm), try batch.weight(l.bn2_h.rv), n_tot, d, self.bn_eps);
        }

        const b_gate = try batch.scratchF32(n_tot * nh);
        const b_val = try batch.scratchF32(n_tot * d);
        const b_out = try batch.scratchF32(n_mols * d);
        try batch.linearW(b_x, self.pool_gate_w, self.pool_gate_b, b_gate, n_tot, nh, d, false);
        try batch.linearW(b_x, self.pool_val_w, null, b_val, n_tot, d, d, false);
        batch.gritPoolBatch(b_gate, b_val, b_offs, b_out, n_mols, nh, hd);

        try batch.commitAndWait();
        @memcpy(out[0 .. n_mols * d], b_out.slice(f32)[0 .. n_mols * d]);
    }

    /// Encode a pre-built `GraphInput` (real nodes & edges before virtual node addition).
    pub fn encodeGraph(
        self: *const Monroe,
        eng: *ops.Engine,
        allocator: Allocator,
        g: *const GraphInput,
        out: []f32,
    ) !void {
        if (out.len != self.hidden_dim) return error.InvalidDim;
        if (eng.metal_ctx) |*mctx| {
            const arr = [_]GraphInput{g.*};
            return self.encodeGraphsBatchMetal(mctx, allocator, &arr, out);
        }
        const n_real = g.n_nodes;
        const e_real = g.edge_src.len;
        const n_tot = n_real + 1; // +1 virtual node
        const e_tot = e_real + 2 * n_real; // +2*n_real VN edges (fwd + rev)
        const d = self.hidden_dim;
        const nh = self.num_heads;
        const hd = self.head_dim;
        const emb_d = self.emb_dim;
        const wl = self.walk_len;
        const rbf_d = self.rbf_dim;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

        // 1. Compute RRWP from real bonds only (bond_type != 4).
        const adj = try allocator.alloc(f32, n_real * n_real);
        defer allocator.free(adj);
        @memset(adj, 0.0);
        for (0..n_real) |i| adj[i * n_real + i] = 1.0;
        for (0..e_real) |ei| {
            if (g.edge_codes[ei][2] == 4) continue; // skip stereo virtual edges
            const u = g.edge_src[ei];
            const v = g.edge_dst[ei];
            adj[u * n_real + v] = 1.0;
            adj[v * n_real + u] = 1.0;
        }
        const log_deg = try allocator.alloc(f32, n_tot);
        defer allocator.free(log_deg);
        const trans = try allocator.alloc(f32, n_real * n_real);
        defer allocator.free(trans);
        for (0..n_real) |i| {
            var deg: f32 = 0.0;
            for (0..n_real) |j| deg += adj[i * n_real + j];
            log_deg[i] = @log(deg + 1.0);
            const inv = 1.0 / deg;
            for (0..n_real) |j| trans[i * n_real + j] = adj[i * n_real + j] * inv;
        }
        log_deg[n_real] = 0.0; // VN log_deg = 0

        const rrwp_node = try allocator.alloc(f32, n_tot * wl);
        defer allocator.free(rrwp_node);
        @memset(rrwp_node, 0.0);
        const rrwp_edge = try allocator.alloc(f32, e_tot * wl);
        defer allocator.free(rrwp_edge);
        @memset(rrwp_edge, 0.0);

        const cur = try allocator.alloc(f32, n_real * n_real);
        defer allocator.free(cur);
        const nxt = try allocator.alloc(f32, n_real * n_real);
        defer allocator.free(nxt);
        @memcpy(cur, trans);
        for (0..wl) |w| {
            for (0..n_real) |i| rrwp_node[i * wl + w] = cur[i * n_real + i];
            for (0..e_real) |ei| {
                const u = g.edge_src[ei];
                const v = g.edge_dst[ei];
                rrwp_edge[ei * wl + w] = 0.5 * (cur[u * n_real + v] + cur[v * n_real + u]);
            }
            if (w + 1 < wl) {
                // nxt = cur @ trans
                for (0..n_real) |i| {
                    for (0..n_real) |j| {
                        var acc: f32 = 0.0;
                        for (0..n_real) |kk| acc = @mulAdd(f32, cur[i * n_real + kk], trans[kk * n_real + j], acc);
                        nxt[i * n_real + j] = acc;
                    }
                }
                @memcpy(cur, nxt);
            }
        }

        // 2. Build full edge_index & codes (real + VN fwd + VN rev).
        const edge_src = try allocator.alloc(u32, e_tot);
        defer allocator.free(edge_src);
        const edge_dst = try allocator.alloc(u32, e_tot);
        defer allocator.free(edge_dst);
        @memcpy(edge_src[0..e_real], g.edge_src);
        @memcpy(edge_dst[0..e_real], g.edge_dst);
        for (0..n_real) |i| {
            edge_src[e_real + i] = @intCast(i);
            edge_dst[e_real + i] = @intCast(n_real);
            edge_src[e_real + n_real + i] = @intCast(n_real);
            edge_dst[e_real + n_real + i] = @intCast(i);
        }

        // 3. Initial node features x_cat [n_tot, emb_d + 8*rbf_d + wl]
        const node_in_dim = emb_d + 8 * rbf_d + wl;
        const x_cat = try allocator.alloc(f32, n_tot * node_in_dim);
        defer allocator.free(x_cat);
        @memset(x_cat, 0.0);
        const missing_cols = [_]usize{ 1, 2, 4 };
        for (0..n_real) |i| {
            const row = x_cat[i * node_in_dim ..][0..node_in_dim];
            // sum node_oh embeddings
            for (0..11) |fi| {
                const code = @as(usize, g.node_codes[i][fi]);
                ops.addInplace(row[0..emb_d], self.node_oh[fi][code * emb_d ..][0..emb_d]);
            }
            // node_float with missing_fill -> PerFeatureRBF
            var nf = g.node_float[i];
            for (missing_cols, 0..) |col, mi| {
                if (nf[col] == 0.0) nf[col] = self.missing_fill[mi];
            }
            for (0..8) |fi| {
                const val = nf[fi];
                const gamma = self.node_rbf_gammas[fi];
                const centers = self.node_rbf_centers[fi * rbf_d ..][0..rbf_d];
                const dst = row[emb_d + fi * rbf_d ..][0..rbf_d];
                for (0..rbf_d) |r| {
                    const diff = val - centers[r];
                    dst[r] = @exp(-gamma * diff * diff);
                }
            }
            @memcpy(row[emb_d + 8 * rbf_d ..][0..wl], rrwp_node[i * wl ..][0..wl]);
        }
        // Virtual node: OOV codes, zero float RBF, zero RRWP.
        {
            const vn_row = x_cat[n_real * node_in_dim ..][0..node_in_dim];
            for (0..11) |fi| {
                const oov = self.node_oh_n[fi] - 1;
                ops.addInplace(vn_row[0..emb_d], self.node_oh[fi][oov * emb_d ..][0..emb_d]);
            }
        }

        // 4. Initial edge features e_cat [e_tot, emb_d + rbf_d + wl]
        const edge_in_dim = emb_d + rbf_d + wl;
        const e_cat = try allocator.alloc(f32, e_tot * edge_in_dim);
        defer allocator.free(e_cat);
        @memset(e_cat, 0.0);
        for (0..e_tot) |ei| {
            const row = e_cat[ei * edge_in_dim ..][0..edge_in_dim];
            if (ei < e_real) {
                for (0..4) |fi| {
                    const code = @as(usize, g.edge_codes[ei][fi]);
                    ops.addInplace(row[0..emb_d], self.edge_oh[fi][code * emb_d ..][0..emb_d]);
                }
            } else {
                for (0..4) |fi| {
                    const oov = self.edge_oh_n[fi] - 1;
                    ops.addInplace(row[0..emb_d], self.edge_oh[fi][oov * emb_d ..][0..emb_d]);
                }
            }
            if (!(self.zero_vn_edge_rbf and ei >= e_real)) {
                const su = edge_src[ei];
                const dv = edge_dst[ei];
                const pu: [3]f32 = if (su < n_real) g.pos[su] else .{ 0, 0, 0 };
                const pv: [3]f32 = if (dv < n_real) g.pos[dv] else .{ 0, 0, 0 };
                const dx = pu[0] - pv[0];
                const dy = pu[1] - pv[1];
                const dz = pu[2] - pv[2];
                const dist = @sqrt(dx * dx + dy * dy + dz * dz);
                const dst = row[emb_d .. emb_d + rbf_d];
                for (0..rbf_d) |r| {
                    const diff = dist - self.edge_rbf_centers[r];
                    dst[r] = @exp(-self.edge_rbf_gamma * diff * diff);
                }
            }
            @memcpy(row[emb_d + rbf_d ..][0..wl], rrwp_edge[ei * wl ..][0..wl]);
        }

        const x = try allocator.alloc(f32, n_tot * d);
        defer allocator.free(x);
        const e = try allocator.alloc(f32, e_tot * d);
        defer allocator.free(e);
        try eng.linear(x_cat, self.node_proj_w, self.node_proj_b, x, n_tot, d, node_in_dim, false);
        try eng.linear(e_cat, self.edge_proj_w, self.edge_proj_b, e, e_tot, d, edge_in_dim, false);

        const rwpe_bias = try allocator.alloc(f32, e_tot * nh);
        defer allocator.free(rwpe_bias);
        try eng.linear(rrwp_edge, self.rwpe_bias_w, null, rwpe_bias, e_tot, nh, wl, false);

        // Scratch buffers for GRIT layers
        const q_h = try allocator.alloc(f32, n_tot * d);
        defer allocator.free(q_h);
        const k_h = try allocator.alloc(f32, n_tot * d);
        defer allocator.free(k_h);
        const v_h = try allocator.alloc(f32, n_tot * d);
        defer allocator.free(v_h);
        const e_proj = try allocator.alloc(f32, e_tot * 2 * d);
        defer allocator.free(e_proj);
        const w_e = try allocator.alloc(f32, e_tot * d);
        defer allocator.free(w_e);
        const logits = try allocator.alloc(f32, e_tot * nh);
        defer allocator.free(logits);
        const alpha = try allocator.alloc(f32, e_tot * nh);
        defer allocator.free(alpha);
        const w_v = try allocator.alloc(f32, n_tot * d);
        defer allocator.free(w_v);
        const row_v = try allocator.alloc(f32, n_tot * d);
        defer allocator.free(row_v);
        const h_tmp = try allocator.alloc(f32, n_tot * d);
        defer allocator.free(h_tmp);
        const e_tmp = try allocator.alloc(f32, e_tot * d);
        defer allocator.free(e_tmp);
        const ffn_h = try allocator.alloc(f32, n_tot * 2 * d);
        defer allocator.free(ffn_h);
        const seg_max = try allocator.alloc(f32, n_tot * nh);
        defer allocator.free(seg_max);
        const seg_sum = try allocator.alloc(f32, n_tot * nh);
        defer allocator.free(seg_sum);

        // 5. 10 GRIT layers
        for (self.layers) |l| {
            try eng.linear(x, l.q_w, l.q_b, q_h, n_tot, d, d, false);
            try eng.linear(x, l.k_w, l.k_b, k_h, n_tot, d, d, false);
            try eng.linear(x, l.v_w, l.v_b, v_h, n_tot, d, d, false);
            try eng.linear(e, l.e_w, l.e_b, e_proj, e_tot, 2 * d, d, false);

            // Edge attention score: score = clamp(sign(K*Q*E_w)*sqrt(|.| + 1e-9), -clamp, clamp) + E_b
            // And logit = clamp((score . Aw) * scale + rwpe_bias, -clamp, clamp)
            @memset(seg_max, -std.math.inf(f32));
            for (0..e_tot) |ei| {
                const su = edge_src[ei];
                const dv = edge_dst[ei];
                const kr = k_h[su * d ..][0..d];
                const qr = q_h[dv * d ..][0..d];
                const epr = e_proj[ei * 2 * d ..][0 .. 2 * d];
                const wer = w_e[ei * d ..][0..d];
                for (0..nh) |h| {
                    // E is [H, 2*D] where first D is E_w, second D is E_b
                    const e_base = h * 2 * hd;
                    var dot_aw: f32 = 0.0;
                    for (0..hd) |dd| {
                        const c = h * hd + dd;
                        const ew = epr[e_base + dd];
                        const eb = epr[e_base + hd + dd];
                        const raw = kr[c] * qr[c] * ew;
                        const sign_v: f32 = if (raw > 0.0) 1.0 else if (raw < 0.0) -1.0 else 0.0;
                        var sc = sign_v * @sqrt(@abs(raw) + 1e-9);
                        sc = std.math.clamp(sc, -self.clamp, self.clamp);
                        sc += eb;
                        wer[c] = sc;
                        // Aw layout: [hd, nh, 1] -> [dd * nh + h]
                        dot_aw = @mulAdd(f32, sc, l.aw[dd * nh + h], dot_aw);
                    }
                    const lgt = std.math.clamp(dot_aw * scale + rwpe_bias[ei * nh + h], -self.clamp, self.clamp);
                    logits[ei * nh + h] = lgt;
                    if (lgt > seg_max[dv * nh + h]) seg_max[dv * nh + h] = lgt;
                }
            }

            // Segment softmax per destination node and head
            @memset(seg_sum, 0.0);
            for (0..e_tot) |ei| {
                const dv = edge_dst[ei];
                for (0..nh) |h| {
                    const ex = @exp(logits[ei * nh + h] - seg_max[dv * nh + h]);
                    alpha[ei * nh + h] = ex;
                    seg_sum[dv * nh + h] += ex;
                }
            }
            for (0..e_tot) |ei| {
                const dv = edge_dst[ei];
                for (0..nh) |h| {
                    const s = seg_sum[dv * nh + h];
                    alpha[ei * nh + h] = if (s > 0.0) alpha[ei * nh + h] / s else 0.0;
                }
            }

            // Scatter V*alpha -> w_v and e_t*alpha -> row_v
            @memset(w_v, 0.0);
            @memset(row_v, 0.0);
            for (0..e_tot) |ei| {
                const su = edge_src[ei];
                const dv = edge_dst[ei];
                const vr = v_h[su * d ..][0..d];
                const wer = w_e[ei * d ..][0..d];
                const wvr = w_v[dv * d ..][0..d];
                const rvr = row_v[dv * d ..][0..d];
                for (0..nh) |h| {
                    const a_val = alpha[ei * nh + h];
                    const off = h * hd;
                    for (0..hd) |dd| {
                        wvr[off + dd] = @mulAdd(f32, vr[off + dd], a_val, wvr[off + dd]);
                        rvr[off + dd] = @mulAdd(f32, wer[off + dd], a_val, rvr[off + dd]);
                    }
                }
            }

            // einsum("nhd,dhc->nhc", row_v, VeRow) added to w_v; VeRow layout [hd, nh, hd]
            for (0..n_tot) |ni| {
                const rvr = row_v[ni * d ..][0..d];
                const wvr = w_v[ni * d ..][0..d];
                for (0..nh) |h| {
                    const off = h * hd;
                    for (0..hd) |cc| {
                        var acc: f32 = 0.0;
                        for (0..hd) |dd| {
                            acc = @mulAdd(f32, rvr[off + dd], l.verow[(dd * nh + h) * hd + cc], acc);
                        }
                        wvr[off + cc] += acc;
                    }
                }
            }

            // Degree scaler: h = deg_coef[c, 0] * h + deg_coef[c, 1] * (h * log_deg[ni])
            for (0..n_tot) |ni| {
                const ld = log_deg[ni];
                const wvr = w_v[ni * d ..][0..d];
                for (0..d) |c| {
                    const hv = wvr[c];
                    wvr[c] = hv * l.deg_coef[c * 2] + (hv * ld) * l.deg_coef[c * 2 + 1];
                }
            }

            // O_h, O_e + residual + BatchNorm1d
            try eng.linear(w_v, l.o_h_w, l.o_h_b, h_tmp, n_tot, d, d, false);
            ops.addInplace(x, h_tmp);
            eng.batchNormInferInplace(x, l.bn1_h.w, l.bn1_h.b, l.bn1_h.rm, l.bn1_h.rv, n_tot, d, self.bn_eps);

            try eng.linear(w_e, l.o_e_w, l.o_e_b, e_tmp, e_tot, d, d, false);
            ops.addInplace(e, e_tmp);
            eng.batchNormInferInplace(e, l.bn1_e.w, l.bn1_e.b, l.bn1_e.rm, l.bn1_e.rv, e_tot, d, self.bn_eps);

            // FFN for h: Linear(d->2d) -> ReLU -> Linear(2d->d) + residual + BatchNorm1d
            try eng.linear(x, l.ffn1_w, l.ffn1_b, ffn_h, n_tot, 2 * d, d, false);
            eng.reluInplace(ffn_h);
            try eng.linear(ffn_h, l.ffn2_w, l.ffn2_b, h_tmp, n_tot, d, 2 * d, false);
            ops.addInplace(x, h_tmp);
            eng.batchNormInferInplace(x, l.bn2_h.w, l.bn2_h.b, l.bn2_h.rm, l.bn2_h.rv, n_tot, d, self.bn_eps);
        }

        // 6. Multi-head gated attention pooling over all nodes (including virtual node).
        const gate_scores = try allocator.alloc(f32, n_tot * nh);
        defer allocator.free(gate_scores);
        try eng.linear(x, self.pool_gate_w, self.pool_gate_b, gate_scores, n_tot, nh, d, false);
        const val = try allocator.alloc(f32, n_tot * d);
        defer allocator.free(val);
        try eng.linear(x, self.pool_val_w, null, val, n_tot, d, d, false);

        @memset(out, 0.0);
        for (0..nh) |h| {
            var mx: f32 = gate_scores[h];
            for (1..n_tot) |ni| {
                const s = gate_scores[ni * nh + h];
                if (s > mx) mx = s;
            }
            var sum_e: f32 = 0.0;
            for (0..n_tot) |ni| {
                const ex = @exp(gate_scores[ni * nh + h] - mx);
                gate_scores[ni * nh + h] = ex;
                sum_e += ex;
            }
            const inv = 1.0 / sum_e;
            const off = h * hd;
            for (0..n_tot) |ni| {
                const a_val = gate_scores[ni * nh + h] * inv;
                const vr = val[ni * d + off ..][0..hd];
                for (0..hd) |dd| out[off + dd] = @mulAdd(f32, vr[dd], a_val, out[off + dd]);
            }
        }
    }
};

fn parseMetaUsize(store: *const st.Store, key: []const u8, default_val: usize) !usize {
    const s = store.getMeta(key) orelse return default_val;
    return std.fmt.parseInt(usize, s, 10);
}
