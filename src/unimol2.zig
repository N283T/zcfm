//! Pure-Zig Uni-Mol2 (84M) two-track Atom+Pair Graph+3D Transformer encoder.
//!
//! Matches `deepmodeling/Uni-Mol/unimol2` (`UniMol2Model` + `TransformerEncoderWithPair`):
//!   - 12 layers, `embed_dim=768, pair_dim=512, pair_hidden=64, ffn_dim=768, heads=48, head_dim=16`
//!   - Inputs: atomic numbers (`embed_tokens`), 8 OGB atom features, heavy-atom degree,
//!     3 OGB bond features, Floyd-Warshall shortest path distance, and 3D coordinates.
//!   - `SE3InvariantKernel`: 128-kernel Gaussian RBF on 3D distances with `pair_type` affine
//!     transform -> `NonLinear(128 -> 128 -> 512)` added to `edge_feature` pair bias (atoms only).
//!   - Each layer updates BOTH atom track (`x`) and pair track (`pair`):
//!     - Pre-LN biased multi-head self-attention (bias = `linear_bias(pair)`)
//!     - Atom FFN (`Transition`: GELU)
//!     - `OuterProduct` (`x_norm -> pair`)
//!     - `TriangleMultiplication` (`pair_norm -> pair`, outgoing+incoming sum)
//!     - Pair FFN (`Transition`: GELU)
//!   - Output: `cls` (virtual node token 0, 768d) or `mean` (over heavy atoms).

const std = @import("std");
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const st = @import("safetensors.zig");
const ops = @import("ops.zig");
const conformer = @import("conformer.zig");

pub const PoolMode = enum { cls, mean };

const Layer = struct {
    attn_ln_w: []f32,
    attn_ln_b: []f32,
    q_w: []f32,
    k_w: []f32,
    v_w: []f32,
    o_w: []f32,
    o_b: []f32,
    bias_w: []f32,
    bias_b: []f32,

    final_ln_w: []f32,
    final_ln_b: []f32,
    ffn1_w: []f32,
    ffn1_b: []f32,
    ffn2_w: []f32,
    ffn2_b: []f32,

    opm_ln_w: []f32,
    opm_ln_b: []f32,
    opm_in_w: []f32,
    opm_in_b: []f32,
    opm_out_w: []f32,
    opm_out_b: []f32,

    trimul_ln_w: []f32,
    trimul_ln_b: []f32,
    trimul_ab_p_w: []f32,
    trimul_ab_p_b: []f32,
    trimul_ab_g_w: []f32,
    trimul_ab_g_b: []f32,
    trimul_g_w: []f32,
    trimul_g_b: []f32,
    trimul_z_w: []f32,
    trimul_z_b: []f32,
    trimul_out_ln_w: []f32,
    trimul_out_ln_b: []f32,

    pair_ffn_ln_w: []f32,
    pair_ffn_ln_b: []f32,
    pair_ffn1_w: []f32,
    pair_ffn1_b: []f32,
    pair_ffn2_w: []f32,
    pair_ffn2_b: []f32,

    fn deinit(self: *Layer, allocator: Allocator) void {
        allocator.free(self.attn_ln_w);
        allocator.free(self.attn_ln_b);
        allocator.free(self.q_w);
        allocator.free(self.k_w);
        allocator.free(self.v_w);
        allocator.free(self.o_w);
        allocator.free(self.o_b);
        allocator.free(self.bias_w);
        allocator.free(self.bias_b);
        allocator.free(self.final_ln_w);
        allocator.free(self.final_ln_b);
        allocator.free(self.ffn1_w);
        allocator.free(self.ffn1_b);
        allocator.free(self.ffn2_w);
        allocator.free(self.ffn2_b);
        allocator.free(self.opm_ln_w);
        allocator.free(self.opm_ln_b);
        allocator.free(self.opm_in_w);
        allocator.free(self.opm_in_b);
        allocator.free(self.opm_out_w);
        allocator.free(self.opm_out_b);
        allocator.free(self.trimul_ln_w);
        allocator.free(self.trimul_ln_b);
        allocator.free(self.trimul_ab_p_w);
        allocator.free(self.trimul_ab_p_b);
        allocator.free(self.trimul_ab_g_w);
        allocator.free(self.trimul_ab_g_b);
        allocator.free(self.trimul_g_w);
        allocator.free(self.trimul_g_b);
        allocator.free(self.trimul_z_w);
        allocator.free(self.trimul_z_b);
        allocator.free(self.trimul_out_ln_w);
        allocator.free(self.trimul_out_ln_b);
        allocator.free(self.pair_ffn_ln_w);
        allocator.free(self.pair_ffn_ln_b);
        allocator.free(self.pair_ffn1_w);
        allocator.free(self.pair_ffn1_b);
        allocator.free(self.pair_ffn2_w);
        allocator.free(self.pair_ffn2_b);
    }
};

pub const UniMol2 = struct {
    allocator: Allocator,
    embed_dim: usize,
    pair_dim: usize,
    pair_hidden: usize,
    ffn_dim: usize,
    num_heads: usize,
    head_dim: usize,
    num_layers: usize,
    num_kernels: usize,
    gaussian_std: f32,

    embed_tokens: []f32, // [128, d]
    atom_encoder: []f32, // [512, d]
    degree_encoder: []f32, // [128, d]
    vnode_encoder: []f32, // [1, d]

    edge_encoder: []f32, // [64, pair_dim]
    shortest_path_encoder: []f32, // [512, pair_dim]
    vnode_virtual_distance: []f32, // [1, pair_dim]

    g_mean: []f32, // [K]
    g_mul: []f32, // [512]
    g_bias: []f32, // [512]
    se3_l1_w: []f32,
    se3_l1_b: []f32,
    se3_l2_w: []f32,
    se3_l2_b: []f32,

    enc_ln_w: []f32,
    enc_ln_b: []f32,
    enc_pair_ln_w: []f32,
    enc_pair_ln_b: []f32,

    layers: []Layer,

    pub fn load(allocator: Allocator, path: []const u8) !UniMol2 {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();

        const embed_dim = try parseMetaUsize(&store, "embed_dim", 768);
        const pair_dim = try parseMetaUsize(&store, "pair_dim", 512);
        const pair_hidden = try parseMetaUsize(&store, "pair_hidden_dim", 64);
        const ffn_dim = try parseMetaUsize(&store, "ffn_dim", 768);
        const num_heads = try parseMetaUsize(&store, "num_heads", 48);
        const num_layers = try parseMetaUsize(&store, "num_layers", 12);
        const num_kernels = try parseMetaUsize(&store, "num_kernels", 128);
        const g_std: f32 = if (store.getMeta("gaussian_std")) |s| try std.fmt.parseFloat(f32, s) else (9.0 / 127.0);

        const layers = try allocator.alloc(Layer, num_layers);
        errdefer allocator.free(layers);
        var loaded: usize = 0;
        errdefer {
            for (layers[0..loaded]) |*l| l.deinit(allocator);
        }
        var kb: [160]u8 = undefined;
        for (0..num_layers) |li| {
            layers[li] = .{
                .attn_ln_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.self_attn_layer_norm.weight", .{li})),
                .attn_ln_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.self_attn_layer_norm.bias", .{li})),
                .q_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.self_attn.linear_q.weight", .{li})),
                .k_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.self_attn.linear_k.weight", .{li})),
                .v_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.self_attn.linear_v.weight", .{li})),
                .o_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.self_attn.linear_o.weight", .{li})),
                .o_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.self_attn.linear_o.bias", .{li})),
                .bias_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.self_attn.linear_bias.weight", .{li})),
                .bias_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.self_attn.linear_bias.bias", .{li})),

                .final_ln_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.final_layer_norm.weight", .{li})),
                .final_ln_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.final_layer_norm.bias", .{li})),
                .ffn1_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.ffn.linear_1.weight", .{li})),
                .ffn1_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.ffn.linear_1.bias", .{li})),
                .ffn2_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.ffn.linear_2.weight", .{li})),
                .ffn2_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.ffn.linear_2.bias", .{li})),

                .opm_ln_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.x_layer_norm_opm.weight", .{li})),
                .opm_ln_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.x_layer_norm_opm.bias", .{li})),
                .opm_in_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.opm.linear_in.weight", .{li})),
                .opm_in_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.opm.linear_in.bias", .{li})),
                .opm_out_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.opm.linear_out.weight", .{li})),
                .opm_out_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.opm.linear_out.bias", .{li})),

                .trimul_ln_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.pair_layer_norm_trimul.weight", .{li})),
                .trimul_ln_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.pair_layer_norm_trimul.bias", .{li})),
                .trimul_ab_p_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.pair_tri_mul.linear_ab_p.weight", .{li})),
                .trimul_ab_p_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.pair_tri_mul.linear_ab_p.bias", .{li})),
                .trimul_ab_g_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.pair_tri_mul.linear_ab_g.weight", .{li})),
                .trimul_ab_g_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.pair_tri_mul.linear_ab_g.bias", .{li})),
                .trimul_g_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.pair_tri_mul.linear_g.weight", .{li})),
                .trimul_g_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.pair_tri_mul.linear_g.bias", .{li})),
                .trimul_z_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.pair_tri_mul.linear_z.weight", .{li})),
                .trimul_z_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.pair_tri_mul.linear_z.bias", .{li})),
                .trimul_out_ln_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.pair_tri_mul.layer_norm_out.weight", .{li})),
                .trimul_out_ln_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.pair_tri_mul.layer_norm_out.bias", .{li})),

                .pair_ffn_ln_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.pair_layer_norm_ffn.weight", .{li})),
                .pair_ffn_ln_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.pair_layer_norm_ffn.bias", .{li})),
                .pair_ffn1_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.pair_ffn.linear_1.weight", .{li})),
                .pair_ffn1_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.pair_ffn.linear_1.bias", .{li})),
                .pair_ffn2_w = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.pair_ffn.linear_2.weight", .{li})),
                .pair_ffn2_b = try store.allocF32(allocator, try std.fmt.bufPrint(&kb, "encoder.layers.{d}.pair_ffn.linear_2.bias", .{li})),
            };
            loaded += 1;
        }

        return .{
            .allocator = allocator,
            .embed_dim = embed_dim,
            .pair_dim = pair_dim,
            .pair_hidden = pair_hidden,
            .ffn_dim = ffn_dim,
            .num_heads = num_heads,
            .head_dim = embed_dim / num_heads,
            .num_layers = num_layers,
            .num_kernels = num_kernels,
            .gaussian_std = g_std,
            .embed_tokens = try store.allocF32(allocator, "embed_tokens.weight"),
            .atom_encoder = try store.allocF32(allocator, "atom_feature.atom_encoder.weight"),
            .degree_encoder = try store.allocF32(allocator, "atom_feature.degree_encoder.weight"),
            .vnode_encoder = try store.allocF32(allocator, "atom_feature.vnode_encoder.weight"),
            .edge_encoder = try store.allocF32(allocator, "edge_feature.edge_encoder.weight"),
            .shortest_path_encoder = try store.allocF32(allocator, "edge_feature.shorest_path_encoder.weight"),
            .vnode_virtual_distance = try store.allocF32(allocator, "edge_feature.vnode_virtual_distance.weight"),
            .g_mean = try store.allocF32(allocator, "se3_invariant_kernel.gaussian.mean"),
            .g_mul = try store.allocF32(allocator, "se3_invariant_kernel.gaussian.mul.weight"),
            .g_bias = try store.allocF32(allocator, "se3_invariant_kernel.gaussian.bias.weight"),
            .se3_l1_w = try store.allocF32(allocator, "se3_invariant_kernel.out_proj.layer1.weight"),
            .se3_l1_b = try store.allocF32(allocator, "se3_invariant_kernel.out_proj.layer1.bias"),
            .se3_l2_w = try store.allocF32(allocator, "se3_invariant_kernel.out_proj.layer2.weight"),
            .se3_l2_b = try store.allocF32(allocator, "se3_invariant_kernel.out_proj.layer2.bias"),
            .enc_ln_w = try store.allocF32(allocator, "encoder.layer_norm.weight"),
            .enc_ln_b = try store.allocF32(allocator, "encoder.layer_norm.bias"),
            .enc_pair_ln_w = try store.allocF32(allocator, "encoder.pair_layer_norm.weight"),
            .enc_pair_ln_b = try store.allocF32(allocator, "encoder.pair_layer_norm.bias"),
            .layers = layers,
        };
    }

    pub fn deinit(self: *UniMol2) void {
        self.allocator.free(self.embed_tokens);
        self.allocator.free(self.atom_encoder);
        self.allocator.free(self.degree_encoder);
        self.allocator.free(self.vnode_encoder);
        self.allocator.free(self.edge_encoder);
        self.allocator.free(self.shortest_path_encoder);
        self.allocator.free(self.vnode_virtual_distance);
        self.allocator.free(self.g_mean);
        self.allocator.free(self.g_mul);
        self.allocator.free(self.g_bias);
        self.allocator.free(self.se3_l1_w);
        self.allocator.free(self.se3_l1_b);
        self.allocator.free(self.se3_l2_w);
        self.allocator.free(self.se3_l2_b);
        self.allocator.free(self.enc_ln_w);
        self.allocator.free(self.enc_ln_b);
        self.allocator.free(self.enc_pair_ln_w);
        self.allocator.free(self.enc_pair_ln_b);
        for (self.layers) |*l| l.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.* = undefined;
    }

    pub fn encodeMol3D(
        self: *const UniMol2,
        eng: *ops.Engine,
        allocator: Allocator,
        m3d: *const conformer.Mol3D,
        pool: PoolMode,
        out: []f32,
    ) !void {
        if (out.len != self.embed_dim) return error.InvalidDim;
        const mol: *zchem.Mol = @constCast(&m3d.mol);
        const n_atoms = mol.numAtoms();
        const seq = n_atoms + 1; // [vnode] + heavy atoms
        const d = self.embed_dim;
        const pd = self.pair_dim;
        const ph = self.pair_hidden;
        const nh = self.num_heads;
        const hd = self.head_dim;
        const ffn = self.ffn_dim;
        const k_g = self.num_kernels;

        // 1. Featurize heavy-atom graph matching unimol2_dataset.py + molecule_dataset.py
        const conjugated = try zchem.rdkit_props.conjugatedBonds(allocator, mol);
        defer allocator.free(conjugated);
        const bstereo = try zchem.rdkit_props.bondStereo(allocator, mol);
        defer allocator.free(bstereo);
        const ring_info = try mol.ringInfo();

        const src_tokens = try allocator.alloc(u32, n_atoms);
        defer allocator.free(src_tokens);
        const atom_feat = try allocator.alloc([8]u32, n_atoms);
        defer allocator.free(atom_feat);
        const degree = try allocator.alloc(u32, n_atoms);
        defer allocator.free(degree);
        @memset(degree, 0);

        for (0..n_atoms) |i| {
            const idx: zchem.AtomIdx = @intCast(i);
            const a = mol.atoms.items[i];
            src_tokens[i] = if (a.atomic_num >= 1 and a.atomic_num < 128) @intCast(a.atomic_num) else 119;
            const ct = zchem.rdkit_props.chiralTag(mol, idx, null);
            const chi: u32 = switch (ct) {
                .unspecified => 0,
                .tetrahedral_cw => 1,
                .tetrahedral_ccw => 2,
                .trigonal_bipyramidal => 3,
                .octahedral => 4,
                .square_planar => 5,
                else => 6,
            };
            const td = zchem.rdkit_props.totalDegree(mol, idx);
            const deg_f: u32 = if (td <= 10) @intCast(td) else 11;
            const fc_f: u32 = if (a.formal_charge >= -5 and a.formal_charge <= 5) @intCast(a.formal_charge + 5) else 11;
            const ths = a.totalHs();
            const h_f: u32 = if (ths >= 0 and ths <= 8) @intCast(ths) else 9;
            const rad = a.radical_electrons;
            const rad_f: u32 = if (rad >= 0 and rad <= 4) @intCast(rad) else 5;
            const hyb = zchem.rdkit_props.hybridization(mol, conjugated, idx);
            const hyb_f: u32 = switch (hyb) {
                .sp => 0,
                .sp2 => 1,
                .sp3 => 2,
                .sp3d => 3,
                .sp3d2 => 4,
                else => 5,
            };
            const arom_f: u32 = if (mol.isAromaticAtom(idx)) 1 else 0;
            const ring_f: u32 = if (ring_info.isAtomInRing(idx)) 1 else 0;
            const vals = [8]u32{ chi, deg_f, fc_f, h_f, rad_f, hyb_f, arom_f, ring_f };
            for (0..8) |fi| atom_feat[i][fi] = vals[fi] + 3 + @as(u32, @intCast(fi)) * 16;
        }

        // Adjacency, shortest path (Floyd-Warshall), and edge features [n_atoms, n_atoms, 3]
        const sp_mat = try allocator.alloc(i32, n_atoms * n_atoms);
        defer allocator.free(sp_mat);
        const edge_feat = try allocator.alloc([3]u32, n_atoms * n_atoms);
        defer allocator.free(edge_feat);
        for (0..n_atoms * n_atoms) |idx| {
            sp_mat[idx] = 509;
            edge_feat[idx] = .{ 2, 2, 2 };
        }
        for (0..n_atoms) |i| sp_mat[i * n_atoms + i] = 0;

        for (mol.bonds.items, 0..) |b, bi| {
            const u: usize = b.begin;
            const v: usize = b.end;
            degree[u] += 1;
            degree[v] += 1;
            sp_mat[u * n_atoms + v] = 1;
            sp_mat[v * n_atoms + u] = 1;
            const bt: u32 = switch (zchem.rdkit_props.bondType(mol, @intCast(bi))) {
                .single => 0,
                .double => 1,
                .triple => 2,
                .aromatic => 3,
                else => 4,
            };
            const st_f: u32 = switch (bstereo[bi]) {
                .none => 0,
                .z => 1,
                .e => 2,
                .cis => 3,
                .trans => 4,
                .any => 5,
                else => 0,
            };
            const conj_f: u32 = if (conjugated[bi]) 1 else 0;
            const ef = [3]u32{ bt + 4, st_f + 20, conj_f + 36 };
            edge_feat[u * n_atoms + v] = ef;
            edge_feat[v * n_atoms + u] = ef;
        }
        for (0..n_atoms) |k_i| {
            for (0..n_atoms) |i| {
                const dik = sp_mat[i * n_atoms + k_i];
                for (0..n_atoms) |j| {
                    const c = dik + sp_mat[k_i * n_atoms + j];
                    if (c < sp_mat[i * n_atoms + j]) sp_mat[i * n_atoms + j] = c;
                }
            }
        }
        for (sp_mat) |*v| {
            if (v.* > 509) v.* = 509;
            v.* += 1;
        }

        // 2. Initial atom representation x [seq, d]
        const x_init = try allocator.alloc(f32, seq * d);
        defer allocator.free(x_init);
        @memcpy(x_init[0..d], self.vnode_encoder[0..d]);
        for (0..n_atoms) |i| {
            const dst = x_init[(i + 1) * d ..][0..d];
            @memcpy(dst, self.embed_tokens[@as(usize, src_tokens[i]) * d ..][0..d]);
            ops.addInplace(dst, self.degree_encoder[@as(usize, degree[i] + 2) * d ..][0..d]);
            for (0..8) |fi| {
                ops.addInplace(dst, self.atom_encoder[@as(usize, atom_feat[i][fi]) * d ..][0..d]);
            }
        }

        // 3. Initial pair representation pair_init [seq, seq, pd]
        const pair_init = try allocator.alloc(f32, seq * seq * pd);
        defer allocator.free(pair_init);
        for (0..seq) |j| {
            @memcpy(pair_init[j * pd ..][0..pd], self.vnode_virtual_distance[0..pd]);
        }
        for (1..seq) |i| {
            @memcpy(pair_init[(i * seq) * pd ..][0..pd], self.vnode_virtual_distance[0..pd]);
            for (1..seq) |j| {
                const ai = i - 1;
                const aj = j - 1;
                const dst = pair_init[(i * seq + j) * pd ..][0..pd];
                const sp_idx: usize = @intCast(sp_mat[ai * n_atoms + aj]);
                @memcpy(dst, self.shortest_path_encoder[sp_idx * pd ..][0..pd]);
                const ef = edge_feat[ai * n_atoms + aj];
                const inv3: f32 = 1.0 / 3.0;
                const e0 = self.edge_encoder[@as(usize, ef[0]) * pd ..][0..pd];
                const e1 = self.edge_encoder[@as(usize, ef[1]) * pd ..][0..pd];
                const e2 = self.edge_encoder[@as(usize, ef[2]) * pd ..][0..pd];
                for (0..pd) |c| dst[c] += (e0[c] + e1[c] + e2[c]) * inv3;
            }
        }

        // 4. SE3 invariant Gaussian RBF on heavy atoms [n_atoms * n_atoms, K]
        const n_pairs_a = n_atoms * n_atoms;
        const gbf_feat = try allocator.alloc(f32, n_pairs_a * k_g);
        defer allocator.free(gbf_feat);
        const inv_std: f32 = 1.0 / self.gaussian_std;
        const norm_c: f32 = 1.0 / (@sqrt(2.0 * 3.14159) * self.gaussian_std);
        for (0..n_atoms) |i| {
            const p0 = atom_feat[i][0] + 1;
            for (0..n_atoms) |j| {
                const p1 = atom_feat[j][0] + 129;
                const dx = m3d.coords[i][0] - m3d.coords[j][0];
                const dy = m3d.coords[i][1] - m3d.coords[j][1];
                const dz = m3d.coords[i][2] - m3d.coords[j][2];
                const dist: f32 = @sqrt(dx * dx + dy * dy + dz * dz);
                const mul = @abs(self.g_mul[p0]) + @abs(self.g_mul[p1]);
                const bias = self.g_bias[p0] + self.g_bias[p1];
                const x_aff = mul * dist + bias;
                const dst = gbf_feat[(i * n_atoms + j) * k_g ..][0..k_g];
                for (0..k_g) |kk| {
                    const z = (x_aff - self.g_mean[kk]) * inv_std;
                    dst[kk] = @exp(-0.5 * z * z) * norm_c;
                }
            }
        }

        if (eng.gpu_ctx) |*mctx| {
            return self.encodeMetal(mctx, allocator, x_init, pair_init, gbf_feat, n_atoms, seq, pool, out);
        }

        // CPU SE3 projection + add to pair_init[:, 1:, 1:, :]
        const se3_h = try allocator.alloc(f32, n_pairs_a * k_g);
        defer allocator.free(se3_h);
        try eng.linear(gbf_feat, self.se3_l1_w, self.se3_l1_b, se3_h, n_pairs_a, k_g, k_g, false);
        eng.geluInplace(se3_h);
        const se3_out = try allocator.alloc(f32, n_pairs_a * pd);
        defer allocator.free(se3_out);
        try eng.linear(se3_h, self.se3_l2_w, self.se3_l2_b, se3_out, n_pairs_a, pd, k_g, false);
        for (0..n_atoms) |i| {
            for (0..n_atoms) |j| {
                const dst = pair_init[((i + 1) * seq + (j + 1)) * pd ..][0..pd];
                const src = se3_out[(i * n_atoms + j) * pd ..][0..pd];
                ops.addInplace(dst, src);
            }
        }

        const n_pairs = seq * seq;
        const x = try allocator.alloc(f32, seq * d);
        defer allocator.free(x);
        const x_norm = try allocator.alloc(f32, seq * d);
        defer allocator.free(x_norm);
        const pair = try allocator.alloc(f32, n_pairs * pd);
        defer allocator.free(pair);
        const pair_norm = try allocator.alloc(f32, n_pairs * pd);
        defer allocator.free(pair_norm);

        eng.layerNorm(x_init, self.enc_ln_w, self.enc_ln_b, x, seq, d, 1e-5);
        eng.layerNorm(pair_init, self.enc_pair_ln_w, self.enc_pair_ln_b, pair, n_pairs, pd, 1e-5);

        const q = try allocator.alloc(f32, seq * d);
        defer allocator.free(q);
        const k = try allocator.alloc(f32, seq * d);
        defer allocator.free(k);
        const v = try allocator.alloc(f32, seq * d);
        defer allocator.free(v);
        const ctx = try allocator.alloc(f32, seq * d);
        defer allocator.free(ctx);
        const bias_nnh = try allocator.alloc(f32, n_pairs * nh);
        defer allocator.free(bias_nnh);
        const bias_hnn = try allocator.alloc(f32, nh * n_pairs);
        defer allocator.free(bias_hnn);
        const scores = try allocator.alloc(f32, seq);
        defer allocator.free(scores);
        const ffn_h = try allocator.alloc(f32, seq * ffn);
        defer allocator.free(ffn_h);

        const opm_ab = try allocator.alloc(f32, seq * 2 * ph);
        defer allocator.free(opm_ab);
        const opm_outer = try allocator.alloc(f32, n_pairs * ph * ph);
        defer allocator.free(opm_outer);

        const tm_ab_p = try allocator.alloc(f32, n_pairs * 2 * ph);
        defer allocator.free(tm_ab_p);
        const tm_ab_g = try allocator.alloc(f32, n_pairs * 2 * ph);
        defer allocator.free(tm_ab_g);
        const tm_g = try allocator.alloc(f32, n_pairs * pd);
        defer allocator.free(tm_g);
        const tm_mid = try allocator.alloc(f32, n_pairs * ph);
        defer allocator.free(tm_mid);
        const tm_mid_n = try allocator.alloc(f32, n_pairs * ph);
        defer allocator.free(tm_mid_n);

        const pffn_h = try allocator.alloc(f32, n_pairs * pd);
        defer allocator.free(pffn_h);

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const seq_f: f32 = @floatFromInt(seq);
        const mask_scale: f32 = 1.0 / @sqrt(seq_f);
        const opm_norm_val: f32 = 1.0 / (1e-3 + 1.0 / seq_f);
        const opm_ab_scale: f32 = mask_scale;

        for (self.layers) |l| {
            // Atom self-attention
            eng.layerNorm(x, l.attn_ln_w, l.attn_ln_b, x_norm, seq, d, 1e-5);
            try eng.linear(x_norm, l.q_w, null, q, seq, d, d, false);
            try eng.linear(x_norm, l.k_w, null, k, seq, d, d, false);
            try eng.linear(x_norm, l.v_w, null, v, seq, d, d, false);
            try eng.linear(pair, l.bias_w, l.bias_b, bias_nnh, n_pairs, nh, pd, false);
            for (0..seq) |i| {
                for (0..seq) |j| {
                    const src = bias_nnh[(i * seq + j) * nh ..][0..nh];
                    for (0..nh) |h| bias_hnn[(h * seq + i) * seq + j] = src[h];
                }
            }
            ops.multiHeadAttention(q, k, v, bias_hnn, ctx, null, scores, seq, nh, hd, attn_scale);
            try eng.linear(ctx, l.o_w, l.o_b, x_norm, seq, d, d, false);
            ops.addInplace(x, x_norm);

            // Atom FFN
            eng.layerNorm(x, l.final_ln_w, l.final_ln_b, x_norm, seq, d, 1e-5);
            try eng.linear(x_norm, l.ffn1_w, l.ffn1_b, ffn_h, seq, ffn, d, false);
            eng.geluInplace(ffn_h);
            try eng.linear(ffn_h, l.ffn2_w, l.ffn2_b, x_norm, seq, d, ffn, false);
            ops.addInplace(x, x_norm);

            // OuterProduct: x -> pair
            eng.layerNorm(x, l.opm_ln_w, l.opm_ln_b, x_norm, seq, d, 1e-5);
            try eng.linear(x_norm, l.opm_in_w, l.opm_in_b, opm_ab, seq, 2 * ph, d, false);
            for (opm_ab) |*val| val.* *= opm_ab_scale;
            const ph2 = ph * ph;
            for (0..seq) |i| {
                const ar = opm_ab[i * 2 * ph ..][0..ph];
                for (0..seq) |j| {
                    const br = opm_ab[j * 2 * ph + ph ..][0..ph];
                    const dst = opm_outer[(i * seq + j) * ph2 ..][0..ph2];
                    for (0..ph) |da| {
                        const av = ar[da];
                        for (0..ph) |db| dst[da * ph + db] = av * br[db];
                    }
                }
            }
            try eng.linear(opm_outer, l.opm_out_w, l.opm_out_b, pair_norm, n_pairs, pd, ph2, false);
            for (pair_norm) |*val| val.* *= opm_norm_val;
            ops.addInplace(pair, pair_norm);

            // TriangleMultiplication: pair -> pair
            eng.layerNorm(pair, l.trimul_ln_w, l.trimul_ln_b, pair_norm, n_pairs, pd, 1e-5);
            try eng.linear(pair_norm, l.trimul_g_w, l.trimul_g_b, tm_g, n_pairs, pd, pd, false);
            try eng.linear(pair_norm, l.trimul_ab_p_w, l.trimul_ab_p_b, tm_ab_p, n_pairs, 2 * ph, pd, false);
            try eng.linear(pair_norm, l.trimul_ab_g_w, l.trimul_ab_g_b, tm_ab_g, n_pairs, 2 * ph, pd, false);
            for (0..n_pairs * 2 * ph) |idx| {
                const s = 1.0 / (1.0 + @exp(-tm_ab_g[idx]));
                tm_ab_p[idx] = tm_ab_p[idx] * mask_scale * s;
            }
            for (0..seq) |i| {
                for (0..seq) |j| {
                    const dst = tm_mid[(i * seq + j) * ph ..][0..ph];
                    @memset(dst, 0.0);
                    for (0..seq) |kk| {
                        const ik = tm_ab_p[(i * seq + kk) * 2 * ph ..][0 .. 2 * ph];
                        const jk = tm_ab_p[(j * seq + kk) * 2 * ph ..][0 .. 2 * ph];
                        for (0..ph) |c| {
                            dst[c] = @mulAdd(f32, ik[c], jk[ph + c], dst[c]);
                            dst[c] = @mulAdd(f32, ik[ph + c], jk[c], dst[c]);
                        }
                    }
                }
            }
            eng.layerNorm(tm_mid, l.trimul_out_ln_w, l.trimul_out_ln_b, tm_mid_n, n_pairs, ph, 1e-5);
            try eng.linear(tm_mid_n, l.trimul_z_w, l.trimul_z_b, pair_norm, n_pairs, pd, ph, false);
            for (0..n_pairs * pd) |idx| pair[idx] += tm_g[idx] * pair_norm[idx];

            // Pair FFN
            eng.layerNorm(pair, l.pair_ffn_ln_w, l.pair_ffn_ln_b, pair_norm, n_pairs, pd, 1e-5);
            try eng.linear(pair_norm, l.pair_ffn1_w, l.pair_ffn1_b, pffn_h, n_pairs, pd, pd, false);
            eng.geluInplace(pffn_h);
            try eng.linear(pffn_h, l.pair_ffn2_w, l.pair_ffn2_b, pair_norm, n_pairs, pd, pd, false);
            ops.addInplace(pair, pair_norm);
        }

        switch (pool) {
            .cls => @memcpy(out, x[0..d]),
            .mean => {
                @memset(out, 0.0);
                for (1..seq) |i| ops.addInplace(out, x[i * d ..][0..d]);
                const inv = 1.0 / @as(f32, @floatFromInt(@max(n_atoms, 1)));
                for (out) |*val| val.* *= inv;
            },
        }
    }

    fn encodeMetal(
        self: *const UniMol2,
        mctx: *ops.gpu.Context,
        allocator: Allocator,
        x_init: []const f32,
        pair_init_host: []f32,
        gbf_feat: []const f32,
        n_atoms: usize,
        seq: usize,
        pool: PoolMode,
        out: []f32,
    ) !void {
        const d = self.embed_dim;
        const pd = self.pair_dim;
        const ph = self.pair_hidden;
        const nh = self.num_heads;
        const hd = self.head_dim;
        const ffn = self.ffn_dim;
        const k_g = self.num_kernels;
        const n_pairs = seq * seq;
        const n_pairs_a = n_atoms * n_atoms;
        const ph2 = ph * ph;

        // First run SE3 projection on GPU (tiny) to fill pair_init[:, 1:, 1:, :]
        var se3_out_host = try allocator.alloc(f32, n_pairs_a * pd);
        defer allocator.free(se3_out_host);
        {
            var b0 = try mctx.beginBatch();
            defer b0.deinit();
            const b_gbf = try b0.uploadF32(gbf_feat);
            const b_sh = try b0.scratchF32(n_pairs_a * k_g);
            const b_so = try b0.scratchF32(n_pairs_a * pd);
            try b0.linearW(b_gbf, self.se3_l1_w, self.se3_l1_b, b_sh, n_pairs_a, k_g, k_g, false);
            b0.gelu(b_sh, n_pairs_a * k_g);
            try b0.linearW(b_sh, self.se3_l2_w, self.se3_l2_b, b_so, n_pairs_a, pd, k_g, false);
            try b0.commitAndWait();
            try b0.downloadF32(b_so, se3_out_host[0 .. n_pairs_a * pd]);
        }
        for (0..n_atoms) |i| {
            for (0..n_atoms) |j| {
                const dst = pair_init_host[((i + 1) * seq + (j + 1)) * pd ..][0..pd];
                const src = se3_out_host[(i * n_atoms + j) * pd ..][0..pd];
                ops.addInplace(dst, src);
            }
        }

        // Now encode ALL 12 two-track layers in a SINGLE MTLCommandBuffer!
        var batch = try mctx.beginBatch();
        defer batch.deinit();

        const b_x_init = try batch.uploadF32(x_init);
        const b_p_init = try batch.uploadF32(pair_init_host);
        const b_x = try batch.scratchF32(seq * d);
        const b_x_norm = try batch.scratchF32(seq * d);
        const b_pair = try batch.scratchF32(n_pairs * pd);
        const b_pair_norm = try batch.scratchF32(n_pairs * pd);

        try batch.layerNormW(b_x_init, self.enc_ln_w, self.enc_ln_b, b_x, seq, d, 1e-5);
        try batch.layerNormW(b_p_init, self.enc_pair_ln_w, self.enc_pair_ln_b, b_pair, n_pairs, pd, 1e-5);

        const b_q = try batch.scratchF32(seq * d);
        const b_k = try batch.scratchF32(seq * d);
        const b_v = try batch.scratchF32(seq * d);
        const b_ctx = try batch.scratchF32(seq * d);
        const b_bias_nnh = try batch.scratchF32(n_pairs * nh);
        const b_bias_hnn = try batch.scratchF32(nh * n_pairs);
        const b_ffn_h = try batch.scratchF32(seq * ffn);
        const b_opm_ab = try batch.scratchF32(seq * 2 * ph);
        const b_opm_outer = try batch.scratchF32(n_pairs * ph2);
        const b_tm_ab_p = try batch.scratchF32(n_pairs * 2 * ph);
        const b_tm_ab_g = try batch.scratchF32(n_pairs * 2 * ph);
        const b_tm_g = try batch.scratchF32(n_pairs * pd);
        const b_tm_mid = try batch.scratchF32(n_pairs * ph);
        const b_tm_mid_n = try batch.scratchF32(n_pairs * ph);
        const b_pffn_h = try batch.scratchF32(n_pairs * pd);

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const seq_f: f32 = @floatFromInt(seq);
        const mask_scale: f32 = 1.0 / @sqrt(seq_f);
        const opm_norm_val: f32 = 1.0 / (1e-3 + 1.0 / seq_f);
        const opm_ab_scale: f32 = mask_scale;

        for (self.layers) |l| {
            // Atom self-attention
            try batch.layerNormW(b_x, l.attn_ln_w, l.attn_ln_b, b_x_norm, seq, d, 1e-5);
            try batch.linearW(b_x_norm, l.q_w, null, b_q, seq, d, d, false);
            try batch.linearW(b_x_norm, l.k_w, null, b_k, seq, d, d, false);
            try batch.linearW(b_x_norm, l.v_w, null, b_v, seq, d, d, false);
            try batch.linearW(b_pair, l.bias_w, l.bias_b, b_bias_nnh, n_pairs, nh, pd, false);
            batch.permuteNNHtoHNN(b_bias_nnh, b_bias_hnn, seq, nh);
            batch.mhaBiased(b_q, b_k, b_v, b_bias_hnn, b_ctx, null, seq, nh, hd, attn_scale);
            try batch.linearW(b_ctx, l.o_w, l.o_b, b_x_norm, seq, d, d, false);
            batch.addInplace(b_x, b_x_norm, seq * d);

            // Atom FFN
            try batch.layerNormW(b_x, l.final_ln_w, l.final_ln_b, b_x_norm, seq, d, 1e-5);
            try batch.linearW(b_x_norm, l.ffn1_w, l.ffn1_b, b_ffn_h, seq, ffn, d, false);
            batch.gelu(b_ffn_h, seq * ffn);
            try batch.linearW(b_ffn_h, l.ffn2_w, l.ffn2_b, b_x_norm, seq, d, ffn, false);
            batch.addInplace(b_x, b_x_norm, seq * d);

            // OuterProduct
            try batch.layerNormW(b_x, l.opm_ln_w, l.opm_ln_b, b_x_norm, seq, d, 1e-5);
            try batch.linearW(b_x_norm, l.opm_in_w, l.opm_in_b, b_opm_ab, seq, 2 * ph, d, false);
            batch.unimol2OpmOuter(b_opm_ab, b_opm_outer, seq, ph, opm_ab_scale);
            try batch.linearW(b_opm_outer, l.opm_out_w, l.opm_out_b, b_pair_norm, n_pairs, pd, ph2, false);
            batch.scaleInplace(b_pair_norm, n_pairs * pd, opm_norm_val);
            batch.addInplace(b_pair, b_pair_norm, n_pairs * pd);

            // TriangleMultiplication
            try batch.layerNormW(b_pair, l.trimul_ln_w, l.trimul_ln_b, b_pair_norm, n_pairs, pd, 1e-5);
            try batch.linearW(b_pair_norm, l.trimul_g_w, l.trimul_g_b, b_tm_g, n_pairs, pd, pd, false);
            try batch.linearW(b_pair_norm, l.trimul_ab_p_w, l.trimul_ab_p_b, b_tm_ab_p, n_pairs, 2 * ph, pd, false);
            try batch.linearW(b_pair_norm, l.trimul_ab_g_w, l.trimul_ab_g_b, b_tm_ab_g, n_pairs, 2 * ph, pd, false);
            batch.sigmoidMul(b_tm_ab_p, b_tm_ab_g, n_pairs * 2 * ph);
            batch.scaleInplace(b_tm_ab_p, n_pairs * 2 * ph, mask_scale);
            batch.unimol2TrimulMatmul(b_tm_ab_p, b_tm_mid, seq, ph);
            try batch.layerNormW(b_tm_mid, l.trimul_out_ln_w, l.trimul_out_ln_b, b_tm_mid_n, n_pairs, ph, 1e-5);
            try batch.linearW(b_tm_mid_n, l.trimul_z_w, l.trimul_z_b, b_pair_norm, n_pairs, pd, ph, false);
            batch.mulInplace(b_pair_norm, b_tm_g, n_pairs * pd);
            batch.addInplace(b_pair, b_pair_norm, n_pairs * pd);

            // Pair FFN
            try batch.layerNormW(b_pair, l.pair_ffn_ln_w, l.pair_ffn_ln_b, b_pair_norm, n_pairs, pd, 1e-5);
            try batch.linearW(b_pair_norm, l.pair_ffn1_w, l.pair_ffn1_b, b_pffn_h, n_pairs, pd, pd, false);
            batch.gelu(b_pffn_h, n_pairs * pd);
            try batch.linearW(b_pffn_h, l.pair_ffn2_w, l.pair_ffn2_b, b_pair_norm, n_pairs, pd, pd, false);
            batch.addInplace(b_pair, b_pair_norm, n_pairs * pd);
        }

        try batch.commitAndWait();
        const x_slice = try allocator.alloc(f32, seq * d);
        defer allocator.free(x_slice);
        try batch.downloadF32(b_x, x_slice);
        switch (pool) {
            .cls => @memcpy(out, x_slice[0..d]),
            .mean => {
                @memset(out, 0.0);
                for (1..seq) |i| ops.addInplace(out, x_slice[i * d ..][0..d]);
                const inv = 1.0 / @as(f32, @floatFromInt(@max(n_atoms, 1)));
                for (out) |*val| val.* *= inv;
            },
        }
    }
};

fn parseMetaUsize(store: *const st.Store, key: []const u8, default_val: usize) !usize {
    const s = store.getMeta(key) orelse return default_val;
    return std.fmt.parseInt(usize, s, 10);
}
