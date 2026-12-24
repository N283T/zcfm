//! Molecule input loader: supports SMILES lists and SDF 3D coordinate files.
//! For 3D models (Uni-Mol, Monroe), SMILES inputs are embedded via pure-Zig
//! `zchem.embed` (ETKDGv3 + UFF/MMFF optimization), while `.sdf` inputs preserve
//! exact input 3D coordinates.

const std = @import("std");
const zchem = @import("zchem");
const Allocator = std.mem.Allocator;

pub const Mol3D = struct {
    mol: zchem.Mol,
    coords: [][3]f32, // aligned with mol.atoms.items

    pub fn deinit(self: *Mol3D, allocator: Allocator) void {
        allocator.free(self.coords);
        self.mol.deinit();
        self.* = undefined;
    }
};

/// Embed a SMILES string into 3D coordinates using `zchem.embed` (ETKDGv3).
/// If `keep_h` is false, explicit hydrogens added for embedding are stripped afterwards.
pub fn mol3DFromSmiles(
    allocator: Allocator,
    smiles: []const u8,
    keep_h: bool,
    seed: u64,
    torsion_model: ?*const zchem.embed.torsion_preferences.Model,
) !Mol3D {
    var mol = try zchem.parseSmiles(allocator, smiles, .{
        .smiles_dialect = .rdkit,
        .remove_hs = true,
    });
    errdefer mol.deinit();

    // Embed with ETKDGv3 + MMFF94s/UFF optimization.
    const opts: zchem.embed.Options = .{
        .seed = seed,
        .optimize = true,
        .max_iterations = 200,
        .force_field = if (keep_h) .mmff94s else .uff,
        .conformers = 1,
        .torsions = if (torsion_model != null) .etkdg_v3 else .zchem,
        .torsion_model = torsion_model,
    };
    const embedded = zchem.embed.embed(allocator, &mol, opts) catch
        try zchem.embed.embed(allocator, &mol, .{
            .seed = seed,
            .optimize = false,
        });
    mol.deinit();
    mol = embedded;

    if (!keep_h) {
        try zchem.hydrogens.removeHs(&mol);
    }

    const n = mol.numAtoms();
    const coords = try allocator.alloc([3]f32, n);
    errdefer allocator.free(coords);
    for (0..n) |i| {
        const c = if (mol.coords) |cs| cs[i] else [3]f64{ 0, 0, 0 };
        coords[i] = .{ @floatCast(c[0]), @floatCast(c[1]), @floatCast(c[2]) };
    }
    return .{ .mol = mol, .coords = coords };
}

/// Extract Mol3D from a pre-parsed SDF record, optionally stripping explicit hydrogens.
pub fn mol3DFromRecord(
    allocator: Allocator,
    src_mol: *const zchem.Mol,
    keep_h: bool,
) !Mol3D {
    // Re-build a clean copy via Molfile roundtrip so we own it safely.
    var mol = try cloneMolWithCoords(allocator, src_mol);
    errdefer mol.deinit();

    if (keep_h) {
        var has_h = false;
        for (mol.atoms.items) |a| {
            if (a.atomic_num == 1) {
                has_h = true;
                break;
            }
        }
        if (!has_h) {
            try zchem.hydrogens.addHsWithCoords(&mol);
        }
    } else {
        try zchem.hydrogens.removeHs(&mol);
    }

    const n = mol.numAtoms();
    const coords = try allocator.alloc([3]f32, n);
    errdefer allocator.free(coords);
    for (0..n) |i| {
        const c = if (mol.coords) |cs| cs[i] else [3]f64{ 0, 0, 0 };
        coords[i] = .{ @floatCast(c[0]), @floatCast(c[1]), @floatCast(c[2]) };
    }
    return .{ .mol = mol, .coords = coords };
}

fn cloneMolWithCoords(allocator: Allocator, src: *const zchem.Mol) !zchem.Mol {
    const text = try zchem.writeMolfile(allocator, @constCast(src), .{});
    defer allocator.free(text);
    return zchem.parseMolfile(allocator, text, .{
        .sanitize = true,
        .remove_hs = false,
    });
}
