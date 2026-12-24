//! `zcfm` CLI — Pure-Zig Chemical Foundation Models suite.
//!
//! Commands:
//!   zcfm encode --model baby-omni|chemberta|molformer|unimol|monroe \
//!               --input <smiles.txt|mols.sdf> --out <out.npy|out.csv> \
//!               [--weights <path.safetensors>] [--dim N] [--pool mean|cls] \
//!               [--cpu|--gpu] [--batch-size N] [--seed N]
//!   zcfm list
//!   zcfm doctor

const std = @import("std");
const zchem = @import("zchem");
const zcfm = @import("zcfm");
const Allocator = std.mem.Allocator;

const ModelKind = enum {
    baby_omni,
    chemeleon,
    minimol,
    chemberta,
    molformer,
    unimol,
    unimol2,
    monroe,

    fn parse(s: []const u8) ?ModelKind {
        if (std.mem.eql(u8, s, "baby-omni") or std.mem.eql(u8, s, "baby_omni")) return .baby_omni;
        if (std.mem.eql(u8, s, "chemeleon")) return .chemeleon;
        if (std.mem.eql(u8, s, "minimol")) return .minimol;
        if (std.mem.eql(u8, s, "chemberta")) return .chemberta;
        if (std.mem.eql(u8, s, "molformer")) return .molformer;
        if (std.mem.eql(u8, s, "unimol")) return .unimol;
        if (std.mem.eql(u8, s, "unimol2") or std.mem.eql(u8, s, "unimol2-84m")) return .unimol2;
        if (std.mem.eql(u8, s, "monroe")) return .monroe;
        return null;
    }

    fn defaultFilename(self: ModelKind) []const u8 {
        return switch (self) {
            .baby_omni => "baby-omni.safetensors",
            .chemeleon => "chemeleon.safetensors",
            .minimol => "minimol.safetensors",
            .chemberta => "chemberta.safetensors",
            .molformer => "molformer.safetensors",
            .unimol => "unimol.safetensors",
            .unimol2 => "unimol2.safetensors",
            .monroe => "monroe.safetensors",
        };
    }

    fn defaultDim(self: ModelKind) usize {
        return switch (self) {
            .baby_omni => 512,
            .chemeleon => 2048,
            .minimol => 512,
            .chemberta => 384,
            .molformer => 768,
            .unimol => 512,
            .unimol2 => 768,
            .monroe => 720,
        };
    }
};

fn defaultWeightsPath(allocator: Allocator, io: std.Io, kind: ModelKind, env_home: ?[]const u8) ![]u8 {
    // Check repo-local weights/ first, then ~/.cache/zcfm/safetensors/
    const fname = kind.defaultFilename();
    const local = try std.fmt.allocPrint(allocator, "weights/{s}", .{fname});
    if (std.Io.Dir.cwd().access(io, local, .{})) |_| return local else |_| allocator.free(local);

    if (env_home) |home| {
        return std.fmt.allocPrint(allocator, "{s}/.cache/zcfm/safetensors/{s}", .{ home, fname });
    }
    return std.fmt.allocPrint(allocator, "weights/{s}", .{fname});
}

fn readSmilesLines(allocator: Allocator, io: std.Io, path: []const u8) !struct { items: [][]u8, raw: []u8 } {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(256 * 1024 * 1024));
    errdefer allocator.free(raw);
    var items: std.ArrayList([]u8) = .empty;
    errdefer items.deinit(allocator);
    var it = std.mem.splitScalar(u8, raw, '\n');
    while (it.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r");
        if (line.len == 0) continue;
        // Take first whitespace-delimited field as SMILES (ignore optional ID/name column).
        var tok_it = std.mem.tokenizeAny(u8, line, " \t");
        const smi = tok_it.next() orelse continue;
        try items.append(allocator, @constCast(smi));
    }
    return .{ .items = try items.toOwnedSlice(allocator), .raw = raw };
}

fn printUsage() void {
    std.debug.print(
        \\zcfm — Pure-Zig Chemical Foundation Models suite
        \\
        \\Usage:
        \\  zcfm encode --model <name> --input <smiles.txt|mols.sdf> --out <out.npy|out.csv> [options]
        \\  zcfm list
        \\  zcfm doctor
        \\
        \\Models: baby-omni, chemeleon, minimol, chemberta, molformer, unimol, unimol2, monroe
        \\Options:
        \\  --weights <path.safetensors>  Override default weights path
        \\  --dim <N>                     Matryoshka prefix dim (baby-omni: 64|128|256|512)
        \\  --pool <mean|cls>             Pooling mode (chemberta/molformer: mean; unimol/unimol2: cls)
        \\  --cpu | --gpu                 Select compute backend (default: --cpu)
        \\  --batch-size <N>              Batch size for batched GNN encoders (default: 256)
        \\  --seed <N>                    Conformer seed for SMILES -> 3D (default: 42)
        \\
    , .{});
}

fn cmdList(io: std.Io, env_home: ?[]const u8, allocator: Allocator) !void {
    const entries = [_]struct { name: []const u8, kind: ModelKind, input: []const u8, dim: []const u8 }{
        .{ .name = "baby-omni", .kind = .baby_omni, .input = "2D SMILES", .dim = "512 (MRL: 64/128/256/512)" },
        .{ .name = "chemeleon", .kind = .chemeleon, .input = "2D SMILES", .dim = "2048 (D-MPNN mean pool)" },
        .{ .name = "minimol", .kind = .minimol, .input = "2D SMILES", .dim = "512 (GINE+LapPE+RWSE)" },
        .{ .name = "chemberta", .kind = .chemberta, .input = "SMILES text", .dim = "384 (mean/cls)" },
        .{ .name = "molformer", .kind = .molformer, .input = "SMILES text", .dim = "768 (mean/cls, det. feature map)" },
        .{ .name = "unimol", .kind = .unimol, .input = "3D SDF or SMILES", .dim = "512 (cls/mean)" },
        .{ .name = "unimol2", .kind = .unimol2, .input = "3D SDF or SMILES", .dim = "768 (84M 2-track TriMul)" },
        .{ .name = "monroe", .kind = .monroe, .input = "3D SDF or SMILES", .dim = "720 (attn pool)" },
    };
    var buf: [256]u8 = undefined;
    for (entries) |e| {
        const p = try defaultWeightsPath(allocator, io, e.kind, env_home);
        defer allocator.free(p);
        const present = if (std.Io.Dir.cwd().access(io, p, .{})) |_| "OK" else |_| "missing";
        const line = try std.fmt.bufPrint(&buf, "{s:<12} dim={s:<32} input={s:<18} weights={s} ({s})\n", .{ e.name, e.dim, e.input, present, p });
        std.debug.print("{s}", .{line});
    }
}

fn cmdDoctor(allocator: Allocator, io: std.Io, env_home: ?[]const u8) !void {
    std.debug.print("zcfm doctor\n", .{});
    std.debug.print("  zchem version: {s}\n", .{zchem.version});
    var cpu_eng = try zcfm.ops.Engine.init(allocator, .cpu);
    defer cpu_eng.deinit();
    std.debug.print("  CPU backend:   {s} ({d} threads)\n", .{ cpu_eng.deviceName(), cpu_eng.n_threads });
    var diag: zcfm.metal.Diag = .{};
    if (zcfm.metal.Context.open(&diag)) |ctx_val| {
        var ctx = ctx_val;
        defer ctx.deinit();
        std.debug.print("  Metal backend: OK ({s})\n", .{ctx.name()});
    } else |err| {
        std.debug.print("  Metal backend: unavailable ({s}: {s})\n", .{ @errorName(err), diag.message() });
    }
    try cmdList(io, env_home, allocator);
}

fn cmdEncode(
    allocator: Allocator,
    io: std.Io,
    env_home: ?[]const u8,
    args: []const []const u8,
) !void {
    var model_str: ?[]const u8 = null;
    var input_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var weights_override: ?[]const u8 = null;
    var dim_opt: ?usize = null;
    var pool_str: ?[]const u8 = null;
    var backend: zcfm.ops.Backend = .cpu;
    var batch_size: usize = 256;
    var seed: u64 = 42;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--model") and i + 1 < args.len) {
            i += 1;
            model_str = args[i];
        } else if (std.mem.eql(u8, a, "--input") and i + 1 < args.len) {
            i += 1;
            input_path = args[i];
        } else if (std.mem.eql(u8, a, "--out") and i + 1 < args.len) {
            i += 1;
            out_path = args[i];
        } else if (std.mem.eql(u8, a, "--weights") and i + 1 < args.len) {
            i += 1;
            weights_override = args[i];
        } else if (std.mem.eql(u8, a, "--dim") and i + 1 < args.len) {
            i += 1;
            dim_opt = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--pool") and i + 1 < args.len) {
            i += 1;
            pool_str = args[i];
        } else if (std.mem.eql(u8, a, "--cpu")) {
            backend = .cpu;
        } else if (std.mem.eql(u8, a, "--gpu")) {
            backend = .metal;
        } else if (std.mem.eql(u8, a, "--batch-size") and i + 1 < args.len) {
            i += 1;
            batch_size = try std.fmt.parseInt(usize, args[i], 10);
            if (batch_size == 0) batch_size = 1;
        } else if (std.mem.eql(u8, a, "--seed") and i + 1 < args.len) {
            i += 1;
            seed = try std.fmt.parseInt(u64, args[i], 10);
        } else {
            std.debug.print("Unknown or incomplete argument: {s}\n", .{a});
            return error.InvalidArguments;
        }
    }

    const kind = ModelKind.parse(model_str orelse return error.MissingModel) orelse return error.UnknownModel;
    const in_file = input_path orelse return error.MissingInput;
    const out_file = out_path orelse return error.MissingOutput;

    const weights_path = if (weights_override) |w|
        try allocator.dupe(u8, w)
    else
        try defaultWeightsPath(allocator, io, kind, env_home);
    defer allocator.free(weights_path);

    var eng = try zcfm.ops.Engine.init(allocator, backend);
    defer eng.deinit();

    const is_sdf = std.mem.endsWith(u8, in_file, ".sdf") or std.mem.endsWith(u8, in_file, ".mol");
    var ids_list: std.ArrayList([]const u8) = .empty;
    defer ids_list.deinit(allocator);

    const out_dim = dim_opt orelse kind.defaultDim();
    var emb: std.ArrayList(f32) = .empty;
    defer emb.deinit(allocator);

    const t0 = std.Io.Clock.Timestamp.now(io, .awake);

    if (is_sdf) {
        const sdf_raw = try std.Io.Dir.cwd().readFileAlloc(io, in_file, allocator, .limited(256 * 1024 * 1024));
        defer allocator.free(sdf_raw);
        var freader = std.Io.Reader.fixed(sdf_raw);
        var reader = zchem.SdfReader.init(allocator, &freader, .{ .remove_hs = false });
        defer reader.deinit();
        var idx: usize = 0;

        switch (kind) {
            .unimol => {
                var model = try zcfm.unimol.UniMol.load(allocator, weights_path);
                defer model.deinit();
                const pool: zcfm.unimol.PoolMode = if (pool_str != null and std.mem.eql(u8, pool_str.?, "mean")) .mean else .cls;
                const row = try allocator.alloc(f32, model.embed_dim);
                defer allocator.free(row);
                while (try reader.next()) |rec_val| {
                    var rec = rec_val;
                    defer rec.deinit();
                    var m3d = try zcfm.conformer.mol3DFromRecord(allocator, &rec.mol, false);
                    defer m3d.deinit(allocator);
                    try model.encodeMol3D(&eng, allocator, &m3d, pool, row);
                    try emb.appendSlice(allocator, row[0..@min(out_dim, row.len)]);
                    try ids_list.append(allocator, try std.fmt.allocPrint(allocator, "mol_{d}", .{idx}));
                    idx += 1;
                }
            },
            .unimol2 => {
                var model = try zcfm.unimol2.UniMol2.load(allocator, weights_path);
                defer model.deinit();
                const pool: zcfm.unimol2.PoolMode = if (pool_str != null and std.mem.eql(u8, pool_str.?, "mean")) .mean else .cls;
                const row = try allocator.alloc(f32, model.embed_dim);
                defer allocator.free(row);
                while (try reader.next()) |rec_val| {
                    var rec = rec_val;
                    defer rec.deinit();
                    var m3d = try zcfm.conformer.mol3DFromRecord(allocator, &rec.mol, false);
                    defer m3d.deinit(allocator);
                    try model.encodeMol3D(&eng, allocator, &m3d, pool, row);
                    try emb.appendSlice(allocator, row[0..@min(out_dim, row.len)]);
                    try ids_list.append(allocator, try std.fmt.allocPrint(allocator, "mol_{d}", .{idx}));
                    idx += 1;
                }
            },
            .monroe => {
                var model = try zcfm.monroe.Monroe.load(allocator, weights_path);
                defer model.deinit();
                const row = try allocator.alloc(f32, model.hidden_dim);
                defer allocator.free(row);
                while (try reader.next()) |rec_val| {
                    var rec = rec_val;
                    defer rec.deinit();
                    var m3d = try zcfm.conformer.mol3DFromRecord(allocator, &rec.mol, true);
                    defer m3d.deinit(allocator);
                    var g = try zcfm.monroe.buildGraphFromMol3D(allocator, &m3d, model.use_stereo_edges);
                    defer g.deinit(allocator);
                    try model.encodeGraph(&eng, allocator, &g, row);
                    try emb.appendSlice(allocator, row[0..@min(out_dim, row.len)]);
                    try ids_list.append(allocator, try std.fmt.allocPrint(allocator, "mol_{d}", .{idx}));
                    idx += 1;
                }
            },
            else => {
                std.debug.print("SDF input is supported for 3D models (unimol, unimol2, monroe); got {s}\n", .{@tagName(kind)});
                return error.UnsupportedInputFormat;
            },
        }
    } else {
        const smi_data = try readSmilesLines(allocator, io, in_file);
        defer {
            allocator.free(smi_data.items);
            allocator.free(smi_data.raw);
        }
        const n = smi_data.items.len;
        try emb.ensureTotalCapacity(allocator, n * out_dim);

        switch (kind) {
            .baby_omni, .chemeleon => {
                var model = try zcfm.baby_omni.BabyOmni.load(allocator, weights_path);
                defer model.deinit();
                const smi_const = try allocator.alloc([]const u8, n);
                defer allocator.free(smi_const);
                for (smi_data.items, 0..) |s, si| smi_const[si] = s;
                try emb.resize(allocator, n * out_dim);
                var start: usize = 0;
                while (start < n) {
                    const end = @min(start + batch_size, n);
                    try model.encodeBatch(&eng, allocator, smi_const[start..end], emb.items[start * out_dim .. end * out_dim], out_dim);
                    for (smi_data.items[start..end]) |smi| try ids_list.append(allocator, smi);
                    start = end;
                }
            },
            .minimol => {
                var model = try zcfm.minimol.MiniMol.load(allocator, weights_path);
                defer model.deinit();
                const row = try allocator.alloc(f32, model.out_dim);
                defer allocator.free(row);
                for (smi_data.items) |smi| {
                    try model.encodeOne(&eng, allocator, smi, row);
                    try emb.appendSlice(allocator, row[0..@min(out_dim, row.len)]);
                    try ids_list.append(allocator, smi);
                }
            },
            .chemberta => {
                var model = try zcfm.chemberta.Chemberta.load(allocator, weights_path);
                defer model.deinit();
                const pool: zcfm.chemberta.PoolMode = if (pool_str != null and std.mem.eql(u8, pool_str.?, "cls")) .cls else .mean;
                const row = try allocator.alloc(f32, model.hidden_size);
                defer allocator.free(row);
                for (smi_data.items) |smi| {
                    try model.encodeOne(&eng, allocator, smi, pool, row);
                    try emb.appendSlice(allocator, row[0..out_dim]);
                    try ids_list.append(allocator, smi);
                }
            },
            .molformer => {
                var model = try zcfm.molformer.Molformer.load(allocator, weights_path);
                defer model.deinit();
                const pool: zcfm.molformer.PoolMode = if (pool_str != null and std.mem.eql(u8, pool_str.?, "cls")) .cls else .mean;
                const row = try allocator.alloc(f32, model.hidden_size);
                defer allocator.free(row);
                for (smi_data.items) |smi| {
                    try model.encodeOne(&eng, allocator, smi, pool, row);
                    try emb.appendSlice(allocator, row[0..out_dim]);
                    try ids_list.append(allocator, smi);
                }
            },
            .unimol => {
                var model = try zcfm.unimol.UniMol.load(allocator, weights_path);
                defer model.deinit();
                var tmodel = try zchem.embed.torsion_preferences.Model.init(allocator, .etkdg_v3);
                defer tmodel.deinit();
                const pool: zcfm.unimol.PoolMode = if (pool_str != null and std.mem.eql(u8, pool_str.?, "mean")) .mean else .cls;
                const row = try allocator.alloc(f32, model.embed_dim);
                defer allocator.free(row);
                for (smi_data.items) |smi| {
                    var m3d = try zcfm.conformer.mol3DFromSmiles(allocator, smi, false, seed, &tmodel);
                    defer m3d.deinit(allocator);
                    try model.encodeMol3D(&eng, allocator, &m3d, pool, row);
                    try emb.appendSlice(allocator, row[0..out_dim]);
                    try ids_list.append(allocator, smi);
                }
            },
            .unimol2 => {
                var model = try zcfm.unimol2.UniMol2.load(allocator, weights_path);
                defer model.deinit();
                var tmodel = try zchem.embed.torsion_preferences.Model.init(allocator, .etkdg_v3);
                defer tmodel.deinit();
                const pool: zcfm.unimol2.PoolMode = if (pool_str != null and std.mem.eql(u8, pool_str.?, "mean")) .mean else .cls;
                const row = try allocator.alloc(f32, model.embed_dim);
                defer allocator.free(row);
                for (smi_data.items) |smi| {
                    var m3d = try zcfm.conformer.mol3DFromSmiles(allocator, smi, false, seed, &tmodel);
                    defer m3d.deinit(allocator);
                    try model.encodeMol3D(&eng, allocator, &m3d, pool, row);
                    try emb.appendSlice(allocator, row[0..@min(out_dim, row.len)]);
                    try ids_list.append(allocator, smi);
                }
            },
            .monroe => {
                var model = try zcfm.monroe.Monroe.load(allocator, weights_path);
                defer model.deinit();
                var tmodel = try zchem.embed.torsion_preferences.Model.init(allocator, .etkdg_v3);
                defer tmodel.deinit();
                const row = try allocator.alloc(f32, model.hidden_dim);
                defer allocator.free(row);
                for (smi_data.items) |smi| {
                    var m3d = try zcfm.conformer.mol3DFromSmiles(allocator, smi, true, seed, &tmodel);
                    defer m3d.deinit(allocator);
                    var g = try zcfm.monroe.buildGraphFromMol3D(allocator, &m3d, model.use_stereo_edges);
                    defer g.deinit(allocator);
                    try model.encodeGraph(&eng, allocator, &g, row);
                    try emb.appendSlice(allocator, row[0..out_dim]);
                    try ids_list.append(allocator, smi);
                }
            },
        }
    }

    const elapsed = t0.untilNow(io);
    const n_rows = ids_list.items.len;
    if (std.mem.endsWith(u8, out_file, ".csv")) {
        try zcfm.npy.writeCsvF32(allocator, io, out_file, ids_list.items, emb.items, n_rows, out_dim);
    } else {
        try zcfm.npy.writeNpyF32(allocator, io, out_file, emb.items, n_rows, out_dim);
    }
    const ms: f64 = @as(f64, @floatFromInt(elapsed.raw.nanoseconds)) / 1e6;
    std.debug.print("Encoded {d} x {d} ({s}, {s}) in {d:.2} ms -> {s}\n", .{ n_rows, out_dim, @tagName(kind), @tagName(backend), ms, out_file });

    if (is_sdf) {
        for (ids_list.items) |s| allocator.free(s);
    }
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const env_home = init.environ_map.get("HOME");

    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len < 2) {
        printUsage();
        return;
    }
    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "list")) {
        try cmdList(io, env_home, allocator);
    } else if (std.mem.eql(u8, cmd, "doctor")) {
        try cmdDoctor(allocator, io, env_home);
    } else if (std.mem.eql(u8, cmd, "encode")) {
        try cmdEncode(allocator, io, env_home, args[2..]);
    } else if (std.mem.eql(u8, cmd, "-h") or std.mem.eql(u8, cmd, "--help")) {
        printUsage();
    } else {
        printUsage();
        return error.UnknownCommand;
    }
}
