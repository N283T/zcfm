//! `zcfm` CLI — Pure-Zig Chemical Foundation Models suite.
//!
//! Commands:
//!   zcfm encode  --model baby-omni|chemeleon|minimol|chemberta|molformer|unimol|unimol2|monroe \
//!                --input <smiles.txt|mols.sdf> --out <out.npy|out.csv> \
//!                [--level mol|atom] [--offsets-out <offsets.npy>] \
//!                [--weights <path.safetensors>] [--dim N] [--pool mean|cls] \
//!                [--cpu|--gpu] [--batch-size N] [--seed N]
//!   zcfm predict --model chemberta-mtr|admet-ai \
//!                --input <smiles.txt> --out <out.csv|out.npy> \
//!                [--weights <path.safetensors>] [--cpu|--gpu] [--batch-size N]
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

fn defaultWeightsPathForFile(allocator: Allocator, io: std.Io, fname: []const u8, env_home: ?[]const u8) ![]u8 {
    // Check repo-local weights/ first, then ~/.cache/zcfm/safetensors/
    const local = try std.fmt.allocPrint(allocator, "weights/{s}", .{fname});
    if (std.Io.Dir.cwd().access(io, local, .{})) |_| return local else |_| allocator.free(local);

    if (env_home) |home| {
        return std.fmt.allocPrint(allocator, "{s}/.cache/zcfm/safetensors/{s}", .{ home, fname });
    }
    return std.fmt.allocPrint(allocator, "weights/{s}", .{fname});
}

fn defaultWeightsPath(allocator: Allocator, io: std.Io, kind: ModelKind, env_home: ?[]const u8) ![]u8 {
    return defaultWeightsPathForFile(allocator, io, kind.defaultFilename(), env_home);
}

const EncodeLevel = enum {
    mol,
    atom,

    fn parse(s: []const u8) ?EncodeLevel {
        if (std.mem.eql(u8, s, "mol")) return .mol;
        if (std.mem.eql(u8, s, "atom")) return .atom;
        return null;
    }
};

fn defaultOffsetsPath(allocator: Allocator, out_path: []const u8) ![]u8 {
    const slash = std.mem.lastIndexOfScalar(u8, out_path, '/');
    const base_start: usize = if (slash) |s| s + 1 else 0;
    const base = out_path[base_start..];
    const dot = std.mem.lastIndexOfScalar(u8, base, '.');
    const stem_end: usize = if (dot) |d| (if (d > 0) base_start + d else out_path.len) else out_path.len;
    return std.fmt.allocPrint(allocator, "{s}_offsets.npy", .{out_path[0..stem_end]});
}

fn readSmilesLines(allocator: Allocator, io: std.Io, path: []const u8) !struct { items: [][]u8, raw: []u8 } {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(1024 * 1024 * 1024));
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
        \\  zcfm encode  --model <name> --input <smiles.txt|mols.sdf> --out <out.npy|out.csv> [options]
        \\  zcfm predict --model <chemberta-mtr|admet-ai> --input <smiles.txt> --out <out.csv|out.npy> [options]
        \\  zcfm list
        \\  zcfm doctor
        \\
        \\Encode models:  baby-omni, chemeleon, minimol, chemberta, molformer, unimol, unimol2, monroe
        \\Predict models: chemberta-mtr (199 tasks), admet-ai (41 TDC endpoints)
        \\Options:
        \\  --level <mol|atom>            Embedding level (default: mol; atom supported for baby-omni, chemeleon)
        \\  --offsets-out <path.npy>      CSR int64 offsets output for --level atom (default: <out_stem>_offsets.npy)
        \\  --weights <path.safetensors>  Override default weights path
        \\  --dim <N>                     Matryoshka prefix dim (baby-omni: 64|128|256|512)
        \\  --pool <mean|cls>             Pooling mode (chemberta/molformer: mean; unimol/unimol2: cls)
        \\  --device <auto|cuda|metal|cpu> Select compute backend (default: cpu)
        \\  --cpu | --gpu                 Shorthand for --device cpu / native GPU
        \\  --batch-size <N>              Batch size for batched encoders/predictors (default: 256)
        \\  --seed <N>                    Conformer seed for SMILES -> 3D (default: 42)
        \\
    , .{});
}

fn cmdList(io: std.Io, env_home: ?[]const u8, allocator: Allocator) !void {
    const entries = [_]struct { name: []const u8, fname: []const u8, input: []const u8, dim: []const u8 }{
        .{ .name = "baby-omni", .fname = "baby-omni.safetensors", .input = "2D SMILES", .dim = "512 (MRL: 64/128/256/512)" },
        .{ .name = "chemeleon", .fname = "chemeleon.safetensors", .input = "2D SMILES", .dim = "2048 (D-MPNN mean pool)" },
        .{ .name = "minimol", .fname = "minimol.safetensors", .input = "2D SMILES", .dim = "512 (GINE+LapPE+RWSE)" },
        .{ .name = "chemberta", .fname = "chemberta.safetensors", .input = "SMILES text", .dim = "384 (mean/cls; MTR 199t)" },
        .{ .name = "molformer", .fname = "molformer.safetensors", .input = "SMILES text", .dim = "768 (mean/cls, det. feature map)" },
        .{ .name = "unimol", .fname = "unimol.safetensors", .input = "3D SDF or SMILES", .dim = "512 (cls/mean)" },
        .{ .name = "unimol2", .fname = "unimol2.safetensors", .input = "3D SDF or SMILES", .dim = "768 (84M 2-track TriMul)" },
        .{ .name = "monroe", .fname = "monroe.safetensors", .input = "3D SDF or SMILES", .dim = "720 (attn pool)" },
        .{ .name = "admet-ai", .fname = "admet-ai.safetensors", .input = "2D SMILES (predict)", .dim = "41 (31 clf + 10 reg TDC)" },
    };
    var buf: [256]u8 = undefined;
    for (entries) |e| {
        const p = try defaultWeightsPathForFile(allocator, io, e.fname, env_home);
        defer allocator.free(p);
        const present = if (std.Io.Dir.cwd().access(io, p, .{})) |_| "OK" else |_| "missing";
        const line = try std.fmt.bufPrint(&buf, "{s:<12} dim={s:<32} input={s:<20} weights={s} ({s})\n", .{ e.name, e.dim, e.input, present, p });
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
    var cuda_diag: zcfm.cuda.Diag = .{};
    if (zcfm.cuda.Context.open(&cuda_diag)) |ctx_val| {
        var ctx = ctx_val;
        defer ctx.deinit();
        std.debug.print("  CUDA backend:  OK ({s})\n", .{ctx.name()});
    } else |err| {
        std.debug.print("  CUDA backend:  unavailable ({s}: {s})\n", .{ @errorName(err), cuda_diag.message() });
    }
    try cmdList(io, env_home, allocator);
}

fn parseDevice(s: []const u8) !zcfm.ops.Backend {
    if (std.mem.eql(u8, s, "auto")) return .auto;
    if (std.mem.eql(u8, s, "cpu")) return .cpu;
    if (std.mem.eql(u8, s, "metal")) return .metal;
    if (std.mem.eql(u8, s, "cuda")) return .cuda;
    if (std.mem.eql(u8, s, "gpu")) return if (zcfm.cuda.enabled) .cuda else .metal;
    std.debug.print("Unknown device: {s} (expected auto|cuda|metal|cpu)\n", .{s});
    return error.InvalidArguments;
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
    var offsets_out_opt: ?[]const u8 = null;
    var level: EncodeLevel = .mol;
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
        } else if (std.mem.eql(u8, a, "--level") and i + 1 < args.len) {
            i += 1;
            level = EncodeLevel.parse(args[i]) orelse {
                std.debug.print("Unknown --level: {s} (expected mol|atom)\n", .{args[i]});
                return error.InvalidArguments;
            };
        } else if (std.mem.eql(u8, a, "--offsets-out") and i + 1 < args.len) {
            i += 1;
            offsets_out_opt = args[i];
        } else if (std.mem.eql(u8, a, "--weights") and i + 1 < args.len) {
            i += 1;
            weights_override = args[i];
        } else if (std.mem.eql(u8, a, "--dim") and i + 1 < args.len) {
            i += 1;
            dim_opt = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--pool") and i + 1 < args.len) {
            i += 1;
            pool_str = args[i];
        } else if (std.mem.eql(u8, a, "--device") and i + 1 < args.len) {
            i += 1;
            backend = try parseDevice(args[i]);
        } else if (std.mem.eql(u8, a, "--cpu")) {
            backend = .cpu;
        } else if (std.mem.eql(u8, a, "--gpu")) {
            backend = if (zcfm.cuda.enabled) .cuda else .metal;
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
    const is_sdf = std.mem.endsWith(u8, in_file, ".sdf") or std.mem.endsWith(u8, in_file, ".mol");
    const is_csv = std.mem.endsWith(u8, out_file, ".csv");

    if (level == .atom) {
        if (kind != .baby_omni and kind != .chemeleon) {
            std.debug.print("--level atom is supported only for baby-omni and chemeleon (got {s})\n", .{@tagName(kind)});
            return error.UnsupportedEncodeLevel;
        }
        if (is_sdf) {
            std.debug.print("--level atom requires SMILES input (got {s})\n", .{in_file});
            return error.UnsupportedInputFormat;
        }
        if (is_csv) {
            std.debug.print("--level atom requires a .npy output path (got {s})\n", .{out_file});
            return error.UnsupportedOutputFormat;
        }
    } else if (offsets_out_opt != null) {
        std.debug.print("--offsets-out is only valid with --level atom\n", .{});
        return error.InvalidArguments;
    }

    const weights_path = if (weights_override) |w|
        try allocator.dupe(u8, w)
    else
        try defaultWeightsPath(allocator, io, kind, env_home);
    defer allocator.free(weights_path);

    var eng = try zcfm.ops.Engine.init(allocator, backend);
    defer eng.deinit();

    // Streaming path for baby-omni / chemeleon (.npy output, both --level mol and --level atom)
    // keeps host RAM strictly O(batch_size) even on 100k-700k SMILES datasets.
    if ((kind == .baby_omni or kind == .chemeleon) and !is_sdf and !is_csv) {
        const smi_data = try readSmilesLines(allocator, io, in_file);
        defer {
            allocator.free(smi_data.items);
            allocator.free(smi_data.raw);
        }
        const n = smi_data.items.len;
        const smi_const = try allocator.alloc([]const u8, n);
        defer allocator.free(smi_const);
        for (smi_data.items, 0..) |s, si| smi_const[si] = s;

        var model = try zcfm.baby_omni.BabyOmni.load(allocator, weights_path);
        defer model.deinit();
        const out_dim = dim_opt orelse model.d_h;
        if (out_dim == 0 or out_dim > model.d_h) return error.InvalidDim;

        const t0 = std.Io.Clock.Timestamp.now(io, .awake);

        if (level == .atom) {
            const offsets_path = if (offsets_out_opt) |p|
                try allocator.dupe(u8, p)
            else
                try defaultOffsetsPath(allocator, out_file);
            defer allocator.free(offsets_path);

            var writer = try zcfm.npy.NpyF32StreamWriter.init(io, out_file, out_dim);
            defer writer.deinit();

            var all_offsets: std.ArrayList(i64) = .empty;
            defer all_offsets.deinit(allocator);
            try all_offsets.ensureTotalCapacity(allocator, n + 1);
            all_offsets.appendAssumeCapacity(0);

            var total_atoms: i64 = 0;
            var start: usize = 0;
            while (start < n) {
                const end = @min(start + batch_size, n);
                const nb = end - start;
                var res = try model.encodeAtomsBatch(&eng, allocator, smi_const[start..end], out_dim);
                defer res.deinit(allocator);
                try writer.writeRows(res.embeddings);
                for (1..nb + 1) |k| {
                    all_offsets.appendAssumeCapacity(total_atoms + @as(i64, res.offsets[k]));
                }
                total_atoms += @intCast(res.n_atoms);
                start = end;
            }

            try writer.finish();
            try zcfm.npy.writeNpyI64(allocator, io, offsets_path, all_offsets.items);

            const elapsed = t0.untilNow(io);
            const ms: f64 = @as(f64, @floatFromInt(elapsed.raw.nanoseconds)) / 1e6;
            std.debug.print(
                "Encoded {d} atoms ({d} mols) x {d} ({s}, {s}, atom) in {d:.2} ms -> {s} (offsets -> {s})\n",
                .{ total_atoms, n, out_dim, @tagName(kind), @tagName(eng.backend), ms, out_file, offsets_path },
            );
            return;
        } else {
            var writer = try zcfm.npy.NpyF32StreamWriter.init(io, out_file, out_dim);
            defer writer.deinit();

            const chunk_cap = @min(batch_size, @max(n, 1));
            const batch_buf = try allocator.alloc(f32, chunk_cap * out_dim);
            defer allocator.free(batch_buf);

            var start: usize = 0;
            while (start < n) {
                const end = @min(start + batch_size, n);
                const nb = end - start;
                const chunk_out = batch_buf[0 .. nb * out_dim];
                try model.encodeBatch(&eng, allocator, smi_const[start..end], chunk_out, out_dim);
                try writer.writeRows(chunk_out);
                start = end;
            }
            try writer.finish();

            const elapsed = t0.untilNow(io);
            const ms: f64 = @as(f64, @floatFromInt(elapsed.raw.nanoseconds)) / 1e6;
            std.debug.print(
                "Encoded {d} x {d} ({s}, {s}) in {d:.2} ms -> {s}\n",
                .{ n, out_dim, @tagName(kind), @tagName(eng.backend), ms, out_file },
            );
            return;
        }
    }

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
                const d = model.hidden_dim;
                const copy_dim = @min(out_dim, d);
                var graphs: std.ArrayList(zcfm.monroe.GraphInput) = .empty;
                defer {
                    for (graphs.items) |*g| g.deinit(allocator);
                    graphs.deinit(allocator);
                }
                const batch_out = try allocator.alloc(f32, batch_size * d);
                defer allocator.free(batch_out);
                while (try reader.next()) |rec_val| {
                    var rec = rec_val;
                    defer rec.deinit();
                    var m3d = try zcfm.conformer.mol3DFromRecord(allocator, &rec.mol, true);
                    defer m3d.deinit(allocator);
                    const g = try zcfm.monroe.buildGraphFromMol3D(allocator, &m3d, model.use_stereo_edges);
                    try graphs.append(allocator, g);
                    try ids_list.append(allocator, try std.fmt.allocPrint(allocator, "mol_{d}", .{idx}));
                    idx += 1;
                    if (graphs.items.len == batch_size) {
                        const nb = graphs.items.len;
                        try model.encodeGraphsBatch(&eng, allocator, graphs.items, batch_out[0 .. nb * d]);
                        for (0..nb) |bi| try emb.appendSlice(allocator, batch_out[bi * d ..][0..copy_dim]);
                        for (graphs.items) |*gi| gi.deinit(allocator);
                        graphs.clearRetainingCapacity();
                    }
                }
                if (graphs.items.len > 0) {
                    const nb = graphs.items.len;
                    try model.encodeGraphsBatch(&eng, allocator, graphs.items, batch_out[0 .. nb * d]);
                    for (0..nb) |bi| try emb.appendSlice(allocator, batch_out[bi * d ..][0..copy_dim]);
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
                const d = model.out_dim;
                const copy_dim = @min(out_dim, d);
                const smi_const = try allocator.alloc([]const u8, n);
                defer allocator.free(smi_const);
                for (smi_data.items, 0..) |s, si| smi_const[si] = s;
                const batch_out = try allocator.alloc(f32, @min(batch_size, @max(n, 1)) * d);
                defer allocator.free(batch_out);
                var start: usize = 0;
                while (start < n) {
                    const end = @min(start + batch_size, n);
                    const nb = end - start;
                    try model.encodeBatch(&eng, allocator, smi_const[start..end], batch_out[0 .. nb * d]);
                    for (0..nb) |bi| try emb.appendSlice(allocator, batch_out[bi * d ..][0..copy_dim]);
                    for (smi_data.items[start..end]) |smi| try ids_list.append(allocator, smi);
                    start = end;
                }
            },
            .chemberta => {
                var model = try zcfm.chemberta.Chemberta.load(allocator, weights_path);
                defer model.deinit();
                const pool: zcfm.chemberta.PoolMode = if (pool_str != null and std.mem.eql(u8, pool_str.?, "cls")) .cls else .mean;
                const d = model.hidden_size;
                const copy_dim = @min(out_dim, d);
                const smi_const = try allocator.alloc([]const u8, n);
                defer allocator.free(smi_const);
                for (smi_data.items, 0..) |s, si| smi_const[si] = s;
                const batch_out = try allocator.alloc(f32, @min(batch_size, @max(n, 1)) * d);
                defer allocator.free(batch_out);
                var start: usize = 0;
                while (start < n) {
                    const end = @min(start + batch_size, n);
                    const nb = end - start;
                    try model.encodeBatch(&eng, allocator, smi_const[start..end], pool, batch_out[0 .. nb * d]);
                    for (0..nb) |bi| try emb.appendSlice(allocator, batch_out[bi * d ..][0..copy_dim]);
                    for (smi_data.items[start..end]) |smi| try ids_list.append(allocator, smi);
                    start = end;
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
                const d = model.hidden_dim;
                const copy_dim = @min(out_dim, d);
                const max_b = @min(batch_size, @max(n, 1));
                const batch_out = try allocator.alloc(f32, max_b * d);
                defer allocator.free(batch_out);
                var start: usize = 0;
                while (start < n) {
                    const end = @min(start + batch_size, n);
                    const nb = end - start;
                    var graphs = try allocator.alloc(zcfm.monroe.GraphInput, nb);
                    var built: usize = 0;
                    defer {
                        for (graphs[0..built]) |*gi| gi.deinit(allocator);
                        allocator.free(graphs);
                    }
                    for (smi_data.items[start..end], 0..) |smi, bi| {
                        var m3d = try zcfm.conformer.mol3DFromSmiles(allocator, smi, true, seed, &tmodel);
                        defer m3d.deinit(allocator);
                        graphs[bi] = try zcfm.monroe.buildGraphFromMol3D(allocator, &m3d, model.use_stereo_edges);
                        built += 1;
                    }
                    try model.encodeGraphsBatch(&eng, allocator, graphs, batch_out[0 .. nb * d]);
                    for (0..nb) |bi| try emb.appendSlice(allocator, batch_out[bi * d ..][0..copy_dim]);
                    for (smi_data.items[start..end]) |smi| try ids_list.append(allocator, smi);
                    start = end;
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
    std.debug.print("Encoded {d} x {d} ({s}, {s}) in {d:.2} ms -> {s}\n", .{ n_rows, out_dim, @tagName(kind), @tagName(eng.backend), ms, out_file });

    if (is_sdf) {
        for (ids_list.items) |s| allocator.free(s);
    }
}

fn cmdPredict(
    allocator: Allocator,
    io: std.Io,
    env_home: ?[]const u8,
    args: []const []const u8,
) !void {
    var model_str: ?[]const u8 = null;
    var input_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var weights_override: ?[]const u8 = null;
    var backend: zcfm.ops.Backend = .cpu;
    var batch_size: usize = 256;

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
        } else if (std.mem.eql(u8, a, "--device") and i + 1 < args.len) {
            i += 1;
            backend = try parseDevice(args[i]);
        } else if (std.mem.eql(u8, a, "--cpu")) {
            backend = .cpu;
        } else if (std.mem.eql(u8, a, "--gpu")) {
            backend = if (zcfm.cuda.enabled) .cuda else .metal;
        } else if (std.mem.eql(u8, a, "--batch-size") and i + 1 < args.len) {
            i += 1;
            batch_size = try std.fmt.parseInt(usize, args[i], 10);
            if (batch_size == 0) batch_size = 1;
        } else {
            std.debug.print("Unknown or incomplete argument: {s}\n", .{a});
            return error.InvalidArguments;
        }
    }

    const mname = model_str orelse return error.MissingModel;
    const in_file = input_path orelse return error.MissingInput;
    const out_file = out_path orelse return error.MissingOutput;

    const is_chemberta_mtr = std.mem.eql(u8, mname, "chemberta-mtr") or std.mem.eql(u8, mname, "chemberta_mtr");
    const is_admet_ai = std.mem.eql(u8, mname, "admet-ai") or std.mem.eql(u8, mname, "admet_ai");
    if (!is_chemberta_mtr and !is_admet_ai) {
        std.debug.print("Unknown predict model: {s} (expected chemberta-mtr or admet-ai)\n", .{mname});
        return error.UnknownModel;
    }

    const default_fname: []const u8 = if (is_chemberta_mtr) "chemberta.safetensors" else "admet-ai.safetensors";
    const weights_path = if (weights_override) |w|
        try allocator.dupe(u8, w)
    else
        try defaultWeightsPathForFile(allocator, io, default_fname, env_home);
    defer allocator.free(weights_path);

    const smi_data = try readSmilesLines(allocator, io, in_file);
    defer {
        allocator.free(smi_data.items);
        allocator.free(smi_data.raw);
    }
    const n = smi_data.items.len;
    const smi_const = try allocator.alloc([]const u8, n);
    defer allocator.free(smi_const);
    for (smi_data.items, 0..) |s, si| smi_const[si] = s;

    var eng = try zcfm.ops.Engine.init(allocator, backend);
    defer eng.deinit();

    const t0 = std.Io.Clock.Timestamp.now(io, .awake);
    var n_tasks: usize = 0;

    if (is_chemberta_mtr) {
        var model = try zcfm.chemberta.Chemberta.load(allocator, weights_path);
        defer model.deinit();
        n_tasks = model.num_mtr_tasks;
        if (n_tasks == 0) return error.MissingRegressionHead;
        const preds = try allocator.alloc(f32, n * n_tasks);
        defer allocator.free(preds);
        var start: usize = 0;
        while (start < n) {
            const end = @min(start + batch_size, n);
            try model.predictMtrBatch(&eng, allocator, smi_const[start..end], preds[start * n_tasks .. end * n_tasks]);
            start = end;
        }
        const elapsed = t0.untilNow(io);
        if (std.mem.endsWith(u8, out_file, ".csv")) {
            var name_arena = std.heap.ArenaAllocator.init(allocator);
            defer name_arena.deinit();
            const cols = try allocator.alloc([]const u8, n_tasks);
            defer allocator.free(cols);
            for (0..n_tasks) |ti| {
                cols[ti] = try std.fmt.allocPrint(name_arena.allocator(), "task_{d}", .{ti});
            }
            try zcfm.npy.writeCsvF32Named(allocator, io, out_file, smi_const, cols, preds, n, n_tasks);
        } else {
            try zcfm.npy.writeNpyF32(allocator, io, out_file, preds, n, n_tasks);
        }
        const ms: f64 = @as(f64, @floatFromInt(elapsed.raw.nanoseconds)) / 1e6;
        std.debug.print("Predicted {d} x {d} (chemberta-mtr, {s}) in {d:.2} ms -> {s}\n", .{ n, n_tasks, @tagName(eng.backend), ms, out_file });
    } else {
        var model = try zcfm.admet_ai.AdmetAi.load(allocator, weights_path);
        defer model.deinit();
        n_tasks = model.totalTasks();
        const preds = try allocator.alloc(f32, n * n_tasks);
        defer allocator.free(preds);
        var start: usize = 0;
        while (start < n) {
            const end = @min(start + batch_size, n);
            try model.predictBatch(&eng, allocator, smi_const[start..end], preds[start * n_tasks .. end * n_tasks]);
            start = end;
        }
        const elapsed = t0.untilNow(io);
        if (std.mem.endsWith(u8, out_file, ".csv")) {
            try zcfm.npy.writeCsvF32Named(allocator, io, out_file, smi_const, model.task_names, preds, n, n_tasks);
        } else {
            try zcfm.npy.writeNpyF32(allocator, io, out_file, preds, n, n_tasks);
        }
        const ms: f64 = @as(f64, @floatFromInt(elapsed.raw.nanoseconds)) / 1e6;
        std.debug.print("Predicted {d} x {d} (admet-ai, {s}) in {d:.2} ms -> {s}\n", .{ n, n_tasks, @tagName(eng.backend), ms, out_file });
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
    } else if (std.mem.eql(u8, cmd, "predict")) {
        try cmdPredict(allocator, io, env_home, args[2..]);
    } else if (std.mem.eql(u8, cmd, "-h") or std.mem.eql(u8, cmd, "--help")) {
        printUsage();
    } else {
        printUsage();
        return error.UnknownCommand;
    }
}

test "defaultOffsetsPath handles extensions, subdirs, and hidden files" {
    const alloc = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "atoms.npy", "atoms_offsets.npy" },
        .{ "/tmp/dir.v1/atoms.npy", "/tmp/dir.v1/atoms_offsets.npy" },
        .{ "/tmp/dir.v1/atoms", "/tmp/dir.v1/atoms_offsets.npy" },
        .{ ".hidden", ".hidden_offsets.npy" },
        .{ "a/b/.hidden.npy", "a/b/.hidden_offsets.npy" },
    };
    for (cases) |c| {
        const got = try defaultOffsetsPath(alloc, c[0]);
        defer alloc.free(got);
        try std.testing.expectEqualStrings(c[1], got);
    }
}

test "EncodeLevel parse" {
    try std.testing.expectEqual(EncodeLevel.mol, EncodeLevel.parse("mol").?);
    try std.testing.expectEqual(EncodeLevel.atom, EncodeLevel.parse("atom").?);
    try std.testing.expectEqual(@as(?EncodeLevel, null), EncodeLevel.parse("bond"));
}
