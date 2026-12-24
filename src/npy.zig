//! NumPy `.npy` v1.0 writer (float32 2D C-order `<f4`) and CSV writer.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Writes a row-major `[rows, cols]` f32 matrix as a NumPy `.npy` v1.0 file.
/// Directly readable by `np.load(...)` and `ztab`.
pub fn writeNpyF32(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    data: []const f32,
    rows: usize,
    cols: usize,
) !void {
    if (data.len != rows * cols) return error.ShapeMismatch;

    const magic = "\x93NUMPY\x01\x00";
    var dict_buf: [256]u8 = undefined;
    const dict = try std.fmt.bufPrint(
        &dict_buf,
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({d}, {d}), }}",
        .{ rows, cols },
    );
    // Pad header so (magic(8) + len(2) + dict + pad + '\n') is a multiple of 64 bytes.
    const prefix_len = magic.len + 2;
    const total_unpadded = prefix_len + dict.len + 1;
    const padded_total = ((total_unpadded + 63) / 64) * 64;
    const header_len = padded_total - prefix_len;
    const pad_len = header_len - dict.len - 1;

    var header = try allocator.alloc(u8, padded_total);
    defer allocator.free(header);
    @memcpy(header[0..magic.len], magic);
    std.mem.writeInt(u16, header[magic.len..][0..2], @intCast(header_len), .little);
    var pos: usize = prefix_len;
    @memcpy(header[pos..][0..dict.len], dict);
    pos += dict.len;
    @memset(header[pos..][0..pad_len], ' ');
    pos += pad_len;
    header[pos] = '\n';

    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, header);
    try file.writeStreamingAll(io, std.mem.sliceAsBytes(data));
}

/// Writes a row-major `[rows, cols]` f32 matrix as CSV with optional ID column and custom column names.
pub fn writeCsvF32Named(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    ids: []const []const u8,
    col_names: ?[]const []const u8,
    data: []const f32,
    rows: usize,
    cols: usize,
) !void {
    if (data.len != rows * cols) return error.ShapeMismatch;
    if (ids.len != rows) return error.ShapeMismatch;
    if (col_names) |cn| if (cn.len != cols) return error.ShapeMismatch;

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);

    try out.appendSlice(allocator, "id");
    var num_buf: [64]u8 = undefined;
    if (col_names) |cn| {
        for (cn) |name| {
            try out.append(allocator, ',');
            try out.appendSlice(allocator, name);
        }
    } else {
        for (0..cols) |j| {
            const s = try std.fmt.bufPrint(&num_buf, ",dim_{d}", .{j});
            try out.appendSlice(allocator, s);
        }
    }
    try out.append(allocator, '\n');

    for (0..rows) |i| {
        const id = ids[i];
        const needs_quote = std.mem.indexOfAny(u8, id, ",\"\n\r") != null;
        if (needs_quote) {
            try out.append(allocator, '"');
            for (id) |c| {
                if (c == '"') try out.append(allocator, '"');
                try out.append(allocator, c);
            }
            try out.append(allocator, '"');
        } else {
            try out.appendSlice(allocator, id);
        }
        const row = data[i * cols ..][0..cols];
        for (row) |v| {
            const s = try std.fmt.bufPrint(&num_buf, ",{d:.7}", .{v});
            try out.appendSlice(allocator, s);
        }
        try out.append(allocator, '\n');
    }

    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, out.items);
}

/// Writes a row-major `[rows, cols]` f32 matrix as CSV with optional ID column.
pub fn writeCsvF32(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    ids: []const []const u8,
    data: []const f32,
    rows: usize,
    cols: usize,
) !void {
    return writeCsvF32Named(allocator, io, path, ids, null, data, rows, cols);
}

test "npy roundtrip header alignment" {
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    const tmp_path = "/tmp/zcfm_test_npy.npy";
    const vals = [_]f32{ 1.0, -2.5, 3.25, 0.0, 4.75, -0.125 };
    try writeNpyF32(std.testing.allocator, io, tmp_path, &vals, 2, 3);
    defer std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};

    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, tmp_path, std.testing.allocator, .limited(4096));
    defer std.testing.allocator.free(bytes);
    try std.testing.expectEqualSlices(u8, "\x93NUMPY\x01\x00", bytes[0..8]);
    const hlen = std.mem.readInt(u16, bytes[8..10], .little);
    try std.testing.expectEqual(@as(usize, 0), (10 + @as(usize, hlen)) % 64);
    const body = bytes[10 + hlen ..];
    try std.testing.expectEqual(vals.len * 4, body.len);
    const read_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, body));
    try std.testing.expectEqualSlices(f32, &vals, read_f32);
}
