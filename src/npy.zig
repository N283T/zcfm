//! NumPy `.npy` v1.0 writers (float32 2D C-order `<f4`, streaming 2D `<f4`,
//! int64 1D `<i8`) and CSV writer.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Fixed 128-byte aligned header size for streaming 2D `.npy` v1.0 files.
/// Prefix (10 B) + max shape dict (`<f4`, 64-bit dims: <= 99 B) + '\n' (1 B) <= 128 B.
const STREAM_HEADER_BYTES: usize = 128;

/// Chunk size for positional file writes (stays well below macOS `pwrite` 2 GiB single-call cap).
const MAX_WRITE_CHUNK: usize = 64 * 1024 * 1024;

fn formatNpyHeader128(comptime descr: []const u8, rows: usize, cols: usize) ![STREAM_HEADER_BYTES]u8 {
    const magic = "\x93NUMPY\x01\x00";
    var dict_buf: [STREAM_HEADER_BYTES]u8 = undefined;
    const dict = try std.fmt.bufPrint(
        &dict_buf,
        "{{'descr': '{s}', 'fortran_order': False, 'shape': ({d}, {d}), }}",
        .{ descr, rows, cols },
    );
    const prefix_len = magic.len + 2;
    if (prefix_len + dict.len + 1 > STREAM_HEADER_BYTES) return error.HeaderTooLarge;
    const header_len = STREAM_HEADER_BYTES - prefix_len;
    const pad_len = header_len - dict.len - 1;

    var header: [STREAM_HEADER_BYTES]u8 = undefined;
    @memcpy(header[0..magic.len], magic);
    std.mem.writeInt(u16, header[magic.len..][0..2], @intCast(header_len), .little);
    var pos: usize = prefix_len;
    @memcpy(header[pos..][0..dict.len], dict);
    pos += dict.len;
    @memset(header[pos..][0..pad_len], ' ');
    pos += pad_len;
    header[pos] = '\n';
    return header;
}

/// Streaming writer for a row-major `[rows, cols]` float32 `.npy` v1.0 file.
/// Writes a fixed 128-byte placeholder header on `init`, streams raw float32 chunks
/// with O(chunk) RAM via `writeRows`, and patches the exact final `(rows, cols)` shape
/// at file offset 0 in `finish`.
pub const NpyF32StreamWriter = struct {
    io: std.Io,
    file: std.Io.File,
    cols: usize,
    rows_written: usize = 0,
    file_offset: u64 = STREAM_HEADER_BYTES,
    closed: bool = false,

    pub fn init(io: std.Io, path: []const u8, cols: usize) !NpyF32StreamWriter {
        const file = try std.Io.Dir.cwd().createFile(io, path, .{});
        errdefer file.close(io);
        const placeholder = try formatNpyHeader128("<f4", 0, cols);
        try file.writePositionalAll(io, &placeholder, 0);
        return .{
            .io = io,
            .file = file,
            .cols = cols,
        };
    }

    pub fn writeRows(self: *NpyF32StreamWriter, data: []const f32) !void {
        if (self.closed) return error.WriterClosed;
        if (self.cols == 0) {
            if (data.len != 0) return error.ShapeMismatch;
            return;
        }
        if (data.len % self.cols != 0) return error.ShapeMismatch;
        if (data.len == 0) return;

        const raw = std.mem.sliceAsBytes(data);
        var pos: usize = 0;
        while (pos < raw.len) {
            const end = @min(pos + MAX_WRITE_CHUNK, raw.len);
            try self.file.writePositionalAll(self.io, raw[pos..end], self.file_offset);
            self.file_offset += @intCast(end - pos);
            pos = end;
        }
        self.rows_written += data.len / self.cols;
    }

    pub fn finish(self: *NpyF32StreamWriter) !void {
        if (self.closed) return;
        const header = try formatNpyHeader128("<f4", self.rows_written, self.cols);
        try self.file.writePositionalAll(self.io, &header, 0);
        self.file.close(self.io);
        self.closed = true;
    }

    pub fn deinit(self: *NpyF32StreamWriter) void {
        if (!self.closed) {
            self.file.close(self.io);
            self.closed = true;
        }
    }
};

/// Writes a 1D `[len]` int64 array as a NumPy `.npy` v1.0 file (`<i8`, shape `(len,)`).
pub fn writeNpyI64(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    data: []const i64,
) !void {
    const magic = "\x93NUMPY\x01\x00";
    var dict_buf: [256]u8 = undefined;
    const dict = try std.fmt.bufPrint(
        &dict_buf,
        "{{'descr': '<i8', 'fortran_order': False, 'shape': ({d},), }}",
        .{data.len},
    );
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

test "npy i64 1D roundtrip" {
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    const tmp_path = "/tmp/zcfm_test_npy_i64.npy";
    const offsets = [_]i64{ 0, 13, 27, 42, 10000000000 };
    try writeNpyI64(std.testing.allocator, io, tmp_path, &offsets);
    defer std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};

    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, tmp_path, std.testing.allocator, .limited(4096));
    defer std.testing.allocator.free(bytes);
    try std.testing.expectEqualSlices(u8, "\x93NUMPY\x01\x00", bytes[0..8]);
    const hlen = std.mem.readInt(u16, bytes[8..10], .little);
    try std.testing.expectEqual(@as(usize, 0), (10 + @as(usize, hlen)) % 64);
    try std.testing.expect(std.mem.indexOf(u8, bytes[10 .. 10 + hlen], "'descr': '<i8'") != null);
    try std.testing.expect(std.mem.indexOf(u8, bytes[10 .. 10 + hlen], "'shape': (5,)") != null);
    const body = bytes[10 + hlen ..];
    try std.testing.expectEqual(offsets.len * 8, body.len);
    const read_i64: []const i64 = @alignCast(std.mem.bytesAsSlice(i64, body));
    try std.testing.expectEqualSlices(i64, &offsets, read_i64);
}

test "npy f32 streaming writer multi-chunk and empty" {
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();

    // Multi-chunk streaming
    {
        const tmp_path = "/tmp/zcfm_test_npy_stream.npy";
        defer std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
        var w = try NpyF32StreamWriter.init(io, tmp_path, 3);
        defer w.deinit();
        try w.writeRows(&[_]f32{ 1.0, 2.0, 3.0 });
        try w.writeRows(&[_]f32{ 4.0, 5.0, 6.0, -7.5, 8.25, 0.0 });
        try w.finish();

        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, tmp_path, std.testing.allocator, .limited(4096));
        defer std.testing.allocator.free(bytes);
        try std.testing.expectEqualSlices(u8, "\x93NUMPY\x01\x00", bytes[0..8]);
        const hlen = std.mem.readInt(u16, bytes[8..10], .little);
        try std.testing.expectEqual(@as(usize, STREAM_HEADER_BYTES), 10 + @as(usize, hlen));
        try std.testing.expect(std.mem.indexOf(u8, bytes[10 .. 10 + hlen], "'shape': (3, 3)") != null);
        const body = bytes[10 + hlen ..];
        const expected = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -7.5, 8.25, 0.0 };
        const read_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, body));
        try std.testing.expectEqualSlices(f32, &expected, read_f32);
    }

    // Empty 0-row streaming
    {
        const tmp_path = "/tmp/zcfm_test_npy_stream_empty.npy";
        defer std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
        var w = try NpyF32StreamWriter.init(io, tmp_path, 512);
        defer w.deinit();
        try w.finish();

        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, tmp_path, std.testing.allocator, .limited(4096));
        defer std.testing.allocator.free(bytes);
        try std.testing.expectEqual(@as(usize, STREAM_HEADER_BYTES), bytes.len);
        try std.testing.expect(std.mem.indexOf(u8, bytes[10..], "'shape': (0, 512)") != null);
    }
}
