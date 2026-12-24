//! Zero-copy mmap safetensors loader (adapted from zfold/src/safetensors.zig).
//!
//! Format specification:
//!   - bytes [0..8]: u64 little-endian header length `N`
//!   - bytes [8..8+N]: UTF-8 JSON mapping tensor names to `{dtype, shape, data_offsets: [start, end]}`
//!   - bytes [8+N..]: raw little-endian tensor data; `data_offsets` are relative to `8 + N`.

const std = @import("std");
const posix = std.posix;
const Allocator = std.mem.Allocator;

pub const DType = enum {
    f32,
    bf16,
    f16,
    i32,
    i64,
    i8,
    u8,
    bool_,

    pub fn parse(s: []const u8) ?DType {
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        if (std.mem.eql(u8, s, "I8")) return .i8;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "BOOL")) return .bool_;
        return null;
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .f32, .i32 => 4,
            .bf16, .f16 => 2,
            .i64 => 8,
            .i8, .u8, .bool_ => 1,
        };
    }
};

pub const TensorInfo = struct {
    dtype: DType,
    ndim: u8,
    shape: [6]usize,
    offset: usize, // absolute byte offset within the mmap'd file
    len: usize,

    pub fn numel(self: TensorInfo) usize {
        var n: usize = 1;
        for (self.shape[0..self.ndim]) |d| n *= d;
        return n;
    }
};

pub const Store = struct {
    allocator: Allocator,
    arena: std.heap.ArenaAllocator,
    data: []align(std.heap.page_size_min) const u8,
    tensors: std.StringHashMapUnmanaged(TensorInfo) = .empty,
    metadata: std.StringHashMapUnmanaged([]const u8) = .empty,

    pub fn open(allocator: Allocator, path: []const u8) !Store {
        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const stat = try file.stat(io);
        if (stat.size < 8) return error.InvalidSafetensors;
        const size: usize = @intCast(stat.size);
        const mapped = try posix.mmap(
            null,
            size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        errdefer posix.munmap(mapped);

        const header_len = std.mem.readInt(u64, mapped[0..8], .little);
        if (header_len == 0 or header_len > 128 * 1024 * 1024 or 8 + header_len > mapped.len) {
            return error.InvalidSafetensors;
        }
        const data_base: usize = @intCast(8 + header_len);
        const header_json = mapped[8..data_base];

        var store: Store = .{
            .allocator = allocator,
            .arena = std.heap.ArenaAllocator.init(allocator),
            .data = mapped,
        };
        errdefer {
            store.tensors.deinit(allocator);
            store.metadata.deinit(allocator);
            store.arena.deinit();
        }

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, header_json, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidSafetensors;

        var obj_it = parsed.value.object.iterator();
        while (obj_it.next()) |kv| {
            const name = kv.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) {
                if (kv.value_ptr.* == .object) {
                    var mit = kv.value_ptr.object.iterator();
                    while (mit.next()) |mkv| {
                        if (mkv.value_ptr.* == .string) {
                            const k = try store.arena.allocator().dupe(u8, mkv.key_ptr.*);
                            const v = try store.arena.allocator().dupe(u8, mkv.value_ptr.string);
                            try store.metadata.put(allocator, k, v);
                        }
                    }
                }
                continue;
            }
            if (kv.value_ptr.* != .object) return error.InvalidSafetensors;
            const meta = kv.value_ptr.object;

            const dtype_val = meta.get("dtype") orelse return error.InvalidSafetensors;
            if (dtype_val != .string) return error.InvalidSafetensors;
            const dtype = DType.parse(dtype_val.string) orelse return error.UnsupportedDType;

            const shape_val = meta.get("shape") orelse return error.InvalidSafetensors;
            if (shape_val != .array or shape_val.array.items.len > 6) return error.InvalidSafetensors;
            var shape: [6]usize = .{ 1, 1, 1, 1, 1, 1 };
            for (shape_val.array.items, 0..) |dim_v, d| {
                if (dim_v != .integer or dim_v.integer < 0) return error.InvalidSafetensors;
                shape[d] = @intCast(dim_v.integer);
            }

            const off_val = meta.get("data_offsets") orelse return error.InvalidSafetensors;
            if (off_val != .array or off_val.array.items.len != 2) return error.InvalidSafetensors;
            if (off_val.array.items[0] != .integer or off_val.array.items[1] != .integer) return error.InvalidSafetensors;
            if (off_val.array.items[0].integer < 0 or off_val.array.items[1].integer < 0) return error.InvalidSafetensors;
            const s_off: usize = @intCast(off_val.array.items[0].integer);
            const e_off: usize = @intCast(off_val.array.items[1].integer);
            if (e_off < s_off or e_off > mapped.len - data_base) return error.InvalidSafetensors;

            const key_copy = try store.arena.allocator().dupe(u8, name);
            try store.tensors.put(allocator, key_copy, .{
                .dtype = dtype,
                .ndim = @intCast(shape_val.array.items.len),
                .shape = shape,
                .offset = data_base + s_off,
                .len = e_off - s_off,
            });
        }
        return store;
    }

    pub fn deinit(self: *Store) void {
        posix.munmap(self.data);
        self.tensors.deinit(self.allocator);
        self.metadata.deinit(self.allocator);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn get(self: *const Store, name: []const u8) ?TensorInfo {
        return self.tensors.get(name);
    }

    pub fn getMeta(self: *const Store, key: []const u8) ?[]const u8 {
        return self.metadata.get(key);
    }

    pub fn rawBytes(self: *const Store, info: TensorInfo) []const u8 {
        return self.data[info.offset .. info.offset + info.len];
    }

    /// Zero-copy slice when tensor is F32 and 4-byte aligned (safetensors header may not be aligned).
    pub fn allocF32(self: *const Store, allocator: Allocator, name: []const u8) ![]f32 {
        const info = self.tensors.get(name) orelse return error.MissingTensor;
        const n = info.numel();
        const dst = try allocator.alloc(f32, n);
        errdefer allocator.free(dst);
        try self.copyAsF32(name, dst);
        return dst;
    }

    pub fn copyAsF32(self: *const Store, name: []const u8, dst: []f32) !void {
        const info = self.tensors.get(name) orelse return error.MissingTensor;
        const n = info.numel();
        if (dst.len != n) return error.ShapeMismatch;
        const raw = self.rawBytes(info);
        switch (info.dtype) {
            .f32 => @memcpy(std.mem.sliceAsBytes(dst), raw),
            .bf16 => {
                for (0..n) |i| {
                    const bits: u32 = @as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16;
                    dst[i] = @bitCast(bits);
                }
            },
            .f16 => {
                for (0..n) |i| {
                    const h: f16 = @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
                    dst[i] = @floatCast(h);
                }
            },
            else => return error.UnsupportedDType,
        }
    }

    pub fn allocI64(self: *const Store, allocator: Allocator, name: []const u8) ![]i64 {
        const info = self.tensors.get(name) orelse return error.MissingTensor;
        if (info.dtype != .i64) return error.UnsupportedDType;
        const n = info.numel();
        const dst = try allocator.alloc(i64, n);
        @memcpy(std.mem.sliceAsBytes(dst), self.rawBytes(info));
        return dst;
    }
};
