//! Pure-Zig tokenizers for ChemBERTa-77M-MTR and MoLFormer-XL-both-10pct.
//!
//! - ChemBERTa: Replicates HF `AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MTR")`.
//!   Its published `tokenizer.json` has `merges: []` and `unk_token: null`, so ByteLevel BPE
//!   keeps only single-character tokens present in the vocabulary (silently dropping others,
//!   e.g. `'l'` in `Cl`, `'['`, `'@'`, `'H'`, `']'`, `'+'`, `'0'`) and wraps with `[CLS]=12`, `[SEP]=13`.
//! - MoLFormer: Replicates HF `AutoTokenizer.from_pretrained("ibm-research/MoLFormer-XL-both-10pct")`.
//!   Uses the exact SMILES regex pre-tokenizer:
//!   `(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])`
//!   maps tokens to vocab IDs (falling back to `<unk>=2361`), and wraps with `<bos>=0`, `<eos>=1`.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Vocab = struct {
    arena: std.heap.ArenaAllocator,
    map: std.StringHashMapUnmanaged(u32) = .empty,
    special_a: u32, // [CLS] or <bos>
    special_b: u32, // [SEP] or <eos>
    unk_id: ?u32, // null for ChemBERTa (drop unknown), 2361 for MoLFormer

    pub fn fromJsonArray(
        allocator: Allocator,
        vocab_json: []const u8,
        special_a: u32,
        special_b: u32,
        unk_id: ?u32,
    ) !Vocab {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        var map: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer map.deinit(allocator);

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, vocab_json, .{});
        defer parsed.deinit();
        if (parsed.value != .array) return error.InvalidVocab;

        for (parsed.value.array.items, 0..) |item, i| {
            if (item != .string) return error.InvalidVocab;
            const tok = try arena.allocator().dupe(u8, item.string);
            try map.put(allocator, tok, @intCast(i));
        }
        return .{
            .arena = arena,
            .map = map,
            .special_a = special_a,
            .special_b = special_b,
            .unk_id = unk_id,
        };
    }

    pub fn deinit(self: *Vocab, allocator: Allocator) void {
        self.map.deinit(allocator);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn lookup(self: *const Vocab, tok: []const u8) ?u32 {
        return self.map.get(tok);
    }
};

/// ChemBERTa-77M-MTR exact tokenization matching HF `tokenizer.json` (`merges: []`, `unk_token: null`).
pub fn tokenizeChemberta(
    allocator: Allocator,
    vocab: *const Vocab,
    smiles: []const u8,
    max_len: usize,
) ![]u32 {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(allocator);
    try ids.append(allocator, vocab.special_a); // [CLS] = 12
    const body_limit = if (max_len > 2) max_len - 2 else 0;
    for (smiles) |ch| {
        if (ids.items.len - 1 >= body_limit) break;
        const single = [_]u8{ch};
        if (vocab.lookup(&single)) |id| {
            try ids.append(allocator, id);
        }
        // Bytes not in single-char vocab are dropped, matching HF BPE with empty merges & unk_token=null.
    }
    try ids.append(allocator, vocab.special_b); // [SEP] = 13
    return ids.toOwnedSlice(allocator);
}

/// MoLFormer exact SMILES regex pre-tokenizer + vocab lookup + `<bos>` / `<eos>`.
/// Matches: `(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])`
pub fn tokenizeMolformer(
    allocator: Allocator,
    vocab: *const Vocab,
    smiles: []const u8,
    max_len: usize,
) ![]u32 {
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(allocator);
    try ids.append(allocator, vocab.special_a); // <bos> = 0
    const body_limit = if (max_len > 2) max_len - 2 else 0;

    var i: usize = 0;
    while (i < smiles.len and ids.items.len - 1 < body_limit) {
        const ch = smiles[i];
        var tok_end: usize = i;
        if (ch == '[') {
            if (std.mem.indexOfScalarPos(u8, smiles, i + 1, ']')) |close| {
                tok_end = close + 1;
            } else {
                i += 1;
                continue;
            }
        } else if (ch == 'B') {
            tok_end = if (i + 1 < smiles.len and smiles[i + 1] == 'r') i + 2 else i + 1;
        } else if (ch == 'C') {
            tok_end = if (i + 1 < smiles.len and smiles[i + 1] == 'l') i + 2 else i + 1;
        } else if (ch == '%' and i + 2 < smiles.len and std.ascii.isDigit(smiles[i + 1]) and std.ascii.isDigit(smiles[i + 2])) {
            tok_end = i + 3;
        } else if (isSingleSmilesToken(ch)) {
            tok_end = i + 1;
        } else {
            // Ignored by HF Split(behavior="Removed", invert=true)
            i += 1;
            continue;
        }
        const tok = smiles[i..tok_end];
        if (vocab.lookup(tok)) |id| {
            try ids.append(allocator, id);
        } else if (vocab.unk_id) |unk| {
            try ids.append(allocator, unk);
        }
        i = tok_end;
    }

    try ids.append(allocator, vocab.special_b); // <eos> = 1
    return ids.toOwnedSlice(allocator);
}

inline fn isSingleSmilesToken(ch: u8) bool {
    return switch (ch) {
        'N', 'O', 'S', 'P', 'F', 'I', 'b', 'c', 'n', 'o', 's', 'p', '(', ')', '.', '=', '#', '-', '+', '\\', '/', ':', '~', '@', '?', '>', '*', '$', '0'...'9' => true,
        else => false,
    };
}

test "molformer regex tokenizer" {
    const json = "[\"<bos>\",\"<eos>\",\"<pad>\",\"<mask>\",\"C\",\"c\",\"(\",\")\",\"1\",\"O\",\"Cl\",\"[N+]\",\"[O-]\",\"%10\",\"=\",\"<unk>\"]";
    var vocab = try Vocab.fromJsonArray(std.testing.allocator, json, 0, 1, 15);
    defer vocab.deinit(std.testing.allocator);
    const ids = try tokenizeMolformer(std.testing.allocator, &vocab, "Clc1([N+](=O)[O-])%10", 202);
    defer std.testing.allocator.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 0, 10, 5, 8, 6, 11, 6, 14, 9, 7, 12, 7, 13, 1 }, ids);
}

test "chemberta char-level empty-merges tokenizer" {
    const json = "[\"[PAD]\",\"[UNK]\",\"[CLS]\",\"[SEP]\",\"C\",\"c\",\"O\",\"-\"]";
    var vocab = try Vocab.fromJsonArray(std.testing.allocator, json, 2, 3, null);
    defer vocab.deinit(std.testing.allocator);
    const ids = try tokenizeChemberta(std.testing.allocator, &vocab, "Clc[O-]", 512);
    defer std.testing.allocator.free(ids);
    // 'l', '[', ']' are dropped
    try std.testing.expectEqualSlices(u32, &.{ 2, 4, 5, 6, 7, 3 }, ids);
}
