const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;

/// Zero-dependency Safetensors parser + Loop4-HC v3.0 Pre-Folded FP32 Bridge Builder.
/// Matches `0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B` (`loop4hc-mlx/loop4hc_mlx/bridge.py`) bit-accurately.
pub const MAX_EXTRA_PASSES: usize = 3; // T up to 4 (passes p = 1, 2, 3)
pub const NUM_MIXERS: usize = 4;

pub const LoopConfig = struct {
    sidecar_path: []const u8 = "",
    num_passes: usize = 1, // T = 1 (off), 2, 3, or 4
    prompt_split: bool = false, // true -> T_prompt=1 -> T_gen=T (forks Pass-0 states)
    loop_cd_omega: f32 = 0.0, // optional LoopCD-Hidden extrapolation (e.g. 0.15)
};

pub const PassOffsets = struct {
    q_horizon: u64 = 0, // [hc_count, query_dim]
    slot_biases: u64 = 0, // [num_candidates, hc_count]
    g_state_eff: u64 = 0, // [hc_count, hidden_size] (g_open_eff for WE, g_state_eff for Mixer)
    g_mix_eff: u64 = 0, // [hc_count, hidden_size] (g_mix_eff for WE, gamma_eff for Mixer)
};

pub const ModuleOffsets = struct {
    q_proj_t: u64 = 0, // [hc_count, query_dim, hidden_size] (transposed for coalesced dot!)
    k_proj_t: u64 = 0, // [hc_count, query_dim, hidden_size]
    norm_s_w1: u64 = 0, // [hc_count, hidden_size] = 1.0 + norm_s.weight (or norm.weight)
    norm_a_w1: u64 = 0, // [hc_count, hidden_size] = 1.0 + norm_a.weight (WE only)
    mat_a: u64 = 0, // [rank, cat_dim] (entry_a: [128, 16384], mix_a: [128, 8192])
    mat_b: u64 = 0, // [stream_dim, rank] (entry_b / mix_b: [8192, 128])
    passes: [MAX_EXTRA_PASSES]PassOffsets = @splat(.{}),
};

pub const SafetensorEntry = struct {
    dtype: Dtype,
    shape: [4]usize = .{ 0, 0, 0, 0 },
    n_dims: usize = 0,
    data_start: usize = 0,
    data_end: usize = 0,

    pub const Dtype = enum { f32, bf16, f16 };

    pub fn numel(self: SafetensorEntry) usize {
        if (self.n_dims == 0) return 0;
        var n: usize = 1;
        for (0..self.n_dims) |i| n *= self.shape[i];
        return n;
    }
};

pub const SafetensorsFile = struct {
    allocator: Allocator,
    data: []const u8,
    entries: std.StringHashMapUnmanaged(SafetensorEntry) = .empty,

    pub fn parseSlice(allocator: Allocator, bytes: []const u8) !SafetensorsFile {
        if (bytes.len < 8) return error.InvalidSafetensors;
        const hdr_len = std.mem.readInt(u64, bytes[0..8], .little);
        if (hdr_len == 0 or 8 + hdr_len > bytes.len) return error.InvalidSafetensors;
        const hdr_bytes = bytes[8 .. 8 + hdr_len];
        const data_base: usize = @intCast(8 + hdr_len);

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, hdr_bytes, .{});
        defer parsed.deinit();

        const root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidSafetensors,
        };

        var entries: std.StringHashMapUnmanaged(SafetensorEntry) = .empty;
        errdefer {
            var it = entries.keyIterator();
            while (it.next()) |k| allocator.free(k.*);
            entries.deinit(allocator);
        }

        var it = root.iterator();
        while (it.next()) |kv| {
            const name = kv.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            const obj = switch (kv.value_ptr.*) {
                .object => |o| o,
                else => continue,
            };
            const dtype_v = obj.get("dtype") orelse return error.InvalidSafetensors;
            const dtype_s = switch (dtype_v) {
                .string => |s| s,
                else => return error.InvalidSafetensors,
            };
            const dtype: SafetensorEntry.Dtype = if (std.mem.eql(u8, dtype_s, "F32"))
                .f32
            else if (std.mem.eql(u8, dtype_s, "BF16"))
                .bf16
            else if (std.mem.eql(u8, dtype_s, "F16"))
                .f16
            else
                return error.UnsupportedDtype;

            var entry = SafetensorEntry{ .dtype = dtype };

            const shape_v = obj.get("shape") orelse return error.InvalidSafetensors;
            const shape_arr = switch (shape_v) {
                .array => |a| a,
                else => return error.InvalidSafetensors,
            };
            if (shape_arr.items.len > 4) return error.UnsupportedShape;
            entry.n_dims = shape_arr.items.len;
            for (shape_arr.items, 0..) |dim_v, di| {
                entry.shape[di] = switch (dim_v) {
                    .integer => |iv| @intCast(iv),
                    else => return error.InvalidSafetensors,
                };
            }

            const offs_v = obj.get("data_offsets") orelse return error.InvalidSafetensors;
            const offs_arr = switch (offs_v) {
                .array => |a| a,
                else => return error.InvalidSafetensors,
            };
            if (offs_arr.items.len != 2) return error.InvalidSafetensors;
            const rel_s: usize = switch (offs_arr.items[0]) {
                .integer => |iv| @intCast(iv),
                else => return error.InvalidSafetensors,
            };
            const rel_e: usize = switch (offs_arr.items[1]) {
                .integer => |iv| @intCast(iv),
                else => return error.InvalidSafetensors,
            };
            if (rel_e < rel_s or data_base + rel_e > bytes.len) return error.InvalidSafetensors;
            entry.data_start = data_base + rel_s;
            entry.data_end = data_base + rel_e;

            const name_dup = try allocator.dupe(u8, name);
            try entries.put(allocator, name_dup, entry);
        }

        return .{
            .allocator = allocator,
            .data = bytes,
            .entries = entries,
        };
    }

    pub fn deinit(self: *SafetensorsFile) void {
        var it = self.entries.keyIterator();
        while (it.next()) |k| self.allocator.free(k.*);
        self.entries.deinit(self.allocator);
    }

    pub fn get(self: *const SafetensorsFile, name: []const u8) ?SafetensorEntry {
        return self.entries.get(name);
    }

    pub fn readF32Alloc(self: *const SafetensorsFile, allocator: Allocator, name: []const u8) ![]f32 {
        const entry = self.entries.get(name) orelse return error.MissingTensor;
        const n = entry.numel();
        const out = try allocator.alloc(f32, n);
        errdefer allocator.free(out);
        try self.readF32Into(entry, out);
        return out;
    }

    pub fn readF32Into(self: *const SafetensorsFile, entry: SafetensorEntry, out: []f32) !void {
        const raw = self.data[entry.data_start..entry.data_end];
        const n = entry.numel();
        if (out.len != n) return error.ShapeMismatch;
        switch (entry.dtype) {
            .f32 => {
                if (raw.len != n * 4) return error.InvalidSafetensors;
                for (0..n) |i| {
                    const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                    out[i] = @bitCast(bits);
                }
            },
            .bf16 => {
                if (raw.len != n * 2) return error.InvalidSafetensors;
                for (0..n) |i| {
                    const b16 = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                    const bits: u32 = @as(u32, b16) << 16;
                    out[i] = @bitCast(bits);
                }
            },
            .f16 => {
                if (raw.len != n * 2) return error.InvalidSafetensors;
                for (0..n) |i| {
                    const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                    const h: f16 = @bitCast(bits);
                    out[i] = @floatCast(h);
                }
            },
        }
    }
};

pub const Loop4HcPack = struct {
    allocator: Allocator,
    core_start: usize = 12,
    core_end: usize = 28,
    mixer_layers: [NUM_MIXERS]usize = .{ 15, 19, 23, 27 },
    hc_count: usize = 4,
    hidden_size: usize = 2048,
    rank: usize = 128,
    query_dim: usize = 64,
    num_passes: usize = 3,
    prompt_split: bool = false,
    loop_cd_omega: f32 = 0.0,
    rms_eps: f32 = 1e-6,

    /// All pre-folded FP32 bridge weights packed into ONE contiguous buffer (ready for Metal!)
    weights_f32: []f32,
    we: ModuleOffsets = .{},
    mixers: [NUM_MIXERS]ModuleOffsets = @splat(.{}),

    pub fn deinit(self: *Loop4HcPack) void {
        self.allocator.free(self.weights_f32);
    }

    pub fn mixerIndexForLayer(self: *const Loop4HcPack, il: usize) ?usize {
        for (self.mixer_layers, 0..) |ml, i| {
            if (ml == il) return i;
        }
        return null;
    }

    pub fn loadFromFile(allocator: Allocator, io: Io, cfg: LoopConfig) !Loop4HcPack {
        const file = try Io.Dir.cwd().openFile(io, cfg.sidecar_path, .{});
        defer file.close(io);
        const stat = try file.stat(io);
        const len = std.math.cast(usize, stat.size) orelse return error.FileTooBig;
        var mmap = try file.createMemoryMap(io, .{
            .len = len,
            .protection = .{ .read = true, .write = false },
        });
        defer mmap.destroy(io);
        return loadFromSlice(allocator, mmap.memory, cfg);
    }

    pub fn loadFromSlice(allocator: Allocator, bytes: []const u8, cfg: LoopConfig) !Loop4HcPack {
        var sf = try SafetensorsFile.parseSlice(allocator, bytes);
        defer sf.deinit();

        const num_passes = @max(@as(usize, 2), @min(@as(usize, MAX_EXTRA_PASSES + 1), cfg.num_passes));

        // Detect dimensions directly from workspace_entry.q_proj & entry_a
        const q_entry = sf.get("workspace_entry.q_proj") orelse return error.MissingTensor;
        if (q_entry.n_dims != 3) return error.ShapeMismatch;
        const hc_count = q_entry.shape[0];
        const hidden_size = q_entry.shape[1];
        const query_dim = q_entry.shape[2];

        const ea_entry = sf.get("workspace_entry.entry_a") orelse return error.MissingTensor;
        if (ea_entry.n_dims != 2) return error.ShapeMismatch;
        const rank = ea_entry.shape[0];

        const qpe_entry = sf.get("workspace_entry.q_pass_emb") orelse return error.MissingTensor;
        const max_ep = qpe_entry.shape[0];

        var buf: std.ArrayList(f32) = .empty;
        errdefer buf.deinit(allocator);

        var pack = Loop4HcPack{
            .allocator = allocator,
            .hc_count = hc_count,
            .hidden_size = hidden_size,
            .rank = rank,
            .query_dim = query_dim,
            .num_passes = num_passes,
            .prompt_split = cfg.prompt_split,
            .loop_cd_omega = cfg.loop_cd_omega,
            .weights_f32 = &.{},
        };

        // 1. Pack WorkspaceEntry
        pack.we = try packModule(
            allocator,
            &sf,
            &buf,
            "workspace_entry.",
            true,
            hc_count,
            hidden_size,
            query_dim,
            rank,
            max_ep,
            num_passes,
        );

        // 2. Pack the 4 QSA CrossPassMixers (L15, L19, L23, L27)
        var pfx_buf: [64]u8 = undefined;
        for (pack.mixer_layers, 0..) |mlid, mi| {
            const pfx = std.fmt.bufPrint(&pfx_buf, "cross_pass_mixers.{d}.", .{mlid}) catch unreachable;
            pack.mixers[mi] = try packModule(
                allocator,
                &sf,
                &buf,
                pfx,
                false,
                hc_count,
                hidden_size,
                query_dim,
                rank,
                max_ep,
                num_passes,
            );
        }

        pack.weights_f32 = try buf.toOwnedSlice(allocator);
        return pack;
    }
};

fn clampSlot(idx: usize, n_slots: usize) usize {
    if (n_slots == 0) return 0;
    return @min(idx, n_slots - 1);
}

fn appendF32(buf: *std.ArrayList(f32), allocator: Allocator, slice: []const f32) !u64 {
    // Align each tensor start to 16 bytes (4 floats) for clean SIMD / Metal alignment
    while ((buf.items.len & 3) != 0) try buf.append(allocator, 0.0);
    const off_bytes: u64 = @intCast(buf.items.len * 4);
    try buf.appendSlice(allocator, slice);
    return off_bytes;
}

fn packModule(
    allocator: Allocator,
    sf: *const SafetensorsFile,
    buf: *std.ArrayList(f32),
    pfx: []const u8,
    is_entry: bool,
    hc_count: usize,
    hidden_size: usize,
    query_dim: usize,
    rank: usize,
    max_ep: usize,
    num_passes: usize,
) !ModuleOffsets {
    var name_buf: [128]u8 = undefined;
    const stream_dim = hc_count * hidden_size;
    var mod: ModuleOffsets = .{};

    // Helper closure-style name builder
    const q_raw = try sf.readF32Alloc(allocator, std.fmt.bufPrint(&name_buf, "{s}q_proj", .{pfx}) catch unreachable);
    defer allocator.free(q_raw);
    const k_raw = try sf.readF32Alloc(allocator, std.fmt.bufPrint(&name_buf, "{s}k_proj", .{pfx}) catch unreachable);
    defer allocator.free(k_raw);

    // Transpose q_proj & k_proj from [H, D, Q] -> [H, Q, D] for 100% coalesced dot products on GPU!
    const proj_t = try allocator.alloc(f32, hc_count * query_dim * hidden_size);
    defer allocator.free(proj_t);
    for (0..hc_count) |h| {
        for (0..hidden_size) |d| {
            for (0..query_dim) |q| {
                proj_t[(h * query_dim + q) * hidden_size + d] = q_raw[(h * hidden_size + d) * query_dim + q];
            }
        }
    }
    mod.q_proj_t = try appendF32(buf, allocator, proj_t);

    for (0..hc_count) |h| {
        for (0..hidden_size) |d| {
            for (0..query_dim) |q| {
                proj_t[(h * query_dim + q) * hidden_size + d] = k_raw[(h * hidden_size + d) * query_dim + q];
            }
        }
    }
    mod.k_proj_t = try appendF32(buf, allocator, proj_t);

    // Norm weights: pre-add 1.0 (zero-centered RMSNorm weight!)
    const ns_name = if (is_entry)
        (std.fmt.bufPrint(&name_buf, "{s}norm_s.weight", .{pfx}) catch unreachable)
    else
        (std.fmt.bufPrint(&name_buf, "{s}norm.weight", .{pfx}) catch unreachable);
    const ns_w = try sf.readF32Alloc(allocator, ns_name);
    defer allocator.free(ns_w);
    for (ns_w) |*v| v.* = 1.0 + v.*;
    mod.norm_s_w1 = try appendF32(buf, allocator, ns_w);

    if (is_entry) {
        const na_w = try sf.readF32Alloc(allocator, std.fmt.bufPrint(&name_buf, "{s}norm_a.weight", .{pfx}) catch unreachable);
        defer allocator.free(na_w);
        for (na_w) |*v| v.* = 1.0 + v.*;
        mod.norm_a_w1 = try appendF32(buf, allocator, na_w);
    }

    // Low-rank bridge matrices A [rank, cat_dim] and B [stream_dim, rank]
    const a_name = if (is_entry)
        (std.fmt.bufPrint(&name_buf, "{s}entry_a", .{pfx}) catch unreachable)
    else
        (std.fmt.bufPrint(&name_buf, "{s}mix_a", .{pfx}) catch unreachable);
    const mat_a = try sf.readF32Alloc(allocator, a_name);
    defer allocator.free(mat_a);
    const expected_a = rank * (if (is_entry) 2 * stream_dim else stream_dim);
    if (mat_a.len != expected_a) return error.ShapeMismatch;
    mod.mat_a = try appendF32(buf, allocator, mat_a);

    const b_name = if (is_entry)
        (std.fmt.bufPrint(&name_buf, "{s}entry_b", .{pfx}) catch unreachable)
    else
        (std.fmt.bufPrint(&name_buf, "{s}mix_b", .{pfx}) catch unreachable);
    const mat_b = try sf.readF32Alloc(allocator, b_name);
    defer allocator.free(mat_b);
    if (mat_b.len != stream_dim * rank) return error.ShapeMismatch;
    mod.mat_b = try appendF32(buf, allocator, mat_b);

    // Horizon / pass-conditioned parameters -> pre-fold for each pass p = 1..num_passes-1!
    const q_pass = try sf.readF32Alloc(allocator, std.fmt.bufPrint(&name_buf, "{s}q_pass_emb", .{pfx}) catch unreachable);
    defer allocator.free(q_pass);
    const q_rem = try sf.readF32Alloc(allocator, std.fmt.bufPrint(&name_buf, "{s}q_rem_emb", .{pfx}) catch unreachable);
    defer allocator.free(q_rem);

    const self_bias_name = if (is_entry)
        (std.fmt.bufPrint(&name_buf, "{s}anchor_logit_bias", .{pfx}) catch unreachable)
    else
        (std.fmt.bufPrint(&name_buf, "{s}self_logit_bias", .{pfx}) catch unreachable);
    const self_bias = try sf.readF32Alloc(allocator, self_bias_name);
    defer allocator.free(self_bias);
    const slot_bias = try sf.readF32Alloc(allocator, std.fmt.bufPrint(&name_buf, "{s}slot_bias", .{pfx}) catch unreachable);
    defer allocator.free(slot_bias);

    const gs_base = try sf.readF32Alloc(allocator, std.fmt.bufPrint(&name_buf, "{s}{s}_base", .{ pfx, if (is_entry) "g_open" else "g_state" }) catch unreachable);
    defer allocator.free(gs_base);
    const gs_pass = try sf.readF32Alloc(allocator, std.fmt.bufPrint(&name_buf, "{s}{s}_pass", .{ pfx, if (is_entry) "g_open" else "g_state" }) catch unreachable);
    defer allocator.free(gs_pass);
    const gs_rem = try sf.readF32Alloc(allocator, std.fmt.bufPrint(&name_buf, "{s}{s}_rem", .{ pfx, if (is_entry) "g_open" else "g_state" }) catch unreachable);
    defer allocator.free(gs_rem);

    const gm_base = try sf.readF32Alloc(allocator, std.fmt.bufPrint(&name_buf, "{s}{s}_base", .{ pfx, if (is_entry) "g_mix" else "gamma" }) catch unreachable);
    defer allocator.free(gm_base);
    const gm_pass = try sf.readF32Alloc(allocator, std.fmt.bufPrint(&name_buf, "{s}{s}_pass", .{ pfx, if (is_entry) "g_mix" else "gamma" }) catch unreachable);
    defer allocator.free(gm_pass);
    const gm_rem = try sf.readF32Alloc(allocator, std.fmt.bufPrint(&name_buf, "{s}{s}_rem", .{ pfx, if (is_entry) "g_mix" else "gamma" }) catch unreachable);
    defer allocator.free(gm_rem);

    const q_hor = try allocator.alloc(f32, hc_count * query_dim);
    defer allocator.free(q_hor);
    const biases = try allocator.alloc(f32, (MAX_EXTRA_PASSES + 1) * hc_count);
    defer allocator.free(biases);
    const gate_tmp = try allocator.alloc(f32, stream_dim);
    defer allocator.free(gate_tmp);

    for (1..num_passes) |p| {
        const pi = clampSlot(p - 1, max_ep);
        const ri = clampSlot(num_passes - 1 - p, max_ep);
        const num_cands = p + 1;

        for (0..hc_count * query_dim) |i| {
            q_hor[i] = q_pass[pi * hc_count * query_dim + i] + q_rem[ri * hc_count * query_dim + i];
        }
        mod.passes[p - 1].q_horizon = try appendF32(buf, allocator, q_hor);

        @memset(biases, 0.0);
        for (0..hc_count) |h| biases[h] = self_bias[h];
        for (0..num_cands - 1) |j| {
            const sj = clampSlot(j, max_ep);
            for (0..hc_count) |h| {
                biases[(j + 1) * hc_count + h] = slot_bias[sj * hc_count + h];
            }
        }
        mod.passes[p - 1].slot_biases = try appendF32(buf, allocator, biases[0 .. num_cands * hc_count]);

        for (0..stream_dim) |i| {
            gate_tmp[i] = std.math.tanh(gs_base[i] + gs_pass[pi * stream_dim + i] + gs_rem[ri * stream_dim + i]);
        }
        mod.passes[p - 1].g_state_eff = try appendF32(buf, allocator, gate_tmp);

        for (0..stream_dim) |i| {
            gate_tmp[i] = std.math.tanh(gm_base[i] + gm_pass[pi * stream_dim + i] + gm_rem[ri * stream_dim + i]);
        }
        mod.passes[p - 1].g_mix_eff = try appendF32(buf, allocator, gate_tmp);
    }

    return mod;
}

/// CPU reference implementation of one Depth-AttnRes bridge step (used for unit verification!).
pub fn cpuReferenceBridge(
    allocator: Allocator,
    pack: *const Loop4HcPack,
    mod: *const ModuleOffsets,
    is_entry: bool,
    pass_p: usize, // 1..T-1
    ref_x: []const f32, // [stream_dim]
    prev_list: []const []const f32, // len = pass_p, each [stream_dim]
    out: []f32, // [stream_dim]
) !void {
    const H = pack.hc_count;
    const D = pack.hidden_size;
    const Q = pack.query_dim;
    const R = pack.rank;
    const S = H * D;
    const K = 1 + prev_list.len;
    const eps = pack.rms_eps;
    const w = pack.weights_f32;
    const po = mod.passes[pass_p - 1];

    const q_proj_t = w[@intCast(mod.q_proj_t / 4)..];
    const k_proj_t = w[@intCast(mod.k_proj_t / 4)..];
    const q_hor = w[@intCast(po.q_horizon / 4)..];
    const biases = w[@intCast(po.slot_biases / 4)..];
    const ns_w1 = w[@intCast(mod.norm_s_w1 / 4)..];
    const na_w1 = if (is_entry) w[@intCast(mod.norm_a_w1 / 4)..] else ns_w1;
    const mat_a = w[@intCast(mod.mat_a / 4)..];
    const mat_b = w[@intCast(mod.mat_b / 4)..];
    const g_state = w[@intCast(po.g_state_eff / 4)..];
    const g_mix = w[@intCast(po.g_mix_eff / 4)..];

    const cands = try allocator.alloc(f32, K * S);
    defer allocator.free(cands);
    const s_tilde = try allocator.alloc(f32, S);
    defer allocator.free(s_tilde);
    const cat_dim = if (is_entry) 2 * S else S;
    const cat = try allocator.alloc(f32, cat_dim);
    defer allocator.free(cat);
    const mid = try allocator.alloc(f32, R);
    defer allocator.free(mid);
    const delta = try allocator.alloc(f32, S);
    defer allocator.free(delta);

    const inv_sqrt_q: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(Q)));

    // Per-stream RMS matching + depth attention
    for (0..H) |h| {
        const ref_h = ref_x[h * D ..][0..D];
        var ref_ss: f32 = 0.0;
        for (ref_h) |v| ref_ss += v * v;
        const ref_rms = @sqrt(ref_ss / @as(f32, @floatFromInt(D)) + eps);

        // Build matched candidates k=0..K-1
        @memcpy(cands[0 * S + h * D ..][0..D], ref_h);
        for (0..prev_list.len) |j| {
            const src_h = prev_list[j][h * D ..][0..D];
            var src_ss: f32 = 0.0;
            for (src_h) |v| src_ss += v * v;
            const scale = ref_rms / @sqrt(src_ss / @as(f32, @floatFromInt(D)) + eps);
            const dst = cands[(j + 1) * S + h * D ..][0..D];
            for (0..D) |d| dst[d] = src_h[d] * scale;
        }

        // Compute logits[0..K-1]
        var logits: [MAX_EXTRA_PASSES + 1]f32 = @splat(-1e30);
        var c_inv_rms: [MAX_EXTRA_PASSES + 1]f32 = undefined;
        for (0..K) |k| {
            const ch = cands[k * S + h * D ..][0..D];
            var ss: f32 = 0.0;
            for (ch) |v| ss += v * v;
            c_inv_rms[k] = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(D)) + eps);
        }
        for (0..K) |k| logits[k] = biases[k * H + h];
        for (0..Q) |qi| {
            const qp = q_proj_t[(h * Q + qi) * D ..][0..D];
            const kp = k_proj_t[(h * Q + qi) * D ..][0..D];
            var qv: f32 = q_hor[h * Q + qi];
            for (0..D) |d| qv += (ref_h[d] / ref_rms) * qp[d];
            for (0..K) |k| {
                const ch = cands[k * S + h * D ..][0..D];
                var kv: f32 = 0.0;
                for (0..D) |d| kv += (ch[d] * c_inv_rms[k]) * kp[d];
                logits[k] += qv * kv * inv_sqrt_q;
            }
        }

        // Softmax over k=0..K-1
        var max_l: f32 = logits[0];
        for (1..K) |k| max_l = @max(max_l, logits[k]);
        var sum_e: f32 = 0.0;
        var alpha: [MAX_EXTRA_PASSES + 1]f32 = @splat(0.0);
        for (0..K) |k| {
            alpha[k] = @exp(logits[k] - max_l);
            sum_e += alpha[k];
        }
        for (0..K) |k| alpha[k] /= sum_e;

        // Weighted sum s_tilde + RMSNorm into cat
        const st_h = s_tilde[h * D ..][0..D];
        var st_ss: f32 = 0.0;
        for (0..D) |d| {
            var acc: f32 = 0.0;
            for (0..K) |k| acc += alpha[k] * cands[k * S + h * D + d];
            st_h[d] = acc;
            st_ss += acc * acc;
        }
        const st_inv = 1.0 / @sqrt(st_ss / @as(f32, @floatFromInt(D)) + eps);
        for (0..D) |d| {
            cat[h * D + d] = st_h[d] * st_inv * ns_w1[h * D + d];
            if (is_entry) {
                cat[S + h * D + d] = (ref_h[d] / ref_rms) * na_w1[h * D + d];
            }
        }
    }

    // Low-rank bridge delta = (cat @ A^T) @ B^T
    for (0..R) |r| {
        var acc: f32 = 0.0;
        const row = mat_a[r * cat_dim ..][0..cat_dim];
        for (0..cat_dim) |j| acc += cat[j] * row[j];
        mid[r] = acc;
    }
    for (0..S) |i| {
        var acc: f32 = 0.0;
        const row = mat_b[i * R ..][0..R];
        for (0..R) |r| acc += mid[r] * row[r];
        delta[i] = acc;
    }

    // Per-stream RMS-match delta -> ref_x and gate
    for (0..H) |h| {
        const ref_h = ref_x[h * D ..][0..D];
        const del_h = delta[h * D ..][0..D];
        var ref_ss: f32 = 0.0;
        var del_ss: f32 = 0.0;
        for (0..D) |d| {
            ref_ss += ref_h[d] * ref_h[d];
            del_ss += del_h[d] * del_h[d];
        }
        const scale = @sqrt(ref_ss / @as(f32, @floatFromInt(D)) + eps) / @sqrt(del_ss / @as(f32, @floatFromInt(D)) + eps);
        for (0..D) |d| {
            const idx = h * D + d;
            out[idx] = ref_x[idx] + g_state[idx] * (s_tilde[idx] - ref_x[idx]) + g_mix[idx] * (delta[idx] * scale);
        }
    }
}

test "safetensors parser decodes BF16 and F32 accurately" {
    const allocator = std.testing.allocator;
    // Build a minimal in-memory safetensors file with 1 BF16 tensor [2] and 1 F32 tensor [2]
    const hdr = "{\"a\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]},\"b\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[4,12]}}";
    var file_buf: std.ArrayList(u8) = .empty;
    defer file_buf.deinit(allocator);

    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, hdr.len, .little);
    try file_buf.appendSlice(allocator, &len_le);
    try file_buf.appendSlice(allocator, hdr);

    // BF16: 1.5 (0x3FC0), -2.0 (0xC000)
    var b16: [2]u8 = undefined;
    std.mem.writeInt(u16, &b16, 0x3FC0, .little);
    try file_buf.appendSlice(allocator, &b16);
    std.mem.writeInt(u16, &b16, 0xC000, .little);
    try file_buf.appendSlice(allocator, &b16);

    // F32: 3.25, -0.5
    var f32b: [4]u8 = undefined;
    std.mem.writeInt(u32, &f32b, @bitCast(@as(f32, 3.25)), .little);
    try file_buf.appendSlice(allocator, &f32b);
    std.mem.writeInt(u32, &f32b, @bitCast(@as(f32, -0.5)), .little);
    try file_buf.appendSlice(allocator, &f32b);

    var sf = try SafetensorsFile.parseSlice(allocator, file_buf.items);
    defer sf.deinit();

    const a = try sf.readF32Alloc(allocator, "a");
    defer allocator.free(a);
    const b = try sf.readF32Alloc(allocator, "b");
    defer allocator.free(b);

    try std.testing.expectApproxEqAbs(@as(f32, 1.5), a[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), a[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.25), b[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -0.5), b[1], 1e-6);
}
