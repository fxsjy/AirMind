//! Native Qwen4-35B-A3B DFlash2 Block-Diffusion Speculative Drafter on Apple Silicon Metal GPU.
//! - Zero external dependencies: zero-copy mmap of `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` (411 MiB).
//! - 5 causal GQA layers with dynamic grouped causal convolutions (k=2, g=16) + 2048 sliding-window KV ring (10 MiB FP16).
//! - Reuses target model's embedding table, LM Head (with a frequency shortlist), and Rank-256 Top-16 Candidate Selector.

const std = @import("std");
const gguf = @import("gguf.zig");
const quant = @import("quant.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;

const c = struct {
    pub const MtlCtx = opaque {};
    pub const MtlBuf = opaque {};
    pub const MtlPipe = opaque {};
    pub const MtlEnc = opaque {};

    pub extern "c" fn mtl_init(msl_source: [*]const u8, msl_len: usize) ?*MtlCtx;
    pub extern "c" fn mtl_deinit(ctx: *MtlCtx) void;
    pub extern "c" fn mtl_pipe_create(ctx: *MtlCtx, fn_name: [*:0]const u8) ?*MtlPipe;
    pub extern "c" fn mtl_pipe_create_spec(ctx: *MtlCtx, fn_name: [*:0]const u8, fc0: u32, fc1: u32) ?*MtlPipe;
    pub extern "c" fn mtl_pipe_free(pipe: *MtlPipe) void;
    pub extern "c" fn mtl_buf_alloc_shared(ctx: *MtlCtx, size: usize) ?*MtlBuf;
    pub extern "c" fn mtl_buf_wrap_nocopy(ctx: *MtlCtx, ptr: *anyopaque, size: usize) ?*MtlBuf;
    pub extern "c" fn mtl_buf_contents(buf: *MtlBuf) *anyopaque;
    pub extern "c" fn mtl_buf_free(buf: *MtlBuf) void;
    pub extern "c" fn mtl_enc_begin(ctx: *MtlCtx) *MtlEnc;
    pub extern "c" fn mtl_enc_run(
        enc: *MtlEnc,
        pipe: *MtlPipe,
        bufs: [*]const *MtlBuf,
        offsets: [*]const u64,
        n_bufs: u32,
        params: ?*const anyopaque,
        params_size: usize,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        tg_x: u32,
        tg_y: u32,
        tg_z: u32,
    ) void;
    pub extern "c" fn mtl_enc_commit_and_wait(enc: *MtlEnc) f64;
};

pub const DFLASH_MAX_LAYERS: usize = 8;
pub const DFLASH_MAX_TAPS: usize = 8;
pub const DFLASH_BLOCK_SIZE: usize = 8;
pub const DFLASH_TOP_K: usize = 16;

/// Auto-discover `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` (via AIRMIND_DFLASH2_PATH, ./models/, or ~/.airmind/models/).
pub fn findDefaultModelPath(allocator: Allocator) ?[]u8 {
    if (std.c.getenv("AIRMIND_NO_DFLASH2") != null) return null;
    if (std.c.getenv("AIRMIND_DFLASH2_PATH")) |env_p| {
        const s = std.mem.span(env_p);
        if (s.len > 0) return allocator.dupe(u8, s) catch null;
    }
    const candidates = [_][]const u8{
        "models/Qwen4-35B-A3B-DFlash2-Q8_0.gguf",
        "models/Qwen4-35B-A3B-ik_llama-DFlash2-Q8_0.gguf",
    };
    for (candidates) |cand| {
        const z = allocator.allocSentinel(u8, cand.len, 0) catch continue;
        defer allocator.free(z);
        @memcpy(z, cand);
        if (std.c.access(z.ptr, 4) == 0) {
            return allocator.dupe(u8, cand) catch null;
        }
    }
    if (std.c.getenv("HOME")) |home_c| {
        const home = std.mem.span(home_c);
        const home_cands = [_][]const u8{
            "/.airmind/models/Qwen4-35B-A3B-DFlash2-Q8_0.gguf",
            "/.airmind/models/Qwen4-35B-A3B-ik_llama-DFlash2-Q8_0.gguf",
        };
        for (home_cands) |rel| {
            const full = std.fmt.allocPrintSentinel(allocator, "{s}{s}", .{ home, rel }, 0) catch continue;
            if (std.c.access(full.ptr, 4) == 0) {
                const dup = allocator.dupe(u8, full) catch null;
                allocator.free(full);
                return dup;
            }
            allocator.free(full);
        }
    }
    return null;
}

const DFlashTapParams = extern struct {
    M: u32,
    tap_idx: u32,
    n_embd: u32,
    n_taps: u32,
};

const DFlashSgmParams = extern struct {
    cols: u32,
    rows: u32,
    row_bytes: u32,
    M: u32,
    extra0: u32,
    extra1: u32,
};

const DFLASH_INGEST_CHUNK: usize = 256;

pub const DFlashMatParams = extern struct {
    cols: u32,
    rows: u32,
    row_bytes: u32,
    M: u32,
    is_target: u32 = 0, // Shared Q8 kernels distinguish verification from drafting in diagnostics.
};

const DFlashNormParams = extern struct {
    dim: u32,
    eps: f32,
};

const DFlashConvParams = extern struct {
    B: u32,
    dim: u32,
    n_groups: u32,
    group_size: u32,
    side: u32,
};

const DFlashHeadNormRopeParams = extern struct {
    M: u32,
    n_head: u32,
    head_dim: u32,
    start_pos: u32,
    eps: f32,
    theta: f32,
};

const DFlashKvStoreParams = extern struct {
    M: u32,
    layer_idx: u32,
    start_pos: u32,
    write_cursor: u32,
    window: u32,
    n_head_kv: u32,
    head_dim: u32,
};

const DFlashAttnParams = extern struct {
    B: u32,
    layer_idx: u32,
    base_pos: u32,
    window: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    ctx_scan: u32,
};

const DFlashAttnSplitParams = extern struct {
    B: u32,
    layer_idx: u32,
    base_pos: u32,
    window: u32,
    n_head: u32,
    n_head_kv: u32,
    head_dim: u32,
    ctx_scan: u32,
    n_splits: u32,
};

const DFlashElemParams = extern struct {
    count: u32,
};

const DFlashSiluTransParams = extern struct {
    n_ff: u32,
    B: u32,
};

const DFlashShortlistMatParams = extern struct {
    cols: u32,
    n_short: u32,
    row_bytes: u32,
    M: u32,
};

const DFlashTop16Params = extern struct {
    n_logits: u32,
    use_shortlist: u32,
};

const LayerOffs = struct {
    attn_norm: u64,
    attn_conv_proj: u64,
    attn_conv_base: u64,
    attn_q: u64,
    attn_k: u64,
    attn_v: u64,
    attn_q_norm: u64,
    attn_k_norm: u64,
    attn_output: u64,
    ffn_norm: u64,
    ffn_conv_proj: u64,
    ffn_conv_base: u64,
    ffn_gate: u64,
    ffn_up: u64,
    ffn_down: u64,
};

pub const DFlash2Drafter = struct {
    allocator: Allocator,
    io: Io,
    ctx: *c.MtlCtx,
    model: gguf.GgufModel,
    w_buf: *c.MtlBuf,
    shard_bytes: []const u8,

    // Hyperparameters read from GGUF
    n_layers: usize,
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    block_size: usize,
    mask_token_id: u32,
    window: usize,
    conv_group_size: usize,
    selector_rank: usize,
    selector_top_k: usize,
    rms_eps: f32,
    rope_theta: f32,
    n_taps: usize,
    target_layers: [DFLASH_MAX_TAPS]usize, // 0-based Qwen4 layer indices where `cur` (attn_input) is captured!

    // Weight byte offsets inside w_buf
    off_fc: u64,
    off_enc_norm: u64,
    off_out_norm: u64,
    off_sel_hidden: u64,
    off_sel_pred: u64,
    off_sel_succ: u64,
    sel_row_bytes: usize,
    layers: [DFLASH_MAX_LAYERS]LayerOffs,

    // Metal pipelines
    p_copy_tap: *c.MtlPipe,
    p_q8_matmul: *c.MtlPipe,
    p_q8_sgm: *c.MtlPipe,
    p_q8_m4: *c.MtlPipe,
    p_q8_m8: *c.MtlPipe,
    p_transpose_m4: *c.MtlPipe,
    p_transpose_m8: *c.MtlPipe,
    p_rmsnorm: *c.MtlPipe,
    p_rmsnorm_trans_m4: *c.MtlPipe,
    p_conv: *c.MtlPipe,
    p_conv_trans_m4: *c.MtlPipe,
    p_conv_add: *c.MtlPipe,
    p_head_norm_rope: *c.MtlPipe,
    p_kv_store: *c.MtlPipe,
    p_attn_swa: *c.MtlPipe,
    p_attn_swa_splitk: *c.MtlPipe,
    p_attn_swa_reduce: *c.MtlPipe,
    p_silu_mul: *c.MtlPipe,
    p_silu_mul_trans_m4: *c.MtlPipe,
    p_add_inplace: *c.MtlPipe,
    p_top16_s1: *c.MtlPipe,
    p_top16_s2: *c.MtlPipe,
    p_lm_short_m4: ?*c.MtlPipe = null,
    p_lm_short_m8: ?*c.MtlPipe = null,
    lm_pipe_type: u32 = 0,
    lm_pipe_use_short: u32 = 0,

    // Compact GPU working buffers
    staging_cap: usize,
    buf_kv_k: *c.MtlBuf, // [n_layers][window][n_head_kv * head_dim] FP16 (5 MiB)
    buf_kv_v: *c.MtlBuf, // [n_layers][window][n_head_kv * head_dim] FP16 (5 MiB)
    buf_kv_pos: *c.MtlBuf, // [window] i32 (8 KiB)
    buf_tap_staging: *c.MtlBuf, // [staging_cap][n_taps * n_embd] F32
    buf_fused_ctx: *c.MtlBuf, // [DFLASH_INGEST_CHUNK][n_embd] F32
    buf_fused_norm: *c.MtlBuf, // [DFLASH_INGEST_CHUNK][n_embd] F32
    buf_ctx_k: *c.MtlBuf, // [DFLASH_INGEST_CHUNK][n_head_kv * head_dim] F32
    buf_ctx_v: *c.MtlBuf, // [DFLASH_INGEST_CHUNK][n_head_kv * head_dim] F32

    // Block forward scratch (B = 8)
    buf_x_trans: *c.MtlBuf, // [max_cols * 2] half4 (6144 * 16B = 96 KiB)
    buf_x: *c.MtlBuf, // [B][n_embd]
    buf_xn: *c.MtlBuf, // [B][n_embd]
    buf_conv_dyn: *c.MtlBuf, // [B][4 * n_groups]
    buf_conv_out: *c.MtlBuf, // [B][n_embd]
    buf_q: *c.MtlBuf, // [B][n_head * head_dim]
    buf_k: *c.MtlBuf, // [B][n_head_kv * head_dim]
    buf_v: *c.MtlBuf, // [B][n_head_kv * head_dim]
    buf_attn: *c.MtlBuf, // [B][n_head * head_dim]
    buf_attn_split: *c.MtlBuf, // [B][n_head][8][130] f32 (~520 KiB)
    buf_wo: *c.MtlBuf, // [B][n_embd]
    buf_ff_g: *c.MtlBuf, // [B][n_ff]
    buf_ff_u: *c.MtlBuf, // [B][n_ff]
    buf_sel_h: *c.MtlBuf, // [B][selector_rank]
    buf_draft_logits: *c.MtlBuf, // [(B-1)][max_vocab]
    buf_part_ids: *c.MtlBuf, // [(B-1)][64 * 16] u32 (28 KiB)
    buf_part_vals: *c.MtlBuf, // [(B-1)][64 * 16] f32 (28 KiB)
    buf_top16_ids: *c.MtlBuf, // [(B-1)][16] u32
    buf_top16_vals: *c.MtlBuf, // [(B-1)][16] f32

    // Ring buffer state
    ctx_filled: usize = 0,
    write_cursor: usize = 0,
    pending_tap_m: usize = 0,
    pending_tap_pos: usize = 0,
    mask_emb_cache: ?[]f32 = null,

    pub fn init(allocator: Allocator, io: Io, raw_ctx: *anyopaque, gguf_path: []const u8, target_n_vocab: usize, staging_cap: usize) !DFlash2Drafter {
        const ctx: *c.MtlCtx = @ptrCast(raw_ctx);
        var model = gguf.GgufModel.init(allocator);
        errdefer model.deinit(io);
        try model.addFile(io, gguf_path);
        if (model.shards.items.len == 0) return error.InvalidDFlash2Model;

        const metaU64 = struct {
            fn get(m: *const gguf.GgufModel, k: []const u8, def: u64) u64 {
                return if (m.getMeta(k)) |mv| (mv.asU64() orelse def) else def;
            }
        }.get;
        const metaF32 = struct {
            fn get(m: *const gguf.GgufModel, k: []const u8, def: f32) f32 {
                return if (m.getMeta(k)) |mv| (mv.asF32() orelse def) else def;
            }
        }.get;

        const n_layers: usize = @intCast(metaU64(&model, "dflash.block_count", 5));
        const n_embd: usize = @intCast(metaU64(&model, "dflash.embedding_length", 2048));
        const n_ff: usize = @intCast(metaU64(&model, "dflash.feed_forward_length", 6144));
        const n_head: usize = @intCast(metaU64(&model, "dflash.attention.head_count", 16));
        const n_head_kv: usize = @intCast(metaU64(&model, "dflash.attention.head_count_kv", 2));
        const head_dim: usize = @intCast(metaU64(&model, "dflash.attention.key_length", 128));
        const block_size: usize = @intCast(metaU64(&model, "dflash.block_size", 8));
        const mask_token_id: u32 = @intCast(metaU64(&model, "tokenizer.ggml.mask_token_id", 248077));
        const window: usize = @intCast(metaU64(&model, "dflash.attention.sliding_window", 2048));
        const conv_group_size: usize = @intCast(metaU64(&model, "dflash.conv_group_size", 16));
        const selector_rank: usize = @intCast(metaU64(&model, "dflash.selector_rank", 256));
        const selector_top_k: usize = @intCast(metaU64(&model, "dflash.selector_top_k", 16));
        const rms_eps: f32 = metaF32(&model, "dflash.attention.layer_norm_rms_epsilon", 1e-6);
        const rope_theta: f32 = metaF32(&model, "dflash.rope.freq_base", 10000000.0);

        if (window == 0 or n_layers > DFLASH_MAX_LAYERS or block_size != DFLASH_BLOCK_SIZE or head_dim != 128) {
            return error.UnsupportedDFlash2Config;
        }

        var target_layers: [DFLASH_MAX_TAPS]usize = @splat(0);
        var n_taps: usize = 0;
        if (model.getMeta("dflash.target_layers")) |mv| {
            switch (mv) {
                .array => |arr| {
                    n_taps = @min(@as(usize, @intCast(arr.len)), DFLASH_MAX_TAPS);
                    for (0..n_taps) |i| {
                        const raw_v: usize = switch (arr.elem_type) {
                            .int32 => @intCast(std.mem.readInt(i32, arr.raw[i * 4 ..][0..4], .little)),
                            .uint32 => @intCast(std.mem.readInt(u32, arr.raw[i * 4 ..][0..4], .little)),
                            .int64 => @intCast(std.mem.readInt(i64, arr.raw[i * 8 ..][0..8], .little)),
                            .uint64 => @intCast(std.mem.readInt(u64, arr.raw[i * 8 ..][0..8], .little)),
                            else => 0,
                        };
                        target_layers[i] = raw_v;
                    }
                },
                else => {},
            }
        }
        if (n_taps == 0) {
            n_taps = 5;
            target_layers[0] = 20;
            target_layers[1] = 24;
            target_layers[2] = 28;
            target_layers[3] = 32;
            target_layers[4] = 36;
        }

        const shard = &model.shards.items[0];
        const page_size: usize = 16384;
        const aligned_len = std.mem.alignForward(usize, shard.bytes.len, page_size);
        const w_buf: *c.MtlBuf = blk: {
            if (c.mtl_buf_wrap_nocopy(ctx, @ptrCast(@constCast(shard.bytes.ptr)), aligned_len)) |b| {
                break :blk b;
            }
            const b = c.mtl_buf_alloc_shared(ctx, shard.bytes.len) orelse return error.OutOfMemory;
            const dst: [*]u8 = @ptrCast(c.mtl_buf_contents(b));
            @memcpy(dst[0..shard.bytes.len], shard.bytes);
            break :blk b;
        };
        errdefer c.mtl_buf_free(w_buf);

        const data_base = shard.data_offset;
        const tOff = struct {
            fn get(m: *const gguf.GgufModel, base: u64, name: []const u8) !u64 {
                const ti = m.getTensor(name) orelse {
                    std.log.err("dflash2: missing tensor '{s}'", .{name});
                    return error.MissingTensor;
                };
                return base + ti.rel_offset;
            }
        };

        var layers: [DFLASH_MAX_LAYERS]LayerOffs = undefined;
        var nb: [96]u8 = undefined;
        for (0..n_layers) |i| {
            layers[i] = .{
                .attn_norm = try tOff.get(&model, data_base, std.fmt.bufPrint(&nb, "blk.{d}.attn_norm.weight", .{i}) catch unreachable),
                .attn_conv_proj = try tOff.get(&model, data_base, std.fmt.bufPrint(&nb, "blk.{d}.attn_conv_proj.weight", .{i}) catch unreachable),
                .attn_conv_base = try tOff.get(&model, data_base, std.fmt.bufPrint(&nb, "blk.{d}.attn_conv_base", .{i}) catch unreachable),
                .attn_q = try tOff.get(&model, data_base, std.fmt.bufPrint(&nb, "blk.{d}.attn_q.weight", .{i}) catch unreachable),
                .attn_k = try tOff.get(&model, data_base, std.fmt.bufPrint(&nb, "blk.{d}.attn_k.weight", .{i}) catch unreachable),
                .attn_v = try tOff.get(&model, data_base, std.fmt.bufPrint(&nb, "blk.{d}.attn_v.weight", .{i}) catch unreachable),
                .attn_q_norm = try tOff.get(&model, data_base, std.fmt.bufPrint(&nb, "blk.{d}.attn_q_norm.weight", .{i}) catch unreachable),
                .attn_k_norm = try tOff.get(&model, data_base, std.fmt.bufPrint(&nb, "blk.{d}.attn_k_norm.weight", .{i}) catch unreachable),
                .attn_output = try tOff.get(&model, data_base, std.fmt.bufPrint(&nb, "blk.{d}.attn_output.weight", .{i}) catch unreachable),
                .ffn_norm = try tOff.get(&model, data_base, std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm.weight", .{i}) catch unreachable),
                .ffn_conv_proj = try tOff.get(&model, data_base, std.fmt.bufPrint(&nb, "blk.{d}.ffn_conv_proj.weight", .{i}) catch unreachable),
                .ffn_conv_base = try tOff.get(&model, data_base, std.fmt.bufPrint(&nb, "blk.{d}.ffn_conv_base", .{i}) catch unreachable),
                .ffn_gate = try tOff.get(&model, data_base, std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate.weight", .{i}) catch unreachable),
                .ffn_up = try tOff.get(&model, data_base, std.fmt.bufPrint(&nb, "blk.{d}.ffn_up.weight", .{i}) catch unreachable),
                .ffn_down = try tOff.get(&model, data_base, std.fmt.bufPrint(&nb, "blk.{d}.ffn_down.weight", .{i}) catch unreachable),
            };
        }

        const off_fc = try tOff.get(&model, data_base, "fc.weight");
        const off_enc_norm = try tOff.get(&model, data_base, "enc.output_norm.weight");
        const off_out_norm = try tOff.get(&model, data_base, "output_norm.weight");
        const off_sel_hidden = try tOff.get(&model, data_base, "selector_hidden.weight");
        const off_sel_pred = try tOff.get(&model, data_base, "selector_predecessor.weight");
        const off_sel_succ = try tOff.get(&model, data_base, "selector_successor.weight");
        const sel_row_bytes = (selector_rank / 32) * 34; // Q8_0: 34 bytes per 32 elems

        const kv_dim = n_head_kv * head_dim;
        const n_groups = n_embd / conv_group_size;

        const kv_ring_bytes = n_layers * window * kv_dim * 2; // FP16
        const buf_kv_k = c.mtl_buf_alloc_shared(ctx, kv_ring_bytes) orelse return error.OutOfMemory;
        const buf_kv_v = c.mtl_buf_alloc_shared(ctx, kv_ring_bytes) orelse return error.OutOfMemory;
        const buf_kv_pos = c.mtl_buf_alloc_shared(ctx, window * 4) orelse return error.OutOfMemory;

        var self: DFlash2Drafter = .{
            .allocator = allocator,
            .io = io,
            .ctx = ctx,
            .model = model,
            .w_buf = w_buf,
            .shard_bytes = shard.bytes,
            .n_layers = n_layers,
            .n_embd = n_embd,
            .n_ff = n_ff,
            .n_head = n_head,
            .n_head_kv = n_head_kv,
            .head_dim = head_dim,
            .block_size = block_size,
            .mask_token_id = mask_token_id,
            .window = window,
            .conv_group_size = conv_group_size,
            .selector_rank = selector_rank,
            .selector_top_k = selector_top_k,
            .rms_eps = rms_eps,
            .rope_theta = rope_theta,
            .n_taps = n_taps,
            .target_layers = target_layers,
            .off_fc = off_fc,
            .off_enc_norm = off_enc_norm,
            .off_out_norm = off_out_norm,
            .off_sel_hidden = off_sel_hidden,
            .off_sel_pred = off_sel_pred,
            .off_sel_succ = off_sel_succ,
            .sel_row_bytes = sel_row_bytes,
            .layers = layers,
            .p_copy_tap = c.mtl_pipe_create(ctx, "k_dflash2_copy_tap") orelse return error.ShaderCompileFailed,
            .p_q8_matmul = c.mtl_pipe_create(ctx, "k_dflash2_q8_matmul") orelse return error.ShaderCompileFailed,
            .p_q8_sgm = c.mtl_pipe_create_spec(ctx, "k_gemm_sgm", 8, 0) orelse return error.ShaderCompileFailed,
            .p_q8_m4 = c.mtl_pipe_create(ctx, "k_dflash2_q8_m4") orelse return error.ShaderCompileFailed,
            .p_q8_m8 = c.mtl_pipe_create(ctx, "k_dflash2_q8_m8") orelse return error.ShaderCompileFailed,
            .p_transpose_m4 = c.mtl_pipe_create(ctx, "k_transpose_m4") orelse return error.ShaderCompileFailed,
            .p_transpose_m8 = c.mtl_pipe_create(ctx, "k_transpose_m8") orelse return error.ShaderCompileFailed,
            .p_rmsnorm = c.mtl_pipe_create(ctx, "k_dflash2_rmsnorm") orelse return error.ShaderCompileFailed,
            .p_rmsnorm_trans_m4 = c.mtl_pipe_create(ctx, "k_dflash2_rmsnorm_trans_m4") orelse return error.ShaderCompileFailed,
            .p_conv = c.mtl_pipe_create(ctx, "k_dflash2_conv") orelse return error.ShaderCompileFailed,
            .p_conv_trans_m4 = c.mtl_pipe_create(ctx, "k_dflash2_conv_trans_m4") orelse return error.ShaderCompileFailed,
            .p_conv_add = c.mtl_pipe_create(ctx, "k_dflash2_conv_add") orelse return error.ShaderCompileFailed,
            .p_head_norm_rope = c.mtl_pipe_create(ctx, "k_dflash2_head_norm_rope") orelse return error.ShaderCompileFailed,
            .p_kv_store = c.mtl_pipe_create(ctx, "k_dflash2_kv_store") orelse return error.ShaderCompileFailed,
            .p_attn_swa = c.mtl_pipe_create(ctx, "k_dflash2_attn_swa") orelse return error.ShaderCompileFailed,
            .p_attn_swa_splitk = c.mtl_pipe_create(ctx, "k_dflash2_attn_swa_splitk") orelse return error.ShaderCompileFailed,
            .p_attn_swa_reduce = c.mtl_pipe_create(ctx, "k_dflash2_attn_swa_reduce") orelse return error.ShaderCompileFailed,
            .p_silu_mul = c.mtl_pipe_create(ctx, "k_dflash2_silu_mul") orelse return error.ShaderCompileFailed,
            .p_silu_mul_trans_m4 = c.mtl_pipe_create(ctx, "k_dflash2_silu_mul_trans_m4") orelse return error.ShaderCompileFailed,
            .p_add_inplace = c.mtl_pipe_create(ctx, "k_dflash2_add_inplace") orelse return error.ShaderCompileFailed,
            .p_top16_s1 = c.mtl_pipe_create(ctx, "k_dflash2_top16_s1") orelse return error.ShaderCompileFailed,
            .p_top16_s2 = c.mtl_pipe_create(ctx, "k_dflash2_top16_s2") orelse return error.ShaderCompileFailed,
            .staging_cap = @max(staging_cap, DFLASH_BLOCK_SIZE),
            .buf_kv_k = buf_kv_k,
            .buf_kv_v = buf_kv_v,
            .buf_kv_pos = buf_kv_pos,
            .buf_tap_staging = c.mtl_buf_alloc_shared(ctx, @max(staging_cap, DFLASH_BLOCK_SIZE) * n_taps * n_embd * 4) orelse return error.OutOfMemory,
            .buf_fused_ctx = c.mtl_buf_alloc_shared(ctx, DFLASH_INGEST_CHUNK * n_embd * 4) orelse return error.OutOfMemory,
            .buf_fused_norm = c.mtl_buf_alloc_shared(ctx, DFLASH_INGEST_CHUNK * n_embd * 4) orelse return error.OutOfMemory,
            .buf_ctx_k = c.mtl_buf_alloc_shared(ctx, DFLASH_INGEST_CHUNK * kv_dim * 4) orelse return error.OutOfMemory,
            .buf_ctx_v = c.mtl_buf_alloc_shared(ctx, DFLASH_INGEST_CHUNK * kv_dim * 4) orelse return error.OutOfMemory,
            .buf_x_trans = c.mtl_buf_alloc_shared(ctx, @max(n_ff, n_taps * n_embd) * 16) orelse return error.OutOfMemory,
            .buf_x = c.mtl_buf_alloc_shared(ctx, block_size * n_embd * 4) orelse return error.OutOfMemory,
            .buf_xn = c.mtl_buf_alloc_shared(ctx, block_size * n_embd * 4) orelse return error.OutOfMemory,
            .buf_conv_dyn = c.mtl_buf_alloc_shared(ctx, block_size * 4 * n_groups * 4) orelse return error.OutOfMemory,
            .buf_conv_out = c.mtl_buf_alloc_shared(ctx, block_size * n_embd * 4) orelse return error.OutOfMemory,
            .buf_q = c.mtl_buf_alloc_shared(ctx, block_size * n_head * head_dim * 4) orelse return error.OutOfMemory,
            .buf_k = c.mtl_buf_alloc_shared(ctx, block_size * kv_dim * 4) orelse return error.OutOfMemory,
            .buf_v = c.mtl_buf_alloc_shared(ctx, block_size * kv_dim * 4) orelse return error.OutOfMemory,
            .buf_attn = c.mtl_buf_alloc_shared(ctx, block_size * n_head * head_dim * 4) orelse return error.OutOfMemory,
            .buf_attn_split = c.mtl_buf_alloc_shared(ctx, block_size * n_head * 8 * 130 * 4) orelse return error.OutOfMemory,
            .buf_wo = c.mtl_buf_alloc_shared(ctx, block_size * n_embd * 4) orelse return error.OutOfMemory,
            .buf_ff_g = c.mtl_buf_alloc_shared(ctx, block_size * n_ff * 4) orelse return error.OutOfMemory,
            .buf_ff_u = c.mtl_buf_alloc_shared(ctx, block_size * n_ff * 4) orelse return error.OutOfMemory,
            .buf_sel_h = c.mtl_buf_alloc_shared(ctx, block_size * selector_rank * 4) orelse return error.OutOfMemory,
            .buf_draft_logits = c.mtl_buf_alloc_shared(ctx, (block_size - 1) * target_n_vocab * 4) orelse return error.OutOfMemory,
            .buf_part_ids = c.mtl_buf_alloc_shared(ctx, (block_size - 1) * 64 * DFLASH_TOP_K * 4) orelse return error.OutOfMemory,
            .buf_part_vals = c.mtl_buf_alloc_shared(ctx, (block_size - 1) * 64 * DFLASH_TOP_K * 4) orelse return error.OutOfMemory,
            .buf_top16_ids = c.mtl_buf_alloc_shared(ctx, (block_size - 1) * DFLASH_TOP_K * 4) orelse return error.OutOfMemory,
            .buf_top16_vals = c.mtl_buf_alloc_shared(ctx, (block_size - 1) * DFLASH_TOP_K * 4) orelse return error.OutOfMemory,
        };
        self.reset();

        std.debug.print(
            "[airmind-dflash2] Loaded {s}: {d} layers, block={d}, window={d} (10 MiB FP16 KV), taps={any}, weights={d:.1} MiB\n",
            .{ gguf_path, n_layers, block_size, window, target_layers[0..n_taps], @as(f64, @floatFromInt(shard.bytes.len)) / (1024.0 * 1024.0) },
        );
        return self;
    }

    pub fn deinit(self: *DFlash2Drafter) void {
        c.mtl_pipe_free(self.p_copy_tap);
        c.mtl_pipe_free(self.p_q8_matmul);
        c.mtl_pipe_free(self.p_q8_sgm);
        c.mtl_pipe_free(self.p_q8_m4);
        c.mtl_pipe_free(self.p_q8_m8);
        c.mtl_pipe_free(self.p_transpose_m4);
        c.mtl_pipe_free(self.p_transpose_m8);
        c.mtl_pipe_free(self.p_rmsnorm);
        c.mtl_pipe_free(self.p_rmsnorm_trans_m4);
        c.mtl_pipe_free(self.p_conv);
        c.mtl_pipe_free(self.p_conv_trans_m4);
        c.mtl_pipe_free(self.p_conv_add);
        c.mtl_pipe_free(self.p_head_norm_rope);
        c.mtl_pipe_free(self.p_kv_store);
        c.mtl_pipe_free(self.p_attn_swa);
        c.mtl_pipe_free(self.p_attn_swa_splitk);
        c.mtl_pipe_free(self.p_attn_swa_reduce);
        c.mtl_pipe_free(self.p_silu_mul);
        c.mtl_pipe_free(self.p_silu_mul_trans_m4);
        c.mtl_pipe_free(self.p_add_inplace);
        c.mtl_pipe_free(self.p_top16_s1);
        c.mtl_pipe_free(self.p_top16_s2);
        if (self.p_lm_short_m4) |p| c.mtl_pipe_free(p);
        if (self.p_lm_short_m8) |p| c.mtl_pipe_free(p);

        c.mtl_buf_free(self.buf_kv_k);
        c.mtl_buf_free(self.buf_kv_v);
        c.mtl_buf_free(self.buf_kv_pos);
        c.mtl_buf_free(self.buf_tap_staging);
        c.mtl_buf_free(self.buf_fused_ctx);
        c.mtl_buf_free(self.buf_fused_norm);
        c.mtl_buf_free(self.buf_ctx_k);
        c.mtl_buf_free(self.buf_ctx_v);
        c.mtl_buf_free(self.buf_x_trans);
        c.mtl_buf_free(self.buf_x);
        c.mtl_buf_free(self.buf_xn);
        c.mtl_buf_free(self.buf_conv_dyn);
        c.mtl_buf_free(self.buf_conv_out);
        c.mtl_buf_free(self.buf_q);
        c.mtl_buf_free(self.buf_k);
        c.mtl_buf_free(self.buf_v);
        c.mtl_buf_free(self.buf_attn);
        c.mtl_buf_free(self.buf_attn_split);
        c.mtl_buf_free(self.buf_wo);
        c.mtl_buf_free(self.buf_ff_g);
        c.mtl_buf_free(self.buf_ff_u);
        c.mtl_buf_free(self.buf_sel_h);
        c.mtl_buf_free(self.buf_draft_logits);
        c.mtl_buf_free(self.buf_part_ids);
        c.mtl_buf_free(self.buf_part_vals);
        c.mtl_buf_free(self.buf_top16_ids);
        c.mtl_buf_free(self.buf_top16_vals);
        c.mtl_buf_free(self.w_buf);
        if (self.mask_emb_cache) |m| self.allocator.free(m);
        self.mask_emb_cache = null;
        self.model.deinit(self.io);
    }

    pub fn reset(self: *DFlash2Drafter) void {
        const pos_ptr: [*]i32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_kv_pos)));
        @memset(pos_ptr[0..self.window], -1);
        self.ctx_filled = 0;
        self.write_cursor = 0;
        self.pending_tap_m = 0;
        self.pending_tap_pos = 0;
    }

    pub const StateSnapshot = struct {
        kv_k: []u8,
        kv_v: []u8,
        kv_pos: []u8,
        tap_staging: []u8,
        ctx_filled: usize,
        write_cursor: usize,
        pending_tap_m: usize,
        pending_tap_pos: usize,

        pub fn deinit(self: *StateSnapshot, allocator: Allocator) void {
            allocator.free(self.kv_k);
            allocator.free(self.kv_v);
            allocator.free(self.kv_pos);
            if (self.tap_staging.len > 0) allocator.free(self.tap_staging);
        }
    };

    /// Save the compact 10 MiB DFlash2 sliding-window KV ring + ring cursors + any pending
    /// staged taps (`<= 160 KiB`) for 100% bit-exact mid-generation time-slice preemption.
    pub fn saveSnapshot(self: *const DFlash2Drafter, allocator: Allocator) !StateSnapshot {
        const kv_ring_bytes = self.n_layers * self.window * self.n_head_kv * self.head_dim * 2;
        const pos_bytes = self.window * @sizeOf(i32);
        const pending_bytes = self.pending_tap_m * self.n_taps * self.n_embd * @sizeOf(f32);
        const kv_k = try allocator.alloc(u8, kv_ring_bytes);
        errdefer allocator.free(kv_k);
        const kv_v = try allocator.alloc(u8, kv_ring_bytes);
        errdefer allocator.free(kv_v);
        const kv_pos = try allocator.alloc(u8, pos_bytes);
        errdefer allocator.free(kv_pos);
        const tap_staging: []u8 = if (pending_bytes > 0) try allocator.alloc(u8, pending_bytes) else &.{};
        errdefer if (tap_staging.len > 0) allocator.free(tap_staging);
        @memcpy(kv_k, @as([*]const u8, @ptrCast(c.mtl_buf_contents(self.buf_kv_k)))[0..kv_ring_bytes]);
        @memcpy(kv_v, @as([*]const u8, @ptrCast(c.mtl_buf_contents(self.buf_kv_v)))[0..kv_ring_bytes]);
        @memcpy(kv_pos, @as([*]const u8, @ptrCast(c.mtl_buf_contents(self.buf_kv_pos)))[0..pos_bytes]);
        if (pending_bytes > 0) {
            @memcpy(tap_staging, @as([*]const u8, @ptrCast(c.mtl_buf_contents(self.buf_tap_staging)))[0..pending_bytes]);
        }
        return .{
            .kv_k = kv_k,
            .kv_v = kv_v,
            .kv_pos = kv_pos,
            .tap_staging = tap_staging,
            .ctx_filled = self.ctx_filled,
            .write_cursor = self.write_cursor,
            .pending_tap_m = self.pending_tap_m,
            .pending_tap_pos = self.pending_tap_pos,
        };
    }

    pub fn restoreSnapshot(self: *DFlash2Drafter, snap: *const StateSnapshot) void {
        @memcpy(@as([*]u8, @ptrCast(c.mtl_buf_contents(self.buf_kv_k)))[0..snap.kv_k.len], snap.kv_k);
        @memcpy(@as([*]u8, @ptrCast(c.mtl_buf_contents(self.buf_kv_v)))[0..snap.kv_v.len], snap.kv_v);
        @memcpy(@as([*]u8, @ptrCast(c.mtl_buf_contents(self.buf_kv_pos)))[0..snap.kv_pos.len], snap.kv_pos);
        if (snap.tap_staging.len > 0) {
            @memcpy(@as([*]u8, @ptrCast(c.mtl_buf_contents(self.buf_tap_staging)))[0..snap.tap_staging.len], snap.tap_staging);
        }
        self.ctx_filled = snap.ctx_filled;
        self.write_cursor = snap.write_cursor;
        self.pending_tap_m = snap.pending_tap_m;
        self.pending_tap_pos = snap.pending_tap_pos;
    }

    /// Returns tap index (0..n_taps-1) if Qwen4 layer `il` is one of DFlash2's attn_input capture points.
    pub inline fn tapIndexForLayer(self: *const DFlash2Drafter, il: usize) ?usize {
        for (0..self.n_taps) |ti| {
            if (self.target_layers[ti] == il) return ti;
        }
        return null;
    }

    /// Record target `buf_cur[M][n_embd]` right after `hc_attn` mix at layer `il`.
    pub fn encodeCaptureTap(self: *DFlash2Drafter, raw_enc: *anyopaque, tap_idx: usize, raw_buf_cur: *anyopaque, M: u32) void {
        if (M == 0 or M > self.staging_cap) return;
        const enc: *c.MtlEnc = @ptrCast(raw_enc);
        const buf_cur: *c.MtlBuf = @ptrCast(raw_buf_cur);
        const tp = DFlashTapParams{
            .M = M,
            .tap_idx = @intCast(tap_idx),
            .n_embd = @intCast(self.n_embd),
            .n_taps = @intCast(self.n_taps),
        };
        const bufs = [_]*c.MtlBuf{ buf_cur, self.buf_tap_staging };
        const offs = [_]u64{ 0, 0 };
        const n4: u32 = @intCast(self.n_embd / 4);
        c.mtl_enc_run(enc, self.p_copy_tap, &bufs, &offs, 2, &tp, @sizeOf(DFlashTapParams), (n4 + 255) / 256, M, 1, 256, 1, 1);
    }

    /// Project `M` staged target tap rows `[0..M-1]` (at positions `start_pos..start_pos+M-1`)
    /// through `fc -> enc.output_norm -> 5 x (wk + k_norm + RoPE, wv)` and store into FP16 KV ring!
    pub fn encodeIngestTaps(self: *DFlash2Drafter, raw_enc: *anyopaque, M: usize, start_pos: usize) void {
        self.encodeIngest(raw_enc, M, start_pos, null);
    }

    // Non-owning target scratch, valid only after the last prefill layer.
    pub const ProjectedTaps = struct {
        ctx: *c.MtlBuf,
        norm: *c.MtlBuf,
        keys: *c.MtlBuf,
        values: *c.MtlBuf,
    };

    pub fn canIngestProjected(self: *const DFlash2Drafter, rows: usize) bool {
        // Keep the small tail on its original M4/M8 or scalar path.
        const tail = rows % DFLASH_INGEST_CHUNK;
        return rows >= 512 and rows <= self.window and rows <= self.staging_cap and (tail == 0 or tail >= 16);
    }

    pub fn encodeIngest(self: *DFlash2Drafter, raw_enc: *anyopaque, M: usize, start_pos: usize, prepared: ?ProjectedTaps) void {
        std.debug.assert(prepared == null or self.canIngestProjected(M));
        const scratch = prepared orelse ProjectedTaps{
            .ctx = self.buf_fused_ctx,
            .norm = self.buf_fused_norm,
            .keys = self.buf_ctx_k,
            .values = self.buf_ctx_v,
        };
        if (M == 0) return;
        const enc: *c.MtlEnc = @ptrCast(raw_enc);
        const feat_dim: usize = self.n_taps * self.n_embd;
        const kv_dim: usize = self.n_head_kv * self.head_dim;
        const fc_row_bytes: u32 = @intCast((feat_dim / 32) * 34);
        const embd_row_bytes: u32 = @intCast((self.n_embd / 32) * 34);

        var off_m: usize = 0;
        while (off_m < M) {
            // A single dispatch must not wrap onto a slot another row still writes.
            const chunk: usize = if (prepared != null) M else @min(DFLASH_INGEST_CHUNK, self.window, M - off_m);
            const chunk_u: u32 = @intCast(chunk);
            const tap_byte_off: u64 = @intCast(off_m * feat_dim * 4);

            // 1. fc.weight: [chunk, 10240] -> [chunk, 2048]
            //    - chunk >= 16 (prefill): hardware simdgroup_matrix (`p_q8_sgm`)
            //    - chunk <= 8  (decode):  vectorized half4 X_T (`p_q8_m4` / `p_q8_m8`)
            if (prepared == null) {
                if (chunk >= 16 and (feat_dim & 31) == 0) {
                    const sp = DFlashSgmParams{
                        .cols = @intCast(feat_dim),
                        .rows = @intCast(self.n_embd),
                        .row_bytes = fc_row_bytes,
                        .M = chunk_u,
                        .extra0 = 0,
                        .extra1 = 0,
                    };
                    const bufs = [_]*c.MtlBuf{ self.w_buf, self.buf_tap_staging, scratch.ctx, scratch.ctx, self.w_buf };
                    const offs = [_]u64{ self.off_fc, tap_byte_off, 0, 0, 0 };
                    c.mtl_enc_run(enc, self.p_q8_sgm, &bufs, &offs, 5, &sp, @sizeOf(DFlashSgmParams), (chunk_u + 31) / 32, (@as(u32, @intCast(self.n_embd)) + 63) / 64, 1, 128, 1, 1);
                } else if (chunk <= 8) {
                    self.encodeTranspose(enc, self.buf_tap_staging, tap_byte_off, @intCast(feat_dim), chunk_u);
                    self.encodeQ8FromTrans(enc, self.off_fc, scratch.ctx, @intCast(feat_dim), @intCast(self.n_embd), fc_row_bytes, chunk_u);
                } else {
                    const mp = DFlashMatParams{
                        .cols = @intCast(feat_dim),
                        .rows = @intCast(self.n_embd),
                        .row_bytes = fc_row_bytes,
                        .M = chunk_u,
                    };
                    const bufs = [_]*c.MtlBuf{ self.w_buf, self.buf_tap_staging, scratch.ctx };
                    const offs = [_]u64{ self.off_fc, tap_byte_off, 0 };
                    c.mtl_enc_run(enc, self.p_q8_matmul, &bufs, &offs, 3, &mp, @sizeOf(DFlashMatParams), (@as(u32, @intCast(self.n_embd)) + 3) / 4, 1, 1, 64, 1, 1);
                }
            }

            // 2. enc.output_norm: RMSNorm([chunk, 2048])
            {
                const np = DFlashNormParams{ .dim = @intCast(self.n_embd), .eps = self.rms_eps };
                const bufs = [_]*c.MtlBuf{ scratch.ctx, self.w_buf, scratch.norm };
                const offs = [_]u64{ 0, self.off_enc_norm, 0 };
                c.mtl_enc_run(enc, self.p_rmsnorm, &bufs, &offs, 3, &np, @sizeOf(DFlashNormParams), chunk_u, 1, 1, 256, 1, 1);
            }

            // 3. Per draft layer: wk -> k_norm + RoPE, wv -> FP16 ring store (share ONE transpose across all 5 layers!)
            if (chunk <= 8) {
                self.encodeTranspose(enc, scratch.norm, 0, @intCast(self.n_embd), chunk_u);
            }
            for (0..self.n_layers) |dl| {
                const ly = self.layers[dl];
                if (chunk >= 16 and (self.n_embd & 31) == 0) {
                    const sp = DFlashSgmParams{
                        .cols = @intCast(self.n_embd),
                        .rows = @intCast(kv_dim),
                        .row_bytes = embd_row_bytes,
                        .M = chunk_u,
                        .extra0 = 0,
                        .extra1 = 0,
                    };
                    const kbufs = [_]*c.MtlBuf{ self.w_buf, scratch.norm, scratch.keys, scratch.keys, self.w_buf };
                    const koffs = [_]u64{ ly.attn_k, 0, 0, 0, 0 };
                    c.mtl_enc_run(enc, self.p_q8_sgm, &kbufs, &koffs, 5, &sp, @sizeOf(DFlashSgmParams), (chunk_u + 31) / 32, (@as(u32, @intCast(kv_dim)) + 63) / 64, 1, 128, 1, 1);

                    const vbufs = [_]*c.MtlBuf{ self.w_buf, scratch.norm, scratch.values, scratch.values, self.w_buf };
                    const voffs = [_]u64{ ly.attn_v, 0, 0, 0, 0 };
                    c.mtl_enc_run(enc, self.p_q8_sgm, &vbufs, &voffs, 5, &sp, @sizeOf(DFlashSgmParams), (chunk_u + 31) / 32, (@as(u32, @intCast(kv_dim)) + 63) / 64, 1, 128, 1, 1);
                } else if (chunk <= 8) {
                    self.encodeQ8FromTrans(enc, ly.attn_k, scratch.keys, @intCast(self.n_embd), @intCast(kv_dim), embd_row_bytes, chunk_u);
                    self.encodeQ8FromTrans(enc, ly.attn_v, scratch.values, @intCast(self.n_embd), @intCast(kv_dim), embd_row_bytes, chunk_u);
                } else {
                    const mp = DFlashMatParams{ .cols = @intCast(self.n_embd), .rows = @intCast(kv_dim), .row_bytes = embd_row_bytes, .M = chunk_u };
                    const kbufs = [_]*c.MtlBuf{ self.w_buf, scratch.norm, scratch.keys };
                    const koffs = [_]u64{ ly.attn_k, 0, 0 };
                    c.mtl_enc_run(enc, self.p_q8_matmul, &kbufs, &koffs, 3, &mp, @sizeOf(DFlashMatParams), (@as(u32, @intCast(kv_dim)) + 3) / 4, 1, 1, 64, 1, 1);

                    const vbufs = [_]*c.MtlBuf{ self.w_buf, scratch.norm, scratch.values };
                    const voffs = [_]u64{ ly.attn_v, 0, 0 };
                    c.mtl_enc_run(enc, self.p_q8_matmul, &vbufs, &voffs, 3, &mp, @sizeOf(DFlashMatParams), (@as(u32, @intCast(kv_dim)) + 3) / 4, 1, 1, 64, 1, 1);
                }
                {
                    const rp = DFlashHeadNormRopeParams{
                        .M = chunk_u,
                        .n_head = @intCast(self.n_head_kv),
                        .head_dim = @intCast(self.head_dim),
                        .start_pos = @intCast(start_pos + off_m),
                        .eps = self.rms_eps,
                        .theta = self.rope_theta,
                    };
                    const rbufs = [_]*c.MtlBuf{ scratch.keys, self.w_buf };
                    const roffs = [_]u64{ 0, ly.attn_k_norm };
                    c.mtl_enc_run(enc, self.p_head_norm_rope, &rbufs, &roffs, 2, &rp, @sizeOf(DFlashHeadNormRopeParams), @intCast(self.n_head_kv), chunk_u, 1, 64, 1, 1);
                }
                {
                    const sp = DFlashKvStoreParams{
                        .M = chunk_u,
                        .layer_idx = @intCast(dl),
                        .start_pos = @intCast(start_pos + off_m),
                        .write_cursor = @intCast((self.write_cursor + off_m) % self.window),
                        .window = @intCast(self.window),
                        .n_head_kv = @intCast(self.n_head_kv),
                        .head_dim = @intCast(self.head_dim),
                    };
                    const sbufs = [_]*c.MtlBuf{ scratch.keys, scratch.values, self.buf_kv_k, self.buf_kv_v, self.buf_kv_pos };
                    const soffs = [_]u64{ 0, 0, 0, 0, 0 };
                    c.mtl_enc_run(enc, self.p_kv_store, &sbufs, &soffs, 5, &sp, @sizeOf(DFlashKvStoreParams), (@as(u32, @intCast(kv_dim)) + 255) / 256, chunk_u, 1, 256, 1, 1);
                }
            }

            off_m += chunk;
        }
        self.write_cursor = (self.write_cursor + M) % self.window;
        self.ctx_filled = @min(self.window, self.ctx_filled + M);
    }

    /// Defer committing `n_commit` accepted tokens from the most recent `forwardBatch`
    /// for the next draft or verification command buffer, without an extra GPU sync.
    pub fn queueCommit(self: *DFlash2Drafter, n_commit: usize, start_pos: usize) void {
        self.pending_tap_m = n_commit;
        self.pending_tap_pos = start_pos;
    }

    /// A history draft skips draftBlock. Consume the previous verified rows
    /// in the verification command buffer before new taps overwrite staging.
    pub fn encodePendingTaps(self: *DFlash2Drafter, enc: *anyopaque) void {
        if (self.pending_tap_m == 0) return;
        self.encodeIngestTaps(enc, self.pending_tap_m, self.pending_tap_pos);
        self.pending_tap_m = 0;
    }

    const TransParams = extern struct { cols: u32, M: u32 };

    fn encodeTranspose(self: *DFlash2Drafter, enc: *c.MtlEnc, x_buf: *c.MtlBuf, x_off: u64, cols: u32, M: u32) void {
        const tp = TransParams{ .cols = cols, .M = M };
        const tbufs = [_]*c.MtlBuf{ x_buf, self.buf_x_trans };
        const toffs = [_]u64{ x_off, 0 };
        const pipe = if (M <= 4) self.p_transpose_m4 else self.p_transpose_m8;
        c.mtl_enc_run(enc, pipe, &tbufs, &toffs, 2, &tp, @sizeOf(TransParams), (cols + 255) / 256, 1, 1, 256, 1, 1);
    }

    fn encodeQ8FromTrans(self: *DFlash2Drafter, enc: *c.MtlEnc, w_off: u64, y_buf: *c.MtlBuf, cols: u32, rows: u32, row_bytes: u32, M: u32) void {
        const mp = DFlashMatParams{ .cols = cols, .rows = rows, .row_bytes = row_bytes, .M = M };
        const bufs = [_]*c.MtlBuf{ self.w_buf, self.buf_x_trans, y_buf };
        const offs = [_]u64{ w_off, 0, 0 };
        const pipe = if (M <= 4) self.p_q8_m4 else self.p_q8_m8;
        c.mtl_enc_run(enc, pipe, &bufs, &offs, 3, &mp, @sizeOf(DFlashMatParams), (rows + 3) / 4, 1, 1, 64, 1, 1);
    }

    fn encodeTop16(self: *const DFlash2Drafter, enc: *c.MtlEnc, short_buf: *c.MtlBuf, n_out_logits: u32, n_pred_u: u32, use_short: bool) void {
        const t16p = DFlashTop16Params{ .n_logits = n_out_logits, .use_shortlist = @intFromBool(use_short) };
        const s1_bufs = [_]*c.MtlBuf{ self.buf_draft_logits, self.buf_part_ids, self.buf_part_vals };
        const s1_offs = [_]u64{ 0, 0, 0 };
        c.mtl_enc_run(enc, self.p_top16_s1, &s1_bufs, &s1_offs, 3, &t16p, @sizeOf(DFlashTop16Params), 64, n_pred_u, 1, 256, 1, 1);

        const s2_bufs = [_]*c.MtlBuf{ self.buf_part_ids, self.buf_part_vals, short_buf, self.buf_top16_ids, self.buf_top16_vals };
        const s2_offs = [_]u64{ 0, 0, 0, 0, 0 };
        c.mtl_enc_run(enc, self.p_top16_s2, &s2_bufs, &s2_offs, 5, &t16p, @sizeOf(DFlashTop16Params), n_pred_u, 1, 1, 32, 1, 1);
    }

    /// Run one full DFlash2 parallel block draft (1 anchor + 7 MASK tokens -> 7 proposed token IDs).
    /// Returns GPU execution time in seconds.
    pub fn draftBlock(
        self: *DFlash2Drafter,
        id_last: u32,
        draft_pos_base: usize,
        // Target embedding table for anchor + MASK lookup
        tok_embd_type: gguf.GgmlType,
        tok_embd_bytes: []const u8,
        tok_embd_row_bytes: usize,
        // Target LM Head & optional frequency shortlist
        raw_lm_buf: *anyopaque,
        lm_off: u64,
        lm_type: u32,
        lm_row_bytes: u32,
        lm_n_vocab: u32,
        raw_shortlist_buf: ?*anyopaque,
        n_shortlist: u32,
        raw_tables_buf: *anyopaque,
        // Output: 7 drafted token IDs (out_tokens.len == 7)
        out_tokens: []u32,
    ) !f64 {
        return self.draftBlockWithEnc(
            null,
            id_last,
            draft_pos_base,
            tok_embd_type,
            tok_embd_bytes,
            tok_embd_row_bytes,
            raw_lm_buf,
            lm_off,
            lm_type,
            lm_row_bytes,
            lm_n_vocab,
            raw_shortlist_buf,
            n_shortlist,
            raw_tables_buf,
            out_tokens,
        );
    }

    pub fn draftBlockWithEnc(
        self: *DFlash2Drafter,
        pre_enc: ?*anyopaque,
        id_last: u32,
        draft_pos_base: usize,
        // Target embedding table for anchor + MASK lookup
        tok_embd_type: gguf.GgmlType,
        tok_embd_bytes: []const u8,
        tok_embd_row_bytes: usize,
        // Target LM Head & optional frequency shortlist
        raw_lm_buf: *anyopaque,
        lm_off: u64,
        lm_type: u32,
        lm_row_bytes: u32,
        lm_n_vocab: u32,
        raw_shortlist_buf: ?*anyopaque,
        n_shortlist: u32,
        raw_tables_buf: *anyopaque,
        // Output: 7 drafted token IDs (out_tokens.len == 7)
        out_tokens: []u32,
    ) !f64 {
        const n_pred: usize = @min(out_tokens.len, self.block_size - 1); // 1..7
        if (n_pred == 0) {
            if (pre_enc) |pe| return c.mtl_enc_commit_and_wait(@ptrCast(@alignCast(pe)));
            return 0.0;
        }
        // Because Qwen4-35B-A3B-Dflash2 attention AND convolutions are strictly causal,
        // running only `B_active = 1 + n_pred` tokens is 100% mathematically identical to `B = 8`
        // for positions 1..n_pred while cutting draft compute & register pressure in half!
        const B: usize = 1 + n_pred;
        const B_u: u32 = @intCast(B);
        const n_pred_u: u32 = @intCast(n_pred);

        // 0. CPU lookup of anchor + cached MASK token embeddings into buf_x[0..B-1]
        {
            const x_ptr: [*]f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_x)));
            const a_start = @as(usize, id_last) * tok_embd_row_bytes;
            quant.dequantizeRow(tok_embd_type, tok_embd_bytes[a_start .. a_start + tok_embd_row_bytes], x_ptr[0..self.n_embd]);

            if (self.mask_emb_cache == null) {
                const mc = try self.allocator.alloc(f32, self.n_embd);
                const m_start = @as(usize, self.mask_token_id) * tok_embd_row_bytes;
                quant.dequantizeRow(tok_embd_type, tok_embd_bytes[m_start .. m_start + tok_embd_row_bytes], mc);
                self.mask_emb_cache = mc;
            }
            const mask_row = self.mask_emb_cache.?;
            for (1..B) |bi| {
                @memcpy(x_ptr[bi * self.n_embd ..][0..self.n_embd], mask_row);
            }
        }

        const use_short: u32 = if (raw_shortlist_buf != null and n_shortlist > 0) 1 else 0;
        const use_lm_fast = (lm_type == 13 or lm_type == 14);
        if (self.p_lm_short_m4 == null or self.lm_pipe_type != lm_type or self.lm_pipe_use_short != use_short) {
            if (self.p_lm_short_m4) |old_p| c.mtl_pipe_free(old_p);
            if (self.p_lm_short_m8) |old_p| c.mtl_pipe_free(old_p);
            self.p_lm_short_m4 = c.mtl_pipe_create_spec(self.ctx, if (use_lm_fast) "k_dflash2_lm_shortlist_m4" else "k_dflash2_lm_shortlist", lm_type, use_short) orelse return error.ShaderCompileFailed;
            self.p_lm_short_m8 = c.mtl_pipe_create_spec(self.ctx, if (use_lm_fast) "k_dflash2_lm_shortlist_m8" else "k_dflash2_lm_shortlist", lm_type, use_short) orelse return error.ShaderCompileFailed;
            self.lm_pipe_type = lm_type;
            self.lm_pipe_use_short = use_short;
        }

        const enc: *c.MtlEnc = if (pre_enc) |pe| @ptrCast(@alignCast(pe)) else c.mtl_enc_begin(self.ctx);

        self.encodePendingTaps(@ptrCast(enc));

        const n_embd_u: u32 = @intCast(self.n_embd);
        const n_ff_u: u32 = @intCast(self.n_ff);
        const kv_dim_u: u32 = @intCast(self.n_head_kv * self.head_dim);
        const n_groups_u: u32 = @intCast(self.n_embd / self.conv_group_size);
        const conv_proj_rows: u32 = 4 * n_groups_u; // 512
        const embd_rb: u32 = @intCast((self.n_embd / 32) * 34);
        const ff_rb: u32 = @intCast((self.n_ff / 32) * 34);

        // 2. Five causal GQA + dynamic grouped causal conv layers (fused rmsnorm/conv/silu+transpose & conv+add -> -35 dispatches!)
        for (0..self.n_layers) |dl| {
            const ly = self.layers[dl];

            // 2a+2b. attn_norm (+ fused half4 transpose when B<=4) -> attn_conv_proj -> pre-attn conv (+ fused half4 transpose!)
            {
                const np = DFlashNormParams{ .dim = n_embd_u, .eps = self.rms_eps };
                if (B_u <= 4) {
                    const bufs = [_]*c.MtlBuf{ self.buf_x, self.w_buf, self.buf_xn, self.buf_x_trans };
                    const offs = [_]u64{ 0, ly.attn_norm, 0, 0 };
                    c.mtl_enc_run(enc, self.p_rmsnorm_trans_m4, &bufs, &offs, 4, &np, @sizeOf(DFlashNormParams), B_u, 1, 1, 256, 1, 1);
                } else {
                    const bufs = [_]*c.MtlBuf{ self.buf_x, self.w_buf, self.buf_xn };
                    const offs = [_]u64{ 0, ly.attn_norm, 0 };
                    c.mtl_enc_run(enc, self.p_rmsnorm, &bufs, &offs, 3, &np, @sizeOf(DFlashNormParams), B_u, 1, 1, 256, 1, 1);
                    self.encodeTranspose(enc, self.buf_xn, 0, n_embd_u, B_u);
                }
                self.encodeQ8FromTrans(enc, ly.attn_conv_proj, self.buf_conv_dyn, n_embd_u, conv_proj_rows, embd_rb, B_u);

                const cp = DFlashConvParams{ .B = B_u, .dim = n_embd_u, .n_groups = n_groups_u, .group_size = @intCast(self.conv_group_size), .side = 0 };
                if (B_u <= 4) {
                    const cbufs = [_]*c.MtlBuf{ self.buf_xn, self.buf_conv_dyn, self.w_buf, self.buf_x_trans };
                    const coffs = [_]u64{ 0, 0, ly.attn_conv_base, 0 };
                    c.mtl_enc_run(enc, self.p_conv_trans_m4, &cbufs, &coffs, 4, &cp, @sizeOf(DFlashConvParams), (n_embd_u + 255) / 256, 1, 1, 256, 1, 1);
                } else {
                    const cbufs = [_]*c.MtlBuf{ self.buf_xn, self.buf_conv_dyn, self.w_buf, self.buf_conv_out };
                    const coffs = [_]u64{ 0, 0, ly.attn_conv_base, 0 };
                    c.mtl_enc_run(enc, self.p_conv, &cbufs, &coffs, 4, &cp, @sizeOf(DFlashConvParams), (n_embd_u + 255) / 256, B_u, 1, 256, 1, 1);
                    self.encodeTranspose(enc, self.buf_conv_out, 0, n_embd_u, B_u);
                }
            }
            // 2c. wq, wk, wv (already transposed in buf_x_trans!) + Q/K per-head RMSNorm + NeoX RoPE
            {
                self.encodeQ8FromTrans(enc, ly.attn_q, self.buf_q, n_embd_u, n_embd_u, embd_rb, B_u);
                self.encodeQ8FromTrans(enc, ly.attn_k, self.buf_k, n_embd_u, kv_dim_u, embd_rb, B_u);
                self.encodeQ8FromTrans(enc, ly.attn_v, self.buf_v, n_embd_u, kv_dim_u, embd_rb, B_u);

                const qrp = DFlashHeadNormRopeParams{ .M = B_u, .n_head = @intCast(self.n_head), .head_dim = @intCast(self.head_dim), .start_pos = @intCast(draft_pos_base), .eps = self.rms_eps, .theta = self.rope_theta };
                const qrb = [_]*c.MtlBuf{ self.buf_q, self.w_buf };
                const qro = [_]u64{ 0, ly.attn_q_norm };
                c.mtl_enc_run(enc, self.p_head_norm_rope, &qrb, &qro, 2, &qrp, @sizeOf(DFlashHeadNormRopeParams), @intCast(self.n_head), B_u, 1, 64, 1, 1);

                const krp = DFlashHeadNormRopeParams{ .M = B_u, .n_head = @intCast(self.n_head_kv), .head_dim = @intCast(self.head_dim), .start_pos = @intCast(draft_pos_base), .eps = self.rms_eps, .theta = self.rope_theta };
                const krb = [_]*c.MtlBuf{ self.buf_k, self.w_buf };
                const kro = [_]u64{ 0, ly.attn_k_norm };
                c.mtl_enc_run(enc, self.p_head_norm_rope, &krb, &kro, 2, &krp, @sizeOf(DFlashHeadNormRopeParams), @intCast(self.n_head_kv), B_u, 1, 64, 1, 1);
            }
            // 2d. Causal Sliding-Window GQA Attention over [ctx_ring, blk_B]
            if (self.ctx_filled >= 384) {
                const n_splits: u32 = @intCast(@min(@as(usize, 8), (self.ctx_filled + 255) / 256));
                const asp = DFlashAttnSplitParams{
                    .B = B_u,
                    .layer_idx = @intCast(dl),
                    .base_pos = @intCast(draft_pos_base),
                    .window = @intCast(self.window),
                    .n_head = @intCast(self.n_head),
                    .n_head_kv = @intCast(self.n_head_kv),
                    .head_dim = @intCast(self.head_dim),
                    .ctx_scan = @intCast(self.ctx_filled),
                    .n_splits = n_splits,
                };
                const sbufs = [_]*c.MtlBuf{ self.buf_q, self.buf_k, self.buf_v, self.buf_kv_k, self.buf_kv_v, self.buf_kv_pos, self.buf_attn_split };
                const soffs = [_]u64{ 0, 0, 0, 0, 0, 0, 0 };
                c.mtl_enc_run(enc, self.p_attn_swa_splitk, &sbufs, &soffs, 7, &asp, @sizeOf(DFlashAttnSplitParams), @intCast(self.n_head), B_u, n_splits, 32, 1, 1);

                const rbufs = [_]*c.MtlBuf{ self.buf_attn_split, self.buf_attn };
                const roffs = [_]u64{ 0, 0 };
                c.mtl_enc_run(enc, self.p_attn_swa_reduce, &rbufs, &roffs, 2, &asp, @sizeOf(DFlashAttnSplitParams), @intCast(self.n_head), B_u, 1, 32, 1, 1);
            } else {
                const ap = DFlashAttnParams{
                    .B = B_u,
                    .layer_idx = @intCast(dl),
                    .base_pos = @intCast(draft_pos_base),
                    .window = @intCast(self.window),
                    .n_head = @intCast(self.n_head),
                    .n_head_kv = @intCast(self.n_head_kv),
                    .head_dim = @intCast(self.head_dim),
                    .ctx_scan = @intCast(self.ctx_filled),
                };
                const abufs = [_]*c.MtlBuf{ self.buf_q, self.buf_k, self.buf_v, self.buf_kv_k, self.buf_kv_v, self.buf_kv_pos, self.buf_attn };
                const aoffs = [_]u64{ 0, 0, 0, 0, 0, 0, 0 };
                c.mtl_enc_run(enc, self.p_attn_swa, &abufs, &aoffs, 7, &ap, @sizeOf(DFlashAttnParams), @intCast(self.n_head), B_u, 1, 32, 1, 1);
            }
            // 2e. wo + fused post-attn dynamic conv (side=1) + residual add directly into buf_x!
            {
                self.encodeTranspose(enc, self.buf_attn, 0, n_embd_u, B_u);
                self.encodeQ8FromTrans(enc, ly.attn_output, self.buf_wo, n_embd_u, n_embd_u, embd_rb, B_u);

                const cp = DFlashConvParams{ .B = B_u, .dim = n_embd_u, .n_groups = n_groups_u, .group_size = @intCast(self.conv_group_size), .side = 1 };
                const cbufs = [_]*c.MtlBuf{ self.buf_wo, self.buf_conv_dyn, self.w_buf, self.buf_x };
                const coffs = [_]u64{ 0, 0, ly.attn_conv_base, 0 };
                c.mtl_enc_run(enc, self.p_conv_add, &cbufs, &coffs, 4, &cp, @sizeOf(DFlashConvParams), (n_embd_u + 255) / 256, B_u, 1, 256, 1, 1);
            }

            // 2f. ffn_norm (+ fused half4 transpose) -> ffn_conv_proj -> pre-ffn conv (+ fused half4 transpose)
            {
                const np = DFlashNormParams{ .dim = n_embd_u, .eps = self.rms_eps };
                if (B_u <= 4) {
                    const bufs = [_]*c.MtlBuf{ self.buf_x, self.w_buf, self.buf_xn, self.buf_x_trans };
                    const offs = [_]u64{ 0, ly.ffn_norm, 0, 0 };
                    c.mtl_enc_run(enc, self.p_rmsnorm_trans_m4, &bufs, &offs, 4, &np, @sizeOf(DFlashNormParams), B_u, 1, 1, 256, 1, 1);
                } else {
                    const bufs = [_]*c.MtlBuf{ self.buf_x, self.w_buf, self.buf_xn };
                    const offs = [_]u64{ 0, ly.ffn_norm, 0 };
                    c.mtl_enc_run(enc, self.p_rmsnorm, &bufs, &offs, 3, &np, @sizeOf(DFlashNormParams), B_u, 1, 1, 256, 1, 1);
                    self.encodeTranspose(enc, self.buf_xn, 0, n_embd_u, B_u);
                }
                self.encodeQ8FromTrans(enc, ly.ffn_conv_proj, self.buf_conv_dyn, n_embd_u, conv_proj_rows, embd_rb, B_u);

                const cp = DFlashConvParams{ .B = B_u, .dim = n_embd_u, .n_groups = n_groups_u, .group_size = @intCast(self.conv_group_size), .side = 0 };
                if (B_u <= 4) {
                    const cbufs = [_]*c.MtlBuf{ self.buf_xn, self.buf_conv_dyn, self.w_buf, self.buf_x_trans };
                    const coffs = [_]u64{ 0, 0, ly.ffn_conv_base, 0 };
                    c.mtl_enc_run(enc, self.p_conv_trans_m4, &cbufs, &coffs, 4, &cp, @sizeOf(DFlashConvParams), (n_embd_u + 255) / 256, 1, 1, 256, 1, 1);
                } else {
                    const cbufs = [_]*c.MtlBuf{ self.buf_xn, self.buf_conv_dyn, self.w_buf, self.buf_conv_out };
                    const coffs = [_]u64{ 0, 0, ly.ffn_conv_base, 0 };
                    c.mtl_enc_run(enc, self.p_conv, &cbufs, &coffs, 4, &cp, @sizeOf(DFlashConvParams), (n_embd_u + 255) / 256, B_u, 1, 256, 1, 1);
                    self.encodeTranspose(enc, self.buf_conv_out, 0, n_embd_u, B_u);
                }
            }
            // 2g. SwiGLU FFN (gate+up already transposed!) + fused silu_mul+transpose + down + fused conv_add!
            {
                self.encodeQ8FromTrans(enc, ly.ffn_gate, self.buf_ff_g, n_embd_u, n_ff_u, embd_rb, B_u);
                self.encodeQ8FromTrans(enc, ly.ffn_up, self.buf_ff_u, n_embd_u, n_ff_u, embd_rb, B_u);

                if (B_u <= 4) {
                    const stp = DFlashSiluTransParams{ .n_ff = n_ff_u, .B = B_u };
                    const sbufs = [_]*c.MtlBuf{ self.buf_ff_g, self.buf_ff_u, self.buf_x_trans };
                    const soffs = [_]u64{ 0, 0, 0 };
                    c.mtl_enc_run(enc, self.p_silu_mul_trans_m4, &sbufs, &soffs, 3, &stp, @sizeOf(DFlashSiluTransParams), (n_ff_u + 255) / 256, 1, 1, 256, 1, 1);
                } else {
                    const sep = DFlashElemParams{ .count = B_u * n_ff_u };
                    const sbufs = [_]*c.MtlBuf{ self.buf_ff_g, self.buf_ff_u };
                    const soffs = [_]u64{ 0, 0 };
                    c.mtl_enc_run(enc, self.p_silu_mul, &sbufs, &soffs, 2, &sep, @sizeOf(DFlashElemParams), (B_u * n_ff_u + 255) / 256, 1, 1, 256, 1, 1);
                    self.encodeTranspose(enc, self.buf_ff_g, 0, n_ff_u, B_u);
                }
                self.encodeQ8FromTrans(enc, ly.ffn_down, self.buf_wo, n_ff_u, n_embd_u, ff_rb, B_u);

                const cp = DFlashConvParams{ .B = B_u, .dim = n_embd_u, .n_groups = n_groups_u, .group_size = @intCast(self.conv_group_size), .side = 1 };
                const cbufs = [_]*c.MtlBuf{ self.buf_wo, self.buf_conv_dyn, self.w_buf, self.buf_x };
                const coffs = [_]u64{ 0, 0, ly.ffn_conv_base, 0 };
                c.mtl_enc_run(enc, self.p_conv_add, &cbufs, &coffs, 4, &cp, @sizeOf(DFlashConvParams), (n_embd_u + 255) / 256, B_u, 1, 256, 1, 1);
            }
        }

        // 3. Final output_norm -> buf_xn[0..B-1]
        {
            const np = DFlashNormParams{ .dim = n_embd_u, .eps = self.rms_eps };
            const bufs = [_]*c.MtlBuf{ self.buf_x, self.w_buf, self.buf_xn };
            const offs = [_]u64{ 0, self.off_out_norm, 0 };
            c.mtl_enc_run(enc, self.p_rmsnorm, &bufs, &offs, 3, &np, @sizeOf(DFlashNormParams), B_u, 1, 1, 256, 1, 1);
        }

        // 4. Transpose positions 1..n_pred ONCE and share across selector_hidden + LM Head!
        const pred_x_off: u64 = @intCast(self.n_embd * 4); // skip pos 0 (anchor)
        self.encodeTranspose(enc, self.buf_xn, pred_x_off, n_embd_u, n_pred_u);
        self.encodeQ8FromTrans(enc, self.off_sel_hidden, self.buf_sel_h, n_embd_u, @intCast(self.selector_rank), embd_rb, n_pred_u);

        // 5. Shared target LM Head on positions 1..n_pred (using the supplied shortlist when available) + 2-stage parallel Top-16
        const n_out_logits: u32 = if (use_short != 0) n_shortlist else lm_n_vocab;
        const lm_buf: *c.MtlBuf = @ptrCast(raw_lm_buf);
        const tables_buf: *c.MtlBuf = @ptrCast(raw_tables_buf);
        const short_buf: *c.MtlBuf = if (raw_shortlist_buf) |sb| @ptrCast(sb) else self.buf_top16_ids;
        {
            const lmp = DFlashShortlistMatParams{
                .cols = n_embd_u,
                .n_short = n_out_logits,
                .row_bytes = lm_row_bytes,
                .M = n_pred_u,
            };
            const lm_pipe = if (n_pred_u <= 4) self.p_lm_short_m4.? else self.p_lm_short_m8.?;
            const lbufs = [_]*c.MtlBuf{ lm_buf, if (use_lm_fast) self.buf_x_trans else self.buf_xn, self.buf_draft_logits, short_buf, tables_buf };
            const loffs = [_]u64{ lm_off, if (use_lm_fast) 0 else pred_x_off, 0, 0, 0 };
            c.mtl_enc_run(enc, lm_pipe, &lbufs, &loffs, 5, &lmp, @sizeOf(DFlashShortlistMatParams), (n_out_logits + 3) / 4, 1, 1, 64, 1, 1);

            self.encodeTop16(enc, short_buf, n_out_logits, n_pred_u, use_short != 0);
        }

        const gpu_s = c.mtl_enc_commit_and_wait(enc);

        // 6. Ultra-fast CPU Rank-256 Top-16 Candidate Path Selector (~20 us!)
        // S_t(a, b) = U_t(b) + dot(selector_predecessor[a] * h_sel[t], selector_successor[b])
        const top_ids: [*]const u32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_top16_ids)));
        const top_vals: [*]const f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_top16_vals)));
        const sel_h_all: [*]const f32 = @ptrCast(@alignCast(c.mtl_buf_contents(self.buf_sel_h)));

        var pred_vec: [256]f32 = undefined;
        var succ_vec: [256]f32 = undefined;
        var cond_vec: [256]f32 = undefined;

        var prev_tok: u32 = id_last;
        for (0..n_pred) |p_idx| {
            const pred_off = @as(usize, @intCast(self.off_sel_pred)) + @as(usize, prev_tok) * self.sel_row_bytes;
            quant.dequantizeRow(.q8_0, self.shard_bytes[pred_off .. pred_off + self.sel_row_bytes], pred_vec[0..self.selector_rank]);

            const h_row = sel_h_all + p_idx * self.selector_rank;
            for (0..self.selector_rank) |r| {
                cond_vec[r] = pred_vec[r] * h_row[r];
            }

            var best_k: usize = 0;
            var best_score: f32 = -std.math.inf(f32);
            for (0..DFLASH_TOP_K) |k| {
                const cand_id = top_ids[p_idx * DFLASH_TOP_K + k];
                const unary = top_vals[p_idx * DFLASH_TOP_K + k];
                const succ_off = @as(usize, @intCast(self.off_sel_succ)) + @as(usize, cand_id) * self.sel_row_bytes;
                quant.dequantizeRow(.q8_0, self.shard_bytes[succ_off .. succ_off + self.sel_row_bytes], succ_vec[0..self.selector_rank]);

                var dot_s: f32 = 0.0;
                for (0..self.selector_rank) |r| {
                    dot_s += cond_vec[r] * succ_vec[r];
                }
                const score = unary + dot_s;
                if (score > best_score) {
                    best_score = score;
                    best_k = k;
                }
            }
            const chosen = top_ids[p_idx * DFLASH_TOP_K + best_k];
            out_tokens[p_idx] = chosen;
            prev_tok = chosen;
        }

        return gpu_s;
    }
};

test "DFlash2 projected prefill fits the ring and preserves short tail dispatches" {
    var draft: DFlash2Drafter = undefined;
    draft.window = 2048;
    draft.staging_cap = 2048;
    for ([_]usize{ 0, 8, 256, 511, 513, 520, 527, 2049 }) |n| try std.testing.expect(!draft.canIngestProjected(n));
    for ([_]usize{ 512, 528, 545, 1024, 1536, 2048 }) |n| try std.testing.expect(draft.canIngestProjected(n));
    draft.window = 512;
    try std.testing.expect(!draft.canIngestProjected(1024));
    draft.window = 2048;
    draft.staging_cap = 512;
    try std.testing.expect(!draft.canIngestProjected(1024));
}

test "DFlash2 RMSNorm broadcasts one scale to all SIMD groups and transposed rows" {
    const source = @embedFile("qwen4.metal");
    const ctx = c.mtl_init(source.ptr, source.len) orelse return error.SkipZigTest;
    defer c.mtl_deinit(ctx);
    const norm = c.mtl_pipe_create(ctx, "k_dflash2_rmsnorm") orelse return error.MetalPipelineFailed;
    defer c.mtl_pipe_free(norm);
    const transpose = c.mtl_pipe_create(ctx, "k_dflash2_rmsnorm_trans_m4") orelse return error.MetalPipelineFailed;
    defer c.mtl_pipe_free(transpose);
    const dim = 2048;
    const rows = 4;
    const sizes = [_]usize{ rows * dim * 4, dim * 4, rows * dim * 4, rows * dim * 4, rows * dim * 2 };
    var bufs: [sizes.len]*c.MtlBuf = undefined;
    var allocated: usize = 0;
    defer for (bufs[0..allocated]) |buf| c.mtl_buf_free(buf);
    for (sizes, 0..) |size, i| {
        bufs[i] = c.mtl_buf_alloc_shared(ctx, size) orelse return error.OutOfMemory;
        allocated += 1;
    }
    const x: [*]f32 = @ptrCast(@alignCast(c.mtl_buf_contents(bufs[0])));
    const w: [*]f32 = @ptrCast(@alignCast(c.mtl_buf_contents(bufs[1])));
    for (0..dim) |i| {
        w[i] = if (i % 2 == 0) 1 else -1;
        for (0..rows) |m| x[m * dim + i] = @floatFromInt(1 + m + (i / 128) % 8);
    }
    const params = DFlashNormParams{ .dim = dim, .eps = 1e-6 };
    const offsets: [4]u64 = @splat(0);
    const fused = [_]*c.MtlBuf{ bufs[0], bufs[1], bufs[3], bufs[4] };
    const enc = c.mtl_enc_begin(ctx);
    c.mtl_enc_run(enc, norm, &bufs, &offsets, 3, &params, @sizeOf(DFlashNormParams), rows, 1, 1, 256, 1, 1);
    c.mtl_enc_run(enc, transpose, &fused, &offsets, 4, &params, @sizeOf(DFlashNormParams), rows, 1, 1, 256, 1, 1);
    _ = c.mtl_enc_commit_and_wait(enc);
    const y: [*]const f32 = @ptrCast(@alignCast(c.mtl_buf_contents(bufs[2])));
    const y_fused: [*]const f32 = @ptrCast(@alignCast(c.mtl_buf_contents(bufs[3])));
    const xt: [*]const f16 = @ptrCast(@alignCast(c.mtl_buf_contents(bufs[4])));
    for (0..rows) |m| {
        var sum: f32 = 0;
        for (x[m * dim ..][0..dim]) |v| sum += v * v;
        const scale = 1.0 / @sqrt(sum / dim + params.eps);
        for (0..dim) |i| {
            const j = m * dim + i;
            try std.testing.expectApproxEqAbs(x[j] * scale * w[i], y[j], 1e-6);
            try std.testing.expectEqual(y[j], y_fused[j]);
            try std.testing.expectEqual(@as(f16, @floatCast(y[j])), xt[i * rows + m]);
        }
    }
}

test "DFlash2 Q8 recomputes overflowing half dots without changing finite lanes" {
    const source = @embedFile("qwen4.metal");
    const ctx = c.mtl_init(source.ptr, source.len) orelse return error.SkipZigTest;
    defer c.mtl_deinit(ctx);
    var df: DFlash2Drafter = undefined;
    df.p_q8_m4 = c.mtl_pipe_create(ctx, "k_dflash2_q8_m4") orelse return error.MetalPipelineFailed;
    defer c.mtl_pipe_free(df.p_q8_m4);
    df.p_q8_m8 = c.mtl_pipe_create(ctx, "k_dflash2_q8_m8") orelse return error.MetalPipelineFailed;
    defer c.mtl_pipe_free(df.p_q8_m8);
    df.w_buf = c.mtl_buf_alloc_shared(ctx, 3 * 34) orelse return error.OutOfMemory;
    defer c.mtl_buf_free(df.w_buf);
    df.buf_x_trans = c.mtl_buf_alloc_shared(ctx, 32 * 8 * 2) orelse return error.OutOfMemory;
    defer c.mtl_buf_free(df.buf_x_trans);
    const result = c.mtl_buf_alloc_shared(ctx, 3 * 8 * 4) orelse return error.OutOfMemory;
    defer c.mtl_buf_free(result);
    const w: [*]i8 = @ptrCast(c.mtl_buf_contents(df.w_buf));
    const x: [*]f16 = @ptrCast(@alignCast(c.mtl_buf_contents(df.buf_x_trans)));
    const y: [*]const f32 = @ptrCast(@alignCast(c.mtl_buf_contents(result)));
    const weights = [_]i8{ 1, -1, 2 };
    for (weights, 0..) |weight, r| {
        const scale: *f16 = @ptrCast(@alignCast(w + r * 34));
        scale.* = 1.0 / 128.0;
        @memset(w[r * 34 + 2 ..][0..32], weight);
    }
    for ([_]u32{ 3, 4, 5, 8 }) |m| {
        const stride: usize = if (m <= 4) 4 else 8;
        @memset(x[0 .. 32 * stride], 0);
        for (0..m) |lane| {
            switch (lane % 4) {
                0, 1 => for (0..8) |i| {
                    x[i * stride + lane] = if (lane % 4 == 0) 16384 else -16384;
                },
                2 => {
                    // FP16 rounds 2048 + 1 to 2048 before cancellation. A
                    // whole-vector FP32 fallback would incorrectly keep the 1.
                    x[3 * stride + lane] = 2048;
                    x[2 * stride + lane] = 1;
                    x[stride + lane] = -2048;
                },
                else => x[7 * stride + lane] = 64,
            }
        }
        // Padding must not affect live outputs or diagnostic event counts.
        for (m..stride) |lane| x[16 * stride + lane] = std.math.inf(f16);
        const enc = c.mtl_enc_begin(ctx);
        df.encodeQ8FromTrans(enc, 0, result, 32, 3, 34, m);
        _ = c.mtl_enc_commit_and_wait(enc);
        const expected = [_]f32{ 1024, -1024, 0, 0.5 };
        for (0..m) |lane| {
            for (weights, 0..) |weight, r| {
                try std.testing.expectEqual(expected[lane % 4] * @as(f32, @floatFromInt(weight)), y[lane * 3 + r]);
            }
        }
    }
}

test "DFlash2 two-stage top 16 handles same-lane collisions, ties and shortlist remapping" {
    const source = @embedFile("qwen4.metal");
    const ctx = c.mtl_init(source.ptr, source.len) orelse return error.SkipZigTest;
    defer c.mtl_deinit(ctx);
    var df: DFlash2Drafter = undefined;
    df.p_top16_s1 = c.mtl_pipe_create(ctx, "k_dflash2_top16_s1") orelse return error.MetalPipelineFailed;
    defer c.mtl_pipe_free(df.p_top16_s1);
    df.p_top16_s2 = c.mtl_pipe_create(ctx, "k_dflash2_top16_s2") orelse return error.MetalPipelineFailed;
    defer c.mtl_pipe_free(df.p_top16_s2);
    const vocab = 248320;
    const k = DFLASH_TOP_K;
    const sizes = [_]usize{ 2 * vocab, 2 * 64 * k, 2 * 64 * k, 2 * k, 2 * k, vocab };
    var bufs: [sizes.len]*c.MtlBuf = undefined;
    var allocated: usize = 0;
    defer for (bufs[0..allocated]) |buf| c.mtl_buf_free(buf);
    for (sizes, 0..) |len, i| {
        bufs[i] = c.mtl_buf_alloc_shared(ctx, len * 4) orelse return error.OutOfMemory;
        allocated += 1;
    }
    df.buf_draft_logits = bufs[0];
    df.buf_part_ids = bufs[1];
    df.buf_part_vals = bufs[2];
    df.buf_top16_ids = bufs[3];
    df.buf_top16_vals = bufs[4];
    const logits: [*]f32 = @ptrCast(@alignCast(c.mtl_buf_contents(bufs[0])));
    const ids: [*]const u32 = @ptrCast(@alignCast(c.mtl_buf_contents(bufs[3])));
    const values: [*]const f32 = @ptrCast(@alignCast(c.mtl_buf_contents(bufs[4])));
    const mapping: [*]u32 = @ptrCast(@alignCast(c.mtl_buf_contents(bufs[5])));
    for (0..vocab) |i| mapping[i] = @intCast(vocab - 1 - i);
    for ([_]u32{ vocab, 145113, 8192 }) |len| {
        const slice = (len + 63) / 64;
        const remap = len != vocab;
        @memset(logits[0 .. 2 * len], -10);
        for (0..k) |i| {
            // All 16 full-vocabulary winners land in the same thread of slice 0.
            const idx = if (remap) len - 1 - i else i * 256;
            logits[idx] = @floatFromInt(k - i);
            // One equal winner per slice: preserve the original reduction's tie order.
            logits[len + i * slice] = 2;
        }
        const enc = c.mtl_enc_begin(ctx);
        df.encodeTop16(enc, bufs[5], len, 2, remap);
        _ = c.mtl_enc_commit_and_wait(enc);
        for (0..k) |i| {
            const idx = if (remap) len - 1 - i else i * 256;
            const tie = @as(usize, @bitReverse(@as(u4, @intCast(i)))) * slice;
            try std.testing.expectEqual(@as(f32, @floatFromInt(k - i)), values[i]);
            try std.testing.expectEqual(@as(u32, @intCast(if (remap) mapping[idx] else idx)), ids[i]);
            try std.testing.expectEqual(@as(f32, 2), values[k + i]);
            try std.testing.expectEqual(@as(u32, @intCast(if (remap) mapping[tie] else tie)), ids[k + i]);
        }
    }
}
