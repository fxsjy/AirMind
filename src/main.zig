const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const airmind = @import("airmind");

const HostProfile = struct {
    mem_gib: u64,
    p_cores: usize,
    e_cores: usize,
    total_cores: usize,
    chip_buf: [64]u8 = @splat(0),
    chip_len: usize = 0,
    os_buf: [32]u8 = @splat(0),
    os_len: usize = 0,
    default_ctx: usize,
    default_max_tokens_chat: usize,
    default_max_tokens_serve: usize,
    default_use_spec: bool,

    extern fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: *usize, newp: ?*const anyopaque, newlen: usize) c_int;

    fn readSysctlU64(name: [*:0]const u8) ?u64 {
        if (builtin.os.tag != .macos) return null;
        var val: u64 = 0;
        var len: usize = @sizeOf(u64);
        if (sysctlbyname(name, &val, &len, null, 0) == 0) {
            if (len == 4) return @as(u32, @truncate(val));
            return val;
        }
        return null;
    }

    fn readSysctlStr(name: [*:0]const u8, dst: []u8) usize {
        if (builtin.os.tag != .macos) return 0;
        var len: usize = dst.len;
        if (sysctlbyname(name, dst.ptr, &len, null, 0) == 0 and len > 0) {
            const raw = dst[0..@min(len, dst.len)];
            return std.mem.trimEnd(u8, raw, &.{ 0, '\n', '\r', ' ' }).len;
        }
        return 0;
    }

    pub fn chipName(self: *const HostProfile) []const u8 {
        return if (self.chip_len > 0) self.chip_buf[0..self.chip_len] else @tagName(builtin.cpu.arch);
    }

    pub fn osVersion(self: *const HostProfile) []const u8 {
        return if (self.os_len > 0) self.os_buf[0..self.os_len] else @tagName(builtin.os.tag);
    }

    fn detect() HostProfile {
        const mem_bytes = readSysctlU64("hw.memsize") orelse (16 * 1024 * 1024 * 1024);
        const mem_gib = mem_bytes / (1024 * 1024 * 1024);
        const p_cores: usize = @intCast(
            readSysctlU64("hw.perflevel0.physicalcpu") orelse
                readSysctlU64("hw.physicalcpu") orelse
                4,
        );
        const e_cores: usize = @intCast(readSysctlU64("hw.perflevel1.physicalcpu") orelse 0);
        const total_cores: usize = @intCast(readSysctlU64("hw.logicalcpu") orelse (p_cores + e_cores));
        var prof = HostProfile{
            .mem_gib = mem_gib,
            .p_cores = @max(1, p_cores),
            .e_cores = e_cores,
            .total_cores = @max(1, total_cores),
            .default_ctx = if (mem_gib <= 18) 8192 else if (mem_gib < 36) 16384 else 65536,
            .default_max_tokens_chat = if (mem_gib <= 18) 512 else 1024,
            .default_max_tokens_serve = if (mem_gib <= 18) 3072 else 4096,
            // Off by default: on 4-bit UD-IQ4_XS, ungrouped forwardBatch(M=3) takes 3.6x single-token decode (18 vs 37.5 tok/s).
            // Users can still opt in with `--spec` on IQ2 when desired.
            .default_use_spec = false,
        };
        prof.chip_len = readSysctlStr("machdep.cpu.brand_string", &prof.chip_buf);
        prof.os_len = readSysctlStr("kern.osproductversion", &prof.os_buf);
        return prof;
    }
};

/// Auto-discover local GGUF shards under `models/` when `-m` is omitted.
/// On <=18 GiB Macs, prefers full-resident `UD-IQ2_XXS` for zero-swap speed; pass `--iq4` for 4-bit streaming.
fn discoverDefaultShards(arena: std.mem.Allocator, io: Io, out_paths: *std.ArrayList([]const u8), prefer_iq2: bool) !void {
    const candidates_iq2 = [_][]const u8{
        "models/Qwen4-35B-A3B-UD-IQ2_XXS",
        "models/Qwen4-35B-A3B-UD-IQ4_XS",
        "models",
    };
    const candidates_iq4 = [_][]const u8{
        "models/Qwen4-35B-A3B-UD-IQ4_XS",
        "models/Qwen4-35B-A3B-UD-IQ2_XXS",
        "models",
    };
    const candidates = if (prefer_iq2) &candidates_iq2 else &candidates_iq4;
    for (candidates) |dir_path| {
        var dir = Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch continue;
        defer dir.close(io);
        var has_partial = false;
        var it0 = dir.iterate();
        while (try it0.next(io)) |entry| {
            if (std.mem.endsWith(u8, entry.name, ".aria2")) {
                has_partial = true;
                break;
            }
        }
        if (has_partial) continue;

        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind == .file and std.mem.endsWith(u8, entry.name, ".gguf")) {
                const full = try std.fmt.allocPrint(arena, "{s}/{s}", .{ dir_path, entry.name });
                try out_paths.append(arena, full);
            }
        }
        if (out_paths.items.len > 0) {
            std.mem.sort([]const u8, out_paths.items, {}, struct {
                fn lessThan(_: void, a: []const u8, b: []const u8) bool {
                    return std.mem.order(u8, a, b) == .lt;
                }
            }.lessThan);
            return;
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const io = init.io;

    const args = try init.minimal.args.toSlice(arena);

    var stdout_buffer: [8192]u8 = undefined;
    var stdout_writer_impl: Io.File.Writer = .init(.stdout(), io, &stdout_buffer);
    const out = &stdout_writer_impl.interface;
    defer out.flush() catch {};

    // Bare `airmind` (no subcommand) or `airmind --flag ...` directly enters Local Coding Agent mode!
    var cmd: []const u8 = "agent";
    var arg_start: usize = 2;
    if (args.len < 2) {
        cmd = "agent";
        arg_start = 1;
    } else if (std.mem.eql(u8, args[1], "-h") or std.mem.eql(u8, args[1], "--help") or std.mem.eql(u8, args[1], "help")) {
        try printUsage(out);
        return;
    } else if (std.mem.startsWith(u8, args[1], "-")) {
        cmd = "agent";
        arg_start = 1;
    } else {
        cmd = args[1];
        arg_start = 2;
    }

    if (std.mem.eql(u8, cmd, "inspect")) {
        if (args.len < 3) {
            try out.print("Error: inspect requires at least one .gguf file path.\n", .{});
            return;
        }
        var model = airmind.gguf.GgufModel.init(gpa);
        defer model.deinit(io);
        for (args[2..]) |path| try model.addFile(io, path);
        try airmind.gguf.printSummary(&model, out);
        return;
    }

    if (std.mem.eql(u8, cmd, "verify-quant")) {
        if (args.len < 3) return error.MissingArg;
        const file = try Io.Dir.cwd().openFile(io, args[2], .{});
        defer file.close(io);
        const stat = try file.stat(io);
        const buf = try gpa.alloc(u8, @intCast(stat.size));
        defer gpa.free(buf);
        const nread = try file.readPositionalAll(io, buf, 0);
        const data = buf[0..nread];

        var pos: usize = 0;
        const count = std.mem.readInt(u32, data[pos..][0..4], .little);
        pos += 4;
        var all_ok = true;
        for (0..count) |_| {
            const tid = std.mem.readInt(u32, data[pos..][0..4], .little);
            pos += 4;
            const nb = std.mem.readInt(u32, data[pos..][0..4], .little);
            pos += 4;
            const n = std.mem.readInt(u32, data[pos..][0..4], .little);
            pos += 4;
            const raw = data[pos .. pos + nb];
            pos += nb;
            const ref_bytes = data[pos .. pos + n * 4];
            pos += n * 4;
            const ref: []align(1) const f32 = std.mem.bytesAsSlice(f32, ref_bytes);

            const got = try gpa.alloc(f32, n);
            defer gpa.free(got);
            const gt: airmind.gguf.GgmlType = @enumFromInt(tid);
            airmind.quant.dequantizeRow(gt, raw, got);

            var max_diff: f32 = 0.0;
            for (0..n) |i| {
                const diff = @abs(got[i] - ref[i]);
                if (diff > max_diff) max_diff = diff;
            }
            const ok = max_diff <= 1e-6;
            if (!ok) all_ok = false;
            try out.print("  {s:<10} max_abs_diff = {e:.3}  [{s}]\n", .{
                gt.name(), max_diff, if (ok) "PASS" else "FAIL",
            });
        }
        if (!all_ok) return error.QuantVerificationFailed;
        return;
    }

    if (std.mem.eql(u8, cmd, "tokenize")) {
        if (args.len < 4) {
            try out.print("Usage: airmind tokenize <shard1.gguf> <text>\n", .{});
            return;
        }
        var model = airmind.gguf.GgufModel.init(gpa);
        defer model.deinit(io);
        try model.addFile(io, args[2]);

        var tok = try airmind.tokenizer.Tokenizer.fromGguf(gpa, &model);
        defer tok.deinit();

        const ids = try tok.encode(gpa, args[3]);
        defer gpa.free(ids);

        try out.print("Tokens ({d}):", .{ids.len});
        for (ids) |id| try out.print(" {d}", .{id});
        try out.print("\n", .{});

        const decoded = try tok.decode(gpa, ids);
        defer gpa.free(decoded);
        try out.print("Decoded: {s}\n", .{decoded});
        return;
    }

    if (std.mem.eql(u8, cmd, "run") or std.mem.eql(u8, cmd, "chat")) {
        const is_chat = std.mem.eql(u8, cmd, "chat");
        const host_prof = HostProfile.detect();
        var shard_paths: std.ArrayList([]const u8) = .empty;
        defer shard_paths.deinit(arena);

        var prompt: []const u8 = "Hello";
        var max_tokens: usize = host_prof.default_max_tokens_chat;
        var max_ctx: usize = host_prof.default_ctx;
        var n_threads: usize = host_prof.p_cores;
        var temp: f32 = 0.0;
        var top_k: usize = 20;
        var top_p: f32 = 0.95;
        var seed: u64 = 42;
        var debug_logits = false;
        var no_think = true;
        var profile_gpu = false;
        var prefer_iq2: bool = (host_prof.mem_gib <= 18);
        var use_spec = host_prof.default_use_spec;
        var mtp_k: usize = 2;
        var use_gpu = (builtin.os.tag == .macos);
        var loop_cfg: airmind.loop4hc.LoopConfig = .{};
        var cache_mb: usize = 0;
        var turbo_mode = false;
        const default_loop_sidecar = "models/Loop4-HC-v3.0-Qwen4-35B-A3B/loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors";

        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            const a = args[i];
            if (std.mem.eql(u8, a, "-m") and i + 1 < args.len) {
                i += 1;
                try shard_paths.append(arena, args[i]);
            } else if (std.mem.eql(u8, a, "-p") and i + 1 < args.len) {
                i += 1;
                prompt = args[i];
            } else if (std.mem.eql(u8, a, "-n") and i + 1 < args.len) {
                i += 1;
                max_tokens = try std.fmt.parseInt(usize, args[i], 10);
            } else if (std.mem.eql(u8, a, "-c") and i + 1 < args.len) {
                i += 1;
                max_ctx = try std.fmt.parseInt(usize, args[i], 10);
            } else if (std.mem.eql(u8, a, "-t") and i + 1 < args.len) {
                i += 1;
                n_threads = try std.fmt.parseInt(usize, args[i], 10);
            } else if (std.mem.eql(u8, a, "--temp") and i + 1 < args.len) {
                i += 1;
                temp = try std.fmt.parseFloat(f32, args[i]);
            } else if (std.mem.eql(u8, a, "--top-k") and i + 1 < args.len) {
                i += 1;
                top_k = try std.fmt.parseInt(usize, args[i], 10);
            } else if (std.mem.eql(u8, a, "--top-p") and i + 1 < args.len) {
                i += 1;
                top_p = try std.fmt.parseFloat(f32, args[i]);
            } else if (std.mem.eql(u8, a, "--seed") and i + 1 < args.len) {
                i += 1;
                seed = try std.fmt.parseInt(u64, args[i], 10);
            } else if (std.mem.eql(u8, a, "--debug-logits")) {
                debug_logits = true;
            } else if (std.mem.eql(u8, a, "--think")) {
                no_think = false;
            } else if (std.mem.eql(u8, a, "--no-think")) {
                no_think = true;
            } else if (std.mem.eql(u8, a, "--profile")) {
                profile_gpu = true;
            } else if (std.mem.eql(u8, a, "--spec")) {
                use_spec = true;
            } else if (std.mem.eql(u8, a, "--no-spec")) {
                use_spec = false;
            } else if (std.mem.eql(u8, a, "--mtp-k") and i + 1 < args.len) {
                i += 1;
                mtp_k = try std.fmt.parseInt(usize, args[i], 10);
                use_spec = (mtp_k > 0);
            } else if (std.mem.eql(u8, a, "--iq2")) {
                prefer_iq2 = true;
            } else if (std.mem.eql(u8, a, "--iq4")) {
                prefer_iq2 = false;
            } else if (std.mem.eql(u8, a, "--turbo")) {
                turbo_mode = true;
            } else if (std.mem.eql(u8, a, "--loop") and i + 1 < args.len) {
                i += 1;
                loop_cfg.sidecar_path = args[i];
                if (loop_cfg.num_passes <= 1) loop_cfg.num_passes = 3;
            } else if (std.mem.eql(u8, a, "--loop-depth") and i + 1 < args.len) {
                i += 1;
                loop_cfg.num_passes = try std.fmt.parseInt(usize, args[i], 10);
                if (loop_cfg.num_passes > 1 and loop_cfg.sidecar_path.len == 0) loop_cfg.sidecar_path = default_loop_sidecar;
            } else if (std.mem.eql(u8, a, "--loop-prompt-split")) {
                loop_cfg.prompt_split = true;
                if (loop_cfg.num_passes <= 1) loop_cfg.num_passes = 3;
                if (loop_cfg.sidecar_path.len == 0) loop_cfg.sidecar_path = default_loop_sidecar;
            } else if (std.mem.eql(u8, a, "--loop-cd") and i + 1 < args.len) {
                i += 1;
                loop_cfg.loop_cd_omega = try std.fmt.parseFloat(f32, args[i]);
            } else if (std.mem.eql(u8, a, "--cache-mb") and i + 1 < args.len) {
                i += 1;
                cache_mb = try std.fmt.parseInt(usize, args[i], 10);
            } else if (std.mem.eql(u8, a, "--cpu")) {
                use_gpu = false;
            } else if (std.mem.eql(u8, a, "--gpu")) {
                use_gpu = true;
            } else {
                try shard_paths.append(arena, a);
            }
        }

        if (shard_paths.items.len == 0) {
            try discoverDefaultShards(arena, io, &shard_paths, prefer_iq2);
        }
        if (shard_paths.items.len == 0) {
            try out.print("Error: no GGUF found in models/; pass -m <shard.gguf>.\n", .{});
            return;
        }

        const t_load_start = Io.Clock.awake.now(io);
        var gguf_model = airmind.gguf.GgufModel.init(gpa);
        defer gguf_model.deinit(io);
        for (shard_paths.items) |sp| try gguf_model.addFile(io, sp);

        const cfg = try airmind.qwen4.Config.fromGguf(&gguf_model);
        var tok = try airmind.tokenizer.Tokenizer.fromGguf(gpa, &gguf_model);
        defer tok.deinit();

        var samp = airmind.sampler.Sampler.init(.{
            .temperature = temp,
            .top_k = top_k,
            .top_p = top_p,
            .seed = seed,
        });

        var formatted_buf: std.ArrayList(u8) = .empty;
        defer formatted_buf.deinit(gpa);
        const full_prompt = if (is_chat) blk: {
            try formatted_buf.appendSlice(gpa, "<|im_start|>system\nReasoning effort is set to ");
            try formatted_buf.appendSlice(gpa, if (no_think) "off" else "high");
            try formatted_buf.appendSlice(gpa, ".<|im_end|>\n<|im_start|>user\n");
            try formatted_buf.appendSlice(gpa, prompt);
            try formatted_buf.appendSlice(gpa, "<|im_end|>\n<|im_start|>assistant\n<think>");
            if (no_think) {
                try formatted_buf.appendSlice(gpa, "</think>");
            }
            break :blk formatted_buf.items;
        } else prompt;

        const prompt_ids = try tok.encode(gpa, full_prompt);
        defer gpa.free(prompt_ids);
        if (prompt_ids.len == 0) return error.EmptyPrompt;

        if (builtin.os.tag == .macos and use_gpu) {
            const has_loop = loop_cfg.num_passes > 1 and loop_cfg.sidecar_path.len > 0;
            if (has_loop) use_spec = false;
            const enable_mtp = (use_spec and mtp_k > 0 and temp <= 0.0);
            var eng = try airmind.metal.MetalEngine.init(gpa, &gguf_model, cfg, max_ctx, enable_mtp, prompt_ids.len, cache_mb);
            defer eng.deinit();
            if (turbo_mode and eng.exp_cache != null) {
                eng.setTurboMode(true);
            }
            const use_chunk_only = has_loop;
            if (has_loop) {
                const pack = try airmind.loop4hc.Loop4HcPack.loadFromFile(gpa, io, loop_cfg);
                try eng.attachLoop4Hc(pack);
            }
            const load_ms = @as(f64, @floatFromInt(t_load_start.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
            if (has_loop) {
                std.debug.print(
                    "[airmind-metal] Ready in {d:.1}ms: {d} layers ({d} GDN + {d} QSA), ctx={d}, prompt_tokens={d}, loop=T{d} ({s}{s})\n",
                    .{
                        load_ms, cfg.n_layer, cfg.n_recr_layers, cfg.n_qsa_layers, max_ctx, prompt_ids.len,
                        loop_cfg.num_passes, if (loop_cfg.prompt_split) "prompt-split" else "uniform",
                        if (loop_cfg.loop_cd_omega != 0.0) "+cd" else "",
                    },
                );
            } else {
                std.debug.print(
                    "[airmind-metal] Ready in {d:.1}ms: {d} layers ({d} GDN + {d} QSA), ctx={d}, prompt_tokens={d}\n",
                    .{ load_ms, cfg.n_layer, cfg.n_recr_layers, cfg.n_qsa_layers, max_ctx, prompt_ids.len },
                );
            }

            const greedy = (temp <= 0.0);
            const t0 = Io.Clock.awake.now(io);

            // High-throughput hardware simdgroup_matrix Batched Prefill (chunks up to 512 tokens!)
            // For ultra-short prompts (<= 8 tokens, non-loop), use FP32 M<=4 forwardBatch.
            var first_next_id: u32 = 0;
            var last_logits: []const f32 = &.{};
            var gpu_prefill_s: f64 = 0.0;
            {
                const max_chunk = if (!use_chunk_only and prompt_ids.len <= 8) airmind.metal.MAX_BATCH else eng.maxPrefillChunk();
                var p_off: usize = 0;
                while (p_off < prompt_ids.len) {
                    const chunk = @min(max_chunk, prompt_ids.len - p_off);
                    const is_last_chunk = (p_off + chunk == prompt_ids.len);
                    if (chunk == 1) {
                        const st = try eng.forwardToken(prompt_ids[p_off], is_last_chunk, is_last_chunk and greedy);
                        gpu_prefill_s += st.gpu_seconds;
                        if (use_spec and mtp_k > 0 and eng.mtp != null) {
                            if (p_off > 0) {
                                gpu_prefill_s += eng.mtpFeedKv(prompt_ids[p_off], 0, p_off - 1);
                            }
                            eng.saveTrunkH(0);
                        } else if (is_last_chunk) {
                            eng.saveTrunkH(0);
                        }
                        if (is_last_chunk) {
                            first_next_id = st.argmax_id;
                            last_logits = st.logits;
                        }
                    } else if (!use_chunk_only and chunk <= airmind.metal.MAX_BATCH) {
                        const br = try eng.forwardBatch(prompt_ids[p_off .. p_off + chunk], if (is_last_chunk) .last_only else .none);
                        gpu_prefill_s += br.gpu_seconds;
                        if (use_spec and mtp_k > 0 and eng.mtp != null) {
                            gpu_prefill_s += eng.mtpFeedKvBatch(prompt_ids[p_off .. p_off + chunk], p_off);
                        } else if (is_last_chunk) {
                            eng.saveTrunkH(chunk - 1);
                        }
                        if (is_last_chunk) {
                            first_next_id = br.argmax_ids[chunk - 1];
                            const lp: [*]const f32 = @ptrCast(@alignCast(eng.logitsPtr()));
                            last_logits = lp[0..cfg.n_vocab];
                        }
                        eng.commitBatch(chunk);
                    } else {
                        const pr = try eng.forwardPrefillChunk(prompt_ids[p_off .. p_off + chunk], is_last_chunk);
                        gpu_prefill_s += pr.gpu_seconds;
                        if (use_spec and mtp_k > 0 and eng.mtp != null) {
                            gpu_prefill_s += eng.mtpFeedKvBatch(prompt_ids[p_off .. p_off + chunk], p_off);
                        } else if (is_last_chunk) {
                            eng.saveTrunkH(chunk - 1);
                        }
                        if (is_last_chunk) {
                            first_next_id = pr.argmax_id;
                            const lp: [*]const f32 = @ptrCast(@alignCast(eng.logitsPtr()));
                            last_logits = lp[0..cfg.n_vocab];
                        }
                    }
                    p_off += chunk;
                }
            }
            const prefill_s = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;

            if (debug_logits) printTop5Logits(&tok, last_logits, gpa);

            if (profile_gpu) {
                const pb1 = try eng.profileOneToken(first_next_id);
                const tot1 = pb1.hc_ms + pb1.gdn_proj_ms + pb1.gdn_rec_ms + pb1.qsa_proj_ms + pb1.qsa_attn_ms +
                    pb1.moe_router_ms + pb1.moe_gate_up_ms + pb1.moe_shexp_ms + pb1.moe_down_ms + pb1.lm_head_ms + pb1.ple_ms;
                std.debug.print(
                    \\[airmind-metal] GPU Single-Token Decode (M=1) Breakdown (total {d:.2} ms = {d:.1} tok/s):
                    \\  HC Mix (81x)      : {d:6.2} ms
                    \\  GDN Proj (30x)    : {d:6.2} ms
                    \\  GDN Rec+Conv (30x): {d:6.2} ms
                    \\  QSA Proj (10x)    : {d:6.2} ms
                    \\  QSA Attn (10x)    : {d:6.2} ms
                    \\  MoE Router (40x)  : {d:6.2} ms
                    \\  MoE Gate+Up (40x) : {d:6.2} ms
                    \\  MoE ShExp GU (40x): {d:6.2} ms
                    \\  MoE Down+HC (40x) : {d:6.2} ms
                    \\  LM Head (q5_k)    : {d:6.2} ms
                    \\  PLE Proj (1x)     : {d:6.2} ms
                    \\
                , .{
                    tot1, 1000.0 / tot1,
                    pb1.hc_ms, pb1.gdn_proj_ms, pb1.gdn_rec_ms, pb1.qsa_proj_ms, pb1.qsa_attn_ms,
                    pb1.moe_router_ms, pb1.moe_gate_up_ms, pb1.moe_shexp_ms, pb1.moe_down_ms, pb1.lm_head_ms, pb1.ple_ms,
                });
                const M_prof = @min(prompt_ids.len, airmind.metal.PREFILL_CHUNK);
                const pb = try eng.profilePrefill(prompt_ids[0..M_prof]);
                const tot = pb.hc_ms + pb.gdn_proj_ms + pb.gdn_rec_ms + pb.qsa_proj_ms + pb.qsa_attn_ms +
                    pb.moe_router_ms + pb.moe_gate_up_ms + pb.moe_shexp_ms + pb.moe_down_ms + pb.lm_head_ms + pb.ple_ms;
                std.debug.print(
                    \\[airmind-metal] GPU Prefill (M={d}) Breakdown (total {d:.2} ms = {d:.1} tok/s):
                    \\  HC Mix SGM (80x)  : {d:6.2} ms
                    \\  GDN Proj SGM (30x): {d:6.2} ms
                    \\  GDN Rec+Conv (30x): {d:6.2} ms
                    \\  QSA Proj SGM (10x): {d:6.2} ms
                    \\  QSA Attn (10x)    : {d:6.2} ms
                    \\  MoE Router (40x)  : {d:6.2} ms
                    \\  MoE Gate+Up (40x) : {d:6.2} ms
                    \\  MoE ShExp+Red(40x): {d:6.2} ms
                    \\  MoE Down Grp (40x): {d:6.2} ms
                    \\
                , .{
                    @min(prompt_ids.len, airmind.metal.PREFILL_CHUNK), tot,
                    @as(f64, @floatFromInt(@min(prompt_ids.len, airmind.metal.PREFILL_CHUNK))) / (tot / 1000.0),
                    pb.hc_ms, pb.gdn_proj_ms, pb.gdn_rec_ms, pb.qsa_proj_ms, pb.qsa_attn_ms,
                    pb.moe_router_ms, pb.moe_gate_up_ms, pb.moe_shexp_ms, pb.moe_down_ms,
                });
                return;
            }

            var gen_count: usize = 0;
            var gpu_dec_s: f64 = 0.0;
            var gpu_draft_s: f64 = 0.0;
            var gpu_verify_s: f64 = 0.0;
            var gpu_rollback_s: f64 = 0.0;
            var spec_cycles: usize = 0;
            var spec_drafted: usize = 0;
            var spec_accepted: usize = 0;
            var tok_bytes: std.ArrayList(u8) = .empty;
            defer tok_bytes.deinit(gpa);

            const t_dec_start = Io.Clock.awake.now(io);
            var cur_tok: u32 = if (greedy) first_next_id else try samp.sample(gpa, last_logits);

            while (gen_count < max_tokens) {
                if (cur_tok == tok.eos_id or (tok.im_end_id != null and cur_tok == tok.im_end_id.?)) break;

                // Emit verified token cur_tok
                tok_bytes.clearRetainingCapacity();
                try tok.decodeToken(cur_tok, &tok_bytes, gpa);
                try out.writeAll(tok_bytes.items);
                try out.flush();
                gen_count += 1;
                if (gen_count >= max_tokens) break;

                var draft_buf: [airmind.metal.MAX_BATCH]u32 = undefined;
                const max_d: usize = @min(@as(usize, airmind.metal.MAX_BATCH - 1), max_tokens - gen_count);
                var n_draft: usize = 0;
                var used_ngram = false;
                if (greedy and use_spec and max_d > 0) {
                    // Trick #3: Hybrid N-gram (0.001ms, free up to 3 tok on code/boilerplate) + Native blk.40 MTP!
                    const n_ng = eng.draftNgram(cur_tok, draft_buf[1 .. 1 + max_d]);
                    if (n_ng >= 2) {
                        n_draft = n_ng;
                        used_ngram = true;
                    } else if (mtp_k > 0 and eng.mtp != null) {
                        const k_use: usize = @min(max_d, mtp_k);
                        const dt_d = eng.draftMtp(cur_tok, draft_buf[1 .. 1 + k_use]);
                        gpu_draft_s += dt_d;
                        gpu_dec_s += dt_d;
                        n_draft = k_use;
                    } else if (n_ng > 0) {
                        n_draft = n_ng;
                        used_ngram = true;
                    }
                }

                if (n_draft > 0) {
                    spec_cycles += 1;
                    draft_buf[0] = cur_tok;
                    const M = 1 + n_draft;
                    spec_drafted += n_draft;
                    const pre_pos = eng.pos;
                    const br = try eng.forwardBatch(draft_buf[0..M], .all);
                    gpu_verify_s += br.gpu_seconds;
                    gpu_dec_s += br.gpu_seconds;

                    var n_match: usize = 0;
                    while (n_match < n_draft) : (n_match += 1) {
                        if (br.argmax_ids[n_match] != draft_buf[1 + n_match]) break;
                    }
                    spec_accepted += n_match;

                    // Keep blk.40 MTP KV cache & trunk hidden state synced for next round!
                    const n_consumed = 1 + n_match;
                    if (used_ngram and eng.mtp != null) {
                        const dt_f = eng.mtpFeedKvBatch(draft_buf[0..n_consumed], pre_pos);
                        gpu_draft_s += dt_f;
                        gpu_dec_s += dt_f;
                    } else {
                        eng.saveTrunkH(n_match);
                    }

                    var hit_eos = false;
                    for (0..n_match) |k| {
                        const acc_tok = draft_buf[1 + k];
                        if (acc_tok == tok.eos_id or (tok.im_end_id != null and acc_tok == tok.im_end_id.?)) {
                            hit_eos = true;
                            break;
                        }
                        tok_bytes.clearRetainingCapacity();
                        try tok.decodeToken(acc_tok, &tok_bytes, gpa);
                        try out.writeAll(tok_bytes.items);
                        try out.flush();
                        gen_count += 1;
                        if (gen_count >= max_tokens) {
                            hit_eos = true;
                            break;
                        }
                    }

                    if (n_consumed == M) {
                        eng.commitBatch(M);
                    } else {
                        const dt_r = eng.rollbackBatch(n_consumed);
                        gpu_rollback_s += dt_r;
                        gpu_dec_s += dt_r;
                    }
                    if (hit_eos) break;

                    cur_tok = br.argmax_ids[n_match];
                } else {
                    const step = try eng.forwardToken(cur_tok, true, greedy);
                    gpu_dec_s += step.gpu_seconds;
                    eng.saveTrunkH(0);
                    cur_tok = if (greedy) step.argmax_id else try samp.sample(gpa, step.logits);
                }
            }

            const dec_s = @as(f64, @floatFromInt(t_dec_start.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
            try out.print("\n", .{});
            try out.flush();
            std.debug.print(
                "\n[airmind-metal] Prefill: {d} tok in {d:.2}s wall ({d:.2} tok/s) / {d:.2}s GPU ({d:.2} tok/s) | Decode: {d} tok in {d:.2}s wall ({d:.2} tok/s) / {d:.2}s GPU ({d:.2} tok/s) | Spec: {d}/{d} in {d} cyc (draft {d:.2}s, verify {d:.2}s, rollback {d:.2}s)\n",
                .{
                    prompt_ids.len,
                    prefill_s,
                    if (prefill_s > 0) @as(f64, @floatFromInt(prompt_ids.len)) / prefill_s else 0.0,
                    gpu_prefill_s,
                    if (gpu_prefill_s > 0) @as(f64, @floatFromInt(prompt_ids.len)) / gpu_prefill_s else 0.0,
                    gen_count,
                    dec_s,
                    if (dec_s > 0) @as(f64, @floatFromInt(gen_count)) / dec_s else 0.0,
                    gpu_dec_s,
                    if (gpu_dec_s > 0) @as(f64, @floatFromInt(gen_count)) / gpu_dec_s else 0.0,
                    spec_accepted,
                    spec_drafted,
                    spec_cycles,
                    gpu_draft_s,
                    gpu_verify_s,
                    gpu_rollback_s,
                },
            );
            if (eng.exp_cache) |ec| {
                std.debug.print(
                    "[airmind-cache] Expert LRU hits={d}, misses={d} (hit_rate={d:.1}%), NVMe read={d:.1} MiB\n",
                    .{ ec.total_hits, ec.total_misses, ec.hitRatePct(), @as(f64, @floatFromInt(ec.total_bytes_read)) / (1024.0 * 1024.0) },
                );
            }
            return;
        }

        // CPU fallback
        var weights = try airmind.qwen4.Weights.load(gpa, &gguf_model, &cfg);
        defer weights.deinit();
        var state = try airmind.qwen4.RunState.init(gpa, cfg, max_ctx);
        defer state.deinit();
        const pool = try airmind.quant.ThreadPool.init(gpa, n_threads);
        defer pool.deinit();

        std.debug.print(
            "[airmind-cpu] Ready: {d} layers ({d} GDN + {d} QSA), ctx={d}, threads={d}, prompt_tokens={d}\n",
            .{ cfg.n_layer, cfg.n_recr_layers, cfg.n_qsa_layers, max_ctx, n_threads, prompt_ids.len },
        );

        const t0 = Io.Clock.awake.now(io);
        var logits: []const f32 = &.{};
        for (prompt_ids, 0..) |tid, idx| {
            const is_last = (idx + 1 == prompt_ids.len);
            logits = try airmind.qwen4.forwardToken(&weights, &state, pool, tid, is_last);
        }
        const prefill_s = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
        if (debug_logits) printTop5Logits(&tok, logits, gpa);

        var gen_count: usize = 0;
        var tok_bytes: std.ArrayList(u8) = .empty;
        defer tok_bytes.deinit(gpa);

        const t_dec_start = Io.Clock.awake.now(io);
        while (gen_count < max_tokens) : (gen_count += 1) {
            const next_id = try samp.sample(gpa, logits);
            if (next_id == tok.eos_id or (tok.im_end_id != null and next_id == tok.im_end_id.?)) break;
            tok_bytes.clearRetainingCapacity();
            try tok.decodeToken(next_id, &tok_bytes, gpa);
            try out.writeAll(tok_bytes.items);
            try out.flush();
            if (gen_count + 1 < max_tokens) {
                logits = try airmind.qwen4.forwardToken(&weights, &state, pool, next_id, true);
            }
        }
        const dec_s = @as(f64, @floatFromInt(t_dec_start.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
        try out.print("\n", .{});
        try out.flush();
        std.debug.print(
            "\n[airmind-cpu] Prefill: {d} tok in {d:.2}s ({d:.2} tok/s) | Decode: {d} tok in {d:.2}s ({d:.2} tok/s)\n",
            .{
                prompt_ids.len,
                prefill_s,
                if (prefill_s > 0) @as(f64, @floatFromInt(prompt_ids.len)) / prefill_s else 0.0,
                gen_count,
                dec_s,
                if (dec_s > 0) @as(f64, @floatFromInt(gen_count)) / dec_s else 0.0,
            },
        );
        return;
    }

    if (std.mem.eql(u8, cmd, "repl") or std.mem.eql(u8, cmd, "agent") or std.mem.eql(u8, cmd, "serve")) {
        const is_serve = std.mem.eql(u8, cmd, "serve");
        const host_prof = HostProfile.detect();
        var model_paths: std.ArrayList([]const u8) = .empty;
        defer model_paths.deinit(arena);
        var system_prompt: ?[]const u8 = null;
        var host: []const u8 = "127.0.0.1";
        var port: u16 = 8080;
        var model_name: []const u8 = "qwen4-35b-a3b";
        var max_tokens: usize = host_prof.default_max_tokens_serve;
        var max_ctx: usize = if (is_serve) host_prof.default_ctx else @max(host_prof.default_ctx, @as(usize, 12288));
        var n_threads: usize = host_prof.p_cores;
        var temp: f32 = 0.0;
        var temp_explicit = false;
        var top_k: usize = 20;
        var top_p: f32 = 0.95;
        var min_p: f32 = 0.0;
        var min_p_explicit = false;
        var repeat_penalty: f32 = 1.0;
        var repeat_explicit = false;
        var presence_penalty: f32 = 0.0;
        var think_budget: usize = 0;
        var seed: u64 = 42;
        var no_think = true;
        var prefer_iq2: bool = (host_prof.mem_gib <= 18);
        var use_spec = host_prof.default_use_spec;
        var mtp_k: usize = 2;
        var use_gpu = (builtin.os.tag == .macos);
        var do_warmup = true;
        var loop_cfg: airmind.loop4hc.LoopConfig = .{};
        var loop_explicit = false;
        var smart_mode = false;
        var deep_mode = false;
        var cache_mb: usize = 0;
        // Enable Zero-Amputation Soft-Threshold `--turbo` by default in `repl`/`agent` (only activates on 4-bit streaming)
        var turbo_mode = !is_serve;
        var agent_mode = !is_serve;
        var yolo_mode = false;
        const default_loop_sidecar = "models/Loop4-HC-v3.0-Qwen4-35B-A3B/loop4hc_v30_qwen4_35b_zero_lora_bf16.safetensors";

        var i: usize = arg_start;
        while (i < args.len) : (i += 1) {
            const a = args[i];
            if (std.mem.eql(u8, a, "-m") and i + 1 < args.len) {
                i += 1;
                try model_paths.append(arena, args[i]);
            } else if ((std.mem.eql(u8, a, "--system") or std.mem.eql(u8, a, "-s")) and i + 1 < args.len) {
                i += 1;
                system_prompt = args[i];
            } else if (std.mem.eql(u8, a, "--host") and i + 1 < args.len) {
                i += 1;
                host = args[i];
            } else if ((std.mem.eql(u8, a, "--port") or std.mem.eql(u8, a, "-P")) and i + 1 < args.len) {
                i += 1;
                port = try std.fmt.parseInt(u16, args[i], 10);
            } else if (std.mem.eql(u8, a, "--model-name") and i + 1 < args.len) {
                i += 1;
                model_name = args[i];
            } else if (std.mem.eql(u8, a, "-n") and i + 1 < args.len) {
                i += 1;
                max_tokens = try std.fmt.parseInt(usize, args[i], 10);
            } else if (std.mem.eql(u8, a, "-c") and i + 1 < args.len) {
                i += 1;
                max_ctx = try std.fmt.parseInt(usize, args[i], 10);
            } else if (std.mem.eql(u8, a, "-t") and i + 1 < args.len) {
                i += 1;
                n_threads = try std.fmt.parseInt(usize, args[i], 10);
            } else if (std.mem.eql(u8, a, "--temp") and i + 1 < args.len) {
                i += 1;
                temp = try std.fmt.parseFloat(f32, args[i]);
                temp_explicit = true;
            } else if (std.mem.eql(u8, a, "--top-k") and i + 1 < args.len) {
                i += 1;
                top_k = try std.fmt.parseInt(usize, args[i], 10);
            } else if (std.mem.eql(u8, a, "--top-p") and i + 1 < args.len) {
                i += 1;
                top_p = try std.fmt.parseFloat(f32, args[i]);
            } else if (std.mem.eql(u8, a, "--seed") and i + 1 < args.len) {
                i += 1;
                seed = try std.fmt.parseInt(u64, args[i], 10);
            } else if (std.mem.eql(u8, a, "--think")) {
                no_think = false;
            } else if (std.mem.eql(u8, a, "--no-think")) {
                no_think = true;
            } else if (std.mem.eql(u8, a, "--spec")) {
                use_spec = true;
            } else if (std.mem.eql(u8, a, "--no-spec")) {
                use_spec = false;
            } else if (std.mem.eql(u8, a, "--mtp-k") and i + 1 < args.len) {
                i += 1;
                mtp_k = try std.fmt.parseInt(usize, args[i], 10);
                use_spec = (mtp_k > 0);
            } else if (std.mem.eql(u8, a, "--iq2")) {
                prefer_iq2 = true;
            } else if (std.mem.eql(u8, a, "--iq4")) {
                prefer_iq2 = false;
            } else if (std.mem.eql(u8, a, "--fast")) {
                smart_mode = false;
                loop_explicit = true;
                loop_cfg.num_passes = 1;
            } else if (std.mem.eql(u8, a, "--smart")) {
                smart_mode = true;
            } else if (std.mem.eql(u8, a, "--deep")) {
                deep_mode = true;
            } else if (std.mem.eql(u8, a, "--min-p") and i + 1 < args.len) {
                i += 1;
                min_p = try std.fmt.parseFloat(f32, args[i]);
                min_p_explicit = true;
            } else if (std.mem.eql(u8, a, "--repeat-penalty") and i + 1 < args.len) {
                i += 1;
                repeat_penalty = try std.fmt.parseFloat(f32, args[i]);
                repeat_explicit = true;
            } else if (std.mem.eql(u8, a, "--presence-penalty") and i + 1 < args.len) {
                i += 1;
                presence_penalty = try std.fmt.parseFloat(f32, args[i]);
            } else if (std.mem.eql(u8, a, "--think-budget") and i + 1 < args.len) {
                i += 1;
                think_budget = try std.fmt.parseInt(usize, args[i], 10);
                no_think = false;
            } else if (std.mem.eql(u8, a, "--turbo")) {
                turbo_mode = true;
            } else if (std.mem.eql(u8, a, "--no-turbo")) {
                turbo_mode = false;
            } else if (std.mem.eql(u8, a, "--agent")) {
                agent_mode = true;
            } else if (std.mem.eql(u8, a, "--no-agent")) {
                agent_mode = false;
            } else if (std.mem.eql(u8, a, "--yolo")) {
                yolo_mode = true;
            } else if (std.mem.eql(u8, a, "--no-warmup")) {
                do_warmup = false;
            } else if (std.mem.eql(u8, a, "--loop") and i + 1 < args.len) {
                i += 1;
                loop_cfg.sidecar_path = args[i];
                if (loop_cfg.num_passes <= 1) loop_cfg.num_passes = 3;
                loop_explicit = true;
            } else if (std.mem.eql(u8, a, "--loop-depth") and i + 1 < args.len) {
                i += 1;
                loop_cfg.num_passes = try std.fmt.parseInt(usize, args[i], 10);
                if (loop_cfg.num_passes > 1 and loop_cfg.sidecar_path.len == 0) loop_cfg.sidecar_path = default_loop_sidecar;
                loop_explicit = true;
            } else if (std.mem.eql(u8, a, "--loop-prompt-split")) {
                loop_cfg.prompt_split = true;
                if (loop_cfg.num_passes <= 1) loop_cfg.num_passes = 3;
                if (loop_cfg.sidecar_path.len == 0) loop_cfg.sidecar_path = default_loop_sidecar;
                loop_explicit = true;
            } else if (std.mem.eql(u8, a, "--loop-cd") and i + 1 < args.len) {
                i += 1;
                loop_cfg.loop_cd_omega = try std.fmt.parseFloat(f32, args[i]);
            } else if (std.mem.eql(u8, a, "--cache-mb") and i + 1 < args.len) {
                i += 1;
                cache_mb = try std.fmt.parseInt(usize, args[i], 10);
            } else if (std.mem.eql(u8, a, "--cpu")) {
                use_gpu = false;
            } else if (std.mem.eql(u8, a, "--gpu")) {
                use_gpu = true;
            }
        }
        if (model_paths.items.len == 0) {
            try discoverDefaultShards(arena, io, &model_paths, prefer_iq2);
        }
        if (model_paths.items.len == 0) {
            try out.print("No GGUF model found under models/.\nRun `zig build setup` to automatically download the recommended model for this machine (or pass -m <shard.gguf>).\n", .{});
            return;
        }

        // Detect IQ2 model -> Default to Full-Speed T=1 + Zero-Cost SIMD min_p=0.05 + repeat_penalty=1.05!
        // Pass `--smart` for Loop4-HC T=2 Prompt-Split (8/10 IQ), or `--deep` for Loop T=2 + 320-tok bounded think.
        const is_iq2_model = std.mem.indexOf(u8, model_paths.items[0], "IQ2") != null or
            std.mem.indexOf(u8, model_paths.items[0], "iq2") != null;
        if (is_iq2_model) {
            if (!min_p_explicit) min_p = 0.05;
            if (!repeat_explicit) repeat_penalty = 1.05;
            if (!temp_explicit and !is_serve) temp = 0.4;
        }
        if (smart_mode or deep_mode) {
            if (!loop_explicit) {
                if (Io.Dir.cwd().openFile(io, default_loop_sidecar, .{})) |sf| {
                    sf.close(io);
                    loop_cfg.sidecar_path = default_loop_sidecar;
                    loop_cfg.num_passes = 2;
                    loop_cfg.prompt_split = true;
                } else |_| {}
            }
        }
        if (deep_mode) {
            no_think = false;
            if (think_budget == 0) think_budget = 320;
            if (!temp_explicit) temp = 0.6;
            if (!min_p_explicit) min_p = 0.05;
            if (!repeat_explicit) repeat_penalty = 1.05;
        }

        const t_boot0 = Io.Clock.awake.now(io);
        const th_err = airmind.agent.Theme.detect(2);
        const has_loop_early = loop_cfg.num_passes > 1 and loop_cfg.sidecar_path.len > 0;
        const first_model_base = std.fs.path.basename(model_paths.items[0]);
        std.debug.print(
            "{s}╭─ AirMind {s} ────────────────────────────────────────────────────{s}\n" ++
                "{s}│{s} {s}System :{s} {s} | {d} cores ({d}P + {d}E) | {d} GiB Unified RAM | macOS {s} ({s})\n" ++
                "{s}│{s} {s}Model  :{s} {s} ({d} shard{s})\n",
            .{
                th_err.cyan_b,
                if (is_serve) "OpenAI Server" else if (agent_mode) "Local Coding Agent" else "Interactive REPL",
                th_err.reset,
                th_err.cyan, th_err.reset, th_err.dim, th_err.reset,
                host_prof.chipName(),
                host_prof.total_cores,
                host_prof.p_cores,
                host_prof.e_cores,
                host_prof.mem_gib,
                host_prof.osVersion(),
                @tagName(builtin.cpu.arch),
                th_err.cyan, th_err.reset, th_err.dim, th_err.reset,
                first_model_base,
                model_paths.items.len,
                if (model_paths.items.len == 1) "" else "s",
            },
        );
        std.debug.print(
            "{s}│{s} {s}Engine :{s} {s} | ctx={d} | loop=T{d}({s}) | think={s} | temp={d:.2} | min_p={d:.2}\n" ++
                "{s}╰──────────────────────────────────────────────────────────────────{s}\n" ++
                "{s}[airmind] Loading GGUF weights & Metal GPU kernels...{s}\n",
            .{
                th_err.cyan, th_err.reset, th_err.dim, th_err.reset,
                if (use_gpu) "Metal GPU" else "CPU",
                max_ctx,
                if (has_loop_early) loop_cfg.num_passes else 1,
                if (!has_loop_early) "off" else if (loop_cfg.prompt_split) "prompt-split" else "uniform",
                if (no_think) "off" else "on",
                temp,
                min_p,
                th_err.cyan_b, th_err.reset,
                th_err.dim, th_err.reset,
            },
        );
        var gguf_model = airmind.gguf.GgufModel.init(gpa);
        defer gguf_model.deinit(io);
        for (model_paths.items) |mp| try gguf_model.addFile(io, mp);

        const cfg = try airmind.qwen4.Config.fromGguf(&gguf_model);
        var tok = try airmind.tokenizer.Tokenizer.fromGguf(gpa, &gguf_model);
        defer tok.deinit();

        const has_loop = loop_cfg.num_passes > 1 and loop_cfg.sidecar_path.len > 0;
        if (has_loop) use_spec = false;
        const enable_mtp = (use_spec and mtp_k > 0);
        std.debug.print(
            "[airmind] Host: {d} GiB RAM, {d} P-cores | auto-config: ctx={d}, max_tokens={d}, spec={s}, think={s}, loop=T{d}({s}), shards={d}\n",
            .{
                host_prof.mem_gib, host_prof.p_cores, max_ctx, max_tokens,
                if (enable_mtp) "on" else "off", if (no_think) "off" else "on",
                if (has_loop) loop_cfg.num_passes else 1,
                if (!has_loop) "off" else if (loop_cfg.prompt_split) "prompt-split" else "uniform",
                model_paths.items.len,
            },
        );
        var session = try airmind.server.Session.init(gpa, io, &gguf_model, &tok, cfg, max_ctx, use_gpu, n_threads, enable_mtp, loop_cfg, cache_mb, turbo_mode);
        defer session.deinit();

        if (do_warmup) {
            try session.warmup();
        }
        const boot_ms = @as(f64, @floatFromInt(t_boot0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
        std.debug.print("[airmind] Resident engine ready in {d:.1}ms (warmed={any}, ctx={d}, mtp={any})\n", .{ boot_ms, do_warmup, max_ctx, enable_mtp });

        const params = airmind.server.GenParams{
            .max_tokens = max_tokens,
            .temperature = temp,
            .top_k = top_k,
            .top_p = top_p,
            .min_p = min_p,
            .repeat_penalty = repeat_penalty,
            .presence_penalty = presence_penalty,
            .think_budget = think_budget,
            .seed = seed,
            .mtp_k = mtp_k,
            .use_spec = use_spec,
        };

        // Model fingerprint (shard paths + sizes) for disk-persisted startup prefix cache
        var mfp_hasher = std.hash.Wyhash.init(0x5A515734);
        for (gguf_model.shards.items) |sh| {
            if (sh.path) |sp| mfp_hasher.update(sp);
            const sh_len: u64 = @intCast(sh.bytes.len);
            mfp_hasher.update(std.mem.asBytes(&sh_len));
        }
        const model_fp = mfp_hasher.final();

        if (is_serve) {
            session.enable_snapshots = true;
            try airmind.server.runServe(gpa, io, &session, host, port, params, no_think, model_name);
        } else {
            try airmind.server.runRepl(gpa, io, &session, out, params, no_think, system_prompt, agent_mode, yolo_mode, model_fp);
        }
        return;
    }

    try out.print("Unknown command: {s}\n", .{cmd});
    try printUsage(out);
}

fn printTop5Logits(tok: *const airmind.tokenizer.Tokenizer, logits: []const f32, gpa: std.mem.Allocator) void {
    var top_i: [5]u32 = @splat(0);
    var top_v: [5]f32 = @splat(-std.math.inf(f32));
    for (logits, 0..) |v, idx| {
        if (v > top_v[4]) {
            var p: usize = 4;
            while (p > 0 and v > top_v[p - 1]) : (p -= 1) {
                top_v[p] = top_v[p - 1];
                top_i[p] = top_i[p - 1];
            }
            top_v[p] = v;
            top_i[p] = @intCast(idx);
        }
    }
    std.debug.print("[airmind] Top-5 logits after prefill:\n", .{});
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    for (0..5) |k| {
        buf.clearRetainingCapacity();
        tok.decodeToken(top_i[k], &buf, gpa) catch {};
        std.debug.print("  #{d}: id={d:<6} logit={d:.4} text=\"{s}\"\n", .{ k + 1, top_i[k], top_v[k], buf.items });
    }
}

fn printUsage(out: *Io.Writer) !void {
    try out.print(
        \\AirMind - From-scratch Zig + Metal GPU inference engine for Qwen4-35B-A3B
        \\
        \\Usage (auto-detects Apple Silicon RAM/P-cores and local models/ shards when -m is omitted):
        \\  airmind [options]                     Launch built-in local coding agent directly (default!)
        \\  airmind agent / repl [options]        Same as bare `airmind` (interactive agent REPL)
        \\  airmind serve [--port 8080] [options] OpenAI-compatible HTTP server (SSE + tools + prefix cache)
        \\  airmind chat  -p "<message>" [options] Single-turn chat
        \\  airmind run   -p "<prompt>"  [options] Raw text completion
        \\  airmind inspect <shard1.gguf> [shard2.gguf ...]
        \\  airmind tokenize <shard1.gguf> <text>
        \\
        \\Common options (optional — sensible defaults chosen automatically for this machine):
        \\  -m <path.gguf>    Model shard path (repeatable; omitted = auto-discover under models/)
        \\  -c <ctx>          Context window (auto: 12K on 16 GiB, 16K on 24-32 GiB, 64K on >=36 GiB; Q8_0 KV)
        \\  -n <tokens>       Max tokens to generate per turn (auto: 1024 repl/serve, 512 chat/run)
        \\  --iq2 / --iq4     Select full-resident IQ2_XXS (default <=18 GiB) or 4-bit IQ4_XS streaming
        \\  --smart / --deep  Extra IQ2 depth: --smart (Loop T=2 PS) | --deep (Loop T=2 + 320-tok bounded think)
        \\  --agent/--no-agent Toggle built-in agent tools in repl (default: on in repl/agent)
        \\  --yolo            Auto-approve mutating tools (write_file/edit_file/run_shell) in repl
        \\  --think/--no-think Toggle Qwen4 <think> reasoning (default: --no-think)
        \\  --think-budget <N> Enable bounded <think> that auto-closes </think> after N tokens
        \\  --min-p <f>       Min-P sampling noise filter (auto: 0.05 on IQ2)
        \\  --repeat-penalty <f> Sliding-window repetition penalty (auto: 1.05 on IQ2)
        \\  --spec/--no-spec  Toggle blk.40 MTP speculative decoding (auto: off on 16 GiB, on >=24 GiB)
        \\  --temp <f>        Sampling temperature (default: 0.0 greedy)
        \\  --loop-depth <T>  Enable Loop4-HC v3.0 recurrent depth (T=2 or 3; auto-loads local sidecar)
        \\  --loop <file>     Path to Loop4-HC .safetensors sidecar (defaults to T=3)
        \\  --loop-prompt-split Prompt-Split mode (T_prompt=1 -> T_gen=T: full prefill speed + looped decode)
        \\  --loop-cd <f>     Optional LoopCD-Hidden extrapolation omega (e.g. 0.15)
        \\  --cache-mb <MiB>  Override GPU Expert LRU cache budget (auto-enabled for 4-bit models > RAM)
        \\  --turbo/--no-turbo Zero-Amputation soft-threshold 4-bit mode (default: on in repl/agent)
        \\  --gpu / --cpu     Select Metal GPU (default on macOS) or pure-Zig CPU backend
        \\
    , .{});
}
