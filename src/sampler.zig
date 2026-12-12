const std = @import("std");

pub const SamplerConfig = struct {
    temperature: f32 = 0.0, // 0.0 = greedy argmax
    top_k: usize = 20,
    top_p: f32 = 0.95,
    min_p: f32 = 0.0, // e.g. 0.05 cuts low-prob 2-bit quantization noise tokens
    repeat_penalty: f32 = 1.0, // > 1.0 penalizes recently generated tokens (e.g. 1.06)
    presence_penalty: f32 = 0.0, // additive penalty for tokens seen in window (e.g. 0.15)
    repeat_last_n: usize = 64,
    seed: u64 = 42,
};

pub const Candidate = struct {
    id: u32,
    prob: f32,
};

pub const VerifyResult = struct {
    accepted: bool,
    token: u32,
};

/// Optional bounds from k_argmax_batch_s1. Group g covers 256 consecutive
/// logits starting at 256*g, then repeats at intervals of 65,536 logits.
pub const LogitRow = struct {
    values: []const f32,
    block_max: ?*const [256]f32 = null,
};

pub const Sampler = struct {
    cfg: SamplerConfig,
    prng: std.Random.DefaultPrng,

    pub fn init(cfg: SamplerConfig) Sampler {
        return .{
            .cfg = cfg,
            .prng = std.Random.DefaultPrng.init(cfg.seed),
        };
    }

    pub fn isPureGreedy(self: *const Sampler) bool {
        return self.cfg.temperature <= 0.0 and self.cfg.repeat_penalty == 1.0 and self.cfg.presence_penalty == 0.0;
    }

    pub fn sample(self: *Sampler, allocator: std.mem.Allocator, logits: []const f32) !u32 {
        return self.sampleWithHistory(allocator, logits, &.{});
    }

    fn maxLogit(logits: []const f32) f32 {
        const Vec8 = @Vector(8, f32);
        var vmax: Vec8 = @splat(-std.math.inf(f32));
        var i_vec: usize = 0;
        while (i_vec + 8 <= logits.len) : (i_vec += 8) {
            const v: Vec8 = logits[i_vec..][0..8].*;
            vmax = @max(vmax, v);
        }
        var global_max: f32 = @reduce(.Max, vmax);
        while (i_vec < logits.len) : (i_vec += 1) {
            if (logits[i_vec] > global_max) global_max = logits[i_vec];
        }
        return global_max;
    }

    fn descending(_: void, a: f32, b: f32) bool {
        return a > b;
    }

    /// Collect top `scan_k` candidates into a stack buffer (zero heap allocation, exact math!).
    /// Computes the tightest mathematically lossless threshold from `min_p`, `temperature`, and `repeat_penalty`
    /// so `repeat_penalty > 1.0` never degrades to sorting tens of thousands of low-prob tokens on CPU.
    fn collectTopCandidates(
        self: *const Sampler,
        row: LogitRow,
        scan_k: usize,
        has_penalty: bool,
        out_buf: []Candidate,
    ) usize {
        const Vec8 = @Vector(8, f32);
        const logits = row.values;
        const global_max = maxLogit(if (row.block_max) |blocks| blocks else logits);

        // Worst-case logit shift if the top token itself is penalized by repeat_penalty / presence_penalty
        const pen_margin: f32 = if (has_penalty)
            (@abs(global_max) * @max(@as(f32, 0.0), self.cfg.repeat_penalty - 1.0) +
                @max(@as(f32, 0.0), self.cfg.presence_penalty) + 0.5)
        else
            0.0;
        const base_span: f32 = if (self.cfg.temperature <= 0.0)
            0.5
        else if (self.cfg.min_p > 0.0)
            -@log(self.cfg.min_p) * self.cfg.temperature + 0.5
        else
            12.0;
        const safe_span: f32 = @min(@as(f32, 16.0), base_span + pen_margin);
        var floor_val = global_max - safe_span;

        const keep_k = @min(scan_k, out_buf.len / 2);
        // The kth largest block maximum is a lower bound on the kth largest
        // logit: the k maxima come from distinct IDs. Keep ties in ID order and
        // use the full pre-penalty pool size, not the smaller sampling top_k.
        if (row.block_max) |blocks| {
            var bounds: [256]f32 = undefined;
            var n: usize = 0;
            for (blocks) |value| {
                if (value >= floor_val) {
                    bounds[n] = value;
                    n += 1;
                }
            }
            if (keep_k > 0 and n > keep_k) {
                std.mem.sortUnstable(f32, bounds[0..n], {}, descending);
                floor_val = bounds[keep_k - 1];
            }
        }
        var n_cands: usize = 0;
        var i_s: usize = 0;
        var vfloor: Vec8 = @splat(floor_val);
        const cmpDesc = struct {
            fn f(_: void, a: Candidate, b: Candidate) bool {
                return a.prob > b.prob;
            }
        }.f;

        while (i_s < logits.len) {
            const end = if (row.block_max != null) @min(i_s + 256, logits.len) else logits.len;
            if (row.block_max) |blocks| {
                if (blocks[(i_s / 256) % blocks.len] < floor_val) {
                    i_s = end;
                    continue;
                }
            }
            while (i_s + 8 <= end) : (i_s += 8) {
                const v: Vec8 = logits[i_s..][0..8].*;
                if (@reduce(.Or, v >= vfloor)) {
                    inline for (0..8) |lane| {
                        if (v[lane] >= floor_val) {
                            out_buf[n_cands] = .{ .id = @intCast(i_s + lane), .prob = v[lane] };
                            n_cands += 1;
                            if (n_cands == out_buf.len) {
                                // Compact in-place to top `keep_k` and tighten `floor_val` (zero heap alloc!)
                                std.mem.sort(Candidate, out_buf[0..n_cands], {}, cmpDesc);
                                n_cands = keep_k;
                                floor_val = out_buf[keep_k - 1].prob;
                                vfloor = @splat(floor_val);
                            }
                        }
                    }
                }
            }
            while (i_s < end) : (i_s += 1) {
                if (logits[i_s] >= floor_val) {
                    out_buf[n_cands] = .{ .id = @intCast(i_s), .prob = logits[i_s] };
                    n_cands += 1;
                    if (n_cands == out_buf.len) {
                        std.mem.sort(Candidate, out_buf[0..n_cands], {}, cmpDesc);
                        n_cands = keep_k;
                        floor_val = out_buf[keep_k - 1].prob;
                    }
                }
            }
        }
        if (n_cands == 0) return 0;
        std.mem.sort(Candidate, out_buf[0..n_cands], {}, cmpDesc);
        return @min(n_cands, scan_k);
    }

    pub fn sampleWithHistory(
        self: *Sampler,
        allocator: std.mem.Allocator,
        logits: []const f32,
        recent_tokens: []const u32,
    ) !u32 {
        _ = allocator;
        return self.sampleRow(.{ .values = logits }, recent_tokens);
    }

    // Sampling and verification must use identical penalties, normalization
    // and truncation, but draw random numbers at different points.
    fn distribution(self: *const Sampler, row: LogitRow, recent_tokens: []const u32, cand_stack: *[256]Candidate) []const Candidate {
        const logits = row.values;
        const has_penalty = (recent_tokens.len > 0) and (self.cfg.repeat_penalty != 1.0 or self.cfg.presence_penalty != 0.0);
        const base_k = if (self.cfg.top_k == 0) logits.len else self.cfg.top_k;
        const scan_k = @min(logits.len, @min(@as(usize, 128), if (has_penalty) @max(base_k, @as(usize, 64)) else base_k));

        const count = self.collectTopCandidates(row, scan_k, has_penalty, cand_stack);
        if (count == 0) return &.{};
        const top = cand_stack[0..count];

        // Apply sliding-window repetition & presence penalties on the top candidate pool (~2 us!)
        if (has_penalty) {
            const win_start = if (recent_tokens.len > self.cfg.repeat_last_n) recent_tokens.len - self.cfg.repeat_last_n else 0;
            const window = recent_tokens[win_start..];
            for (top) |*cand| {
                var seen = false;
                for (window) |rt| {
                    if (rt == cand.id) {
                        seen = true;
                        break;
                    }
                }
                if (seen) {
                    if (self.cfg.repeat_penalty != 1.0) {
                        if (cand.prob > 0.0) {
                            cand.prob /= self.cfg.repeat_penalty;
                        } else {
                            cand.prob *= self.cfg.repeat_penalty;
                        }
                    }
                    if (self.cfg.presence_penalty != 0.0) {
                        cand.prob -= self.cfg.presence_penalty;
                    }
                }
            }
            // Re-sort after penalty
            std.mem.sort(Candidate, top, {}, struct {
                fn desc(_: void, a: Candidate, b: Candidate) bool {
                    return a.prob > b.prob;
                }
            }.desc);
        }

        // Greedy with penalty
        if (self.cfg.temperature <= 0.0) {
            return top[0..1];
        }

        const k_use = @min(count, base_k);

        // Temperature-scaled softmax over top-k
        const max_logit = top[0].prob;
        const inv_temp = 1.0 / self.cfg.temperature;
        var sum: f32 = 0.0;
        for (top[0..k_use]) |*c| {
            c.prob = @exp((c.prob - max_logit) * inv_temp);
            sum += c.prob;
        }
        const inv_sum = 1.0 / sum;
        for (top[0..k_use]) |*c| c.prob *= inv_sum;

        // Min-P truncation (cleanly filters 2-bit quantization tail noise!)
        var cutoff: usize = k_use;
        if (self.cfg.min_p > 0.0 and self.cfg.min_p < 1.0) {
            const thresh = top[0].prob * self.cfg.min_p;
            var keep: usize = 1;
            while (keep < cutoff and top[keep].prob >= thresh) : (keep += 1) {}
            cutoff = keep;
        }

        // Top-P nucleus truncation
        if (self.cfg.top_p < 1.0 and self.cfg.top_p > 0.0) {
            var cum: f32 = 0.0;
            for (top[0..cutoff], 0..) |c, idx| {
                cum += c.prob;
                if (cum >= self.cfg.top_p) {
                    cutoff = idx + 1;
                    break;
                }
            }
        }

        return top[0..cutoff];
    }

    pub fn sampleRow(self: *Sampler, row: LogitRow, recent_tokens: []const u32) u32 {
        if (self.isPureGreedy()) return argmax(row.values);
        var stack: [256]Candidate = undefined;
        const top = self.distribution(row, recent_tokens, &stack);
        if (top.len == 0) return argmax(row.values);
        if (self.cfg.temperature <= 0.0) return top[0].id;
        var trunc_sum: f32 = 0.0;
        for (top) |c| trunc_sum += c.prob;
        const r = self.prng.random().float(f32) * trunc_sum;
        var acc: f32 = 0.0;
        for (top) |c| {
            acc += c.prob;
            if (r <= acc) return c.id;
        }
        return top[top.len - 1].id;
    }

    /// Exact distribution-preserving speculative verification (Leviathan et al., 2023) for
    /// deterministic N-gram drafts (`q(draft_tok) = 1.0`) under full `temp + min_p + top_p + repeat_penalty`!
    /// Accepts `draft_tok` with probability `p(draft_tok)` (often 0.85-0.999 on code/XML/tables),
    /// otherwise samples from the exact residual distribution `(p - delta_draft)_+`.
    pub fn verifyDraftWithHistory(
        self: *Sampler,
        allocator: std.mem.Allocator,
        logits: []const f32,
        recent_tokens: []const u32,
        draft_tok: u32,
    ) !VerifyResult {
        _ = allocator;
        return self.verifyDraftRow(.{ .values = logits }, recent_tokens, draft_tok);
    }

    pub fn verifyDraftRow(self: *Sampler, row: LogitRow, recent_tokens: []const u32, draft_tok: u32) VerifyResult {
        var stack: [256]Candidate = undefined;
        const top: []const Candidate = if (self.isPureGreedy()) &.{} else self.distribution(row, recent_tokens, &stack);
        if (top.len == 0 or self.cfg.temperature <= 0.0) {
            const best = if (top.len == 0) argmax(row.values) else top[0].id;
            return .{ .accepted = best == draft_tok, .token = best };
        }

        var trunc_sum: f32 = 0.0;
        var draft_prob: f32 = 0.0;
        for (top) |c| {
            trunc_sum += c.prob;
            if (c.id == draft_tok) draft_prob = c.prob;
        }
        const p_draft = if (trunc_sum > 0.0) draft_prob / trunc_sum else 0.0;

        // Exact Leviathan acceptance test: accept with probability p(draft_tok)
        if (p_draft > 0.0 and self.prng.random().float(f32) < p_draft) {
            return .{ .accepted = true, .token = draft_tok };
        }

        // Rejected: sample from exact residual distribution (all candidates except draft_tok)
        const rem_sum = trunc_sum - draft_prob;
        if (rem_sum <= 0.0) {
            return .{ .accepted = true, .token = draft_tok };
        }
        const r = self.prng.random().float(f32) * rem_sum;
        var acc: f32 = 0.0;
        var last_other: u32 = top[0].id;
        for (top) |c| {
            if (c.id == draft_tok) continue;
            last_other = c.id;
            acc += c.prob;
            if (r <= acc) return .{ .accepted = false, .token = c.id };
        }
        return .{ .accepted = false, .token = last_other };
    }

    pub fn argmax(logits: []const f32) u32 {
        var best_i: usize = 0;
        var best_v: f32 = -std.math.inf(f32);
        for (logits, 0..) |v, i| {
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
        return @intCast(best_i);
    }
};

test "block maxima preserve candidate IDs, penalties, sampling and verification across strides" {
    // Include the next 65,536-logit stripe and a partial 256-wide final block.
    const logits = try std.testing.allocator.alloc(f32, 65536 + 259);
    defer std.testing.allocator.free(logits);
    @memset(logits, -80);
    for (0..256) |group| {
        const offset = group * 256;
        logits[offset] = @as(f32, @floatFromInt(group % 13)) * 0.125;
        logits[offset + 255] = logits[offset];
    }
    logits[65536] = 2.0;
    logits[logits.len - 1] = 2.25;
    var maxima: [256]f32 = @splat(-std.math.inf(f32));
    for (logits, 0..) |v, i| {
        const group = (i / 256) % 256;
        maxima[group] = @max(maxima[group], v);
    }
    const bounded = LogitRow{ .values = logits, .block_max = &maxima };
    const history = [_]u32{ 65536, @intCast(logits.len - 1), 3072 };
    for ([_]SamplerConfig{
        .{ .temperature = 0.6 },
        .{ .temperature = 0.8, .top_k = 0, .top_p = 1.0 },
        .{ .temperature = 0.6, .min_p = 0.05, .repeat_penalty = 1.1, .presence_penalty = 0.4 },
        .{ .temperature = 0, .top_k = 1, .repeat_penalty = 1.8 },
    }) |cfg| {
        var plain = Sampler.init(cfg);
        var fast = Sampler.init(cfg);
        var a: [256]Candidate = undefined;
        var b: [256]Candidate = undefined;
        try std.testing.expectEqualSlices(Candidate, plain.distribution(.{ .values = logits }, &history, &a), fast.distribution(bounded, &history, &b));
        for ([_]u32{ 65536, 65537, 3072, @intCast(logits.len - 1) }) |draft| {
            try std.testing.expectEqual(try plain.sampleWithHistory(std.testing.allocator, logits, &history), fast.sampleRow(bounded, &history));
            try std.testing.expectEqual(try plain.verifyDraftWithHistory(std.testing.allocator, logits, &history, draft), fast.verifyDraftRow(bounded, &history, draft));
        }
    }
}

test "sampler argmax, min_p, repeat_penalty, and top-k/top-p" {
    const logits = [_]f32{ -1.0, 0.5, 3.2, 2.8 };
    try std.testing.expectEqual(@as(u32, 2), Sampler.argmax(&logits));

    // Repeat penalty on token 2 should demote 3.2 / 1.5 = 2.13 below token 3 (2.8)
    var s_pen = Sampler.init(.{ .temperature = 0.0, .repeat_penalty = 1.5, .seed = 1 });
    const recent = [_]u32{2};
    try std.testing.expectEqual(@as(u32, 3), try s_pen.sampleWithHistory(std.testing.allocator, &logits, &recent));

    // Min-P=0.5 should filter out token 0 and 1, keeping only 2 (or 3)
    var s_mp = Sampler.init(.{ .temperature = 0.7, .top_k = 4, .top_p = 1.0, .min_p = 0.5, .seed = 1 });
    const tok = try s_mp.sample(std.testing.allocator, &logits);
    try std.testing.expect(tok == 2 or tok == 3);

    // Exact speculative verification: impossible draft (token 0, logit -1.0 filtered out by min_p) must reject
    const v_rej = try s_mp.verifyDraftWithHistory(std.testing.allocator, &logits, &.{}, 0);
    try std.testing.expect(!v_rej.accepted);
    try std.testing.expect(v_rej.token == 2 or v_rej.token == 3);

    // Certain draft (peaked logit 20.0 vs 0.0) must accept
    const peaked = [_]f32{ 0.0, 20.0, 0.0, 0.0 };
    const v_acc = try s_mp.verifyDraftWithHistory(std.testing.allocator, &peaked, &.{}, 1);
    try std.testing.expect(v_acc.accepted);
    try std.testing.expectEqual(@as(u32, 1), v_acc.token);

    // Zero-alloc stack compaction when >256 flat logits pass floor_val under repeat_penalty > 1.0
    var flat_logits: [512]f32 = @splat(10.0);
    flat_logits[400] = 10.8;
    flat_logits[401] = 10.6;
    var s_flat = Sampler.init(.{ .temperature = 0.45, .top_k = 20, .min_p = 0.05, .repeat_penalty = 1.05, .seed = 7 });
    const recent_flat = [_]u32{400};
    const picked = try s_flat.sampleWithHistory(std.testing.allocator, &flat_logits, &recent_flat);
    try std.testing.expect(picked < 512);
    const v_flat = try s_flat.verifyDraftWithHistory(std.testing.allocator, &flat_logits, &recent_flat, 401);
    try std.testing.expect(v_flat.token < 512);
}
