const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const Allocator = std.mem.Allocator;

const gguf = @import("gguf.zig");
const quant = @import("quant.zig");
const tokenizer = @import("tokenizer.zig");
const sampler = @import("sampler.zig");
const qwen4 = @import("qwen4.zig");
const agent = @import("agent.zig");
const metal = if (builtin.os.tag == .macos) @import("metal.zig") else struct {};
const vision = if (builtin.os.tag == .macos) @import("vision.zig") else struct {};
const dflash2 = if (builtin.os.tag == .macos) @import("dflash2.zig") else struct {};

extern "c" fn usleep(usec: u32) c_int;

pub const ThermalMode = enum {
    auto,
    max,

    pub fn label(self: ThermalMode) []const u8 {
        return switch (self) {
            .auto => "auto",
            .max => "max",
        };
    }

    pub fn parse(raw: []const u8) ?ThermalMode {
        if (std.ascii.eqlIgnoreCase(raw, "auto")) return .auto;
        if (std.ascii.eqlIgnoreCase(raw, "max") or std.ascii.eqlIgnoreCase(raw, "off")) return .max;
        return null;
    }
};

fn sleepThermalMs(ms: u32, check_interrupt: bool) void {
    var rem: u32 = ms;
    while (rem > 0) {
        if (check_interrupt and isReplInterrupted()) return;
        const step: u32 = @min(rem, @as(u32, 10));
        _ = usleep(step * 1000);
        rem -= step;
    }
}

fn currentThermalState() u8 {
    if (builtin.os.tag == .macos) return metal.thermalState();
    return 0;
}

fn currentLowPowerMode() bool {
    if (builtin.os.tag == .macos) return metal.isLowPowerMode();
    return false;
}

fn thermalLabel(st: u8) []const u8 {
    if (builtin.os.tag == .macos) return metal.thermalStateLabel(st);
    return "cool";
}

pub const GenParams = struct {
    max_tokens: usize = 256,
    temperature: f32 = 0.0,
    top_k: usize = 20,
    top_p: f32 = 0.95,
    min_p: f32 = 0.0,
    repeat_penalty: f32 = 1.0,
    presence_penalty: f32 = 0.0,
    repeat_last_n: usize = 64,
    think_budget: usize = 0, // 0 = unlimited; >0 cleanly closes </think> after N thinking tokens
    seed: u64 = 0, // 0 = auto fresh entropy seed per generation; non-zero = deterministic reproducible seed
    mtp_k: usize = 2,
    use_spec: bool = true,
    save_snapshot: bool = true,
    thermal_mode: ThermalMode = .auto,
    show_progress: bool = false,
    check_interrupt: bool = false,
    stop_seqs: []const []const u8 = &.{},
    /// Optional SSE stream writer + keepalive payload (e.g. `event: ping\ndata: {"type":"ping"}\n\n`)
    /// flushed after each prefill chunk to prevent client idle timeouts AND abort GPU work
    /// immediately if the client socket disconnects!
    prefill_ping_writer: ?*Io.Writer = null,
    prefill_ping_payload: []const u8 = "",
    /// Optional cooperative FIFO GPU lock for multi-session time-slicing in `serve` / `ui`.
    /// When another session is waiting (`gpu_lock.hasWaiters()`), `Session.generate` checkpoints
    /// GPU+DFlash2 state at clean decode boundaries and yields round-robin (~250ms slices)
    /// so concurrent browser tabs & Claude Code subagents stream simultaneously with zero data loss!
    gpu_lock: ?*GpuLock = null,
    /// Only enable post-decode snapshot overwrite when the caller preserves verbatim assistant
    /// output (`airmind ui`); Claude Code `/v1/messages` re-serializes `tool_use` JSON and strips
    /// `<think>`, so keeping the pre-decode snapshot guarantees ~100% Turn N -> N+1 prefix hits!
    save_post_decode_snapshot: bool = false,
};

// Async-signal-safe Ctrl-C (SIGINT) flag for interrupting active REPL generation without exiting!
var g_repl_interrupted = std.atomic.Value(bool).init(false);

fn handleReplSigint(_: std.posix.SIG) callconv(.c) void {
    g_repl_interrupted.store(true, .release);
}

fn isReplInterrupted() bool {
    return g_repl_interrupted.load(.acquire);
}

pub const GenStats = struct {
    prompt_tokens: usize = 0,
    cached_tokens: usize = 0,
    prefill_tokens: usize = 0,
    completion_tokens: usize = 0,
    prefill_ms: f64 = 0.0,
    prefill_gpu_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    decode_gpu_ms: f64 = 0.0,
    spec_accepted: usize = 0,
    thermal_paced: bool = false,
    peak_thermal_state: u8 = 0,
    finish_reason: []const u8 = "stop",
};

pub const ToolCallMsg = struct {
    id: []const u8 = "",
    name: []const u8,
    arguments_json: []const u8,
};

pub const ChatMessage = struct {
    role: []const u8,
    content: []const u8,
    tool_calls: []const ToolCallMsg = &.{},
    /// When > 1, this message contains a single `<|image_pad|>` marker whose historical KV/GDN
    /// prefix used `image_pad_count` vision tokens (preserves 100% KV cache across tool steps & follow-up turns!).
    image_pad_count: usize = 0,
};

/// Returns the largest prefix length of `bytes` that ends on a complete UTF-8 codepoint boundary.
/// Any trailing 1..3 bytes of an incomplete multi-byte character remain buffered until the next token.
pub fn validUtf8PrefixLen(bytes: []const u8) usize {
    if (bytes.len == 0) return 0;
    // Scan at most 3 bytes back from the end for a leading byte of an incomplete sequence.
    const max_back = @min(bytes.len, 3);
    var back: usize = 1;
    while (back <= max_back) : (back += 1) {
        const b = bytes[bytes.len - back];
        if (b < 0x80) return bytes.len; // ASCII -> complete
        if ((b & 0xC0) == 0xC0) {
            // Leading byte found at `bytes.len - back`
            const seq_len: usize = if ((b & 0xE0) == 0xC0)
                2
            else if ((b & 0xF0) == 0xE0)
                3
            else if ((b & 0xF8) == 0xF0)
                4
            else
                return bytes.len; // invalid byte, flush as-is
            if (back < seq_len) return bytes.len - back;
            return bytes.len;
        }
    }
    return bytes.len;
}

/// Write a JSON-escaped string (including surrounding quotes) to `w`, sanitizing any invalid UTF-8 bytes
/// so downstream strict JSON parsers (e.g. `executeTool`) can never fail on stray model bytes.
pub fn writeJsonString(w: *Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    var i: usize = 0;
    while (i < s.len) {
        const ch = s[i];
        switch (ch) {
            '"' => {
                try w.writeAll("\\\"");
                i += 1;
            },
            '\\' => {
                try w.writeAll("\\\\");
                i += 1;
            },
            '\n' => {
                try w.writeAll("\\n");
                i += 1;
            },
            '\r' => {
                try w.writeAll("\\r");
                i += 1;
            },
            '\t' => {
                try w.writeAll("\\t");
                i += 1;
            },
            0x08 => {
                try w.writeAll("\\b");
                i += 1;
            },
            0x0c => {
                try w.writeAll("\\f");
                i += 1;
            },
            else => {
                if (ch < 0x20) {
                    try w.print("\\u{x:0>4}", .{ch});
                    i += 1;
                } else if (ch < 0x80) {
                    try w.writeByte(ch);
                    i += 1;
                } else {
                    const seq_len = std.unicode.utf8ByteSequenceLength(ch) catch 0;
                    if (seq_len >= 2 and i + seq_len <= s.len and std.unicode.utf8ValidateSlice(s[i .. i + seq_len])) {
                        try w.writeAll(s[i .. i + seq_len]);
                        i += seq_len;
                    } else {
                        try w.writeByte('?');
                        i += 1;
                    }
                }
            },
        }
    }
    try w.writeByte('"');
}

/// Write any `std.json.Value` as compact JSON to `w`.
fn writeJsonValue(w: *Io.Writer, val: std.json.Value) !void {
    switch (val) {
        .null => try w.writeAll("null"),
        .bool => |b| try w.writeAll(if (b) "true" else "false"),
        .integer => |i| try w.print("{d}", .{i}),
        .float => |f| try w.print("{d}", .{f}),
        .number_string => |s| try w.writeAll(s),
        .string => |s| try writeJsonString(w, s),
        .array => |arr| {
            try w.writeByte('[');
            for (arr.items, 0..) |item, idx| {
                if (idx > 0) try w.writeByte(',');
                try writeJsonValue(w, item);
            }
            try w.writeByte(']');
        },
        .object => |obj| {
            try w.writeByte('{');
            var it = obj.iterator();
            var first = true;
            while (it.next()) |kv| {
                if (!first) try w.writeByte(',');
                first = false;
                try writeJsonString(w, kv.key_ptr.*);
                try w.writeByte(':');
                try writeJsonValue(w, kv.value_ptr.*);
            }
            try w.writeByte('}');
        },
    }
}

/// Format an array of ChatMessages (and optional OpenAI tool JSON specs) into official Qwen4 ChatML format.
pub const ReasoningEffort = enum {
    off,
    low,
    high,

    pub fn label(self: ReasoningEffort) []const u8 {
        return switch (self) {
            .off => "off",
            .low => "low",
            .high => "high",
        };
    }

    pub fn fromNoThink(no_think: bool) ReasoningEffort {
        return if (no_think) .off else .high;
    }
};

pub fn formatChatPromptWithEffort(
    allocator: Allocator,
    messages: []const ChatMessage,
    tools_json: []const []const u8,
    effort: ReasoningEffort,
) ![]u8 {
    return formatChatPromptWithHeaderAndSuffix(allocator, messages, tools_json, effort, effort == .off);
}

/// Format ChatML prompt where `header_effort` controls the leading `Reasoning effort is set to ...` line
/// while `suffix_no_think` controls the trailing `<think></think>\n` vs `<think>` cue.
/// Keeping `header_effort` constant across per-request `thinking: disabled` helper calls preserves 100%
/// of the 50K+ KV/GDN prefix cache instead of busting token #8!
pub fn formatChatPromptWithHeaderAndSuffix(
    allocator: Allocator,
    messages: []const ChatMessage,
    tools_json: []const []const u8,
    header_effort: ReasoningEffort,
    suffix_no_think: bool,
) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);

    try buf.appendSlice(allocator, "<|im_start|>system\nReasoning effort is set to ");
    try buf.appendSlice(allocator, header_effort.label());
    try buf.appendSlice(allocator, ".");
    if (tools_json.len > 0) {
        try buf.appendSlice(allocator,
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" ++
                "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for (tools_json) |tj| {
            try buf.appendSlice(allocator, tj);
            try buf.append(allocator, '\n');
        }
        try buf.appendSlice(allocator,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n" ++
                "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
        );
    }
    try buf.appendSlice(allocator, "<|im_end|>\n");

    for (messages) |msg| {
        const eff_role = if (std.mem.eql(u8, msg.role, "developer")) "system" else msg.role;
        try buf.appendSlice(allocator, "<|im_start|>");
        try buf.appendSlice(allocator, eff_role);
        try buf.append(allocator, '\n');
        if (std.mem.eql(u8, eff_role, "assistant")) {
            const lead_trimmed = std.mem.trimStart(u8, msg.content, " \t\r\n");
            if (std.mem.startsWith(u8, lead_trimmed, "<think>")) {
                try buf.appendSlice(allocator, msg.content);
            } else if (std.mem.indexOf(u8, msg.content, "</think>") != null) {
                // Generated in --think / low-think mode (prompt already had opening `<think>`): restore exact prefix!
                try buf.appendSlice(allocator, "<think>");
                try buf.appendSlice(allocator, msg.content);
            } else {
                try buf.appendSlice(allocator, "<think></think>\n");
                try buf.appendSlice(allocator, msg.content);
            }
            for (msg.tool_calls) |tc| {
                try buf.appendSlice(allocator, "<tool_call>\n<function=");
                try buf.appendSlice(allocator, tc.name);
                try buf.appendSlice(allocator, ">\n");
                if (tc.arguments_json.len > 0) {
                    if (std.json.parseFromSlice(std.json.Value, allocator, tc.arguments_json, .{})) |parsed_args| {
                        defer parsed_args.deinit();
                        if (parsed_args.value == .object) {
                            var it = parsed_args.value.object.iterator();
                            while (it.next()) |kv| {
                                try buf.appendSlice(allocator, "<parameter=");
                                try buf.appendSlice(allocator, kv.key_ptr.*);
                                try buf.appendSlice(allocator, ">\n");
                                if (kv.value_ptr.* == .string) {
                                    try buf.appendSlice(allocator, kv.value_ptr.string);
                                } else {
                                    var aw: Io.Writer.Allocating = .init(allocator);
                                    defer aw.deinit();
                                    try writeJsonValue(&aw.writer, kv.value_ptr.*);
                                    try buf.appendSlice(allocator, aw.written());
                                }
                                try buf.appendSlice(allocator, "\n</parameter>\n");
                            }
                        }
                    } else |_| {}
                }
                try buf.appendSlice(allocator, "</function>\n</tool_call>");
            }
            try buf.appendSlice(allocator, "<|im_end|>\n");
        } else if (std.mem.eql(u8, eff_role, "tool")) {
            try buf.appendSlice(allocator, msg.content);
            try buf.appendSlice(allocator, "\n<|im_end|>\n");
        } else {
            try buf.appendSlice(allocator, msg.content);
            try buf.appendSlice(allocator, "<|im_end|>\n");
        }
    }
    try buf.appendSlice(allocator, "<|im_start|>assistant\n<think>");
    if (suffix_no_think) {
        try buf.appendSlice(allocator, "</think>\n");
    }
    return buf.toOwnedSlice(allocator);
}

pub fn formatChatPromptWithTools(
    allocator: Allocator,
    messages: []const ChatMessage,
    tools_json: []const []const u8,
    no_think: bool,
) ![]u8 {
    return formatChatPromptWithEffort(allocator, messages, tools_json, ReasoningEffort.fromNoThink(no_think));
}

/// Format an array of ChatMessages into Qwen4 ChatML format.
pub fn formatChatPrompt(
    allocator: Allocator,
    messages: []const ChatMessage,
    no_think: bool,
) ![]u8 {
    return formatChatPromptWithTools(allocator, messages, &.{}, no_think);
}

pub const ParsedToolCall = struct {
    name: []u8,
    arguments_json: []u8,

    pub fn deinit(self: *ParsedToolCall, allocator: Allocator) void {
        allocator.free(self.name);
        allocator.free(self.arguments_json);
    }
};

pub const ParsedAssistantReply = struct {
    visible_text: []u8,
    tool_calls: []ParsedToolCall,
    truncated_tool_call: bool = false,

    pub fn deinit(self: *ParsedAssistantReply, allocator: Allocator) void {
        allocator.free(self.visible_text);
        for (self.tool_calls) |*tc| tc.deinit(allocator);
        allocator.free(self.tool_calls);
    }
};

/// Returns true if byte offset `target` lies inside a Markdown fenced code block (``` ... ```)
/// or an inline backtick span (` ... `), so prose/documentation examples mentioning `<tool_call>`
/// are never misinterpreted as live tool invocations.
fn isInsideMarkdownCode(buf: []const u8, target: usize) bool {
    // Never let an unclosed code fence or backtick inside hidden `<think>...</think>` bleed
    // into the visible reply and trick streaming into leaking a genuine `<tool_call>`!
    var i: usize = 0;
    if (std.mem.indexOf(u8, buf[0..target], "</think>")) |th_end| {
        i = th_end + "</think>".len;
    }
    var in_fence = false;
    var in_inline = false;
    while (i < target) {
        if (!in_inline and i + 2 < target and buf[i] == '`' and buf[i + 1] == '`' and buf[i + 2] == '`') {
            in_fence = !in_fence;
            i += 3;
            continue;
        }
        if (!in_fence and buf[i] == '`') {
            in_inline = !in_inline;
        } else if (in_inline and buf[i] == '\n') {
            in_inline = false;
        }
        i += 1;
    }
    return in_fence or in_inline;
}

/// Find the next genuine `<tool_call>` tag starting at or after `from`, ignoring inline-code,
/// fenced code blocks, and quoted prose mentions like `` `<tool_call>` ``.
fn findRealToolCallTag(buf: []const u8, from: usize) ?usize {
    var cur = from;
    while (cur < buf.len) {
        const rel = std.mem.indexOf(u8, buf[cur..], "<tool_call>") orelse return null;
        const abs = cur + rel;
        const prev_ok = (abs == 0) or (buf[abs - 1] != '`' and buf[abs - 1] != '"' and buf[abs - 1] != '\'' and buf[abs - 1] != '\\');
        const after = abs + "<tool_call>".len;
        const next_ok = (after >= buf.len) or (buf[after] != '`' and buf[after] != '"' and buf[after] != '\'');
        if (prev_ok and next_ok and !isInsideMarkdownCode(buf, abs)) return abs;
        cur = after;
    }
    return null;
}

/// Reject malformed tool names caused by missing `>` (e.g. `B grep`, `B/src/build.zig\n</parameter`).
fn isValidToolName(name: []const u8) bool {
    if (name.len == 0 or name.len > 128) return false;
    for (name) |ch| {
        const ok = (ch >= 'a' and ch <= 'z') or
            (ch >= 'A' and ch <= 'Z') or
            (ch >= '0' and ch <= '9') or
            ch == '_' or ch == '-' or ch == '.' or ch == ':';
        if (!ok) return false;
    }
    return true;
}

/// Parses Qwen4 `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`
/// (and fallback JSON `<tool_call>{"name":...,"arguments":...}</tool_call>`) into OpenAI tool calls!
/// Safely rejects truncated `<tool_call>` blocks missing closing `</tool_call>` / `</parameter>`
/// instead of emitting half-parsed calls missing `content`.
pub fn parseQwen4ToolCalls(allocator: Allocator, raw: []const u8) !ParsedAssistantReply {
    var vis: std.ArrayList(u8) = .empty;
    errdefer vis.deinit(allocator);
    var calls: std.ArrayList(ParsedToolCall) = .empty;
    errdefer {
        for (calls.items) |*tc| tc.deinit(allocator);
        calls.deinit(allocator);
    }
    var truncated_tc = false;

    var pos: usize = 0;
    while (pos < raw.len) {
        const abs = findRealToolCallTag(raw, pos) orelse {
            try vis.appendSlice(allocator, raw[pos..]);
            break;
        };
        const body_start = abs + "<tool_call>".len;
        const end_rel = std.mem.indexOf(u8, raw[body_start..], "</tool_call>") orelse {
            const rem = std.mem.trim(u8, raw[body_start..], " \t\r\n");
            if (rem.len < 24 or std.mem.startsWith(u8, rem, "<function=") or std.mem.startsWith(u8, rem, "=") or std.mem.startsWith(u8, rem, "function=")) {
                try vis.appendSlice(allocator, raw[pos..abs]);
                truncated_tc = true;
                break;
            }
            try vis.appendSlice(allocator, raw[pos..body_start]);
            pos = body_start;
            continue;
        };
        try vis.appendSlice(allocator, raw[pos..abs]);
        const block = std.mem.trim(u8, raw[body_start .. body_start + end_rel], " \t\r\n");
        pos = @min(raw.len, body_start + end_rel + "</tool_call>".len);

        // Tolerate occasional Qwen4 sampling glitches where `<function` is dropped right after
        // `<tool_call>` (e.g. `<tool_call>=Bash>\n<parameter=...>...</function></tool_call>`).
        const name_start_opt: ?usize = if (std.mem.indexOf(u8, block, "<function=")) |fn_s|
            fn_s + "<function=".len
        else if (std.mem.startsWith(u8, block, "="))
            1
        else if (std.mem.startsWith(u8, block, "function="))
            "function=".len
        else
            null;

        if (name_start_opt) |name_start| {
            const name_end_rel = std.mem.indexOfScalar(u8, block[name_start..], '>') orelse continue;
            const fn_name = std.mem.trim(u8, block[name_start .. name_start + name_end_rel], " \t\r\n");
            if (!isValidToolName(fn_name)) continue;

            const params_region_start = name_start + name_end_rel + 1;
            const fn_end_rel = std.mem.indexOf(u8, block[params_region_start..], "</function>") orelse (block.len - params_region_start);
            const params_region = block[params_region_start .. params_region_start + fn_end_rel];

            var aw: Io.Writer.Allocating = .init(allocator);
            defer aw.deinit();
            const jw = &aw.writer;
            try jw.writeByte('{');
            var ppos: usize = 0;
            var first_param = true;
            while (ppos < params_region.len) {
                const ps_rel = std.mem.indexOf(u8, params_region[ppos..], "<parameter=") orelse break;
                const k_start = ppos + ps_rel + "<parameter=".len;
                const k_end_rel = std.mem.indexOfScalar(u8, params_region[k_start..], '>') orelse break;
                const pkey = std.mem.trim(u8, params_region[k_start .. k_start + k_end_rel], " \t\r\n");
                const v_start = k_start + k_end_rel + 1;
                const pe_rel = std.mem.indexOf(u8, params_region[v_start..], "</parameter>") orelse break;
                var pval = params_region[v_start .. v_start + pe_rel];
                // Strip the single template newline right after '>' and before '</parameter>'
                if (pval.len > 0 and pval[0] == '\r') pval = pval[1..];
                if (pval.len > 0 and pval[0] == '\n') pval = pval[1..];
                if (pval.len > 0 and pval[pval.len - 1] == '\n') pval = pval[0 .. pval.len - 1];
                if (pval.len > 0 and pval[pval.len - 1] == '\r') pval = pval[0 .. pval.len - 1];

                if (!first_param) try jw.writeByte(',');
                first_param = false;
                try writeJsonString(jw, pkey);
                try jw.writeByte(':');
                // Preserve valid JSON primitives/arrays/objects (except bare strings which aren't quoted)
                const vtrim = std.mem.trim(u8, pval, " \t\r\n");
                const maybe_json = vtrim.len > 0 and (vtrim[0] == '{' or vtrim[0] == '[' or
                    std.mem.eql(u8, vtrim, "true") or std.mem.eql(u8, vtrim, "false") or std.mem.eql(u8, vtrim, "null") or
                    (vtrim[0] == '-' or (vtrim[0] >= '0' and vtrim[0] <= '9')));
                var wrote_raw = false;
                if (maybe_json) {
                    if (std.json.parseFromSlice(std.json.Value, allocator, vtrim, .{})) |pv| {
                        pv.deinit();
                        try jw.writeAll(vtrim);
                        wrote_raw = true;
                    } else |_| {}
                }
                if (!wrote_raw) {
                    try writeJsonString(jw, pval);
                }
                ppos = v_start + pe_rel + "</parameter>".len;
            }
            try jw.writeByte('}');

            try calls.append(allocator, .{
                .name = try allocator.dupe(u8, fn_name),
                .arguments_json = try allocator.dupe(u8, aw.written()),
            });
        } else if (block.len > 0 and block[0] == '{') {
            // Fallback JSON format: {"name": "...", "arguments": {...}}
            if (std.json.parseFromSlice(std.json.Value, allocator, block, .{})) |pv| {
                defer pv.deinit();
                if (pv.value == .object) {
                    if (pv.value.object.get("name")) |nv| {
                        if (nv == .string and nv.string.len > 0) {
                            var aw: Io.Writer.Allocating = .init(allocator);
                            defer aw.deinit();
                            if (pv.value.object.get("arguments")) |av| {
                                if (av == .string) {
                                    try aw.writer.writeAll(av.string);
                                } else {
                                    try writeJsonValue(&aw.writer, av);
                                }
                            } else {
                                try aw.writer.writeAll("{}");
                            }
                            try calls.append(allocator, .{
                                .name = try allocator.dupe(u8, nv.string),
                                .arguments_json = try allocator.dupe(u8, aw.written()),
                            });
                        }
                    }
                }
            } else |_| {}
        }
    }

    return .{
        .visible_text = try vis.toOwnedSlice(allocator),
        .tool_calls = try calls.toOwnedSlice(allocator),
        .truncated_tool_call = truncated_tc,
    };
}

pub const TURBO_CALIB_TEXT =
    "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n" ++
    "<|im_start|>user\nWrite a Zig binary search, explain inclusion-exclusion for 1..1000 divisible by 3 or 5 not 15, " ++
    "compute 7^100 mod 13 using Fermat's Little Theorem, and summarize Apple Silicon Metal GPU optimization in Chinese.<|im_end|>\n" ++
    "<|im_start|>assistant\n<think></think>" ++
    "```zig\npub fn binarySearch(comptime T: type, items: []const T, target: T) ?usize {\n" ++
    "    var lo: usize = 0; var hi: usize = items.len;\n" ++
    "    while (lo < hi) { const mid = lo + (hi - lo) / 2; if (items[mid] == target) return mid; if (items[mid] < target) lo = mid + 1 else hi = mid; }\n" ++
    "    return null;\n}\n```\n" ++
    "```python\ndef solve(n: int) -> int:\n    return n // 3 + n // 5 - 2 * (n // 15)\n```\n" ++
    "Math: 100 = 12 * 8 + 4, 7^2 = 49 = 10 mod 13, 7^4 = 100 = 9 mod 13. Final answer: 401 and 9.\n" ++
    "中文说明：在 Apple M4 统一内存架构下，通过硬件 simdgroup_matrix 矩阵乘、热点专家常驻缓存与投机解码，可以大幅提升本地大模型推理吞吐与代码生成效率。<|im_end|>\n";

/// Detects degenerate verbatim token loops (e.g. a 4..64 token pattern repeating 4x consecutively),
/// preventing models from burning max_tokens in an infinite loop on dense SVG/HTML.
pub fn hasDegenerateRepeatLoop(tokens: []const u32) bool {
    const n = tokens.len;
    var period: usize = 4;
    while (period <= 64) : (period += 1) {
        if (n < period * 4) break;
        const tail = tokens[n - period .. n];
        if (std.mem.eql(u32, tail, tokens[n - period * 2 .. n - period]) and
            std.mem.eql(u32, tail, tokens[n - period * 3 .. n - period * 2]) and
            std.mem.eql(u32, tail, tokens[n - period * 4 .. n - period * 3]))
        {
            return true;
        }
    }
    return false;
}

/// UTF-8-safe head+tail truncation for oversized HTTP `role: "tool"` / `role: "user"` payloads (keeps 25% head + 75% tail
/// so time-series JSONs like CoinGecko `market_chart` preserve schema at the start and the most recent entries at the end!).
/// Guarantees `result.len <= target_bytes` whenever `text.len > target_bytes` and `target_bytes >= 64` so callers
/// iterating `m.content.len > floor` can NEVER spin on the same message due to marker length bloat.
fn headTailTruncateUtf8(allocator: Allocator, text: []const u8, target_bytes: usize) ![]u8 {
    if (text.len <= target_bytes or target_bytes < 64) return allocator.dupe(u8, text);
    const short_marker = "\n... [truncated] ...\n";
    // Compute exact marker first, then budget `keep_head + keep_tail <= target_bytes - marker.len`!
    const use_full_marker = target_bytes >= 256;
    const est_marker_len: usize = if (use_full_marker) 128 else short_marker.len;
    const budget = if (target_bytes > est_marker_len + 16) target_bytes - est_marker_len else 16;
    const keep_head_raw = budget / 4;
    const keep_tail_raw = budget - keep_head_raw;
    const keep_head = validUtf8PrefixLen(text[0..@min(keep_head_raw, text.len)]);
    var tail_start = text.len - @min(keep_tail_raw, text.len);
    // Advance tail_start to a valid UTF-8 leading byte (skip continuation bytes 10xxxxxx)
    while (tail_start < text.len and (text[tail_start] & 0xC0) == 0x80) : (tail_start += 1) {}
    if (tail_start <= keep_head) return allocator.dupe(u8, text);
    const dropped = tail_start - keep_head;
    if (use_full_marker) {
        const res = try std.fmt.allocPrint(
            allocator,
            "{s}\n... [truncated {d} middle bytes by AirMind server to fit context window; kept start + tail] ...\n{s}",
            .{ text[0..keep_head], dropped, text[tail_start..] },
        );
        if (res.len <= target_bytes) return res;
        allocator.free(res);
    }
    return std.fmt.allocPrint(
        allocator,
        "{s}{s}{s}",
        .{ text[0..keep_head], short_marker, text[tail_start..] },
    );
}

const FittedHttpPrompt = struct { prompt_str: []u8, prompt_ids: []u32, orig_tokens: usize };

/// Automatically shrink oversized `role: "tool"` (and if still needed, long `user`) messages in-place when an HTTP
/// request would otherwise fail with HTTP 400 `Prompt exceeds context window`.
fn fitHttpChatPromptToCtx(
    allocator: Allocator,
    tok: *const tokenizer.Tokenizer,
    msgs: []ChatMessage,
    tools_json: []const []const u8,
    no_think: bool,
    max_ctx: usize,
) !FittedHttpPrompt {
    return fitHttpChatPromptToCtxWithEffort(allocator, tok, msgs, tools_json, ReasoningEffort.fromNoThink(no_think), max_ctx);
}

fn fitHttpChatPromptToCtxWithHeader(
    allocator: Allocator,
    tok: *const tokenizer.Tokenizer,
    msgs: []ChatMessage,
    tools_json: []const []const u8,
    header_effort: ReasoningEffort,
    suffix_no_think: bool,
    max_ctx: usize,
) !FittedHttpPrompt {
    var prompt_str = try formatChatPromptWithHeaderAndSuffix(allocator, msgs, tools_json, header_effort, suffix_no_think);
    errdefer allocator.free(prompt_str);
    var prompt_ids = try tok.encode(allocator, prompt_str);
    errdefer allocator.free(prompt_ids);
    const orig_tokens = prompt_ids.len;

    const safe_limit: usize = if (max_ctx > 8192) max_ctx - 4096 else if (max_ctx > 512) max_ctx - 384 else max_ctx;
    if (prompt_ids.len <= safe_limit) {
        return .{ .prompt_str = prompt_str, .prompt_ids = prompt_ids, .orig_tokens = orig_tokens };
    }

    var pass: usize = 0;
    while (prompt_ids.len > safe_limit and pass < 256) : (pass += 1) {
        // CRITICAL FOR KV/GDN PREFIX CACHE (prevents 128K full-window cache avalanches!):
        // Strictly walk BACKWARDS from the newest tail messages FIRST so trimming the latest
        // oversized `tool` / `user` results keeps the existing 100K-118K prefix 100% cache-valid
        // instead of mutating an early Turn-5 file read and triggering a 3-minute 116K re-prefill!
        // Because `headTailTruncateUtf8` strictly guarantees `shrunk.len <= target_bytes`, each
        // message is shrunk at most ONCE per floor tier (1024 -> 512 -> 256 -> 64) and never stalls!
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        var floor_bytes: usize = 1024;

        // Tiered newest-to-oldest search:
        //   1. `tool` > 1024B   (preserves tail context while protecting early prefix)
        //   2. `tool` > 256B    (still only touches tool outputs)
        //   3. `tool`/`user` > 256B
        //   4. `tool`/`user`/older `assistant` > 64B (extreme >150K safety net: never 400!)
        const tiers = [_]struct { floor: usize, allow_user: bool, allow_asst: bool }{
            .{ .floor = 1024, .allow_user = false, .allow_asst = false },
            .{ .floor = 256, .allow_user = false, .allow_asst = false },
            .{ .floor = 256, .allow_user = true, .allow_asst = false },
            .{ .floor = 64, .allow_user = true, .allow_asst = true },
        };
        for (tiers) |tier| {
            var rev: usize = msgs.len;
            while (rev > 0) {
                rev -= 1;
                const m = msgs[rev];
                const is_tool = std.mem.eql(u8, m.role, "tool");
                const is_user = std.mem.eql(u8, m.role, "user");
                const is_asst = std.mem.eql(u8, m.role, "assistant");
                const eligible = is_tool or
                    (tier.allow_user and is_user) or
                    (tier.allow_asst and is_asst and rev + 2 < msgs.len);
                if (eligible and m.content.len > tier.floor) {
                    best_idx = rev;
                    best_len = m.content.len;
                    floor_bytes = tier.floor;
                    break;
                }
            }
            if (best_idx != null) break;
        }
        const bi = best_idx orelse break;
        const excess_tok = prompt_ids.len - safe_limit;
        // Estimate this message's token count proportionally: if shrinking this message alone can fit
        // the excess, keep as much of it as possible; otherwise drop it straight to `floor_bytes` in 1 pass!
        const est_msg_tok = @max(@as(usize, 1), (best_len * prompt_ids.len) / @max(@as(usize, 1), prompt_str.len));
        const target_bytes = if (est_msg_tok > excess_tok + 256)
            @max(floor_bytes, (best_len * (est_msg_tok - excess_tok)) / est_msg_tok)
        else
            floor_bytes;
        if (target_bytes >= msgs[bi].content.len) break;
        const shrunk = try headTailTruncateUtf8(allocator, msgs[bi].content, target_bytes);
        if (shrunk.len >= msgs[bi].content.len) {
            allocator.free(shrunk);
            break;
        }
        allocator.free(msgs[bi].content);
        msgs[bi].content = shrunk;

        allocator.free(prompt_str);
        allocator.free(prompt_ids);
        prompt_str = try formatChatPromptWithHeaderAndSuffix(allocator, msgs, tools_json, header_effort, suffix_no_think);
        prompt_ids = try tok.encode(allocator, prompt_str);
    }

    return .{ .prompt_str = prompt_str, .prompt_ids = prompt_ids, .orig_tokens = orig_tokens };
}

fn fitHttpChatPromptToCtxWithEffort(
    allocator: Allocator,
    tok: *const tokenizer.Tokenizer,
    msgs: []ChatMessage,
    tools_json: []const []const u8,
    effort: ReasoningEffort,
    max_ctx: usize,
) !FittedHttpPrompt {
    return fitHttpChatPromptToCtxWithHeader(allocator, tok, msgs, tools_json, effort, effort == .off, max_ctx);
}

/// Expand any historical `<|image_pad|>` tokens in `prompt_ids_ptr` using each message's recorded
/// `image_pad_count` so subsequent tool steps and follow-up turns match `Session.fed_tokens` 100%
/// without invalidating KV/GDN cache or forgetting previously encoded images!
fn expandHistoricalImagePads(
    allocator: Allocator,
    tok: *const tokenizer.Tokenizer,
    msgs: []const ChatMessage,
    prompt_ids_ptr: *[]u32,
    max_ctx: usize,
) !void {
    var counts: std.ArrayList(usize) = .empty;
    defer counts.deinit(allocator);
    var extra_total: usize = 0;
    for (msgs) |m| {
        if (std.mem.indexOf(u8, m.content, "<|image_pad|>") != null) {
            const cnt: usize = if (m.image_pad_count > 1) m.image_pad_count else 1;
            try counts.append(allocator, cnt);
            if (cnt > 1) extra_total += cnt - 1;
        }
    }
    if (extra_total == 0) return;
    const cur = prompt_ids_ptr.*;
    if (cur.len + extra_total >= max_ctx) return;

    const pad_toks = tok.encode(allocator, "<|image_pad|>") catch return;
    defer allocator.free(pad_toks);
    const img_pad_id: u32 = if (pad_toks.len == 1) pad_toks[0] else 248056;

    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, cur.len + extra_total);
    var occ: usize = 0;
    for (cur) |tid| {
        if (tid == img_pad_id and occ < counts.items.len) {
            const cnt = counts.items[occ];
            occ += 1;
            for (0..cnt) |_| out.appendAssumeCapacity(img_pad_id);
        } else {
            out.appendAssumeCapacity(tid);
        }
    }
    allocator.free(cur);
    prompt_ids_ptr.* = try out.toOwnedSlice(allocator);
}

fn promptRequestsBarChart(msgs: []const ChatMessage) bool {
    var i: usize = msgs.len;
    while (i > 0) {
        i -= 1;
        if (!std.mem.eql(u8, msgs[i].role, "user")) continue;
        const c = msgs[i].content;
        if (std.mem.indexOf(u8, c, "柱状图") != null or
            std.mem.indexOf(u8, c, "条形图") != null or
            std.mem.indexOf(u8, c, "柱形图") != null) return true;
        // Case-insensitive ASCII check for "bar chart" / "bar graph" / "column chart"
        const needles = [_][]const u8{ "bar chart", "bar graph", "column chart" };
        for (needles) |needle| {
            if (c.len >= needle.len) {
                for (0..c.len - needle.len + 1) |pos| {
                    if (std.ascii.eqlIgnoreCase(c[pos .. pos + needle.len], needle)) return true;
                }
            }
        }
        return false;
    }
    return false;
}

/// Returns true if an earlier turn in `prior_msgs` already called `plot_chart` with the same title
/// or identical arguments JSON (prevents accidental replay of Turn 1's chart on Turn 2!).
fn hasPriorPlotChart(prior_msgs: []const ChatMessage, title_opt: ?[]const u8, args_json: []const u8) bool {
    for (prior_msgs) |m| {
        if (!std.mem.eql(u8, m.role, "assistant")) continue;
        if (std.mem.indexOf(u8, m.content, "<function=plot_chart>") == null) continue;
        if (title_opt) |t| {
            if (t.len > 0 and std.mem.indexOf(u8, m.content, t) != null) return true;
        }
        if (args_json.len > 8 and std.mem.indexOf(u8, m.content, args_json) != null) return true;
    }
    return false;
}

/// Unified resident inference session with exact token-prefix KV/GDN state caching.
pub const Session = struct {
    const MAX_SNAP_SLOTS: usize = 8;

    const SnapSlot = struct {
        tokens: std.ArrayList(u32) = .empty,
        snap: if (builtin.os.tag == .macos) ?metal.MetalEngine.StateSnapshot else ?void = null,
        bytes: usize = 0,
        last_used: u64 = 0,

        fn clear(self: *SnapSlot, allocator: Allocator) void {
            self.tokens.clearRetainingCapacity();
            if (builtin.os.tag == .macos) {
                if (self.snap) |*sn| sn.deinit(allocator);
                self.snap = null;
            }
            self.bytes = 0;
            self.last_used = 0;
        }

        fn deinit(self: *SnapSlot, allocator: Allocator) void {
            self.clear(allocator);
            self.tokens.deinit(allocator);
        }
    };

    allocator: Allocator,
    tok: *const tokenizer.Tokenizer,
    cfg: qwen4.Config,
    max_ctx: usize,
    use_gpu: bool,
    cpu_weights: ?qwen4.Weights = null,
    cpu_state: ?qwen4.RunState = null,
    cpu_pool: ?*quant.ThreadPool = null,
    gpu_eng: if (builtin.os.tag == .macos) ?metal.MetalEngine else ?void = null,
    /// Exact sequence of tokens already fed into the engine (`fed_tokens.items.len == engine.pos`).
    fed_tokens: std.ArrayList(u32) = .empty,
    /// Multi-slot LRU pre-decode snapshot pool (up to 6 concurrent agents, e.g. Claude Code
    /// Main + 3-5 parallel Explore subagents) bounded by host RAM budget!
    enable_snapshots: bool = false,
    /// Model weight fingerprint for automatic disk-persisted HTTP system+tools prefix caching.
    model_fp: u64 = 0,
    /// Monotonic counter mixed with high-res clock nanoseconds to derive fresh per-turn random seeds when `params.seed == 0`.
    rng_nonce: u64 = 0,
    snap_slots: [MAX_SNAP_SLOTS]SnapSlot = @splat(.{}),
    snap_tick: u64 = 0,

    pub fn init(
        allocator: Allocator,
        model: *const gguf.GgufModel,
        tok: *const tokenizer.Tokenizer,
        cfg: qwen4.Config,
        max_ctx: usize,
        use_gpu: bool,
        n_threads: usize,
        enable_mtp: bool,
        cache_mb_override: usize,
        turbo_mode: bool,
    ) !Session {
        var s = Session{
            .allocator = allocator,
            .tok = tok,
            .cfg = cfg,
            .max_ctx = max_ctx,
            .use_gpu = use_gpu and (builtin.os.tag == .macos),
        };
        if (builtin.os.tag == .macos and s.use_gpu) {
            // Keep the 512-token small-context path. MetalEngine checks RAM and
            // the actual GPU working set before allowing more than 1024 tokens.
            const prefill_hint: usize = if (max_ctx >= 32768)
                @min(metal.PREFILL_CHUNK, max_ctx)
            else
                @min(@as(usize, 512), max_ctx);
            var eng = try metal.MetalEngine.init(allocator, model, cfg, max_ctx, enable_mtp, prefill_hint, cache_mb_override);
            errdefer eng.deinit();
            if (turbo_mode and eng.exp_cache != null) {
                eng.setTurboMode(true);
            }
            try eng.initMtpShortlist(tok);
            s.gpu_eng = eng;
        } else {
            s.cpu_weights = try qwen4.Weights.load(allocator, model, &s.cfg);
            s.cpu_state = try qwen4.RunState.init(allocator, s.cfg, max_ctx);
            s.cpu_pool = try quant.ThreadPool.init(allocator, n_threads);
        }
        return s;
    }

    pub fn isStreamingMode(self: *const Session) bool {
        if (builtin.os.tag == .macos) {
            if (self.gpu_eng) |*eng| return eng.exp_cache != null;
        }
        return false;
    }

    pub fn hasDFlash2(self: *const Session) bool {
        if (builtin.os.tag == .macos) {
            if (self.gpu_eng) |*eng| return eng.hasDFlash2();
        }
        return false;
    }

    pub fn tryLoadDFlash2(self: *Session, io: Io) void {
        if (builtin.os.tag == .macos) {
            if (self.gpu_eng) |*eng| {
                if (eng.exp_cache != null) return;
                if (dflash2.findDefaultModelPath(self.allocator)) |df_path| {
                    defer self.allocator.free(df_path);
                    eng.loadDFlash2(io, df_path) catch |err| {
                        std.debug.print("[airmind-dflash2] Failed to load {s}: {s}; falling back to blk.40 MTP\n", .{ df_path, @errorName(err) });
                    };
                }
            }
        }
    }

    fn snapPoolBudgetBytes() usize {
        const ram_gib = detectHostRamGib();
        if (ram_gib >= 64) return @as(usize, 8) * 1024 * 1024 * 1024; // 8 GiB on 64G+ Macs
        if (ram_gib >= 36) return @as(usize, 4) * 1024 * 1024 * 1024; // 4 GiB -> safely holds 256K main + parallel subagents on 48G Macs without swap
        if (ram_gib >= 24) return @as(usize, 1280) * 1024 * 1024; // 1.25 GiB -> 3-4 concurrent agents on 24-32G Macs
        return @as(usize, 256) * 1024 * 1024; // 256 MiB safe cap on 16G Macs
    }

    fn snapByteSize(snap: anytype) usize {
        if (builtin.os.tag != .macos) return 0;
        return snap.tok_history.len * @sizeOf(u32) +
            snap.ple_conv_hist.len +
            snap.gdn_conv_hist.len +
            snap.gdn_ssm_state.len +
            snap.kv_k.len +
            snap.kv_v.len +
            snap.mtp_kv_k.len +
            snap.mtp_kv_v.len +
            snap.mtp_h.len +
            snap.idx_k_raw.len +
            snap.idx_k_pooled.len;
    }

    /// Returns the longest in-RAM prefix match length (active `fed_tokens` or any `snap_slots` entry).
    fn bestInRamPrefixLen(self: *const Session, full_prompt_ids: []const u32) usize {
        var best: usize = 0;
        if (self.fed_tokens.items.len > 0 and
            self.fed_tokens.items.len < full_prompt_ids.len and
            std.mem.eql(u32, self.fed_tokens.items, full_prompt_ids[0..self.fed_tokens.items.len]))
        {
            best = self.fed_tokens.items.len;
        }
        if (self.findBestSnapSlot(full_prompt_ids)) |si| {
            best = @max(best, self.snap_slots[si].tokens.items.len);
        }
        return best;
    }

    /// Find the snapshot slot whose token sequence is the LONGEST strict prefix of `full_prompt_ids`.
    fn findBestSnapSlot(self: *const Session, full_prompt_ids: []const u32) ?usize {
        if (builtin.os.tag != .macos or !self.use_gpu) return null;
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        for (&self.snap_slots, 0..) |*sl, idx| {
            if (sl.snap == null) continue;
            const n = sl.tokens.items.len;
            if (n > best_len and n < full_prompt_ids.len and std.mem.eql(u32, sl.tokens.items, full_prompt_ids[0..n])) {
                best_len = n;
                best_idx = idx;
            }
        }
        return best_idx;
    }

    /// Save current GPU state (`self.fed_tokens`) into the multi-slot LRU snapshot pool:
    /// - If an existing slot is a prefix of `self.fed_tokens` (same agent advancing Turn N -> N+1),
    ///   replaces that exact slot in-place so 1 agent never consumes >1 slot!
    /// - Otherwise picks an empty slot or evicts the least-recently-used slot, enforcing RAM budget.
    fn saveCurrentToSnapPool(self: *Session) void {
        if (builtin.os.tag != .macos or !self.use_gpu or !self.enable_snapshots) return;
        const cur_toks = self.fed_tokens.items;
        if (cur_toks.len < 512) return;
        const eng = &(self.gpu_eng orelse return);

        // Skip if an identical or strictly longer snapshot for this exact branch already exists
        for (&self.snap_slots) |*sl| {
            if (sl.snap != null and sl.tokens.items.len >= cur_toks.len and
                std.mem.eql(u32, sl.tokens.items[0..cur_toks.len], cur_toks))
            {
                self.snap_tick +%= 1;
                sl.last_used = self.snap_tick;
                return;
            }
        }

        // 1. Prefer replacing the longest strict-prefix slot (same agent advancing!)
        var target: ?usize = null;
        var best_pref: usize = 0;
        for (&self.snap_slots, 0..) |*sl, idx| {
            if (sl.snap != null and sl.tokens.items.len > best_pref and sl.tokens.items.len < cur_toks.len and
                std.mem.eql(u32, sl.tokens.items, cur_toks[0..sl.tokens.items.len]))
            {
                best_pref = sl.tokens.items.len;
                target = idx;
            }
        }
        // 2. Otherwise pick an empty slot
        if (target == null) {
            for (&self.snap_slots, 0..) |*sl, idx| {
                if (sl.snap == null) {
                    target = idx;
                    break;
                }
            }
        }
        // 3. Otherwise evict the least-recently-used slot
        if (target == null) {
            var lru_idx: usize = 0;
            var lru_tick: u64 = std.math.maxInt(u64);
            for (&self.snap_slots, 0..) |*sl, idx| {
                if (sl.last_used < lru_tick) {
                    lru_tick = sl.last_used;
                    lru_idx = idx;
                }
            }
            target = lru_idx;
        }

        const ti = target.?;
        const new_snap = eng.saveSnapshot(self.allocator) catch return;
        const new_bytes = snapByteSize(&new_snap);
        self.snap_slots[ti].clear(self.allocator);
        self.snap_slots[ti].tokens.appendSlice(self.allocator, cur_toks) catch {
            var tmp = new_snap;
            tmp.deinit(self.allocator);
            return;
        };
        self.snap_slots[ti].snap = new_snap;
        self.snap_slots[ti].bytes = new_bytes;
        self.snap_tick +%= 1;
        self.snap_slots[ti].last_used = self.snap_tick;

        // Enforce host RAM budget by evicting oldest other slots when total exceeds budget
        const budget = snapPoolBudgetBytes();
        while (true) {
            var total_b: usize = 0;
            var lru_other: ?usize = null;
            var lru_t: u64 = std.math.maxInt(u64);
            for (&self.snap_slots, 0..) |*sl, idx| {
                if (sl.snap == null) continue;
                total_b += sl.bytes;
                if (idx != ti and sl.last_used < lru_t) {
                    lru_t = sl.last_used;
                    lru_other = idx;
                }
            }
            if (total_b <= budget) break;
            if (lru_other) |ev| {
                self.snap_slots[ev].clear(self.allocator);
            } else break;
        }
    }

    const YieldResult = struct {
        connected: bool = true,
        swap_ms: f64 = 0.0,
        waited_ns: u64 = 0,
    };

    /// Cooperatively checkpoint the active session's GPU + DFlash2 + `fed_tokens` state into
    /// temporary RAM, hand the GPU FIFO ticket to waiting concurrent sessions, and restore
    /// bit-exactly when our next slice arrives!
    /// Returns `connected = false` if the client SSE socket disconnected while waiting.
    fn yieldGpuSlice(self: *Session, io: Io, gpu_lock: *GpuLock, ping_writer: ?*Io.Writer) YieldResult {
        if (builtin.os.tag != .macos or !self.use_gpu) return .{};
        const eng = &(self.gpu_eng orelse return .{});
        // Skip temporary snapshot allocation in NVMe streaming mode or huge contexts on <=18 GiB Macs
        if (eng.exp_cache != null) return .{};
        if (detectHostRamGib() < 24 and self.fed_tokens.items.len > 8192) return .{};

        const t_save0 = Io.Clock.awake.now(io);
        var eng_snap = eng.saveSnapshot(self.allocator) catch return .{};
        defer eng_snap.deinit(self.allocator);
        var df_snap = eng.saveDFlash2Snapshot(self.allocator) catch null;
        defer if (df_snap) |*ds| ds.deinit(self.allocator);
        const saved_fed = self.allocator.dupe(u32, self.fed_tokens.items) catch return .{};
        defer self.allocator.free(saved_fed);
        const saved_embed = eng.embed_override;
        eng.clearEmbeddingOverride();
        const t_save1 = Io.Clock.awake.now(io);

        const t_wait0 = Io.Clock.awake.now(io);
        const still_connected = gpu_lock.yieldSlice(ping_writer);
        const t_wait1 = Io.Clock.awake.now(io);

        if (!still_connected) {
            return .{
                .connected = false,
                .swap_ms = 0.0,
                .waited_ns = @intCast(@max(@as(i96, 0), t_wait0.durationTo(t_wait1).nanoseconds)),
            };
        }

        const t_rest0 = Io.Clock.awake.now(io);
        eng.restoreSnapshot(&eng_snap);
        if (df_snap) |*ds| eng.restoreDFlash2Snapshot(ds);
        eng.embed_override = saved_embed;
        self.fed_tokens.clearRetainingCapacity();
        self.fed_tokens.appendSlice(self.allocator, saved_fed) catch {};
        const t_rest1 = Io.Clock.awake.now(io);

        const save_ns = @max(@as(i96, 0), t_save0.durationTo(t_save1).nanoseconds);
        const rest_ns = @max(@as(i96, 0), t_rest0.durationTo(t_rest1).nanoseconds);
        const wait_ns = @max(@as(i96, 0), t_wait0.durationTo(t_wait1).nanoseconds);
        return .{
            .connected = true,
            .swap_ms = @as(f64, @floatFromInt(save_ns + rest_ns)) / 1e6,
            .waited_ns = @intCast(wait_ns),
        };
    }

    pub fn deinit(self: *Session) void {
        self.fed_tokens.deinit(self.allocator);
        for (&self.snap_slots) |*sl| sl.deinit(self.allocator);
        if (builtin.os.tag == .macos) {
            if (self.gpu_eng) |*g| g.deinit();
        }
        if (self.cpu_pool) |p| p.deinit();
        if (self.cpu_state) |*st| st.deinit();
        if (self.cpu_weights) |*w| w.deinit();
    }

    pub fn reset(self: *Session) void {
        self.fed_tokens.clearRetainingCapacity();
        if (builtin.os.tag == .macos) {
            if (self.gpu_eng) |*g| g.reset();
        }
        if (self.cpu_state) |*st| st.reset();
    }

    pub fn currentPos(self: *const Session) usize {
        return self.fed_tokens.items.len;
    }

    /// Runs a 1-token warmup forward pass and resets state so macOS Metal wires the
    /// weight pages into the GPU IOMMU table once at boot (making Request #1 instant!).
    /// Extract the byte length of ALL leading static `system`+`<tools>` blocks in a ChatML prompt
    /// (stopping cleanly before `<fx-turn-context>`, `<env>`, or the first `<|im_start|>user\n`).
    pub fn findStaticSystemPrefixEnd(prompt_str: []const u8) ?usize {
        if (!std.mem.startsWith(u8, prompt_str, "<|im_start|>system\n")) return null;
        const user_pos = std.mem.indexOf(u8, prompt_str, "<|im_start|>user\n") orelse return null;
        const sys_region = prompt_str[0..user_pos];
        // Stop cleanly right before dynamic per-session context blocks (`fx` `<fx-turn-context>` or Claude Code `<env>`)
        // so the static multi-thousand-token system+tools block hits 100% across restarts, working directories, and dates!
        if (std.mem.indexOf(u8, sys_region, "<fx-turn-context>")) |dyn_pos| {
            return dyn_pos;
        }
        if (std.mem.indexOf(u8, sys_region, "<env>")) |dyn_pos| {
            return dyn_pos;
        }
        return user_pos;
    }

    /// Extract the L2 project/session prefix boundary: extends past `<env>` and any leading `<system-reminder>...</system-reminder>`
    /// blocks at the start of the first `user` turn (so repeat cold-start "hello" in the same repo skips ALL ~9,900 setup tokens!).
    pub fn findExtendedSystemPrefixEnd(prompt_str: []const u8) ?usize {
        if (!std.mem.startsWith(u8, prompt_str, "<|im_start|>system\n")) return null;
        const user_tag = "<|im_start|>user\n";
        const user_pos = std.mem.indexOf(u8, prompt_str, user_tag) orelse return null;
        var pos = user_pos + user_tag.len;
        const user_end = std.mem.indexOfPos(u8, prompt_str, pos, "<|im_end|>") orelse prompt_str.len;
        var last_rem_end: ?usize = null;
        while (pos < user_end) {
            // Skip whitespace/newlines between leading <system-reminder> blocks
            while (pos < user_end and (prompt_str[pos] == ' ' or prompt_str[pos] == '\n' or prompt_str[pos] == '\r' or prompt_str[pos] == '\t')) : (pos += 1) {}
            if (pos >= user_end) break;
            if (std.mem.startsWith(u8, prompt_str[pos..user_end], "<system-reminder>")) {
                const close_tag = "</system-reminder>";
                if (std.mem.indexOfPos(u8, prompt_str[0..user_end], pos, close_tag)) |ce| {
                    pos = ce + close_tag.len;
                    last_rem_end = pos;
                    continue;
                }
            }
            break;
        }
        // Only extend past `user_pos` if there was an actual leading `<system-reminder>` block
        // AND real user text follows it (never cache the user's own prompt message!).
        if (last_rem_end) |re| {
            var rem_after = re;
            while (rem_after < user_end and (prompt_str[rem_after] == ' ' or prompt_str[rem_after] == '\n' or prompt_str[rem_after] == '\r' or prompt_str[rem_after] == '\t')) : (rem_after += 1) {}
            if (rem_after < user_end) return re;
        }
        return user_pos;
    }

    fn computePrefixCacheKey(self: *const Session, prefix_ids: []const u32, model_fp: u64) u64 {
        var hasher = std.hash.Wyhash.init(model_fp);
        hasher.update(std.mem.asBytes(&self.cfg.n_layer));
        hasher.update(std.mem.asBytes(&self.cfg.n_embd));
        const has_mtp_flag: u8 = if (builtin.os.tag == .macos and self.use_gpu and self.gpu_eng.?.mtp != null) 1 else 0;
        hasher.update(&.{has_mtp_flag});
        hasher.update(std.mem.sliceAsBytes(prefix_ids));
        return hasher.final();
    }

    fn tryRestorePrefixFromDisk(self: *Session, io: Io, prefix_ids: []const u32, model_fp: u64) !bool {
        if (builtin.os.tag != .macos or !self.use_gpu) return false;
        if (prefix_ids.len == 0 or prefix_ids.len + 16 >= self.max_ctx) return false;
        const fp = self.computePrefixCacheKey(prefix_ids, model_fp);
        var path_buf: [128]u8 = undefined;
        const cache_path = try std.fmt.bufPrint(&path_buf, "/tmp/airmind_prefix_{x:0>16}.zqs", .{fp});
        const eng = &self.gpu_eng.?;
        const mtp_active = (eng.mtp != null);
        if (try metal.MetalEngine.StateSnapshot.readFromFile(self.allocator, io, cache_path, fp, self.max_ctx)) |snap_val| {
            var snap = snap_val;
            defer snap.deinit(self.allocator);
            const mtp_ok = !mtp_active or (snap.mtp_kv_k.len > 0 and snap.mtp_h.len > 0);
            if (mtp_ok and snap.tok_history.len == prefix_ids.len and std.mem.eql(u32, snap.tok_history, prefix_ids)) {
                eng.restoreSnapshot(&snap);
                self.fed_tokens.clearRetainingCapacity();
                try self.fed_tokens.appendSlice(self.allocator, prefix_ids);
                return true;
            }
        }
        return false;
    }

    fn prefillAndSavePrefixDelta(self: *Session, io: Io, prefix_ids: []const u32, model_fp: u64) !void {
        if (builtin.os.tag != .macos or !self.use_gpu) return;
        const eng = &self.gpu_eng.?;
        const mtp_active = (eng.mtp != null);
        const start_off: usize = if (self.fed_tokens.items.len <= prefix_ids.len and
            std.mem.eql(u32, self.fed_tokens.items, prefix_ids[0..self.fed_tokens.items.len]))
            self.fed_tokens.items.len
        else blk_rst: {
            self.reset();
            break :blk_rst 0;
        };

        const tail = prefix_ids[start_off..];
        var p_off: usize = 0;
        while (p_off < tail.len) {
            const chunk = eng.nextPrefillChunk(tail.len - p_off);
            const abs_off = start_off + p_off;
            if (chunk == 1) {
                _ = try eng.forwardToken(tail[p_off], false, false);
                if (mtp_active) {
                    if (abs_off > 0) _ = eng.mtpFeedKv(tail[p_off], 0, abs_off - 1);
                    eng.saveTrunkH(0);
                }
            } else if (chunk <= metal.MAX_BATCH) {
                _ = try eng.forwardBatch(tail[p_off .. p_off + chunk], .none);
                if (mtp_active) _ = eng.mtpFeedKvBatch(tail[p_off .. p_off + chunk], abs_off);
                eng.commitBatch(chunk);
                if (eng.hasDFlash2()) eng.commitDFlash2Taps(chunk, abs_off);
            } else {
                const rem_after = tail.len - (p_off + chunk);
                _ = try eng.forwardPrefillChunkOpt(tail[p_off .. p_off + chunk], false, rem_after < 2048);
                if (mtp_active) _ = eng.mtpFeedKvBatch(tail[p_off .. p_off + chunk], abs_off);
            }
            try self.fed_tokens.appendSlice(self.allocator, tail[p_off .. p_off + chunk]);
            p_off += chunk;
        }

        const fp = self.computePrefixCacheKey(prefix_ids, model_fp);
        var path_buf: [128]u8 = undefined;
        const cache_path = try std.fmt.bufPrint(&path_buf, "/tmp/airmind_prefix_{x:0>16}.zqs", .{fp});
        if (eng.saveSnapshot(self.allocator)) |snap_val| {
            var snap = snap_val;
            defer snap.deinit(self.allocator);
            snap.writeToFile(io, cache_path, fp) catch {};
        } else |_| {}
    }

    /// Ensure a static system+tools prefix is loaded into GPU KV/GDN cache (restoring from disk in ~50 ms if cached,
    /// or prefilling + persisting to `/tmp/airmind_prefix_<hash>.zqs` on the very first miss).
    /// Supports 2-tier caching:
    ///   - L1 (cross-repo static tools+system before `<env>`): ~8,600 tok, shared across all dirs/dates
    ///   - L2 (repo-level prefix including `<env>` + leading `<system-reminder>`): ~9,900 tok, makes cold-start "hello" instant!
    pub fn ensureServePrefixCached(self: *Session, io: Io, prompt_str: []const u8, full_prompt_ids: []const u32) !bool {
        if (builtin.os.tag != .macos or !self.use_gpu or self.model_fp == 0) return false;
        const cut_l1 = findStaticSystemPrefixEnd(prompt_str) orelse return false;
        if (cut_l1 < 1024) return false; // only worth disk-caching substantial system+tool prompts (~500+ tok)

        const l1_ids = try self.tok.encode(self.allocator, prompt_str[0..cut_l1]);
        defer self.allocator.free(l1_ids);
        // Normal static system+tools prefixes are 1K-12K tok. Never run un-pinged blocking disk prefill
        // on abnormal dynamic >16K system blocks (e.g. 31K auto-mode classifier payloads) which would
        // block 50s without SSE heartbeats and cause client WriteFailed timeouts!
        if (l1_ids.len < 512 or l1_ids.len > 16384 or l1_ids.len + 16 >= self.max_ctx) return false;
        if (full_prompt_ids.len <= l1_ids.len or !std.mem.eql(u32, full_prompt_ids[0..l1_ids.len], l1_ids)) return false;

        // Optional L2 extended prefix (covers `<env>` + leading `<system-reminder>` blocks when >= 64 extra tokens)
        var l2_ids_opt: ?[]u32 = null;
        defer if (l2_ids_opt) |buf| self.allocator.free(buf);
        if (findExtendedSystemPrefixEnd(prompt_str)) |cut_l2| {
            if (cut_l2 > cut_l1 + 128) {
                const cand = try self.tok.encode(self.allocator, prompt_str[0..cut_l2]);
                if (cand.len >= l1_ids.len + 64 and
                    cand.len <= 16384 and
                    cand.len + 16 < self.max_ctx and
                    full_prompt_ids.len > cand.len and
                    std.mem.eql(u32, full_prompt_ids[0..cand.len], cand))
                {
                    l2_ids_opt = cand;
                } else {
                    self.allocator.free(cand);
                }
            }
        }
        const target_len = if (l2_ids_opt) |l2| l2.len else l1_ids.len;

        // Skip disk restore if `Session.generate` will reuse an in-RAM slot at least as long as `target_len`!
        const active_will_reuse = (self.fed_tokens.items.len >= target_len) and
            (self.fed_tokens.items.len < full_prompt_ids.len) and
            std.mem.eql(u32, self.fed_tokens.items, full_prompt_ids[0..self.fed_tokens.items.len]);
        if (active_will_reuse) return false;

        if (self.findBestSnapSlot(full_prompt_ids)) |si| {
            if (self.snap_slots[si].tokens.items.len >= target_len) return false;
        }

        // NOTE: Do NOT call `saveCurrentToSnapPool()` here! The current conversation's guaranteed-exact
        // pre-decode checkpoint was ALREADY saved right after prefill in `Session.generate`. Saving the
        // post-decode `fed_tokens` here would overwrite that exact checkpoint with raw `<tool_call>` bytes
        // that won't match after Claude Code re-serializes `tool_use` JSON on the next turn!

        const t0 = Io.Clock.awake.now(io);
        // Fast path 1: try restoring L2 (full repo+reminder prefix) directly from disk in ~60ms!
        if (l2_ids_opt) |l2_ids| {
            if (try self.tryRestorePrefixFromDisk(io, l2_ids, self.model_fp)) {
                const dt_ms = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
                std.debug.print("[airmind-serve] Restored {d} L2 repo+system tokens from disk cache in {d:.0}ms!\n", .{ l2_ids.len, dt_ms });
                return true;
            }
        }

        // Fast path 2: try restoring L1 (cross-repo static tools+system) from disk, else compute & save L1!
        const l1_from_disk = try self.tryRestorePrefixFromDisk(io, l1_ids, self.model_fp);
        if (l1_from_disk) {
            const dt_ms = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
            std.debug.print("[airmind-serve] Restored {d} static system+tool tokens from disk cache in {d:.0}ms!\n", .{ l1_ids.len, dt_ms });
        } else {
            try self.prefillAndSavePrefixDelta(io, l1_ids, self.model_fp);
            const dt_ms = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
            std.debug.print("[airmind-serve] Saved {d} static system+tool tokens to disk cache ({d:.1}s) for instant future cold starts.\n", .{ l1_ids.len, dt_ms / 1000.0 });
        }

        // Incrementally extend L1 -> L2 (~1-2s once per repo state) and persist L2 for instant future cold starts!
        if (l2_ids_opt) |l2_ids| {
            const t_l2 = Io.Clock.awake.now(io);
            try self.prefillAndSavePrefixDelta(io, l2_ids, self.model_fp);
            const dt_l2 = @as(f64, @floatFromInt(t_l2.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
            std.debug.print("[airmind-serve] Saved {d} L2 repo+system tokens (+{d} tok in {d:.1}s) to disk cache.\n", .{
                l2_ids.len, l2_ids.len - l1_ids.len, dt_l2 / 1000.0,
            });
        }
        return l1_from_disk;
    }

    /// Pre-fills a static prefix (e.g. Agent system prompt + tool schemas) into KV/GDN cache at startup
    /// so the user's very first message gets an instant cache hit!
    /// Uses an automatic disk snapshot cache under `/tmp/airmind_prefix_<fp>.zqs` (~85 MiB) so repeat
    /// launches restore all 1,100+ tokens in ~40 ms instead of re-prefilling for 8-16 seconds!
    pub fn prefillPrefix(self: *Session, io: Io, prefix_ids: []const u32, model_fp: u64, show_progress: bool) !bool {
        if (prefix_ids.len == 0 or prefix_ids.len + 16 >= self.max_ctx) return false;
        self.reset();
        const t0 = Io.Clock.awake.now(io);

        // Compute exact 64-bit cache key over (model_fp, cfg dims, mtp flag, prefix_ids)
        var hasher = std.hash.Wyhash.init(model_fp);
        hasher.update(std.mem.asBytes(&self.cfg.n_layer));
        hasher.update(std.mem.asBytes(&self.cfg.n_embd));
        const has_mtp_flag: u8 = if (builtin.os.tag == .macos and self.use_gpu and self.gpu_eng.?.mtp != null) 1 else 0;
        hasher.update(&.{has_mtp_flag});
        hasher.update(std.mem.sliceAsBytes(prefix_ids));
        const fp = hasher.final();

        var path_buf: [128]u8 = undefined;
        const cache_path = try std.fmt.bufPrint(&path_buf, "/tmp/airmind_prefix_{x:0>16}.zqs", .{fp});

        if (builtin.os.tag == .macos and self.use_gpu) {
            const eng = &self.gpu_eng.?;
            const mtp_active = (eng.mtp != null);

            // Fast path: restore pre-warmed KV+GDN(+MTP) snapshot from disk (~15-50 ms!)
            if (try metal.MetalEngine.StateSnapshot.readFromFile(self.allocator, io, cache_path, fp, self.max_ctx)) |snap_val| {
                var snap = snap_val;
                defer snap.deinit(self.allocator);
                const mtp_ok = !mtp_active or (snap.mtp_kv_k.len > 0 and snap.mtp_h.len > 0);
                if (mtp_ok and snap.tok_history.len == prefix_ids.len and std.mem.eql(u32, snap.tok_history, prefix_ids)) {
                    eng.restoreSnapshot(&snap);
                    self.fed_tokens.clearRetainingCapacity();
                    try self.fed_tokens.appendSlice(self.allocator, prefix_ids);
                    return true;
                }
            }

            var p_off: usize = 0;
            while (p_off < prefix_ids.len) {
                if (show_progress) printProgressBar("Warming up agent cache", p_off, prefix_ids.len, t0, io);
                const chunk = eng.nextPrefillChunk(prefix_ids.len - p_off);
                if (chunk == 1) {
                    _ = try eng.forwardToken(prefix_ids[p_off], false, false);
                    if (mtp_active) {
                        if (p_off > 0) _ = eng.mtpFeedKv(prefix_ids[p_off], 0, p_off - 1);
                        eng.saveTrunkH(0);
                    }
                } else if (chunk <= metal.MAX_BATCH) {
                    _ = try eng.forwardBatch(prefix_ids[p_off .. p_off + chunk], .none);
                    if (mtp_active) _ = eng.mtpFeedKvBatch(prefix_ids[p_off .. p_off + chunk], p_off);
                    eng.commitBatch(chunk);
                    if (eng.hasDFlash2()) eng.commitDFlash2Taps(chunk, p_off);
                } else {
                    const rem_after = prefix_ids.len - (p_off + chunk);
                    _ = try eng.forwardPrefillChunkOpt(prefix_ids[p_off .. p_off + chunk], false, rem_after < 2048);
                    if (mtp_active) _ = eng.mtpFeedKvBatch(prefix_ids[p_off .. p_off + chunk], p_off);
                }
                try self.fed_tokens.appendSlice(self.allocator, prefix_ids[p_off .. p_off + chunk]);
                p_off += chunk;
            }
            if (show_progress) {
                printProgressBar("Warming up agent cache", prefix_ids.len, prefix_ids.len, t0, io);
                std.debug.print("\n", .{});
            }

            // Persist snapshot to disk for instant ~40ms future launches!
            if (eng.saveSnapshot(self.allocator)) |snap_val| {
                var snap = snap_val;
                defer snap.deinit(self.allocator);
                snap.writeToFile(io, cache_path, fp) catch {};
            } else |_| {}
            return false;
        } else {
            const weights = &self.cpu_weights.?;
            const state = &self.cpu_state.?;
            const pool = self.cpu_pool.?;
            for (prefix_ids, 0..) |tid, idx| {
                if (show_progress and (idx % 32 == 0)) printProgressBar("Warming up agent cache", idx, prefix_ids.len, t0, io);
                _ = try qwen4.forwardToken(weights, state, pool, tid, false);
                try self.fed_tokens.append(self.allocator, tid);
            }
            if (show_progress) {
                printProgressBar("Warming up agent cache", prefix_ids.len, prefix_ids.len, t0, io);
                std.debug.print("\n", .{});
            }
            return false;
        }
    }

    fn printProgressBar(label: []const u8, done: usize, total: usize, t0: Io.Timestamp, io: Io) void {
        const pct: usize = if (total > 0) @min(@as(usize, 100), (done * 100) / total) else 100;
        const bar_w: usize = 20;
        const filled: usize = (pct * bar_w) / 100;
        var bar_buf: [bar_w * 3]u8 = undefined;
        var pos: usize = 0;
        for (0..bar_w) |i| {
            const ch: []const u8 = if (i < filled) "█" else "░";
            @memcpy(bar_buf[pos .. pos + 3], ch);
            pos += 3;
        }
        const elapsed_s = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
        std.debug.print("\r\x1b[2m[airmind] {s}: [{s}] {d:3}% ({d}/{d} tok, {d:.1}s)\x1b[0m\x1b[K", .{
            label, bar_buf[0..pos], pct, done, total, elapsed_s,
        });
    }

    pub fn warmup(self: *Session) !void {
        if (builtin.os.tag == .macos) {
            if (self.gpu_eng) |*g| {
                _ = try g.forwardToken(0, true, true);
                g.reset();
            }
        }
        self.fed_tokens.clearRetainingCapacity();
    }

    /// Generate completion for `full_prompt_ids`, automatically reusing cached prefix state
    /// when `self.fed_tokens` is a strict prefix of `full_prompt_ids`!
    /// Invokes `onChunk(ctx, utf8_bytes)` for each valid UTF-8 piece as it is generated.
    pub fn generate(
        self: *Session,
        io: Io,
        full_prompt_ids: []const u32,
        params: GenParams,
        cb_ctx: anytype,
        comptime onChunk: fn (@TypeOf(cb_ctx), []const u8) anyerror!void,
    ) !GenStats {
        if (full_prompt_ids.len == 0) return error.EmptyPrompt;
        if (full_prompt_ids.len >= self.max_ctx) return error.ContextFull;

        var stats = GenStats{
            .prompt_tokens = full_prompt_ids.len,
        };

        // Check if our current engine state is an exact strict prefix of full_prompt_ids.
        // Because GDN recurrent state cannot rewind to an arbitrary earlier prefix without replay,
        // we reuse state iff ALL of `self.fed_tokens` match the prefix of `full_prompt_ids`
        // AND there is at least 1 new prompt token to feed (so we obtain logits for the last prompt token).
        const can_reuse = (self.fed_tokens.items.len > 0) and
            (self.fed_tokens.items.len < full_prompt_ids.len) and
            std.mem.eql(u32, self.fed_tokens.items, full_prompt_ids[0..self.fed_tokens.items.len]);

        if (!can_reuse) {
            if (self.enable_snapshots and builtin.os.tag == .macos and self.use_gpu) {
                const eng = &self.gpu_eng.?;
                if (self.findBestSnapSlot(full_prompt_ids)) |si| {
                    // Restore directly from the matching agent's pre-decode checkpoint slot without
                    // overwriting any other agent's pre-decode checkpoint with fragile post-decode bytes!
                    if (self.snap_slots[si].snap) |*sn| {
                        eng.restoreSnapshot(sn);
                        self.fed_tokens.clearRetainingCapacity();
                        try self.fed_tokens.appendSlice(self.allocator, self.snap_slots[si].tokens.items);
                        self.snap_tick +%= 1;
                        self.snap_slots[si].last_used = self.snap_tick;
                    } else {
                        self.reset();
                    }
                } else {
                    self.reset();
                }
            } else {
                self.reset();
            }
        }
        const start_idx = self.fed_tokens.items.len;
        stats.cached_tokens = start_idx;
        const new_prompt = full_prompt_ids[start_idx..];
        stats.prefill_tokens = new_prompt.len;

        const max_gen = @min(params.max_tokens, self.max_ctx - full_prompt_ids.len);
        if (max_gen == 0) {
            stats.finish_reason = "length";
            return stats;
        }

        const eff_seed: u64 = if (params.seed != 0) params.seed else blk_seed: {
            self.rng_nonce +%= 1;
            const ns: u64 = @bitCast(@as(i64, @truncate(Io.Clock.awake.now(io).nanoseconds)));
            var z: u64 = ns ^ (self.rng_nonce *% 0x9e3779b97f4a7c15) ^ @as(u64, @intFromPtr(self));
            z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
            z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
            z = z ^ (z >> 31);
            break :blk_seed if (z == 0) 1 else z;
        };
        var samp = sampler.Sampler.init(.{
            .temperature = params.temperature,
            .top_k = params.top_k,
            .top_p = params.top_p,
            .min_p = params.min_p,
            .repeat_penalty = params.repeat_penalty,
            .presence_penalty = params.presence_penalty,
            .repeat_last_n = params.repeat_last_n,
            .seed = eff_seed,
        });
        const greedy = samp.isPureGreedy();

        // Detect bounded thinking (`--think-budget <N>`) when prompt ends with `<think>`
        var think_close_id: ?u32 = null;
        var in_think_budget = false;
        if (params.think_budget > 0) {
            const open_ids = try self.tok.encode(self.allocator, "<think>");
            defer self.allocator.free(open_ids);
            const close_ids = try self.tok.encode(self.allocator, "</think>");
            defer self.allocator.free(close_ids);
            if (open_ids.len == 1 and close_ids.len == 1 and
                full_prompt_ids.len > 0 and full_prompt_ids[full_prompt_ids.len - 1] == open_ids[0])
            {
                think_close_id = close_ids[0];
                in_think_budget = true;
            }
        }

        var gen_tokens: std.ArrayList(u32) = .empty;
        defer gen_tokens.deinit(self.allocator);

        // UTF-8 staging buffer + rolling tail buffer for stop-sequence matching
        var utf8_pending: std.ArrayList(u8) = .empty;
        defer utf8_pending.deinit(self.allocator);
        var tok_bytes: std.ArrayList(u8) = .empty;
        defer tok_bytes.deinit(self.allocator);
        var generated_text: std.ArrayList(u8) = .empty;
        defer generated_text.deinit(self.allocator);

        const max_stop_len = blk: {
            var m: usize = 0;
            for (params.stop_seqs) |sq| m = @max(m, sq.len);
            break :blk m;
        };

        var emitted_len: usize = 0;

        if (builtin.os.tag == .macos and self.use_gpu) {
            const eng = &self.gpu_eng.?;
            const t0 = Io.Clock.awake.now(io);
            var first_next_id: u32 = 0;
            var last_logits: []const f32 = &.{};
            var gpu_prefill_s: f64 = 0.0;

            // Native blk.40 MTP works for BOTH greedy (temp=0) AND sampling (temp>0 via exact Leviathan verification)!
            const use_mtp = params.use_spec and params.mtp_k > 0 and eng.mtp != null;
            const use_dflash = params.use_spec and eng.hasDFlash2();
            var dflash_al_ema: f32 = 4.5;
            const show_pre_prog = params.show_progress and new_prompt.len > 64;
            const log_serve_pre = self.enable_snapshots and new_prompt.len >= 4096;
            // For ANY multi-turn growth >= 1024 tok (no gap between 1024 and 4096!), save a shared
            // penultimate checkpoint strictly 512 tokens before the end (ahead of any 140-450 tok
            // trailing spinner/reminder/fork suffix). Smaller <1024 tok turns never clobber >=4K slots!
            const save_penultimate_snap = self.enable_snapshots and new_prompt.len >= 1024;
            var saved_penultimate = false;
            if (log_serve_pre) {
                std.debug.print("[airmind-serve] Prefilling {d} new tok (cached={d}, total={d}/{d})...\n", .{ new_prompt.len, start_idx, full_prompt_ids.len, self.max_ctx });
            }
            var next_pre_log: usize = 8192;
            const base_max_chunk = if (new_prompt.len <= 8) metal.MAX_BATCH else eng.maxPrefillChunk();
            const mtl_tmode: metal.ThermalMode = switch (params.thermal_mode) {
                .auto => .auto,
                .max => .max,
            };
            var p_off: usize = 0;
            while (p_off < new_prompt.len) {
                if (params.check_interrupt and isReplInterrupted()) {
                    if (show_pre_prog) std.debug.print("\r\x1b[K", .{});
                    stats.finish_reason = "interrupted";
                    return stats;
                }
                const ts_now = metal.thermalState();
                if (ts_now > stats.peak_thermal_state) stats.peak_thermal_state = ts_now;
                const pre_pace = metal.computeThermalPacing(mtl_tmode, ts_now, metal.isLowPowerMode());
                const max_chunk = if (base_max_chunk <= metal.MAX_BATCH) base_max_chunk else @min(base_max_chunk, pre_pace.prefill_chunk_cap);
                if (show_pre_prog) printProgressBar("Reading context", p_off, new_prompt.len, t0, io);
                const rem_all = new_prompt.len - p_off;
                // On large prefills (>= 4096 new tok), split cleanly so a shared penultimate checkpoint lands
                // ~512 tokens before the end (strictly ahead of any trailing 140-400 tok spinner/fork suffix!).
                var chunk = @min(max_chunk, rem_all);
                if (save_penultimate_snap and !saved_penultimate and rem_all > 512 and rem_all - chunk < 512) {
                    chunk = rem_all - 512;
                }
                const is_last = (p_off + chunk == new_prompt.len);
                const abs_off = start_idx + p_off;
                const pre_gpu_before = gpu_prefill_s;
                if (chunk == 1) {
                    const st = try eng.forwardToken(new_prompt[p_off], is_last, is_last and greedy);
                    gpu_prefill_s += st.gpu_seconds;
                    if (use_mtp) {
                        if (abs_off > 0) gpu_prefill_s += eng.mtpFeedKv(new_prompt[p_off], 0, abs_off - 1);
                        eng.saveTrunkH(0);
                    } else if (is_last) {
                        eng.saveTrunkH(0);
                    }
                    if (is_last) {
                        first_next_id = st.argmax_id;
                        last_logits = st.logits;
                    }
                } else if (chunk <= metal.MAX_BATCH) {
                    const br = try eng.forwardBatch(new_prompt[p_off .. p_off + chunk], if (is_last) .last_only else .none);
                    gpu_prefill_s += br.gpu_seconds;
                    if (use_mtp) {
                        gpu_prefill_s += eng.mtpFeedKvBatch(new_prompt[p_off .. p_off + chunk], abs_off);
                    } else if (is_last) {
                        eng.saveTrunkH(chunk - 1);
                    }
                    if (is_last) {
                        first_next_id = br.argmax_ids[chunk - 1];
                        const lp: [*]const f32 = @ptrCast(@alignCast(eng.logitsPtr()));
                        last_logits = lp[0..self.cfg.n_vocab];
                    }
                    eng.commitBatch(chunk);
                    if (use_dflash) eng.commitDFlash2Taps(chunk, abs_off);
                } else {
                    const rem_after = new_prompt.len - (p_off + chunk);
                    const pr = try eng.forwardPrefillChunkOpt(new_prompt[p_off .. p_off + chunk], is_last, rem_after < 2048);
                    gpu_prefill_s += pr.gpu_seconds;
                    if (use_mtp) {
                        gpu_prefill_s += eng.mtpFeedKvBatch(new_prompt[p_off .. p_off + chunk], abs_off);
                    } else if (is_last) {
                        eng.saveTrunkH(chunk - 1);
                    }
                    if (is_last) {
                        first_next_id = pr.argmax_id;
                        const lp: [*]const f32 = @ptrCast(@alignCast(eng.logitsPtr()));
                        last_logits = lp[0..self.cfg.n_vocab];
                    }
                }
                try self.fed_tokens.appendSlice(self.allocator, new_prompt[p_off .. p_off + chunk]);
                p_off += chunk;
                // On any large multi-chunk prefill (>= 4096 new tok), checkpoint right BEFORE the final
                // <= 1024-tok tail chunk (strictly before any divergent 140-tok spinner/summary suffix!).
                // That way even if a forked helper/spinner arrives first and prefills 32K of shared files,
                // the real agent arriving next hits ~99% of the shared KV/GDN cache in 40ms!
                if (save_penultimate_snap and !saved_penultimate and !is_last and (new_prompt.len - p_off) == 512) {
                    self.saveCurrentToSnapPool();
                    saved_penultimate = true;
                }
                if (log_serve_pre and !is_last and p_off >= next_pre_log) {
                    const el_s = @as(f64, @floatFromInt(t0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
                    const cur_tps = if (el_s > 0.0) @as(f64, @floatFromInt(p_off)) / el_s else 0.0;
                    std.debug.print("[airmind-serve]   prefill {d}/{d} tok ({d:.1} tok/s)...\n", .{ p_off, new_prompt.len, cur_tps });
                    next_pre_log = p_off + 8192;
                }
                // Emit SSE keepalive ping after each chunk during multi-chunk prefill & abort immediately if client disconnected!
                if (!is_last) {
                    if (params.prefill_ping_writer) |pw| {
                        if (params.prefill_ping_payload.len > 0) {
                            pw.writeAll(params.prefill_ping_payload) catch {
                                if (self.enable_snapshots and params.save_snapshot and self.fed_tokens.items.len >= 1024) self.saveCurrentToSnapPool();
                                std.debug.print("[airmind-serve] Client disconnected during prefill ({d}/{d} new tok kept in cache); aborting GPU work.\n", .{ p_off, new_prompt.len });
                                stats.finish_reason = "disconnected";
                                return stats;
                            };
                            pw.flush() catch {
                                if (self.enable_snapshots and params.save_snapshot and self.fed_tokens.items.len >= 1024) self.saveCurrentToSnapPool();
                                std.debug.print("[airmind-serve] Client disconnected during prefill ({d}/{d} new tok kept in cache); aborting GPU work.\n", .{ p_off, new_prompt.len });
                                stats.finish_reason = "disconnected";
                                return stats;
                            };
                        }
                    }
                }
                if (chunk >= 64) {
                    const pre_sleep = pre_pace.prefillSleepMs(gpu_prefill_s - pre_gpu_before);
                    if (pre_sleep > 0) {
                        stats.thermal_paced = true;
                        sleepThermalMs(pre_sleep, params.check_interrupt);
                    }
                }
            }

            const t1 = Io.Clock.awake.now(io);
            if (show_pre_prog) {
                std.debug.print("\r\x1b[K", .{});
            }
            stats.prefill_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
            stats.prefill_gpu_ms = gpu_prefill_s * 1000.0;

            // Checkpoint the pre-decode state into the multi-slot LRU snapshot pool so each
            // concurrent agent (Main + Explore subagents) keeps its own warm KV/GDN checkpoint!
            // Skip overwriting slots for one-off background/summary requests (`params.save_snapshot == false`),
            // keep the penultimate shared checkpoint when a large prefill already saved it above,
            // and never overwrite a huge (>= 4K) slot just to advance by < 1024 tok (protects 68K-76K slots
            // from being clobbered by ~675-tok progress-spinner suffixes!).
            const worth_updating_slot = (start_idx < 4096) or (new_prompt.len >= 1024);
            if (self.enable_snapshots and params.save_snapshot and !saved_penultimate and worth_updating_slot and self.fed_tokens.items.len >= 512) {
                self.saveCurrentToSnapPool();
            }

            const t_dec0 = Io.Clock.awake.now(io);
            var gpu_dec_s: f64 = 0.0;
            var yielded_dec_ns: u64 = 0;
            var dec_slice_t0 = t_dec0;
            var dec_slice_target_ms: f64 = 250.0;
            var cur_tok: u32 = if (greedy) first_next_id else try samp.sampleWithHistory(self.allocator, last_logits, gen_tokens.items);
            var gen_count: usize = 0;
            var stopped_by_seq = false;
            var dec_cycles: usize = 0;
            var dec_pace = metal.computeThermalPacing(mtl_tmode, metal.thermalState(), metal.isLowPowerMode());

            while (gen_count < max_gen) {
                if (params.thermal_mode != .max and (dec_cycles & 7) == 0) {
                    const ts_d = metal.thermalState();
                    if (ts_d > stats.peak_thermal_state) stats.peak_thermal_state = ts_d;
                    dec_pace = metal.computeThermalPacing(mtl_tmode, ts_d, metal.isLowPowerMode());
                }
                dec_cycles += 1;
                const dec_gpu_before = gpu_dec_s;
                if (params.check_interrupt and isReplInterrupted()) {
                    stats.finish_reason = "interrupted";
                    break;
                }
                if (cur_tok == self.tok.eos_id or (self.tok.im_end_id != null and cur_tok == self.tok.im_end_id.?)) {
                    stats.finish_reason = "stop";
                    break;
                }

                // Bounded thinking guard: cleanly close `</think>` if thinking hits `think_budget`!
                if (in_think_budget) {
                    if (cur_tok == think_close_id.?) {
                        in_think_budget = false;
                    } else if (gen_count >= params.think_budget) {
                        cur_tok = think_close_id.?;
                        in_think_budget = false;
                    }
                }

                // Emit token cur_tok
                tok_bytes.clearRetainingCapacity();
                try self.tok.decodeToken(cur_tok, &tok_bytes, self.allocator);
                try generated_text.appendSlice(self.allocator, tok_bytes.items);
                try gen_tokens.append(self.allocator, cur_tok);
                gen_count += 1;

                if (try flushSafeChunk(
                    self.allocator,
                    generated_text.items,
                    &emitted_len,
                    max_stop_len,
                    params.stop_seqs,
                    false,
                    cb_ctx,
                    onChunk,
                )) {
                    stopped_by_seq = true;
                    stats.finish_reason = "stop";
                    break;
                }

                if (gen_count >= max_gen) {
                    stats.finish_reason = "length";
                    break;
                }
                if (gen_count >= 64 and (gen_count % 8 == 0) and hasDegenerateRepeatLoop(gen_tokens.items)) {
                    stats.finish_reason = "repeat_loop";
                    break;
                }

                // Cooperative Quantum Time-Slicing across concurrent sessions (`serve` / `ui`):
                // At this exact boundary, `cur_tok` is already emitted and NOT yet fed, while `eng`
                // and `dflash2` hold the exact state of `self.fed_tokens`. When another session is
                // waiting (`gl.hasWaiters()`), checkpoint & yield ~250ms round-robin so both tabs
                // stream simultaneously at full DFlash2 speed with <3% swap overhead!
                if (params.gpu_lock) |gl| {
                    if (gl.hasWaiters()) {
                        const slice_el_ms = @as(f64, @floatFromInt(dec_slice_t0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
                        if (slice_el_ms >= dec_slice_target_ms) {
                            const yr = self.yieldGpuSlice(io, gl, params.prefill_ping_writer);
                            yielded_dec_ns += yr.waited_ns;
                            if (!yr.connected) {
                                stats.finish_reason = "disconnected";
                                return stats;
                            }
                            dec_slice_target_ms = std.math.clamp(yr.swap_ms * 15.0, 250.0, 1200.0);
                            dec_slice_t0 = Io.Clock.awake.now(io);
                        }
                    }
                }

                // Zero-RAM N-gram Speculative Decoding (works for BOTH greedy AND stochastic temp/min_p/repeat_penalty!)
                // + optional Native blk.40 MTP when greedy & enabled
                var draft_buf: [metal.MAX_BATCH]u32 = undefined;
                const max_d: usize = @min(@as(usize, metal.MAX_BATCH - 1), max_gen - gen_count);
                var n_draft: usize = 0;
                var used_ngram = false;
                var used_dflash = false;
                // Zero-RAM N-gram Speculative Decoding: auto-enabled on fast IQ2-sized resident models (<14 GiB)
                // where forwardBatch(M=3..4) beats M=1; on 19 GiB 4-bit models, require explicit `--spec` to avoid batch regression!
                const is_iq2_resident = (eng.exp_cache == null) and (eng.total_gpu_bytes < @as(usize, 14) * 1024 * 1024 * 1024);
                const can_zero_ram_ngram = ((is_iq2_resident or params.use_spec) and eng.exp_cache == null and max_stop_len == 0 and max_d > 0 and !in_think_budget);
                const dflash_ok_now = use_dflash and max_d >= 2 and (!in_think_budget or (gen_count + 4 < params.think_budget));
                if (dflash_ok_now) {
                    const draft = try eng.draftAdaptive(cur_tok, draft_buf[1 .. 1 + max_d], gen_count, dflash_al_ema, greedy);
                    n_draft = draft.count;
                    gpu_dec_s += draft.gpu_seconds;
                    used_dflash = true;
                } else if (can_zero_ram_ngram) {
                    const max_mtp_d: usize = @min(max_d, 3);
                    const min_ng: usize = if (use_mtp and params.use_spec) 3 else 2;
                    const n_ng = eng.draftNgramMin(cur_tok, draft_buf[1 .. 1 + max_mtp_d], min_ng);
                    if (n_ng >= 2) {
                        n_draft = n_ng;
                        used_ngram = true;
                    } else if (use_mtp and params.use_spec) {
                        const adaptive_max: usize = @min(max_mtp_d, if (params.mtp_k == 2) 3 else params.mtp_k);
                        const mr = eng.draftMtpAdaptive(cur_tok, draft_buf[1 .. 1 + adaptive_max], adaptive_max, params.mtp_k >= 2);
                        gpu_dec_s += mr.gpu_seconds;
                        n_draft = mr.n_draft;
                    } else if (greedy and params.use_spec and n_ng > 0) {
                        n_draft = n_ng;
                        used_ngram = true;
                    }
                } else if (params.use_spec and max_d > 0 and (greedy or use_mtp)) {
                    const max_mtp_d: usize = @min(max_d, 3);
                    const min_ng: usize = if (use_mtp) 3 else 2;
                    const n_ng = if (max_stop_len == 0) eng.draftNgramMin(cur_tok, draft_buf[1 .. 1 + max_mtp_d], min_ng) else 0;
                    if (n_ng >= 2) {
                        n_draft = n_ng;
                        used_ngram = true;
                    } else if (use_mtp) {
                        const adaptive_max: usize = @min(max_mtp_d, if (params.mtp_k == 2) 3 else params.mtp_k);
                        const mr = eng.draftMtpAdaptive(cur_tok, draft_buf[1 .. 1 + adaptive_max], adaptive_max, params.mtp_k >= 2);
                        gpu_dec_s += mr.gpu_seconds;
                        n_draft = mr.n_draft;
                    } else if (greedy and n_ng > 0) {
                        n_draft = n_ng;
                        used_ngram = true;
                    }
                }

                if (n_draft > 0) {
                    draft_buf[0] = cur_tok;
                    const M = 1 + n_draft;
                    const pre_pos = eng.pos;
                    const br = try eng.forwardBatch(draft_buf[0..M], .all);
                    gpu_dec_s += br.gpu_seconds;

                    var n_match: usize = 0;
                    var next_after_batch: u32 = 0;
                    if (greedy) {
                        while (n_match < n_draft) : (n_match += 1) {
                            if (br.argmax_ids[n_match] != draft_buf[1 + n_match]) break;
                        }
                        next_after_batch = br.argmax_ids[n_match];
                    } else {
                        // Exact distribution-preserving Leviathan verification on GPU batch logits[0..M]!
                        const orig_gen_len = gen_tokens.items.len;
                        var rejected = false;
                        while (n_match < n_draft) : (n_match += 1) {
                            const vr = samp.verifyDraftRow(eng.batchLogits(n_match), gen_tokens.items, draft_buf[1 + n_match]);
                            if (vr.accepted) {
                                try gen_tokens.append(self.allocator, draft_buf[1 + n_match]);
                            } else {
                                next_after_batch = vr.token;
                                rejected = true;
                                break;
                            }
                        }
                        if (!rejected) {
                            next_after_batch = samp.sampleRow(eng.batchLogits(n_draft), gen_tokens.items);
                        }
                        // Restore gen_tokens length; accepted tokens are re-appended cleanly in the emission loop below
                        gen_tokens.shrinkRetainingCapacity(orig_gen_len);
                    }

                    if (use_dflash) {
                        eng.commitDFlash2Taps(1 + n_match, pre_pos);
                    }
                    if (used_dflash) {
                        dflash_al_ema = dflash_al_ema * 0.75 + @as(f32, @floatFromInt(1 + n_match)) * 0.25;
                    } else if (used_ngram and use_mtp) {
                        gpu_dec_s += eng.mtpFeedKvBatch(draft_buf[0 .. 1 + n_match], pre_pos);
                    } else {
                        eng.saveTrunkH(n_match);
                    }

                    var hit_stop = false;
                    var emitted_accepted: usize = 0;
                    for (0..n_match) |k| {
                        const acc_tok = draft_buf[1 + k];
                        if (acc_tok == self.tok.eos_id or (self.tok.im_end_id != null and acc_tok == self.tok.im_end_id.?)) {
                            hit_stop = true;
                            stats.finish_reason = "stop";
                            break;
                        }
                        if (in_think_budget and acc_tok == think_close_id.?) {
                            in_think_budget = false;
                        }
                        tok_bytes.clearRetainingCapacity();
                        try self.tok.decodeToken(acc_tok, &tok_bytes, self.allocator);
                        try generated_text.appendSlice(self.allocator, tok_bytes.items);
                        try gen_tokens.append(self.allocator, acc_tok);
                        gen_count += 1;
                        emitted_accepted += 1;
                        stats.spec_accepted += 1;
                        if (try flushSafeChunk(
                            self.allocator,
                            generated_text.items,
                            &emitted_len,
                            max_stop_len,
                            params.stop_seqs,
                            false,
                            cb_ctx,
                            onChunk,
                        )) {
                            stopped_by_seq = true;
                            hit_stop = true;
                            stats.finish_reason = "stop";
                            break;
                        }
                        if (gen_count >= max_gen) {
                            hit_stop = true;
                            stats.finish_reason = "length";
                            break;
                        }
                    }

                    const n_keep = 1 + emitted_accepted;
                    if (n_keep == M) {
                        eng.commitBatch(M);
                        try self.fed_tokens.appendSlice(self.allocator, draft_buf[0..M]);
                    } else {
                        gpu_dec_s += eng.rollbackBatch(n_keep);
                        try self.fed_tokens.appendSlice(self.allocator, draft_buf[0..n_keep]);
                    }
                    if (hit_stop) break;
                    cur_tok = next_after_batch;
                } else {
                    const step = try eng.forwardToken(cur_tok, true, greedy);
                    gpu_dec_s += step.gpu_seconds;
                    try self.fed_tokens.append(self.allocator, cur_tok);
                    cur_tok = if (greedy) step.argmax_id else try samp.sampleWithHistory(self.allocator, step.logits, gen_tokens.items);
                }
                const dec_sleep = dec_pace.decodeSleepMs(gpu_dec_s - dec_gpu_before);
                if (dec_sleep > 0) {
                    stats.thermal_paced = true;
                    sleepThermalMs(dec_sleep, params.check_interrupt);
                }
            }

            if (!stopped_by_seq) {
                _ = try flushSafeChunk(
                    self.allocator,
                    generated_text.items,
                    &emitted_len,
                    max_stop_len,
                    params.stop_seqs,
                    true,
                    cb_ctx,
                    onChunk,
                );
            }

            const t_dec1 = Io.Clock.awake.now(io);
            // Update this branch's LRU snapshot slot in-place after decode ONLY when the caller
            // preserves verbatim assistant output (`save_post_decode_snapshot == true`, i.e. Web UI);
            // Claude Code re-serializes `tool_use` JSON, so keeping its exact pre-decode slot avoids cache misses!
            if (self.enable_snapshots and params.save_snapshot and params.save_post_decode_snapshot and gen_count >= 32 and self.fed_tokens.items.len >= 512) {
                self.saveCurrentToSnapPool();
            }
            stats.completion_tokens = gen_count;
            const dec_wall_ns: u64 = @intCast(@max(@as(i96, 0), t_dec0.durationTo(t_dec1).nanoseconds));
            stats.decode_ms = @as(f64, @floatFromInt(if (dec_wall_ns > yielded_dec_ns) dec_wall_ns - yielded_dec_ns else 0)) / 1e6;
            stats.decode_gpu_ms = gpu_dec_s * 1000.0;
            return stats;
        } else {
            // Pure-Zig CPU engine fallback
            const weights = &self.cpu_weights.?;
            const state = &self.cpu_state.?;
            const pool = self.cpu_pool.?;
            const t0 = Io.Clock.awake.now(io);
            var logits: []const f32 = &.{};
            for (new_prompt, 0..) |tid, idx| {
                if (params.check_interrupt and isReplInterrupted()) {
                    stats.finish_reason = "interrupted";
                    return stats;
                }
                const is_last = (idx + 1 == new_prompt.len);
                logits = try qwen4.forwardToken(weights, state, pool, tid, is_last);
                try self.fed_tokens.append(self.allocator, tid);
            }
            const t1 = Io.Clock.awake.now(io);
            stats.prefill_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;

            const t_dec0 = Io.Clock.awake.now(io);
            var cur_tok = try samp.sampleWithHistory(self.allocator, logits, gen_tokens.items);
            var gen_count: usize = 0;
            var stopped_by_seq = false;

            while (gen_count < max_gen) {
                if (params.check_interrupt and isReplInterrupted()) {
                    stats.finish_reason = "interrupted";
                    break;
                }
                if (cur_tok == self.tok.eos_id or (self.tok.im_end_id != null and cur_tok == self.tok.im_end_id.?)) {
                    stats.finish_reason = "stop";
                    break;
                }
                if (in_think_budget) {
                    if (cur_tok == think_close_id.?) {
                        in_think_budget = false;
                    } else if (gen_count >= params.think_budget) {
                        cur_tok = think_close_id.?;
                        in_think_budget = false;
                    }
                }
                tok_bytes.clearRetainingCapacity();
                try self.tok.decodeToken(cur_tok, &tok_bytes, self.allocator);
                try generated_text.appendSlice(self.allocator, tok_bytes.items);
                try gen_tokens.append(self.allocator, cur_tok);
                gen_count += 1;

                if (try flushSafeChunk(
                    self.allocator,
                    generated_text.items,
                    &emitted_len,
                    max_stop_len,
                    params.stop_seqs,
                    false,
                    cb_ctx,
                    onChunk,
                )) {
                    stopped_by_seq = true;
                    stats.finish_reason = "stop";
                    break;
                }
                if (gen_count >= max_gen) {
                    stats.finish_reason = "length";
                    break;
                }
                logits = try qwen4.forwardToken(weights, state, pool, cur_tok, true);
                try self.fed_tokens.append(self.allocator, cur_tok);
                cur_tok = try samp.sampleWithHistory(self.allocator, logits, gen_tokens.items);
            }

            if (!stopped_by_seq) {
                _ = try flushSafeChunk(
                    self.allocator,
                    generated_text.items,
                    &emitted_len,
                    max_stop_len,
                    params.stop_seqs,
                    true,
                    cb_ctx,
                    onChunk,
                );
            }

            const t_dec1 = Io.Clock.awake.now(io);
            stats.completion_tokens = gen_count;
            stats.decode_ms = @as(f64, @floatFromInt(t_dec0.durationTo(t_dec1).nanoseconds)) / 1e6;
            return stats;
        }
    }
};

/// Emits complete UTF-8 text from `full_text[*emitted_len..]`, holding back up to `max_stop_len - 1`
/// bytes when stop sequences are configured so stop markers are never leaked to the caller.
/// Returns `true` if a stop sequence matched.
fn flushSafeChunk(
    allocator: Allocator,
    full_text: []const u8,
    emitted_len: *usize,
    max_stop_len: usize,
    stop_seqs: []const []const u8,
    is_final: bool,
    cb_ctx: anytype,
    comptime onChunk: fn (@TypeOf(cb_ctx), []const u8) anyerror!void,
) !bool {
    _ = allocator;
    const unemitted = full_text[emitted_len.*..];

    // Check if any stop sequence appears anywhere inside unemitted text
    if (stop_seqs.len > 0) {
        var earliest: ?usize = null;
        for (stop_seqs) |sq| {
            if (sq.len == 0) continue;
            if (std.mem.indexOf(u8, unemitted, sq)) |idx| {
                if (earliest == null or idx < earliest.?) earliest = idx;
            }
        }
        if (earliest) |cut| {
            const to_emit = unemitted[0..cut];
            if (to_emit.len > 0) {
                try onChunk(cb_ctx, to_emit);
                emitted_len.* += to_emit.len;
            }
            return true;
        }
    }

    if (is_final) {
        if (unemitted.len > 0) {
            try onChunk(cb_ctx, unemitted);
            emitted_len.* += unemitted.len;
        }
        return false;
    }

    const holdback = if (max_stop_len > 1) max_stop_len - 1 else 0;
    if (unemitted.len <= holdback) return false;
    const avail = unemitted[0 .. unemitted.len - holdback];
    const safe_n = validUtf8PrefixLen(avail);
    if (safe_n > 0) {
        try onChunk(cb_ctx, avail[0..safe_n]);
        emitted_len.* += safe_n;
    }
    return false;
}

// ============================================================================
// Resident Interactive Multi-Turn Coding Agent REPL (`airmind repl` / `airmind agent`)
// ============================================================================

fn freeChatMessage(allocator: Allocator, m: ChatMessage) void {
    allocator.free(m.content);
    for (m.tool_calls) |tc| {
        allocator.free(tc.name);
        allocator.free(tc.arguments_json);
    }
    if (m.tool_calls.len > 0) allocator.free(m.tool_calls);
}

fn freeChatHistory(allocator: Allocator, history: *std.ArrayList(ChatMessage)) void {
    for (history.items) |m| freeChatMessage(allocator, m);
    history.clearRetainingCapacity();
}

/// Two-stage automatic context compaction for long agent sessions:
/// Stage 1: Shrink older verbose `role="tool"` outputs (keeping latest 2 verbatim) AND shrink older large
///          `assistant.tool_calls` payloads (e.g. multi-KB `write_file` source already saved to disk!).
/// Stage 2: If `drop_oldest` is true, drop the oldest non-system user/assistant/tool turn(s) while keeping
///          system prompt + the most recent messages so the session never dead-ends on `context full`.
pub fn compactHistoryStage(allocator: Allocator, history: *std.ArrayList(ChatMessage), drop_oldest: bool) !usize {
    var freed_bytes: usize = 0;

    // Stage 1a: Compact older tool outputs (>220 bytes), preserving the latest 2 tool messages
    // Stage 1b: Compact older large assistant tool_call arguments (e.g. `write_file` > 400 bytes), preserving the latest 1 assistant message
    var tool_seen: usize = 0;
    var asst_seen: usize = 0;
    var idx: usize = history.items.len;
    while (idx > 0) {
        idx -= 1;
        const m = &history.items[idx];
        if (std.mem.eql(u8, m.role, "tool")) {
            tool_seen += 1;
            if (tool_seen > 2 and m.content.len > 220) {
                const keep = validUtf8PrefixLen(m.content[0..@min(m.content.len, 140)]);
                const compact = try std.fmt.allocPrint(allocator, "[compacted earlier tool output ({d} bytes): {s}...]", .{ m.content.len, m.content[0..keep] });
                freed_bytes += m.content.len - @min(m.content.len, compact.len);
                allocator.free(m.content);
                m.content = compact;
            }
        } else if (std.mem.eql(u8, m.role, "assistant")) {
            asst_seen += 1;
            if (asst_seen > 1 and m.tool_calls.len > 0) {
                const mut_tcs: []ToolCallMsg = @constCast(m.tool_calls);
                for (mut_tcs) |*tc| {
                    if (tc.arguments_json.len > 400 and (std.mem.eql(u8, tc.name, "write_file") or std.mem.eql(u8, tc.name, "edit_file"))) {
                        var path_val: []const u8 = "file";
                        if (std.json.parseFromSlice(std.json.Value, allocator, tc.arguments_json, .{})) |pv| {
                            defer pv.deinit();
                            if (pv.value == .object) {
                                if (pv.value.object.get("path")) |pp| {
                                    if (pp == .string) path_val = pp.string;
                                }
                            }
                            const compact_args = try std.fmt.allocPrint(
                                allocator,
                                "{{\"path\":\"{s}\",\"summary\":\"[omitted {d} bytes already applied on disk]\"}}",
                                .{ path_val, tc.arguments_json.len },
                            );
                            freed_bytes += tc.arguments_json.len - @min(tc.arguments_json.len, compact_args.len);
                            allocator.free(tc.arguments_json);
                            tc.arguments_json = compact_args;
                        } else |_| {}
                    }
                }
            }
        }
    }

    if (!drop_oldest) return freed_bytes;

    // Stage 2: Drop oldest non-system turn (from index 1 up to next user message, keeping at least last 3 msgs)
    const start_idx: usize = if (history.items.len > 0 and std.mem.eql(u8, history.items[0].role, "system")) 1 else 0;
    if (history.items.len > start_idx + 3) {
        var drop_end = start_idx + 1;
        while (drop_end + 3 < history.items.len and !std.mem.eql(u8, history.items[drop_end].role, "user")) : (drop_end += 1) {}
        var d: usize = start_idx;
        while (d < drop_end) : (d += 1) {
            freed_bytes += history.items[start_idx].content.len;
            for (history.items[start_idx].tool_calls) |tc| freed_bytes += tc.arguments_json.len;
            freeChatMessage(allocator, history.orderedRemove(start_idx));
        }
    }
    return freed_bytes;
}

/// Removes the last complete UTF-8 codepoint from `buf` (handles 1..4 byte UTF-8 / Chinese CJK cleanly).
pub fn utf8PopLastCodepoint(buf: *std.ArrayList(u8)) bool {
    if (buf.items.len == 0) return false;
    const prev = utf8PrevBoundary(buf.items, buf.items.len);
    buf.shrinkRetainingCapacity(prev);
    return true;
}

pub fn utf8PrevBoundary(slice: []const u8, pos: usize) usize {
    if (pos == 0 or slice.len == 0) return 0;
    var i = @min(pos, slice.len) - 1;
    while (i > 0 and (slice[i] & 0xC0) == 0x80) : (i -= 1) {}
    return i;
}

pub fn utf8NextBoundary(slice: []const u8, pos: usize) usize {
    if (pos >= slice.len) return slice.len;
    const b = slice[pos];
    const seq_len: usize = if (b < 0x80) 1 else if ((b & 0xE0) == 0xC0) 2 else if ((b & 0xF0) == 0xE0) 3 else if ((b & 0xF8) == 0xF0) 4 else 1;
    return @min(slice.len, pos + seq_len);
}

/// Terminal display width of a Unicode codepoint (2 columns for CJK / Fullwidth / Emoji, 1 for ASCII/Latin).
pub fn codepointDisplayWidth(cp: u21) usize {
    if (cp == 0) return 0;
    // Combining diacritical marks
    if ((cp >= 0x0300 and cp <= 0x036F) or (cp >= 0xFE00 and cp <= 0xFE0F) or cp == 0x200D) return 0;
    // East Asian Wide / Fullwidth + CJK + Hangul + Kana + Common Emoji
    if ((cp >= 0x1100 and cp <= 0x115F) or
        (cp >= 0x2E80 and cp <= 0x303E) or
        (cp >= 0x3041 and cp <= 0x33FF) or
        (cp >= 0x3400 and cp <= 0x4DBF) or
        (cp >= 0x4E00 and cp <= 0x9FFF) or
        (cp >= 0xA000 and cp <= 0xA4CF) or
        (cp >= 0xAC00 and cp <= 0xD7A3) or
        (cp >= 0xF900 and cp <= 0xFAFF) or
        (cp >= 0xFE10 and cp <= 0xFE6F) or
        (cp >= 0xFF00 and cp <= 0xFF60) or
        (cp >= 0xFFE0 and cp <= 0xFFE6) or
        (cp >= 0x1F300 and cp <= 0x1FAFF) or
        (cp >= 0x20000 and cp <= 0x3FFFF))
    {
        return 2;
    }
    return 1;
}

pub fn utf8DisplayWidth(slice: []const u8) usize {
    var cols: usize = 0;
    var i: usize = 0;
    while (i < slice.len) {
        // Skip ANSI CSI escape sequences (e.g. `\x1b[1;38;5;183m`) so colored prompts align cursor accurately!
        if (slice[i] == 0x1B and i + 1 < slice.len and slice[i + 1] == '[') {
            i += 2;
            while (i < slice.len and !(slice[i] >= '@' and slice[i] <= '~')) : (i += 1) {}
            if (i < slice.len) i += 1;
            continue;
        }
        const next = utf8NextBoundary(slice, i);
        const cp = std.unicode.utf8Decode(slice[i..next]) catch {
            cols += 1;
            i = next;
            continue;
        };
        cols += codepointDisplayWidth(cp);
        i = next;
    }
    return cols;
}

const TermSize = struct { rows: usize, cols: usize };

fn getTerminalSize() TermSize {
    if (builtin.os.tag == .macos) {
        var ws: std.c.winsize = .{ .row = 24, .col = 80, .xpixel = 0, .ypixel = 0 };
        if (std.c.ioctl(1, std.c.T.IOCGWINSZ, @intFromPtr(&ws)) == 0) {
            return .{
                .rows = if (ws.row >= 6) @intCast(ws.row) else 24,
                .cols = if (ws.col >= 20) @intCast(ws.col) else 80,
            };
        }
    }
    return .{ .rows = 24, .cols = 80 };
}

const VisualPos = struct { row: usize, col: usize, deferred_wrap: bool };

/// Exact VT100 visual cursor position tracker supporting explicit `\n`, ANSI CSI escapes,
/// wide CJK/emoji characters, and deferred end-of-line wrapping.
pub fn calcVisualPos(prompt_w: usize, text: []const u8, term_cols: usize) VisualPos {
    const cols = @max(term_cols, 1);
    var row: usize = if (prompt_w > 0) (prompt_w - 1) / cols else 0;
    var col: usize = if (prompt_w > 0) ((prompt_w - 1) % cols) + 1 else 0;
    var dw: bool = (prompt_w > 0 and col == cols);

    var i: usize = 0;
    while (i < text.len) {
        if (text[i] == '\n') {
            row += 1;
            col = 0;
            dw = false;
            i += 1;
            continue;
        }
        if (text[i] == 0x1B and i + 1 < text.len and text[i + 1] == '[') {
            i += 2;
            while (i < text.len and !(text[i] >= '@' and text[i] <= '~')) : (i += 1) {}
            if (i < text.len) i += 1;
            continue;
        }
        const next = utf8NextBoundary(text, i);
        const cp = std.unicode.utf8Decode(text[i..next]) catch {
            if (dw or col + 1 > cols) {
                row += 1;
                col = 0;
                dw = false;
            }
            col += 1;
            if (col == cols) dw = true;
            i = next;
            continue;
        };
        const w = codepointDisplayWidth(cp);
        if (w > 0) {
            if (dw or col + w > cols) {
                row += 1;
                col = 0;
                dw = false;
            }
            col += w;
            if (col >= cols) {
                col = cols;
                dw = true;
            }
        }
        i = next;
    }
    return .{ .row = row, .col = col, .deferred_wrap = dw };
}

fn readLineRaw(allocator: Allocator, stdin: *Io.Reader, line_buf: *std.ArrayList(u8)) !bool {
    line_buf.clearRetainingCapacity();
    var got_eof = false;
    while (true) {
        const b = stdin.takeByte() catch |err| switch (err) {
            error.EndOfStream => {
                got_eof = true;
                break;
            },
            else => return err,
        };
        if (b == '\n') break;
        if (b != '\r') try line_buf.append(allocator, b);
    }
    return got_eof and line_buf.items.len == 0;
}

/// Full-featured single & multi-line wrapping UTF-8 / CJK redraw with exact cursor positioning!
/// Automatically collapses oversized pastes (> terminal viewport height) into a clean preview
/// with live tail editing so terminal scrollback is never corrupted.
fn redrawInteractiveLine(
    out: *Io.Writer,
    prompt: []const u8,
    content: []const u8,
    cursor: usize,
    prev_cursor_row: *usize,
) !void {
    const ts = getTerminalSize();
    const term_cols = ts.cols;
    const max_vis_rows: usize = @min(if (ts.rows > 4) ts.rows - 4 else 8, 14);

    // Move back up to the first row of our prompt
    if (prev_cursor_row.* > 0) {
        try out.print("\x1b[{d}A", .{prev_cursor_row.*});
    }
    // Clear from start of prompt row through all wrapped lines below
    try out.writeAll("\r\x1b[J");

    const prompt_w = utf8DisplayWidth(prompt);
    const full_end = calcVisualPos(prompt_w, content, term_cols);

    if (full_end.row <= max_vis_rows) {
        try out.writeAll(prompt);
        try out.writeAll(content);

        const cur_pos = calcVisualPos(prompt_w, content[0..@min(cursor, content.len)], term_cols);
        const end_row = full_end.row;
        // When cursor sits at deferred wrap (col == term_cols) and there is still text ahead,
        // or at end of buffer, place cursor on the exact physical row/col.
        const cur_row = if (cur_pos.deferred_wrap and cursor < content.len) cur_pos.row + 1 else cur_pos.row;
        const cur_col = if (cur_pos.deferred_wrap and cursor < content.len) 0 else if (cur_pos.deferred_wrap) term_cols - 1 else cur_pos.col;

        if (end_row > cur_row) {
            try out.print("\x1b[{d}A", .{end_row - cur_row});
        } else if (cur_row > end_row) {
            try out.print("\x1b[{d}B", .{cur_row - end_row});
        }
        try out.writeAll("\r");
        if (cur_col > 0) {
            try out.print("\x1b[{d}C", .{cur_col});
        }
        prev_cursor_row.* = cur_row;
        try out.flush();
        return;
    }

    // Viewport-safe compact preview for tall multi-line pastes (> max_vis_rows visual rows):
    // show first line + dim paste summary + last 3 lines (so typing/backspacing at the end stays live!).
    const total_lines = std.mem.count(u8, content, "\n") + 1;
    const first_nl = std.mem.indexOfScalar(u8, content, '\n') orelse content.len;
    var first_line = content[0..first_nl];
    const max_first_bytes = @min(first_line.len, @max(term_cols -| (prompt_w + 4), 16));
    var f_end: usize = 0;
    while (f_end < max_first_bytes) {
        const nxt = utf8NextBoundary(first_line, f_end);
        if (nxt > max_first_bytes) break;
        f_end = nxt;
    }
    first_line = first_line[0..f_end];

    // Find start of last 3 lines (capped to ~3*term_cols bytes so tail never overflows viewport)
    var tail_start: usize = content.len;
    var tail_nl: usize = 0;
    while (tail_start > 0) {
        if (content[tail_start - 1] == '\n') {
            tail_nl += 1;
            if (tail_nl >= 3) break;
        }
        tail_start -= 1;
    }
    const max_tail_bytes = @max(term_cols * 2, 120);
    if (content.len - tail_start > max_tail_bytes) {
        var cut = content.len - max_tail_bytes;
        while (cut < content.len and (content[cut] & 0xC0) == 0x80) : (cut += 1) {}
        tail_start = cut;
    }
    const tail_slice = content[tail_start..];

    var hdr_buf: [160]u8 = undefined;
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "\n\x1b[38;5;242m  ... [{d} lines, {d} bytes pasted — Enter to send, Ctrl-C to clear] ...\x1b[0m\n",
        .{ total_lines, content.len },
    ) catch "\n  ... [pasted] ...\n";

    try out.writeAll(prompt);
    try out.writeAll(first_line);
    if (f_end < first_nl) try out.writeAll("...");
    try out.writeAll(hdr);
    try out.writeAll(tail_slice);

    // Compute exact rendered visual end row + cursor row inside tail_slice
    const p1 = calcVisualPos(prompt_w, first_line, term_cols);
    var prefix_rows = p1.row + 2; // 2 newlines inside `hdr`
    _ = &prefix_rows;
    const tail_end = calcVisualPos(0, tail_slice, term_cols);
    const total_vis_end_row = prefix_rows + tail_end.row;

    const vis_cur_off = if (cursor >= tail_start) cursor - tail_start else tail_slice.len;
    const tail_cur = calcVisualPos(0, tail_slice[0..@min(vis_cur_off, tail_slice.len)], term_cols);
    const cur_row = prefix_rows + (if (tail_cur.deferred_wrap and vis_cur_off < tail_slice.len) tail_cur.row + 1 else tail_cur.row);
    const cur_col = if (tail_cur.deferred_wrap and vis_cur_off < tail_slice.len) 0 else if (tail_cur.deferred_wrap) term_cols - 1 else tail_cur.col;

    if (total_vis_end_row > cur_row) {
        try out.print("\x1b[{d}A", .{total_vis_end_row - cur_row});
    } else if (cur_row > total_vis_end_row) {
        try out.print("\x1b[{d}B", .{cur_row - total_vis_end_row});
    }
    try out.writeAll("\r");
    if (cur_col > 0) {
        try out.print("\x1b[{d}C", .{cur_col});
    }
    prev_cursor_row.* = cur_row;
    try out.flush();
}

/// UTF-8 / CJK-aware interactive line editor using POSIX `termios` raw mode on TTYs.
/// Supports Left/Right/Home/End cursor navigation across wrapped Chinese+English lines,
/// mid-line insert/Backspace/Forward-Delete, Option+Left/Right word jump, Up/Down history,
/// Ctrl-A/E/K/U/W, and Ctrl-C (cancels line without killing resident model).
const ReadLineResult = enum {
    line,
    eof,
    toggle_details,
    paste_image,
};

/// Background TTY raw-key watcher active while the Agent is prefilling, thinking, running tools, or streaming.
/// Uses a dedicated 20ms poll thread so pressing `Ctrl-O` (0x0F) responds within <=20ms even while the main
/// thread is blocked inside GPU prefill or network tool calls (e.g. `web_search` / `web_fetch`), and costs
/// zero syscalls per token on the hot decode path! Keeps `ISIG = true` so Ctrl-C SIGINT still works normally.
const LiveKeyWatcher = struct {
    active: bool = false,
    orig: if (builtin.os.tag == .windows) void else std.posix.termios = undefined,
    stop_flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    paused_flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    in_stream_flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    details_flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    steer_flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    thread: ?std.Thread = null,

    fn start(self: *LiveKeyWatcher, initial_details: bool) void {
        self.details_flag.store(initial_details, .release);
        self.steer_flag.store(false, .release);
        self.stop_flag.store(false, .release);
        self.paused_flag.store(false, .release);
        self.in_stream_flag.store(false, .release);
        if (builtin.os.tag == .windows or std.c.isatty(0) == 0) return;
        const orig = std.posix.tcgetattr(0) catch return;
        var raw = orig;
        raw.lflag.ICANON = false;
        raw.lflag.ECHO = false;
        raw.lflag.IEXTEN = false; // Crucial on macOS/BSD: prevents kernel from swallowing Ctrl-O (0x0F) as VDISCARD!
        raw.lflag.ISIG = true; // Keep Ctrl-C SIGINT working during generation!
        raw.cc[@intFromEnum(std.posix.V.MIN)] = 0;
        raw.cc[@intFromEnum(std.posix.V.TIME)] = 0;
        std.posix.tcsetattr(0, .NOW, raw) catch return;
        self.orig = orig;
        self.active = true;
        self.thread = std.Thread.spawn(.{}, watchLoop, .{self}) catch null;
    }

    fn watchLoop(self: *LiveKeyWatcher) void {
        if (builtin.os.tag == .windows) return;
        var pfds = [_]std.posix.pollfd{.{ .fd = 0, .events = std.posix.POLL.IN, .revents = 0 }};
        while (!self.stop_flag.load(.acquire)) {
            if (self.paused_flag.load(.acquire)) {
                _ = std.posix.poll(&.{}, 15) catch {};
                continue;
            }
            const rc = std.posix.poll(&pfds, 20) catch break;
            if (rc <= 0 or (pfds[0].revents & std.posix.POLL.IN) == 0) continue;
            if (self.paused_flag.load(.acquire) or self.stop_flag.load(.acquire)) continue;
            var ch: [1]u8 = undefined;
            const n = std.c.read(0, &ch, 1);
            if (n <= 0) continue;
            if (ch[0] == 0x0F) {
                const prev = self.details_flag.load(.acquire);
                const next = !prev;
                self.details_flag.store(next, .release);
                // If main thread is blocked in prefill or a network/shell tool, emit instant visual feedback!
                if (!self.in_stream_flag.load(.acquire)) {
                    std.debug.print("\r\x1b[K\x1b[38;5;81m[details: {s}]\x1b[0m\n", .{
                        if (next) "expanded" else "collapsed",
                    });
                }
            } else if (ch[0] == 0x09) {
                // `Tab`: live mid-turn Steering (pause active step cleanly, keep GPU KV cache warm, inject user course-correction!)
                if (!self.steer_flag.swap(true, .acq_rel)) {
                    g_repl_interrupted.store(true, .release);
                    std.debug.print("\r\x1b[K\x1b[38;5;214m[steer: pausing step for live instruction...]\x1b[0m\n", .{});
                }
            }
        }
    }

    fn setStreaming(self: *LiveKeyWatcher, streaming: bool) void {
        self.in_stream_flag.store(streaming, .release);
    }

    fn desiredDetails(self: *const LiveKeyWatcher) bool {
        return self.details_flag.load(.acquire);
    }

    fn takeSteer(self: *LiveKeyWatcher) bool {
        return self.steer_flag.swap(false, .acq_rel);
    }

    fn pause(self: *LiveKeyWatcher) void {
        if (builtin.os.tag == .windows or !self.active or self.paused_flag.load(.acquire)) return;
        self.paused_flag.store(true, .release);
        _ = std.posix.poll(&.{}, 25) catch {}; // Ensure poll() cycle yields stdin before approval prompt reads it
        std.posix.tcsetattr(0, .NOW, self.orig) catch {};
    }

    fn resumeWatch(self: *LiveKeyWatcher) void {
        if (builtin.os.tag == .windows or !self.active or !self.paused_flag.load(.acquire)) return;
        var raw = self.orig;
        raw.lflag.ICANON = false;
        raw.lflag.ECHO = false;
        raw.lflag.IEXTEN = false;
        raw.lflag.ISIG = true;
        raw.cc[@intFromEnum(std.posix.V.MIN)] = 0;
        raw.cc[@intFromEnum(std.posix.V.TIME)] = 0;
        std.posix.tcsetattr(0, .NOW, raw) catch {};
        self.paused_flag.store(false, .release);
    }

    fn deinit(self: *LiveKeyWatcher) void {
        if (builtin.os.tag == .windows or !self.active) return;
        self.stop_flag.store(true, .release);
        if (self.thread) |t| {
            t.join();
            self.thread = null;
        }
        std.posix.tcsetattr(0, .NOW, self.orig) catch {};
        self.active = false;
    }
};

fn readLineInteractive(
    allocator: Allocator,
    stdin: *Io.Reader,
    out: *Io.Writer,
    prompt: []const u8,
    line_buf: *std.ArrayList(u8),
    cmd_history: []const []const u8,
) !ReadLineResult {
    if (builtin.os.tag == .windows or std.c.isatty(0) == 0) {
        try out.writeAll(prompt);
        try out.flush();
        return if (try readLineRaw(allocator, stdin, line_buf)) .eof else .line;
    }

    const orig = std.posix.tcgetattr(0) catch {
        try out.writeAll(prompt);
        try out.flush();
        return if (try readLineRaw(allocator, stdin, line_buf)) .eof else .line;
    };
    var raw = orig;
    raw.iflag.ICRNL = false;
    raw.lflag.ICANON = false;
    raw.lflag.ECHO = false;
    raw.lflag.ISIG = false;
    raw.lflag.IEXTEN = false;
    raw.cc[@intFromEnum(std.posix.V.MIN)] = 1;
    raw.cc[@intFromEnum(std.posix.V.TIME)] = 0;

    std.posix.tcsetattr(0, .FLUSH, raw) catch {
        try out.writeAll(prompt);
        try out.flush();
        return if (try readLineRaw(allocator, stdin, line_buf)) .eof else .line;
    };
    defer std.posix.tcsetattr(0, .FLUSH, orig) catch {};

    // Enable XTerm Bracketed Paste Mode so multi-line clipboard pastes arrive wrapped in
    // ESC[200~ ... ESC[201~ and keep all embedded newlines inside a single prompt!
    try out.writeAll("\x1b[?2004h");
    try out.flush();
    defer {
        out.writeAll("\x1b[?2004l") catch {};
        out.flush() catch {};
    }

    line_buf.clearRetainingCapacity();
    var cursor: usize = 0;
    var prev_cursor_row: usize = 0;
    var hist_idx: usize = cmd_history.len;
    var unread_byte: ?u8 = null;
    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);

    const hasNextByteQuick = struct {
        fn check(r: *Io.Reader, timeout_ms: i32) bool {
            if (r.buffered().len > 0) return true;
            if (builtin.os.tag == .windows) return false;
            var pfd = [_]std.posix.pollfd{.{ .fd = 0, .events = std.posix.POLL.IN, .revents = 0 }};
            const rc = std.posix.poll(&pfd, timeout_ms) catch 0;
            return rc > 0 and (pfd[0].revents & std.posix.POLL.IN) != 0;
        }
    }.check;

    while (true) {
        const b = if (unread_byte) |ub| blk_ub: {
            unread_byte = null;
            break :blk_ub ub;
        } else stdin.takeByte() catch |err| switch (err) {
            error.EndOfStream => return if (line_buf.items.len == 0) .eof else .line,
            else => return err,
        };

        switch (b) {
            '\r' => {
                // Trailing backslash `\` + Enter inserts a literal newline (universal multi-line continuation)
                if (cursor > 0 and line_buf.items[cursor - 1] == '\\') {
                    line_buf.items[cursor - 1] = '\n';
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                    continue;
                }
                // Move cursor to end of wrapped input before emitting newline
                cursor = line_buf.items.len;
                try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                try out.writeAll("\n");
                try out.flush();
                return .line;
            },
            '\n' => {
                // In raw mode with ICRNL=false, Enter sends `\r` (0x0D) while Ctrl-J sends `\n` (0x0A):
                // insert a literal newline into the multi-line prompt buffer!
                try line_buf.insert(allocator, cursor, '\n');
                cursor += 1;
                try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
            },
            0x01 => { // Ctrl-A: move to start of line
                if (cursor > 0) {
                    cursor = 0;
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            0x02 => { // Ctrl-B: move left one UTF-8 char
                if (cursor > 0) {
                    cursor = utf8PrevBoundary(line_buf.items, cursor);
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            0x03 => { // Ctrl-C: cancel current line without terminating resident engine
                cursor = line_buf.items.len;
                try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                line_buf.clearRetainingCapacity();
                try out.writeAll("^C\n");
                try out.flush();
                return .line;
            },
            0x04 => { // Ctrl-D: EOF on empty line, forward-delete when non-empty
                if (line_buf.items.len == 0) return .eof;
                if (cursor < line_buf.items.len) {
                    const next = utf8NextBoundary(line_buf.items, cursor);
                    line_buf.replaceRangeAssumeCapacity(cursor, next - cursor, &.{});
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            0x0F => { // Ctrl-O: toggle agent execution details (thinking + tool args/outputs)
                if (line_buf.items.len == 0) {
                    // Erase the empty prompt line in-place so toggling doesn't leave orphan `Agent>` lines!
                    try out.writeAll("\r\x1b[K");
                } else {
                    cursor = line_buf.items.len;
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                    try out.writeAll("\n");
                }
                try out.flush();
                return .toggle_details;
            },
            0x16 => { // Ctrl-V: attach image from macOS clipboard (screenshot / copied image)
                cursor = line_buf.items.len;
                try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                try out.writeAll("\n");
                try out.flush();
                return .paste_image;
            },
            0x05 => { // Ctrl-E: move to end of line
                if (cursor < line_buf.items.len) {
                    cursor = line_buf.items.len;
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            0x06 => { // Ctrl-F: move right one UTF-8 char
                if (cursor < line_buf.items.len) {
                    cursor = utf8NextBoundary(line_buf.items, cursor);
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            0x0B => { // Ctrl-K: kill from cursor to end of line
                if (cursor < line_buf.items.len) {
                    line_buf.shrinkRetainingCapacity(cursor);
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            0x7F, 0x08 => { // Backspace / DEL: erase one complete UTF-8 codepoint before cursor
                if (cursor > 0) {
                    const prev = utf8PrevBoundary(line_buf.items, cursor);
                    line_buf.replaceRangeAssumeCapacity(prev, cursor - prev, &.{});
                    cursor = prev;
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            0x15 => { // Ctrl-U: delete from start of line to cursor (or clear whole line)
                if (cursor > 0) {
                    line_buf.replaceRangeAssumeCapacity(0, cursor, &.{});
                    cursor = 0;
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                } else if (line_buf.items.len > 0) {
                    line_buf.clearRetainingCapacity();
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            0x17 => { // Ctrl-W: delete previous word before cursor
                if (cursor > 0) {
                    var p = cursor;
                    while (p > 0 and line_buf.items[p - 1] == ' ') p = utf8PrevBoundary(line_buf.items, p);
                    while (p > 0 and line_buf.items[p - 1] != ' ') p = utf8PrevBoundary(line_buf.items, p);
                    line_buf.replaceRangeAssumeCapacity(p, cursor - p, &.{});
                    cursor = p;
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            0x1B => { // ANSI Escape sequences: Bracketed Paste, Shift/Option+Enter, arrows, Home/End, Delete
                // Terminal escape sequences arrive as a single atomic burst (<1ms).
                // A 5ms timeout cleanly ignores a standalone ESC key (even if followed quickly by Enter!).
                if (!hasNextByteQuick(stdin, 5)) continue;
                const b1 = stdin.takeByte() catch continue;
                if (b1 == '[') {
                    // Collect valid CSI parameter/intermediate bytes (0x20..0x3F) until final byte (0x40..0x7E).
                    // Never swallow control bytes like `\r` if a malformed/incomplete CSI sequence arrives!
                    var param_buf: [24]u8 = undefined;
                    var param_len: usize = 0;
                    var final_b: u8 = 0;
                    while (hasNextByteQuick(stdin, 5)) {
                        const nb = stdin.takeByte() catch break;
                        if (nb >= 0x40 and nb <= 0x7E) {
                            final_b = nb;
                            break;
                        }
                        if (nb < 0x20 or nb > 0x3F) {
                            // Unexpected control byte (e.g. '\r'): abort CSI and push it back so Enter is never lost!
                            unread_byte = nb;
                            break;
                        }
                        if (param_len < param_buf.len) {
                            param_buf[param_len] = nb;
                            param_len += 1;
                        }
                    }
                    if (final_b == 0) continue;
                    const params = param_buf[0..param_len];

                    if (final_b == '~' and std.mem.eql(u8, params, "200")) {
                        // Bracketed Paste start (`ESC [ 200 ~`): bulk-read until `ESC [ 201 ~`
                        var paste_buf: std.ArrayList(u8) = .empty;
                        defer paste_buf.deinit(allocator);
                        var prev_cr = false;
                        const end_seq = "\x1b[201~";
                        var match_len: usize = 0;
                        while (true) {
                            const pb = stdin.takeByte() catch break;
                            if (pb == end_seq[match_len]) {
                                match_len += 1;
                                if (match_len == end_seq.len) break;
                                continue;
                            }
                            // Flush any partial prefix of end_seq that didn't complete
                            if (match_len > 0) {
                                for (end_seq[0..match_len]) |eb| {
                                    if (eb >= 0x20) try paste_buf.append(allocator, eb);
                                }
                                match_len = 0;
                                if (pb == end_seq[0]) {
                                    match_len = 1;
                                    continue;
                                }
                            }
                            if (pb == '\r') {
                                try paste_buf.append(allocator, '\n');
                                prev_cr = true;
                            } else if (pb == '\n') {
                                if (!prev_cr) try paste_buf.append(allocator, '\n');
                                prev_cr = false;
                            } else if (pb == '\t') {
                                prev_cr = false;
                                try paste_buf.appendSlice(allocator, "    ");
                            } else if (pb >= 0x20) {
                                prev_cr = false;
                                try paste_buf.append(allocator, pb);
                            } else {
                                prev_cr = false;
                            }
                        }
                        if (paste_buf.items.len > 0) {
                            try line_buf.insertSlice(allocator, cursor, paste_buf.items);
                            cursor += paste_buf.items.len;
                            try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                        } else if (builtin.os.tag == .macos) {
                            // Empty Bracketed Paste (`ESC[200~ESC[201~`): sent by Ghostty/Kitty/WezTerm on Cmd+V
                            // when the macOS clipboard holds an image instead of plain text!
                            cursor = line_buf.items.len;
                            try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                            try out.writeAll("\n");
                            try out.flush();
                            return .paste_image;
                        }
                    } else if (final_b == 'u' and (std.mem.eql(u8, params, "118;9") or std.mem.eql(u8, params, "86;9") or std.mem.eql(u8, params, "118;5"))) {
                        // CSI-u / Kitty keyboard protocol Cmd+V or Ctrl+V -> attach clipboard image!
                        cursor = line_buf.items.len;
                        try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                        try out.writeAll("\n");
                        try out.flush();
                        return .paste_image;
                    } else if ((final_b == 'u' and (std.mem.eql(u8, params, "13;2") or std.mem.eql(u8, params, "13;3") or std.mem.eql(u8, params, "13;5"))) or
                        (final_b == '~' and std.mem.eql(u8, params, "27;2;13")))
                    {
                        // Shift+Enter / Option+Enter / Ctrl+Enter (Kitty / CSI-u / xterm modifyOtherKeys) -> newline
                        try line_buf.insert(allocator, cursor, '\n');
                        cursor += 1;
                        try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                    } else if (params.len == 0) {
                        switch (final_b) {
                            'A' => { // Up arrow (history)
                                if (cmd_history.len > 0) {
                                    if (hist_idx > 0) hist_idx -= 1;
                                    line_buf.clearRetainingCapacity();
                                    try line_buf.appendSlice(allocator, cmd_history[hist_idx]);
                                    cursor = line_buf.items.len;
                                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                                }
                            },
                            'B' => { // Down arrow (history)
                                line_buf.clearRetainingCapacity();
                                if (hist_idx + 1 < cmd_history.len) {
                                    hist_idx += 1;
                                    try line_buf.appendSlice(allocator, cmd_history[hist_idx]);
                                } else {
                                    hist_idx = cmd_history.len;
                                }
                                cursor = line_buf.items.len;
                                try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                            },
                            'C' => { // Right arrow
                                if (cursor < line_buf.items.len) {
                                    cursor = utf8NextBoundary(line_buf.items, cursor);
                                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                                }
                            },
                            'D' => { // Left arrow
                                if (cursor > 0) {
                                    cursor = utf8PrevBoundary(line_buf.items, cursor);
                                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                                }
                            },
                            'H' => { // Home
                                if (cursor > 0) {
                                    cursor = 0;
                                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                                }
                            },
                            'F' => { // End
                                if (cursor < line_buf.items.len) {
                                    cursor = line_buf.items.len;
                                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                                }
                            },
                            else => {},
                        }
                    } else if (final_b == '~' and std.mem.eql(u8, params, "3")) {
                        // Forward Delete: ESC [ 3 ~
                        if (cursor < line_buf.items.len) {
                            const next = utf8NextBoundary(line_buf.items, cursor);
                            line_buf.replaceRangeAssumeCapacity(cursor, next - cursor, &.{});
                            try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                        }
                    } else if (final_b == '~' and std.mem.eql(u8, params, "1")) {
                        if (cursor > 0) {
                            cursor = 0;
                            try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                        }
                    } else if (final_b == '~' and std.mem.eql(u8, params, "4")) {
                        if (cursor < line_buf.items.len) {
                            cursor = line_buf.items.len;
                            try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                        }
                    } else if (std.mem.startsWith(u8, params, "1;") and final_b == 'D' and cursor > 0) {
                        // Modified Left (Option/Ctrl+Left): word jump left
                        while (cursor > 0 and (line_buf.items[cursor - 1] == ' ' or line_buf.items[cursor - 1] == '\n')) cursor = utf8PrevBoundary(line_buf.items, cursor);
                        while (cursor > 0 and line_buf.items[cursor - 1] != ' ' and line_buf.items[cursor - 1] != '\n') cursor = utf8PrevBoundary(line_buf.items, cursor);
                        try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                    } else if (std.mem.startsWith(u8, params, "1;") and final_b == 'C' and cursor < line_buf.items.len) {
                        // Modified Right (Option/Ctrl+Right): word jump right
                        while (cursor < line_buf.items.len and line_buf.items[cursor] != ' ' and line_buf.items[cursor] != '\n') cursor = utf8NextBoundary(line_buf.items, cursor);
                        while (cursor < line_buf.items.len and (line_buf.items[cursor] == ' ' or line_buf.items[cursor] == '\n')) cursor = utf8NextBoundary(line_buf.items, cursor);
                        try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                    }
                } else if (b1 == '\r' or b1 == '\n') {
                    // Option+Enter (macOS Terminal / iTerm2 Meta-Enter): insert literal newline
                    try line_buf.insert(allocator, cursor, '\n');
                    cursor += 1;
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                } else if (b1 == 'O') {
                    if (!hasNextByteQuick(stdin, 5)) continue;
                    const b2 = stdin.takeByte() catch continue;
                    if (b2 == 'H' and cursor > 0) {
                        cursor = 0;
                        try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                    } else if (b2 == 'F' and cursor < line_buf.items.len) {
                        cursor = line_buf.items.len;
                        try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                    } else if (b2 < 0x20) {
                        unread_byte = b2;
                    }
                } else if (b1 == 'b' and cursor > 0) { // macOS Option+Left sends ESC b
                    while (cursor > 0 and (line_buf.items[cursor - 1] == ' ' or line_buf.items[cursor - 1] == '\n')) cursor = utf8PrevBoundary(line_buf.items, cursor);
                    while (cursor > 0 and line_buf.items[cursor - 1] != ' ' and line_buf.items[cursor - 1] != '\n') cursor = utf8PrevBoundary(line_buf.items, cursor);
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                } else if (b1 == 'f' and cursor < line_buf.items.len) { // macOS Option+Right sends ESC f
                    while (cursor < line_buf.items.len and line_buf.items[cursor] != ' ' and line_buf.items[cursor] != '\n') cursor = utf8NextBoundary(line_buf.items, cursor);
                    while (cursor < line_buf.items.len and (line_buf.items[cursor] == ' ' or line_buf.items[cursor] == '\n')) cursor = utf8NextBoundary(line_buf.items, cursor);
                    try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                }
            },
            else => {
                if (b >= 0x20) {
                    var seq: [4]u8 = undefined;
                    const seq_len: usize = if (b < 0x80) 1 else if ((b & 0xE0) == 0xC0) 2 else if ((b & 0xF0) == 0xE0) 3 else if ((b & 0xF8) == 0xF0) 4 else 1;
                    seq[0] = b;
                    var got: usize = 1;
                    while (got < seq_len) {
                        if (!hasNextByteQuick(stdin, 10)) break;
                        const nb = stdin.takeByte() catch break;
                        if ((nb & 0xC0) != 0x80) {
                            // Not a valid UTF-8 continuation byte (e.g. '\r'): push it back so Enter is NEVER swallowed!
                            unread_byte = nb;
                            break;
                        }
                        seq[got] = nb;
                        got += 1;
                    }
                    if (got == seq_len and std.unicode.utf8ValidateSlice(seq[0..got])) {
                        try line_buf.insertSlice(allocator, cursor, seq[0..got]);
                        cursor += got;
                        try redrawInteractiveLine(out, prompt, line_buf.items, cursor, &prev_cursor_row);
                    }
                }
            },
        }
    }
}

pub const ReplOpts = struct {
    resume_latest: bool = false,
    resume_id: ?[]const u8 = null,
    headless_prompt: ?[]const u8 = null,
    max_tool_steps: usize = 40,
};

pub const SessionSummary = struct {
    id: []u8,
    file_path: []u8,
    title: []u8,
    created_ts: i64,
    msg_count: usize,

    pub fn deinit(self: *const SessionSummary, allocator: Allocator) void {
        allocator.free(self.id);
        allocator.free(self.file_path);
        allocator.free(self.title);
    }
};

pub fn sessionDirForCwd(allocator: Allocator, cwd: []const u8) ![]u8 {
    var h = std.hash.Fnv1a_64.init();
    h.update(cwd);
    const hash_v = h.final();
    if (std.c.getenv("HOME")) |home_c| {
        const home = std.mem.sliceTo(home_c, 0);
        if (home.len > 0) {
            return std.fmt.allocPrint(allocator, "{s}/.airmind/sessions/{x:0>16}", .{ home, hash_v });
        }
    }
    return std.fmt.allocPrint(allocator, "/tmp/.airmind_sessions/{x:0>16}", .{hash_v});
}

fn generateSessionId(allocator: Allocator, ts: i64, salt: u64) ![]u8 {
    var h = std.hash.Fnv1a_64.init();
    h.update(std.mem.asBytes(&ts));
    h.update(std.mem.asBytes(&salt));
    const tag: u16 = @truncate(h.final());
    return std.fmt.allocPrint(allocator, "{d}-{x:0>4}", .{ ts, tag });
}

fn extractSessionTitle(allocator: Allocator, history: []const ChatMessage, override_title: ?[]const u8) ![]u8 {
    if (override_title) |ov| {
        const t = std.mem.trim(u8, ov, " \t\r\n");
        if (t.len > 0) {
            const cap = validUtf8PrefixLen(t[0..@min(t.len, 72)]);
            return allocator.dupe(u8, t[0..cap]);
        }
    }
    for (history) |m| {
        if (!std.mem.eql(u8, m.role, "user")) continue;
        // Strip appended `<attached_file ...>` blocks when forming short session title
        const raw = if (std.mem.indexOf(u8, m.content, "\n\n<attached_file ")) |ai| m.content[0..ai] else m.content;
        const t = std.mem.trim(u8, raw, " \t\r\n");
        if (t.len == 0) continue;
        var clean: std.ArrayList(u8) = .empty;
        defer clean.deinit(allocator);
        for (t) |ch| {
            if (clean.items.len >= 72) break;
            try clean.append(allocator, if (ch == '\n' or ch == '\r' or ch == '\t') ' ' else ch);
        }
        const safe = validUtf8PrefixLen(clean.items);
        return allocator.dupe(u8, clean.items[0..safe]);
    }
    return allocator.dupe(u8, "(untitled session)");
}

/// Persist all non-system messages in `history` to `<dir_path>/<session_id>.jsonl`.
pub fn saveSessionJsonl(
    allocator: Allocator,
    io: Io,
    dir_path: []const u8,
    session_id: []const u8,
    cwd: []const u8,
    created_ts: i64,
    history: []const ChatMessage,
    override_title: ?[]const u8,
) !void {
    try Io.Dir.cwd().createDirPath(io, dir_path);
    const file_path = try std.fmt.allocPrint(allocator, "{s}/{s}.jsonl", .{ dir_path, session_id });
    defer allocator.free(file_path);

    const title = try extractSessionTitle(allocator, history, override_title);
    defer allocator.free(title);

    var aw: Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    const w = &aw.writer;

    // Line 1: session metadata
    try w.writeAll("{\"type\":\"meta\",\"v\":1,\"id\":");
    try writeJsonString(w, session_id);
    try w.writeAll(",\"cwd\":");
    try writeJsonString(w, cwd);
    try w.print(",\"created\":{d},\"title\":", .{created_ts});
    try writeJsonString(w, title);
    try w.writeAll("}\n");

    // Lines 2+: conversation messages (skipping system prompt so fresh AGENTS.md is always injected on resume)
    for (history) |m| {
        if (std.mem.eql(u8, m.role, "system")) continue;
        try w.writeAll("{\"type\":\"msg\",\"role\":");
        try writeJsonString(w, m.role);
        try w.writeAll(",\"content\":");
        try writeJsonString(w, m.content);
        if (m.image_pad_count > 1) {
            try w.print(",\"image_tokens\":{d}", .{m.image_pad_count});
        }
        if (m.tool_calls.len > 0) {
            try w.writeAll(",\"tool_calls\":[");
            for (m.tool_calls, 0..) |tc, ti| {
                if (ti > 0) try w.writeAll(",");
                try w.writeAll("{\"name\":");
                try writeJsonString(w, tc.name);
                try w.writeAll(",\"arguments_json\":");
                try writeJsonString(w, tc.arguments_json);
                try w.writeAll("}");
            }
            try w.writeAll("]");
        }
        try w.writeAll("}\n");
    }

    var file = try Io.Dir.cwd().createFile(io, file_path, .{ .truncate = true });
    defer file.close(io);
    try file.writeStreamingAll(io, aw.written());
}

/// Load a saved JSONL session file and append its messages onto `history` (preserving tool_calls!).
pub fn loadSessionJsonl(
    allocator: Allocator,
    io: Io,
    file_path: []const u8,
    history: *std.ArrayList(ChatMessage),
) !SessionSummary {
    const raw = try Io.Dir.cwd().readFileAlloc(io, file_path, allocator, .limited(16 * 1024 * 1024));
    defer allocator.free(raw);

    var id: []u8 = try allocator.dupe(u8, std.fs.path.stem(file_path));
    errdefer allocator.free(id);
    var title: []u8 = try allocator.dupe(u8, "(untitled session)");
    errdefer allocator.free(title);
    var created_ts: i64 = 0;
    var msg_count: usize = 0;

    var it = std.mem.splitScalar(u8, raw, '\n');
    while (it.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r");
        if (line.len == 0) continue;
        const parsed = std.json.parseFromSlice(std.json.Value, allocator, line, .{}) catch continue;
        defer parsed.deinit();
        if (parsed.value != .object) continue;
        const obj = parsed.value.object;
        const typ = if (obj.get("type")) |tv| (if (tv == .string) tv.string else "") else "";

        if (std.mem.eql(u8, typ, "meta")) {
            if (obj.get("id")) |iv| if (iv == .string and iv.string.len > 0) {
                allocator.free(id);
                id = try allocator.dupe(u8, iv.string);
            };
            if (obj.get("title")) |tv| if (tv == .string and tv.string.len > 0) {
                allocator.free(title);
                title = try allocator.dupe(u8, tv.string);
            };
            if (obj.get("created")) |cv| if (cv == .integer) {
                created_ts = cv.integer;
            };
        } else if (std.mem.eql(u8, typ, "msg")) {
            const role_s = if (obj.get("role")) |rv| (if (rv == .string) rv.string else "") else "";
            const content_s = if (obj.get("content")) |cv| (if (cv == .string) cv.string else "") else "";
            const role_static: []const u8 = if (std.mem.eql(u8, role_s, "user"))
                "user"
            else if (std.mem.eql(u8, role_s, "assistant"))
                "assistant"
            else if (std.mem.eql(u8, role_s, "tool"))
                "tool"
            else
                continue;

            var tc_list: []ToolCallMsg = &.{};
            if (obj.get("tool_calls")) |tcv| {
                if (tcv == .array and tcv.array.items.len > 0) {
                    var arr = try allocator.alloc(ToolCallMsg, tcv.array.items.len);
                    var n_ok: usize = 0;
                    for (tcv.array.items) |item| {
                        if (item != .object) continue;
                        const nm = if (item.object.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                        const ag = if (item.object.get("arguments_json")) |av| (if (av == .string) av.string else "{}") else "{}";
                        if (nm.len == 0) continue;
                        arr[n_ok] = .{
                            .name = try allocator.dupe(u8, nm),
                            .arguments_json = try allocator.dupe(u8, ag),
                        };
                        n_ok += 1;
                    }
                    if (n_ok == arr.len) {
                        tc_list = arr;
                    } else if (n_ok > 0) {
                        tc_list = try allocator.realloc(arr, n_ok);
                    } else {
                        allocator.free(arr);
                    }
                }
            }
            const img_toks: usize = if (obj.get("image_tokens")) |itv| (if (itv == .integer and itv.integer > 0) @intCast(itv.integer) else 0) else 0;
            try history.append(allocator, .{
                .role = role_static,
                .content = try allocator.dupe(u8, content_s),
                .tool_calls = tc_list,
                .image_pad_count = img_toks,
            });
            msg_count += 1;
        }
    }

    return .{
        .id = id,
        .file_path = try allocator.dupe(u8, file_path),
        .title = title,
        .created_ts = created_ts,
        .msg_count = msg_count,
    };
}

/// List saved sessions in `dir_path`, sorted newest-first.
pub fn listSessionsForDir(allocator: Allocator, io: Io, dir_path: []const u8) ![]SessionSummary {
    var dir = Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return try allocator.alloc(SessionSummary, 0);
    defer dir.close(io);

    var names: std.ArrayList([]u8) = .empty;
    defer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".jsonl")) continue;
        try names.append(allocator, try allocator.dupe(u8, entry.name));
    }
    // Descending sort by `<ts>-<hex>.jsonl` filename puts newest sessions first
    std.mem.sort([]u8, names.items, {}, struct {
        fn cmp(_: void, a: []u8, b: []u8) bool {
            return std.mem.order(u8, b, a) == .lt;
        }
    }.cmp);

    var res: std.ArrayList(SessionSummary) = .empty;
    errdefer {
        for (res.items) |*s| s.deinit(allocator);
        res.deinit(allocator);
    }
    const max_scan = @min(names.items.len, 30);
    for (names.items[0..max_scan]) |fname| {
        const fpath = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, fname });
        errdefer allocator.free(fpath);
        const raw = Io.Dir.cwd().readFileAlloc(io, fpath, allocator, .limited(16 * 1024 * 1024)) catch {
            allocator.free(fpath);
            continue;
        };
        defer allocator.free(raw);

        var id: []u8 = try allocator.dupe(u8, std.fs.path.stem(fname));
        var title: []u8 = try allocator.dupe(u8, "(untitled session)");
        var created_ts: i64 = 0;
        var msg_count: usize = 0;
        var line_it = std.mem.splitScalar(u8, raw, '\n');
        var line_no: usize = 0;
        while (line_it.next()) |lr| {
            const line = std.mem.trim(u8, lr, " \t\r");
            if (line.len == 0) continue;
            if (line_no == 0) {
                if (std.json.parseFromSlice(std.json.Value, allocator, line, .{})) |p| {
                    defer p.deinit();
                    if (p.value == .object) {
                        if (p.value.object.get("id")) |iv| if (iv == .string and iv.string.len > 0) {
                            allocator.free(id);
                            id = try allocator.dupe(u8, iv.string);
                        };
                        if (p.value.object.get("title")) |tv| if (tv == .string and tv.string.len > 0) {
                            allocator.free(title);
                            title = try allocator.dupe(u8, tv.string);
                        };
                        if (p.value.object.get("created")) |cv| if (cv == .integer) {
                            created_ts = cv.integer;
                        };
                    }
                } else |_| {}
            } else if (std.mem.indexOf(u8, line, "\"type\":\"msg\"") != null) {
                msg_count += 1;
            }
            line_no += 1;
        }
        try res.append(allocator, .{
            .id = id,
            .file_path = fpath,
            .title = title,
            .created_ts = created_ts,
            .msg_count = msg_count,
        });
    }
    return try res.toOwnedSlice(allocator);
}

const SemanticCompactResult = struct {
    compacted_msgs: usize,
    kept_msgs: usize,
    freed_bytes: usize,
    summary_preview: []u8,
    used_llm: bool,

    fn deinit(self: *SemanticCompactResult, allocator: Allocator) void {
        allocator.free(self.summary_preview);
    }
};

/// Real LLM-backed semantic compaction (Pi-style): summarizes older conversation turns via the local
/// Qwen4 model while keeping the most recent 4 messages verbatim, preserving file paths, edits, and decisions.
/// Falls back cleanly to mechanical compaction if history is short or generation yields empty text.
fn semanticCompactHistory(
    allocator: Allocator,
    io: Io,
    session: *Session,
    history: *std.ArrayList(ChatMessage),
    base_params: GenParams,
) !SemanticCompactResult {
    const start_idx: usize = if (history.items.len > 0 and std.mem.eql(u8, history.items[0].role, "system")) 1 else 0;
    const conv_len = history.items.len - start_idx;
    if (conv_len <= 5) {
        const freed = try compactHistoryStage(allocator, history, true);
        session.reset();
        return .{
            .compacted_msgs = 0,
            .kept_msgs = history.items.len,
            .freed_bytes = freed,
            .summary_preview = try allocator.dupe(u8, ""),
            .used_llm = false,
        };
    }

    // Keep the most recent 4 messages verbatim (never starting on an orphaned `role: "tool"` message)
    var split_idx: usize = history.items.len - 4;
    while (split_idx > start_idx + 1 and std.mem.eql(u8, history.items[split_idx].role, "tool")) {
        split_idx -= 1;
    }
    if (split_idx <= start_idx + 1) {
        const freed = try compactHistoryStage(allocator, history, true);
        session.reset();
        return .{
            .compacted_msgs = 0,
            .kept_msgs = history.items.len,
            .freed_bytes = freed,
            .summary_preview = try allocator.dupe(u8, ""),
            .used_llm = false,
        };
    }

    // Build bounded transcript (<= 14 KiB) of `history[start_idx..split_idx]`
    var old_bytes: usize = 0;
    var transcript: std.ArrayList(u8) = .empty;
    defer transcript.deinit(allocator);
    const max_transcript_bytes: usize = 14 * 1024;
    for (history.items[start_idx..split_idx]) |m| {
        old_bytes += m.content.len;
        if (transcript.items.len >= max_transcript_bytes) continue;
        try transcript.appendSlice(allocator, "[");
        try transcript.appendSlice(allocator, m.role);
        try transcript.appendSlice(allocator, "] ");
        const cap_m = validUtf8PrefixLen(m.content[0..@min(m.content.len, 900)]);
        try transcript.appendSlice(allocator, m.content[0..cap_m]);
        if (cap_m < m.content.len) try transcript.appendSlice(allocator, " ...[truncated]");
        for (m.tool_calls) |tc| {
            old_bytes += tc.arguments_json.len;
            const cap_a = validUtf8PrefixLen(tc.arguments_json[0..@min(tc.arguments_json.len, 200)]);
            try transcript.appendSlice(allocator, "\n  tool_call: ");
            try transcript.appendSlice(allocator, tc.name);
            try transcript.appendSlice(allocator, "(");
            try transcript.appendSlice(allocator, tc.arguments_json[0..cap_a]);
            try transcript.appendSlice(allocator, ")");
        }
        try transcript.append(allocator, '\n');
    }

    const comp_prompt_user = try std.fmt.allocPrint(allocator,
        \\Summarize the conversation transcript below into a compact structured handoff note so work can continue without losing context.
        \\Include exact bullet sections:
        \\1. Goal & User Requests
        \\2. Files Read / Modified (exact paths & key symbols)
        \\3. Key Findings, Fixes & Decisions
        \\4. Current Status & Next Steps
        \\Keep it factual, concise (under 300 words), and in the same language as the user.
        \\
        \\--- TRANSCRIPT ---
        \\{s}
    , .{transcript.items});
    defer allocator.free(comp_prompt_user);

    const comp_msgs = [_]ChatMessage{
        .{ .role = "system", .content = "You are a precise technical summarizer for a coding agent." },
        .{ .role = "user", .content = comp_prompt_user },
    };
    const comp_prompt = try formatChatPromptWithEffort(allocator, &comp_msgs, &.{}, .off);
    defer allocator.free(comp_prompt);
    const comp_ids = try session.tok.encode(allocator, comp_prompt);
    defer allocator.free(comp_ids);

    // Run local model on clean state to produce semantic summary
    session.reset();
    var comp_params = base_params;
    comp_params.max_tokens = 640;
    comp_params.temperature = 0.0;
    comp_params.repeat_penalty = 1.05;
    comp_params.think_budget = 0;

    var summary_raw: std.ArrayList(u8) = .empty;
    defer summary_raw.deinit(allocator);
    const CompCb = struct {
        alloc: Allocator,
        buf: *std.ArrayList(u8),
        fn onChunk(ctx: @This(), chunk: []const u8) !void {
            try ctx.buf.appendSlice(ctx.alloc, chunk);
        }
    };
    _ = session.generate(io, comp_ids, comp_params, CompCb{ .alloc = allocator, .buf = &summary_raw }, CompCb.onChunk) catch {
        const freed = try compactHistoryStage(allocator, history, true);
        session.reset();
        return .{
            .compacted_msgs = 0,
            .kept_msgs = history.items.len,
            .freed_bytes = freed,
            .summary_preview = try allocator.dupe(u8, ""),
            .used_llm = false,
        };
    };
    session.reset();

    const split_s = splitThinkReply(summary_raw.items, false);
    const clean_summary = std.mem.trim(u8, split_s.visible, " \t\r\n");
    if (clean_summary.len < 16) {
        const freed = try compactHistoryStage(allocator, history, true);
        return .{
            .compacted_msgs = 0,
            .kept_msgs = history.items.len,
            .freed_bytes = freed,
            .summary_preview = try allocator.dupe(u8, ""),
            .used_llm = false,
        };
    }

    const n_compacted = split_idx - start_idx;
    const summary_msg = try std.fmt.allocPrint(allocator, "[Compacted conversation summary covering {d} earlier messages]\n{s}", .{ n_compacted, clean_summary });
    errdefer allocator.free(summary_msg);
    const ack_msg = try allocator.dupe(u8, "Understood. I have the compacted context summary and will continue seamlessly from here.");
    errdefer allocator.free(ack_msg);

    // Rebuild history: [system?] + [summary user, ack assistant] + verbatim tail [split_idx..]
    var new_hist: std.ArrayList(ChatMessage) = .empty;
    errdefer new_hist.deinit(allocator);
    if (start_idx == 1) try new_hist.append(allocator, history.items[0]);
    try new_hist.append(allocator, .{ .role = "user", .content = summary_msg });
    try new_hist.append(allocator, .{ .role = "assistant", .content = ack_msg });
    for (history.items[split_idx..]) |m| try new_hist.append(allocator, m);

    for (history.items[start_idx..split_idx]) |m| freeChatMessage(allocator, m);
    history.deinit(allocator);
    history.* = new_hist;

    const new_bytes = summary_msg.len + ack_msg.len;
    const freed_bytes = if (old_bytes > new_bytes) old_bytes - new_bytes else 0;
    const prev_cap = validUtf8PrefixLen(clean_summary[0..@min(clean_summary.len, 240)]);
    return .{
        .compacted_msgs = n_compacted,
        .kept_msgs = history.items.len,
        .freed_bytes = freed_bytes,
        .summary_preview = try allocator.dupe(u8, clean_summary[0..prev_cap]),
        .used_llm = true,
    };
}

/// Replay the most recent user/assistant exchanges to the terminal after `--continue` or `/resume`
/// so the user immediately sees where the conversation left off (stripping hidden `<think>` and raw tool walls).
fn printResumedTranscript(out: *Io.Writer, history: []const ChatMessage, th: agent.Theme) !void {
    const start_idx: usize = if (history.len > 0 and std.mem.eql(u8, history[0].role, "system")) 1 else 0;
    if (history.len <= start_idx) return;

    // Collect indices of user/assistant messages (skipping raw `tool` payloads; tool names show as compact badges!)
    var vis_count: usize = 0;
    for (history[start_idx..]) |m| {
        if (std.mem.eql(u8, m.role, "user") or std.mem.eql(u8, m.role, "assistant")) vis_count += 1;
    }
    if (vis_count == 0) return;

    const max_show: usize = 8;
    const skip_first: usize = if (vis_count > max_show) vis_count - max_show else 0;
    if (skip_first > 0) {
        try out.print("{s}── Resumed History (showing last {d} of {d} turns) ──{s}\n", .{ th.dim, max_show, vis_count, th.reset });
    } else {
        try out.print("{s}── Resumed History ({d} messages) ──{s}\n", .{ th.dim, vis_count, th.reset });
    }

    var seen: usize = 0;
    for (history[start_idx..]) |m| {
        if (!std.mem.eql(u8, m.role, "user") and !std.mem.eql(u8, m.role, "assistant")) continue;
        seen += 1;
        if (seen <= skip_first) continue;

        if (std.mem.eql(u8, m.role, "user")) {
            const has_att = std.mem.indexOf(u8, m.content, "\n\n<attached_file ");
            const body_raw = if (has_att) |ai| m.content[0..ai] else m.content;
            const body = std.mem.trim(u8, body_raw, " \t\r\n");
            const cap = validUtf8PrefixLen(body[0..@min(body.len, 400)]);
            try out.print("{s}You>{s} {s}{s}{s}\n", .{
                th.purple_b, th.reset,
                body[0..cap],
                if (cap < body.len) " ..." else "",
                if (has_att != null) " \x1b[2m[+attached file]\x1b[0m" else "",
            });
        } else {
            const split = splitThinkReply(m.content, std.mem.indexOf(u8, m.content, "</think>") != null);
            const body = std.mem.trim(u8, split.visible, " \t\r\n");
            if (body.len > 0) {
                const cap = validUtf8PrefixLen(body[0..@min(body.len, 600)]);
                try out.print("{s}Agent>{s} {s}{s}\n", .{
                    th.cyan_b, th.reset,
                    body[0..cap],
                    if (cap < body.len) " ..." else "",
                });
            }
            if (m.tool_calls.len > 0) {
                try out.print("  {s}[tools:", .{th.dim});
                for (m.tool_calls, 0..) |tc, ti| {
                    try out.print("{s} {s}", .{ if (ti > 0) "," else "", tc.name });
                }
                try out.print("]{s}\n", .{th.reset});
            }
        }
    }
    try out.print("{s}────────────────────────────────────{s}\n", .{ th.dim, th.reset });
}

pub fn runRepl(
    allocator: Allocator,
    io: Io,
    session: *Session,
    out: *Io.Writer,
    base_params: GenParams,
    initial_effort: ReasoningEffort,
    system_prompt: ?[]const u8,
    initial_agent_mode: bool,
    initial_yolo: bool,
    model_fp: u64,
) !void {
    return runReplWithOpts(allocator, io, session, out, base_params, initial_effort, system_prompt, initial_agent_mode, initial_yolo, model_fp, .{});
}

pub fn runReplWithOpts(
    allocator: Allocator,
    io: Io,
    session: *Session,
    out: *Io.Writer,
    base_params: GenParams,
    initial_effort: ReasoningEffort,
    system_prompt: ?[]const u8,
    initial_agent_mode: bool,
    initial_yolo: bool,
    model_fp: u64,
    opts: ReplOpts,
) !void {
    const is_headless = (opts.headless_prompt != null);
    var err_buf: [4096]u8 = undefined;
    var stderr_writer_impl: Io.File.Writer = .init(.stderr(), io, &err_buf);
    // In headless `-p` mode: all banners/tools/diffs/stats go to `stderr` so `stdout` is 100% clean final text!
    const ui_out: *Io.Writer = if (is_headless) &stderr_writer_impl.interface else out;
    var effort = initial_effort;
    var agent_mode = initial_agent_mode;
    var yolo_mode = initial_yolo;
    var thermal_mode = base_params.thermal_mode;
    var history: std.ArrayList(ChatMessage) = .empty;
    defer {
        freeChatHistory(allocator, &history);
        history.deinit(allocator);
    }

    // Install SIGINT handler so Ctrl-C interrupts active generation/prefill/tool loops without exiting the REPL!
    var old_sigint: std.posix.Sigaction = undefined;
    if (builtin.os.tag != .windows) {
        const sa = std.posix.Sigaction{
            .handler = .{ .handler = handleReplSigint },
            .mask = std.posix.sigemptyset(),
            .flags = std.posix.SA.RESTART,
        };
        std.posix.sigaction(std.posix.SIG.INT, &sa, &old_sigint);
    }
    defer if (builtin.os.tag != .windows) {
        std.posix.sigaction(std.posix.SIG.INT, &old_sigint, null);
    };

    const resetSystemPrompt = struct {
        fn init(alloc: Allocator, io_arg: Io, hist: *std.ArrayList(ChatMessage), sp: ?[]const u8, is_agent: bool) ![]u8 {
            if (is_agent) {
                const apr = try agent.buildAgentSystemPromptWithDocs(alloc, io_arg, sp);
                try hist.append(alloc, .{ .role = "system", .content = apr.prompt });
                return apr.loaded_docs;
            } else if (sp) |s| {
                try hist.append(alloc, .{ .role = "system", .content = try alloc.dupe(u8, s) });
            }
            return try alloc.dupe(u8, "");
        }
    }.init;
    const loaded_docs_str = try resetSystemPrompt(allocator, io, &history, system_prompt, agent_mode);
    defer allocator.free(loaded_docs_str);

    var synced_hist_len: usize = 0;
    var need_close_assistant: bool = false;
    var interrupt_close_prefix: []const u8 = "";

    // Pre-fill static system prompt + tools into GPU KV/GDN cache right at startup so the first "hello" replies instantly!
    if (agent_mode) {
        const pre_prompt = try formatChatPromptWithEffort(allocator, history.items, &agent.AGENT_TOOLS_JSON, effort);
        defer allocator.free(pre_prompt);
        // Strip the trailing `<|im_start|>assistant\n<think>...` suffix so it stops cleanly right after system `<|im_end|>\n`!
        const suffix = if (effort == .off) "<|im_start|>assistant\n<think></think>\n" else "<|im_start|>assistant\n<think>";
        const static_prefix = if (std.mem.endsWith(u8, pre_prompt, suffix))
            pre_prompt[0 .. pre_prompt.len - suffix.len]
        else
            pre_prompt;
        const pre_ids = try session.tok.encode(allocator, static_prefix);
        defer allocator.free(pre_ids);
        const t_p0 = Io.Clock.awake.now(io);
        const from_disk = try session.prefillPrefix(io, pre_ids, model_fp, true);
        if (session.fed_tokens.items.len == pre_ids.len and pre_ids.len > 0) {
            synced_hist_len = history.items.len;
            need_close_assistant = false;
        }
        const pre_ms = @as(f64, @floatFromInt(t_p0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
        const th_err = agent.Theme.detect(2);
        if (from_disk) {
            std.debug.print("{s}[airmind-agent]{s} {s}Restored {d} cached system+tool tokens from disk in {d:.0}ms (instant!){s}\n", .{
                th_err.dim, th_err.reset, th_err.cyan_b, pre_ids.len, pre_ms, th_err.reset,
            });
        } else {
            std.debug.print("{s}[airmind-agent]{s} {s}Ready! Pre-cached {d} system+tool tokens in {d:.1}s (saved for instant future launches){s}\n", .{
                th_err.dim, th_err.reset, th_err.green_b, pre_ids.len, pre_ms / 1000.0, th_err.reset,
            });
        }
    }

    const th = agent.Theme.detect(if (is_headless) 2 else 1);
    var cwd_buf: [512]u8 = undefined;
    const cwd_str = agent.getCwdBuf(&cwd_buf);

    const session_dir = try sessionDirForCwd(allocator, cwd_str);
    defer allocator.free(session_dir);
    var current_session_created: i64 = @intCast(@divTrunc(Io.Clock.real.now(io).nanoseconds, 1_000_000_000));
    var current_session_id: []u8 = try generateSessionId(allocator, current_session_created, model_fp);
    defer allocator.free(current_session_id);
    var current_session_title: ?[]u8 = null;
    defer if (current_session_title) |t| allocator.free(t);

    // Optional `--continue` / `--resume [id]` startup session restoration
    var resumed_on_startup = false;
    if (opts.resume_latest or opts.resume_id != null) {
        const saved = listSessionsForDir(allocator, io, session_dir) catch &.{};
        defer {
            for (saved) |*s| s.deinit(allocator);
            allocator.free(saved);
        }
        var target_idx: ?usize = null;
        if (opts.resume_id) |rid| {
            for (saved, 0..) |s, si| {
                if (std.mem.eql(u8, s.id, rid) or std.mem.startsWith(u8, s.id, rid)) {
                    target_idx = si;
                    break;
                }
            }
        } else if (saved.len > 0) {
            target_idx = 0;
        }
        if (target_idx) |ti| {
            var loaded = loadSessionJsonl(allocator, io, saved[ti].file_path, &history) catch null;
            if (loaded) |*lm| {
                defer lm.deinit(allocator);
                allocator.free(current_session_id);
                current_session_id = try allocator.dupe(u8, lm.id);
                if (lm.created_ts > 0) current_session_created = lm.created_ts;
                synced_hist_len = 0;
                need_close_assistant = false;
                resumed_on_startup = true;
                try ui_out.print("{s}[resumed]{s} session {s}{s}{s} ({d} msgs) — \"{s}\"\n", .{
                    th.cyan_b, th.reset, th.teal, lm.id, th.reset, lm.msg_count, lm.title,
                });
                try ui_out.flush();
            }
        } else if (opts.resume_id) |rid| {
            try ui_out.print("{s}[resume]{s} session '{s}' not found in this workspace; starting fresh.\n", .{ th.gold_b, th.reset, rid });
            try ui_out.flush();
        }
    }

    if (!is_headless) {
        try out.print(
            \\{s}AirMind{s} local coding agent REPL {s}(backend={s}, ctx={d}, think={s}, agent={s}, yolo={s}){s}
            \\{s}Workspace:{s} {s}
            \\{s}Tools:{s} {s}list_files, read_outline, read_file, grep_files, web_search, web_fetch, plot_chart{s} {s}(auto){s} | {s}write_file, edit_file, run_shell{s} {s}(approve){s}
            \\{s}Commands: /agent | /yolo | /think | /power | /undo | /resume | /fork | /skills | /compact | /clear | /quit (@path file, Tab: steer, Ctrl-O: details){s}
            \\
        , .{
            th.cyan_b, th.reset, th.dim,
            if (session.use_gpu) "metal" else "cpu",
            session.max_ctx,
            effort.label(),
            if (agent_mode) "on" else "off",
            if (yolo_mode) "on" else "off",
            th.reset,
            th.dim, th.reset, cwd_str,
            th.dim, th.reset, th.blue, th.reset, th.dim, th.reset, th.gold_b, th.reset, th.dim, th.reset,
            th.dim, th.reset,
        });
        if (loaded_docs_str.len > 0) {
            try out.print("{s}Instructions:{s} {s}{s}{s}\n", .{ th.dim, th.reset, th.teal, loaded_docs_str, th.reset });
        }
        if (resumed_on_startup) {
            try printResumedTranscript(out, history.items, th);
        }
        try out.flush();
    }

    var undo_stack = agent.UndoStack{};
    defer undo_stack.deinit(allocator);

    var stdin_buf: [4096]u8 = undefined;
    var stdin_reader_impl: Io.File.Reader = .init(.stdin(), io, &stdin_buf);
    const stdin = &stdin_reader_impl.interface;

    var line_buf: std.ArrayList(u8) = .empty;
    defer line_buf.deinit(allocator);
    var cmd_history: std.ArrayList([]u8) = .empty;
    defer {
        for (cmd_history.items) |h| allocator.free(h);
        cmd_history.deinit(allocator);
    }
    var last_stats: ?GenStats = null;
    var show_details: bool = false;
    var expanded_prompt_rows: usize = 0; // Visual rows of last Ctrl-O expanded block (for in-place collapse!)
    var last_turn_inline_rows: usize = 0; // Visual rows of last turn if it rendered inline thinking/tool boxes
    var last_turn_trace: std.ArrayList(u8) = .empty;
    defer last_turn_trace.deinit(allocator);
    var turn_screen_buf: std.ArrayList(u8) = .empty;
    defer turn_screen_buf.deinit(allocator);
    var turn_compact_buf: std.ArrayList(u8) = .empty;
    defer turn_compact_buf.deinit(allocator);

    // Lazy native Qwen4 Vision Encoder (loads models/mmproj-F16.gguf on first image paste/drag; 0 RAM for pure text!)
    var vis_enc: if (builtin.os.tag == .macos) ?vision.VisionEncoder else ?void = null;
    defer if (builtin.os.tag == .macos) {
        if (vis_enc) |*v| v.deinit();
    };
    var pending_img: if (builtin.os.tag == .macos) ?vision.VisionEmbedding else ?void = null;
    defer if (builtin.os.tag == .macos) {
        if (pending_img) |*p| p.deinit(allocator);
    };
    // Crisp Retina-readable vision pixel budgets: ~1.05M px (e.g. 1248x832 = 1014 tok) on 16 GiB,
    // ~1.57M px (e.g. 1568x992 = 1519 tok) on >=32K ctx Macs so screenshot text stays razor sharp!
    const img_max_pixels: u32 = if (session.max_ctx >= 32768) 1_572_864 else 1_048_576;

    var prompt_buf: [80]u8 = undefined;
    var headless_ran: bool = false;
    while (true) {
        var trimmed: []const u8 = "";
        if (is_headless) {
            if (headless_ran) break;
            headless_ran = true;
            trimmed = std.mem.trim(u8, opts.headless_prompt.?, " \t\r\n");
            if (trimmed.len == 0) break;
        } else {
            try out.writeAll("\n");
            // Compact Pi-style status bar (git branch, context usage, thinking effort, power mode, session id)
            const cur_pos_sb = session.currentPos();
            const ctx_pct_sb: usize = if (session.max_ctx > 0) (cur_pos_sb * 100) / session.max_ctx else 0;
            const git_br = agent.detectGitBranch(allocator, io);
            defer if (git_br) |gb| allocator.free(gb);
            if (git_br) |gb| {
                try out.print("{s}── git:{s} · ctx {d:.1}K/{d:.0}K ({d}%) · think:{s} · power:{s} · {s} ──{s}\n", .{
                    th.dim, gb,
                    @as(f64, @floatFromInt(cur_pos_sb)) / 1000.0,
                    @as(f64, @floatFromInt(session.max_ctx)) / 1000.0,
                    ctx_pct_sb, effort.label(), thermal_mode.label(), current_session_id, th.reset,
                });
            } else {
                try out.print("{s}── ctx {d:.1}K/{d:.0}K ({d}%) · think:{s} · power:{s} · {s} ──{s}\n", .{
                    th.dim,
                    @as(f64, @floatFromInt(cur_pos_sb)) / 1000.0,
                    @as(f64, @floatFromInt(session.max_ctx)) / 1000.0,
                    ctx_pct_sb, effort.label(), thermal_mode.label(), current_session_id, th.reset,
                });
            }
            try out.flush();
            const has_img_attached = if (builtin.os.tag == .macos) (pending_img != null) else false;
            const prompt_label = try std.fmt.bufPrint(&prompt_buf, "{s}{s}{s}{s}", .{
                th.purple_b,
                if (agent_mode) "Agent" else "You",
                if (has_img_attached) " [img]> " else "> ",
                th.reset,
            });

            const rl_res = try readLineInteractive(allocator, stdin, out, prompt_label, &line_buf, cmd_history.items);
            if (rl_res == .eof) {
                try out.writeAll("\nBye.\n");
                try out.flush();
                break;
            }
            if (rl_res == .paste_image) {
                if (builtin.os.tag == .macos) {
                    if (session.gpu_eng) |*gpu| {
                        if (vis_enc == null) {
                            if (vision.discoverMmprojPath(allocator, io)) |mp| {
                                defer allocator.free(mp);
                                vis_enc = vision.VisionEncoder.init(allocator, io, gpu, mp) catch |err| blk_ve: {
                                    try out.print("{s}[vision error] Failed to load {s}: {s}{s}\n", .{ th.red_b, mp, @errorName(err), th.reset });
                                    break :blk_ve null;
                                };
                            } else {
                                try out.print("{s}[vision] mmproj-F16.gguf not found. Download it with: airmind setup --mmproj{s}\n", .{ th.gold_b, th.reset });
                            }
                        }
                        if (vis_enc) |*ve| {
                            if (ve.encodeClipboard(img_max_pixels)) |emb| {
                                if (pending_img) |*old| old.deinit(allocator);
                                pending_img = emb;
                                try out.print("{s}[image attached: clipboard {d}x{d} -> {d} vision tokens ({d:.0}ms); type your question and press Enter]{s}\n", .{
                                    th.cyan, emb.img_w, emb.img_h, emb.n_tokens, emb.encode_ms, th.reset,
                                });
                            } else |err| {
                                try out.print("{s}[vision] Clipboard has no image ({s}). Copy an image/screenshot first, or drag an image file path here.{s}\n", .{
                                    th.gold_b, @errorName(err), th.reset,
                                });
                            }
                        }
                    } else {
                        try out.print("{s}[vision] Image analysis requires Metal GPU mode.{s}\n", .{ th.gold_b, th.reset });
                    }
                } else {
                    try out.writeAll("[vision] Clipboard image paste is supported on macOS Metal builds.\n");
                }
                try out.flush();
                continue;
            }
            if (rl_res == .toggle_details) {
                show_details = !show_details;
                const ts = getTerminalSize();
                const is_tty_out = (builtin.os.tag != .windows and std.c.isatty(1) != 0);
                const prompt_pad_rows: usize = if (line_buf.items.len == 0) 1 else 2;
                if (!show_details and expanded_prompt_rows > 0 and is_tty_out) {
                    const up_rows = expanded_prompt_rows + prompt_pad_rows;
                    if (up_rows < ts.rows) {
                        try out.print("\x1b[{d}A\r\x1b[J", .{up_rows});
                    }
                    expanded_prompt_rows = 0;
                } else if (!show_details and last_turn_inline_rows > 0 and is_tty_out) {
                    const up_rows = last_turn_inline_rows + prompt_pad_rows;
                    if (up_rows < ts.rows) {
                        try out.print("\x1b[{d}A\r\x1b[J", .{up_rows});
                        try out.writeAll(turn_compact_buf.items);
                    }
                    last_turn_inline_rows = 0;
                    expanded_prompt_rows = 0;
                } else {
                    expanded_prompt_rows = 0;
                }
                if (show_details) {
                    var blk_aw: Io.Writer.Allocating = .init(allocator);
                    defer blk_aw.deinit();
                    try blk_aw.writer.print("{s}[execution details (Ctrl-O): expanded]{s}\n", .{ th.cyan, th.reset });
                    if (last_turn_trace.items.len > 0) {
                        try blk_aw.writer.print("{s}── Last Turn Execution Details ──{s}\n", .{ th.dim, th.reset });
                        const max_trace_rows: usize = @min(@as(usize, 18), if (ts.rows > 12) ts.rows / 2 else 6);
                        var used_rows: usize = 0;
                        var hidden_lines: usize = 0;
                        var lit = std.mem.splitScalar(u8, last_turn_trace.items, '\n');
                        while (lit.next()) |ln| {
                            if (ln.len == 0 and lit.peek() == null) break;
                            const ln_rows: usize = calcVisualPos(0, ln, ts.cols).row + 1;
                            if (used_rows + ln_rows <= max_trace_rows) {
                                try blk_aw.writer.writeAll(ln);
                                try blk_aw.writer.writeAll("\x1b[0m\n");
                                used_rows += ln_rows;
                            } else {
                                hidden_lines += 1;
                            }
                        }
                        if (hidden_lines > 0) {
                            try blk_aw.writer.print("{s}... (+{d} more lines clipped to fit terminal height){s}\n", .{ th.dim, hidden_lines, th.reset });
                        }
                        try blk_aw.writer.print("{s}─────────────────────────────────{s}\n", .{ th.dim, th.reset });
                    } else {
                        try blk_aw.writer.print("{s}(no execution details recorded yet; future turns will stream thinking & tool outputs){s}\n", .{ th.dim, th.reset });
                    }
                    const rendered = blk_aw.written();
                    try out.writeAll(rendered);
                    const vis_rows = calcVisualPos(0, rendered, ts.cols).row;
                    if (is_tty_out and vis_rows > 0) {
                        expanded_prompt_rows = @min(vis_rows, if (ts.rows > 3) ts.rows - 3 else 1);
                    }
                } else {
                    try out.print("{s}[execution details (Ctrl-O): collapsed]{s}\n", .{ th.cyan, th.reset });
                }
                try out.flush();
                continue;
            }
            expanded_prompt_rows = 0;
            last_turn_inline_rows = 0;
            trimmed = std.mem.trim(u8, line_buf.items, " \t\r\n");
            if (trimmed.len == 0) continue;
        }
        if (cmd_history.items.len == 0 or !std.mem.eql(u8, cmd_history.items[cmd_history.items.len - 1], trimmed)) {
            if (cmd_history.items.len >= 50) {
                allocator.free(cmd_history.orderedRemove(0));
            }
            try cmd_history.append(allocator, try allocator.dupe(u8, trimmed));
        }

        if (std.mem.eql(u8, trimmed, "/quit") or std.mem.eql(u8, trimmed, "/exit")) {
            try out.writeAll("Bye.\n");
            try out.flush();
            break;
        }
        if (std.mem.eql(u8, trimmed, "/clear") or std.mem.eql(u8, trimmed, "/reset")) {
            session.reset();
            synced_hist_len = 0;
            need_close_assistant = false;
            interrupt_close_prefix = "";
            freeChatHistory(allocator, &history);
            const _d1 = try resetSystemPrompt(allocator, io, &history, system_prompt, agent_mode);
            allocator.free(_d1);
            if (agent_mode) {
                const pre_p = try formatChatPromptWithEffort(allocator, history.items, &agent.AGENT_TOOLS_JSON, effort);
                defer allocator.free(pre_p);
                const sfx = if (effort == .off) "<|im_start|>assistant\n<think></think>\n" else "<|im_start|>assistant\n<think>";
                const spref = if (std.mem.endsWith(u8, pre_p, sfx)) pre_p[0 .. pre_p.len - sfx.len] else pre_p;
                const pids = try session.tok.encode(allocator, spref);
                defer allocator.free(pids);
                _ = session.prefillPrefix(io, pids, model_fp, false) catch false;
                if (session.fed_tokens.items.len == pids.len and pids.len > 0) {
                    synced_hist_len = history.items.len;
                }
            }
            // Start a fresh session ID so `/clear` never overwrites the previous saved JSONL session!
            current_session_created = @intCast(@divTrunc(Io.Clock.real.now(io).nanoseconds, 1_000_000_000));
            allocator.free(current_session_id);
            current_session_id = try generateSessionId(allocator, current_session_created, model_fp ^ @as(u64, @intCast(cmd_history.items.len)));
            if (current_session_title) |t| {
                allocator.free(t);
                current_session_title = null;
            }
            try out.print("[context cleared — new session {s} (system cache ready)]\n", .{current_session_id});
            try out.flush();
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/think")) {
            effort = switch (effort) {
                .off => .low,
                .low => .high,
                .high => .off,
            };
            synced_hist_len = 0;
            need_close_assistant = false;
            try out.print("[thinking mode: {s}{s}]\n", .{
                effort.label(),
                if (effort == .low) " (balanced, max 384 think tok)" else "",
            });
            try out.flush();
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/agent")) {
            agent_mode = !agent_mode;
            session.reset();
            synced_hist_len = 0;
            need_close_assistant = false;
            freeChatHistory(allocator, &history);
            const _d2 = try resetSystemPrompt(allocator, io, &history, system_prompt, agent_mode);
            allocator.free(_d2);
            try out.print("[agent tools: {s} (context reset)]\n", .{if (agent_mode) "on" else "off"});
            try out.flush();
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/yolo")) {
            yolo_mode = !yolo_mode;
            try out.print("[yolo auto-approve: {s}]\n", .{if (yolo_mode) "on" else "off"});
            try out.flush();
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/power")) {
            thermal_mode = switch (thermal_mode) {
                .auto => .max,
                .max => .auto,
            };
            const ts_now = currentThermalState();
            const lp_now = currentLowPowerMode();
            try out.print("[power mode: {s} | chip={s}{s}]\n", .{
                thermal_mode.label(),
                thermalLabel(ts_now),
                if (lp_now) ", macOS Low Power Mode ON" else "",
            });
            try out.flush();
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/stats")) {
            try out.print("[ctx: {d}/{d} tokens | agent={s} | yolo={s}", .{
                session.currentPos(), session.max_ctx,
                if (agent_mode) "on" else "off", if (yolo_mode) "on" else "off",
            });
            if (last_stats) |st| {
                const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) / (st.prefill_ms / 1000.0) else 0.0;
                const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.completion_tokens)) / (st.decode_ms / 1000.0) else 0.0;
                try out.print(" | last turn: cached={d}, prefill={d} tok ({d:.1} tok/s), decode={d} tok ({d:.1} tok/s)", .{
                    st.cached_tokens, st.prefill_tokens, pre_tps, st.completion_tokens, dec_tps,
                });
            }
            try out.writeAll("]\n");
            try out.flush();
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/undo")) {
            if (try undo_stack.undoLastTurn(allocator, io)) |summary| {
                defer allocator.free(summary);
                try out.print("{s}[undo]{s} Reverted last turn's file edits:\n{s}{s}{s}", .{
                    th.gold_b, th.reset, th.green_b, summary, th.reset,
                });
            } else {
                try out.print("{s}[undo]{s} Nothing to undo.\n", .{ th.dim, th.reset });
            }
            try out.flush();
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/resume") or std.mem.startsWith(u8, trimmed, "/resume ")) {
            const arg = if (trimmed.len > "/resume".len) std.mem.trim(u8, trimmed["/resume".len..], " \t") else "";
            const saved = try listSessionsForDir(allocator, io, session_dir);
            defer {
                for (saved) |*s| s.deinit(allocator);
                allocator.free(saved);
            }
            if (arg.len == 0) {
                if (saved.len == 0) {
                    try out.print("{s}[sessions]{s} No saved sessions in this workspace yet.\n", .{ th.dim, th.reset });
                } else {
                    try out.print("{s}[sessions]{s} Saved sessions in this workspace (active: {s}{s}{s}):\n", .{ th.cyan_b, th.reset, th.teal, current_session_id, th.reset });
                    const lim = @min(saved.len, 10);
                    for (saved[0..lim], 0..) |s, si| {
                        const marker: []const u8 = if (std.mem.eql(u8, s.id, current_session_id)) "*" else " ";
                        try out.print("  {s}{s}#{d:<2} {s}{s}{s}  ({d} msgs)  {s}\n", .{
                            marker, th.gold_b, si + 1, th.teal, s.id, th.reset, s.msg_count, s.title,
                        });
                    }
                    try out.print("{s}Use `/resume <#|id>` to switch, or `airmind --continue` on next launch.{s}\n", .{ th.dim, th.reset });
                }
                try out.flush();
                continue;
            }
            var target_idx: ?usize = null;
            if (std.fmt.parseInt(usize, arg, 10)) |num| {
                if (num >= 1 and num <= saved.len) target_idx = num - 1;
            } else |_| {
                for (saved, 0..) |s, si| {
                    if (std.mem.eql(u8, s.id, arg) or std.mem.startsWith(u8, s.id, arg)) {
                        target_idx = si;
                        break;
                    }
                }
            }
            if (target_idx) |ti| {
                session.reset();
                synced_hist_len = 0;
                need_close_assistant = false;
                interrupt_close_prefix = "";
                freeChatHistory(allocator, &history);
                const _dr = try resetSystemPrompt(allocator, io, &history, system_prompt, agent_mode);
                allocator.free(_dr);
                var lm = try loadSessionJsonl(allocator, io, saved[ti].file_path, &history);
                defer lm.deinit(allocator);
                allocator.free(current_session_id);
                current_session_id = try allocator.dupe(u8, lm.id);
                if (lm.created_ts > 0) current_session_created = lm.created_ts;
                if (current_session_title) |t| {
                    allocator.free(t);
                    current_session_title = null;
                }
                try out.print("{s}[resumed]{s} session {s}{s}{s} ({d} msgs) — \"{s}\"\n", .{
                    th.cyan_b, th.reset, th.teal, lm.id, th.reset, lm.msg_count, lm.title,
                });
                try printResumedTranscript(out, history.items, th);
            } else {
                try out.print("{s}[resume]{s} Session '{s}' not found. Run `/resume` to list.\n", .{ th.red_b, th.reset, arg });
            }
            try out.flush();
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/fork") or std.mem.startsWith(u8, trimmed, "/fork ")) {
            const fork_title = if (trimmed.len > "/fork".len) std.mem.trim(u8, trimmed["/fork".len..], " \t") else "";
            const now_ts: i64 = @intCast(@divTrunc(Io.Clock.real.now(io).nanoseconds, 1_000_000_000));
            const new_id = try generateSessionId(allocator, now_ts, model_fp ^ @as(u64, @intCast(history.items.len * 131 + 17)));
            allocator.free(current_session_id);
            current_session_id = new_id;
            current_session_created = now_ts;
            if (current_session_title) |t| {
                allocator.free(t);
                current_session_title = null;
            }
            if (fork_title.len > 0) current_session_title = try allocator.dupe(u8, fork_title);
            // Save forked branch immediately while keeping live GPU KV/GDN cache 100% WARM (0ms recompute)!
            saveSessionJsonl(allocator, io, session_dir, current_session_id, cwd_str, current_session_created, history.items, current_session_title) catch {};
            try out.print("{s}[forked]{s} New branch session {s}{s}{s} ({d} msgs, GPU KV cache kept warm)\n", .{
                th.cyan_b, th.reset, th.teal, current_session_id, th.reset, if (history.items.len > 0) history.items.len - 1 else 0,
            });
            try out.flush();
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/compact")) {
            try out.print("{s}[compact]{s} Summarizing earlier turns via local model...\n", .{ th.cyan, th.reset });
            try out.flush();
            var cr = try semanticCompactHistory(allocator, io, session, &history, base_params);
            defer cr.deinit(allocator);
            synced_hist_len = 0;
            need_close_assistant = false;
            interrupt_close_prefix = "";
            saveSessionJsonl(allocator, io, session_dir, current_session_id, cwd_str, current_session_created, history.items, current_session_title) catch {};
            if (cr.used_llm) {
                try out.print("{s}[compact]{s} Summarized {d} earlier messages into semantic handoff (freed ~{d} bytes, {d} msgs kept)\n{s}  Preview: {s}{s}\n", .{
                    th.green_b, th.reset, cr.compacted_msgs, cr.freed_bytes, cr.kept_msgs, th.dim, cr.summary_preview, th.reset,
                });
            } else {
                try out.print("[compacted history: freed ~{d} bytes, {d} messages kept]\n", .{ cr.freed_bytes, cr.kept_msgs });
            }
            try out.flush();
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/details") or std.mem.eql(u8, trimmed, "/verbose")) {
            show_details = !show_details;
            try out.print("{s}[execution details (Ctrl-O): {s}]{s}\n", .{
                th.cyan,
                if (show_details) "expanded" else "collapsed",
                th.reset,
            });
            if (show_details and last_turn_trace.items.len > 0) {
                try out.print("{s}── Last Turn Execution Details ──{s}\n{s}{s}─────────────────────────────────{s}\n", .{
                    th.dim, th.reset, last_turn_trace.items, th.dim, th.reset,
                });
            }
            try out.flush();
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/skills")) {
            const skills = try agent.discoverSkills(allocator, io);
            defer {
                for (skills) |*sk| sk.deinit(allocator);
                allocator.free(skills);
            }
            if (skills.len == 0) {
                try out.print("{s}[skills]{s} No SKILL.md found (checked .airmind/skills/, skills/, ~/.airmind/skills/).\n", .{ th.dim, th.reset });
            } else {
                try out.print("{s}[skills]{s} Discovered {d} skill(s):\n", .{ th.cyan_b, th.reset, skills.len });
                for (skills) |sk| {
                    try out.print("  {s}{s}{s} — {s} {s}({s}){s}\n", .{ th.teal, sk.name, th.reset, sk.description, th.dim, sk.path, th.reset });
                }
                try out.print("{s}Use `/skill <name> <task>` to invoke a skill explicitly (or let the agent load it on demand).{s}\n", .{ th.dim, th.reset });
            }
            try out.flush();
            continue;
        }
        var skill_expanded_prompt: ?[]u8 = null;
        defer if (skill_expanded_prompt) |sp| allocator.free(sp);
        if (std.mem.startsWith(u8, trimmed, "/skill ")) {
            const rest = std.mem.trim(u8, trimmed["/skill ".len..], " \t");
            const sp_idx = std.mem.indexOfAny(u8, rest, " \t");
            const sk_name = if (sp_idx) |si| rest[0..si] else rest;
            const sk_task = if (sp_idx) |si| std.mem.trim(u8, rest[si + 1 ..], " \t") else "Follow the skill instructions above and let me know when ready.";
            if (try agent.loadSkillBody(allocator, io, sk_name)) |body| {
                defer allocator.free(body);
                skill_expanded_prompt = try std.fmt.allocPrint(allocator, "{s}\n\n{s}", .{ body, sk_task });
                try ui_out.print("{s}[skill]{s} Loaded {s}{s}{s}\n", .{ th.cyan_b, th.reset, th.teal, sk_name, th.reset });
                try ui_out.flush();
            } else {
                try out.print("{s}[skill]{s} Skill '{s}' not found. Run `/skills` to list available skills.\n", .{ th.red_b, th.reset, sk_name });
                try out.flush();
                continue;
            }
        }
        if (std.mem.eql(u8, trimmed, "/help")) {
            try out.writeAll("Commands: /agent (toggle tools), /yolo (auto-approve), /think, /power, /undo (revert last turn's edits), /resume [#|id], /fork [title], /skills, /skill <name> <task>, /compact (LLM semantic summary), /clear, /details (Ctrl-O), Tab (live mid-turn steer), /paste (Ctrl-V), @path[:start-end], /stats, /quit\n");
            try out.flush();
            continue;
        }

        // Multimodal image commands: `/paste [question]`, `/image <path> [question]`, or dragging an image file path directly!
        var effective_prompt: []const u8 = skill_expanded_prompt orelse trimmed;
        if (builtin.os.tag == .macos) {
            const is_paste_cmd = std.mem.eql(u8, trimmed, "/paste") or std.mem.startsWith(u8, trimmed, "/paste ");
            const is_image_cmd = std.mem.startsWith(u8, trimmed, "/image ");
            var auto_img_path: ?[]u8 = null;
            defer if (auto_img_path) |p| allocator.free(p);
            var auto_img_rest: []const u8 = "";

            if (is_image_cmd) {
                const after = std.mem.trim(u8, trimmed["/image ".len..], " \t");
                if (try vision.extractLeadingImagePath(allocator, after)) |ex| {
                    auto_img_path = ex.path;
                    auto_img_rest = ex.rest;
                } else {
                    try out.print("{s}[vision] Usage: /image /path/to/photo.png [question]{s}\n", .{ th.gold_b, th.reset });
                    try out.flush();
                    continue;
                }
            } else if (!is_paste_cmd and trimmed[0] != '/') {
                if (try vision.extractLeadingImagePath(allocator, trimmed)) |ex| {
                    if (Io.Dir.cwd().access(io, ex.path, .{})) |_| {
                        auto_img_path = ex.path;
                        auto_img_rest = ex.rest;
                    } else |_| {
                        allocator.free(ex.path);
                    }
                }
            } else if (!is_paste_cmd and trimmed[0] == '/' and vision.hasImageExtension(trimmed)) {
                // Dragged absolute path like `/Users/me/Desktop/foo.png` with no extra text
                if (try vision.extractLeadingImagePath(allocator, trimmed)) |ex| {
                    if (Io.Dir.cwd().access(io, ex.path, .{})) |_| {
                        auto_img_path = ex.path;
                        auto_img_rest = ex.rest;
                    } else |_| {
                        allocator.free(ex.path);
                    }
                }
            } else if (!is_paste_cmd and trimmed[0] == '/') {
                // Dragged absolute path followed by question, e.g. `/Users/me/foo.png what is this?`
                if (try vision.extractLeadingImagePath(allocator, trimmed)) |ex| {
                    if (Io.Dir.cwd().access(io, ex.path, .{})) |_| {
                        auto_img_path = ex.path;
                        auto_img_rest = ex.rest;
                    } else |_| {
                        allocator.free(ex.path);
                    }
                }
            }

            if (is_paste_cmd or auto_img_path != null) {
                if (session.gpu_eng) |*gpu| {
                    if (vis_enc == null) {
                        if (vision.discoverMmprojPath(allocator, io)) |mp| {
                            defer allocator.free(mp);
                            vis_enc = vision.VisionEncoder.init(allocator, io, gpu, mp) catch |err| blk_ve2: {
                                try out.print("{s}[vision error] Failed to load {s}: {s}{s}\n", .{ th.red_b, mp, @errorName(err), th.reset });
                                break :blk_ve2 null;
                            };
                        } else {
                            try out.print("{s}[vision] mmproj-F16.gguf not found. Download it with: airmind setup --mmproj{s}\n", .{ th.gold_b, th.reset });
                        }
                    }
                    if (vis_enc) |*ve| {
                        const enc_res = if (auto_img_path) |p|
                            ve.encodeImageFile(p, img_max_pixels)
                        else
                            ve.encodeClipboard(img_max_pixels);
                        if (enc_res) |emb| {
                            if (pending_img) |*old| old.deinit(allocator);
                            pending_img = emb;
                            const src_label: []const u8 = if (auto_img_path) |p| p else "clipboard";
                            try out.print("{s}[image attached: {s} {d}x{d} -> {d} vision tokens ({d:.0}ms)]{s}\n", .{
                                th.cyan, src_label, emb.img_w, emb.img_h, emb.n_tokens, emb.encode_ms, th.reset,
                            });
                            try out.flush();
                            const tail_q = if (is_paste_cmd)
                                std.mem.trim(u8, trimmed["/paste".len..], " \t")
                            else
                                auto_img_rest;
                            if (tail_q.len == 0) {
                                // Image attached; wait for user to type their question!
                                continue;
                            }
                            effective_prompt = tail_q;
                        } else |err| {
                            try out.print("{s}[vision] Failed to load image ({s}).{s}\n", .{ th.gold_b, @errorName(err), th.reset });
                            try out.flush();
                            continue;
                        }
                    } else {
                        try out.flush();
                        continue;
                    }
                } else {
                    try out.print("{s}[vision] Image analysis requires Metal GPU mode.{s}\n", .{ th.gold_b, th.reset });
                    try out.flush();
                    continue;
                }
            }
        }

        // Auto-compact at 85% context window via local LLM semantic summary before starting a new turn!
        if (session.max_ctx > 0 and session.currentPos() >= (session.max_ctx * 85) / 100 and history.items.len > 6) {
            try ui_out.print("{s}[auto-compact]{s} Context reached {d}/{d} (>=85%) — summarizing earlier turns...\n", .{
                th.gold_b, th.reset, session.currentPos(), session.max_ctx,
            });
            try ui_out.flush();
            var acr = semanticCompactHistory(allocator, io, session, &history, base_params) catch null;
            if (acr) |*cr| {
                defer cr.deinit(allocator);
                synced_hist_len = 0;
                need_close_assistant = false;
                interrupt_close_prefix = "";
                saveSessionJsonl(allocator, io, session_dir, current_session_id, cwd_str, current_session_created, history.items, current_session_title) catch {};
                try ui_out.print("{s}[auto-compact]{s} Summarized {d} messages (freed ~{d} bytes, {d} msgs kept).\n", .{
                    th.green_b, th.reset, cr.compacted_msgs, cr.freed_bytes, cr.kept_msgs,
                });
                try ui_out.flush();
            }
        }

        var at_expanded = try agent.expandAtFileMentions(allocator, io, effective_prompt);
        defer at_expanded.deinit(allocator);
        if (at_expanded.attached_summary.len > 0) {
            try ui_out.print("{s}[attached]{s} {s}{s}{s}\n", .{ th.cyan, th.reset, th.dim, at_expanded.attached_summary, th.reset });
            try ui_out.flush();
        }
        const user_msg_content = if (builtin.os.tag == .macos and pending_img != null)
            try std.fmt.allocPrint(allocator, "<|vision_start|><|image_pad|><|vision_end|>\n{s}", .{at_expanded.prompt})
        else
            try allocator.dupe(u8, at_expanded.prompt);
        const turn_user_msg_idx = history.items.len;
        try history.append(allocator, .{ .role = "user", .content = user_msg_content });
        last_turn_trace.clearRetainingCapacity();
        turn_screen_buf.clearRetainingCapacity();
        turn_compact_buf.clearRetainingCapacity();
        var turn_had_inline_details: bool = false;

        var repl_params_turn_reset = false;
        _ = &repl_params_turn_reset;
        g_repl_interrupted.store(false, .release);

        var turn_undo = agent.TurnUndo{};
        defer undo_stack.pushTurn(allocator, &turn_undo) catch turn_undo.deinit(allocator);

        const max_tool_steps: usize = if (agent_mode) opts.max_tool_steps else 1;
        var step_idx: usize = 0;
        var total_tool_calls: usize = 0;
        var readonly_calls: usize = 0;
        var retry_used: usize = 0;
        var boost_repeat_penalty = false;
        // Accumulate full-turn stats across all tool steps (matches Web UI `/api/agent` accounting!)
        var turn_cached: usize = 0;
        var turn_prefill: usize = 0;
        var turn_prefill_ms: f64 = 0.0;
        var turn_completion: usize = 0;
        var turn_decode_ms: f64 = 0.0;
        var turn_spec: usize = 0;

        // Watch for live `Ctrl-O` (toggle execution details mid-turn) via background 20ms poll thread!
        var key_watcher = LiveKeyWatcher{};
        if (!is_headless) key_watcher.start(show_details);
        defer {
            if (!is_headless) {
                show_details = key_watcher.desiredDetails();
                key_watcher.deinit();
            }
        }

        while (step_idx < max_tool_steps) : (step_idx += 1) {
            const tools_slice: []const []const u8 = if (agent_mode) &agent.AGENT_TOOLS_JSON else &.{};
            var prompt_str: []u8 = &.{};
            var prompt_ids: []u32 = &.{};

            // Fast incremental token append: reuse exact `session.fed_tokens` prefix and ONLY tokenize new user/tool turns!
            // Eliminates random `cached 0` resets caused by BPE boundary re-merging, trailing newlines, or XML tool_call reformatting!
            const can_incremental = (synced_hist_len > 0) and
                (synced_hist_len <= history.items.len) and
                (session.fed_tokens.items.len > 0);
            const pre_fed_len = session.fed_tokens.items.len;
            if (can_incremental) {
                var dbuf: std.ArrayList(u8) = .empty;
                defer dbuf.deinit(allocator);
                if (need_close_assistant) {
                    if (interrupt_close_prefix.len > 0) {
                        try dbuf.appendSlice(allocator, interrupt_close_prefix);
                    }
                    try dbuf.appendSlice(allocator, "<|im_end|>\n");
                }
                for (history.items[synced_hist_len..]) |msg| {
                    const eff_role = if (std.mem.eql(u8, msg.role, "developer")) "system" else msg.role;
                    try dbuf.appendSlice(allocator, "<|im_start|>");
                    try dbuf.appendSlice(allocator, eff_role);
                    try dbuf.append(allocator, '\n');
                    try dbuf.appendSlice(allocator, msg.content);
                    if (std.mem.eql(u8, eff_role, "tool")) {
                        try dbuf.appendSlice(allocator, "\n<|im_end|>\n");
                    } else {
                        try dbuf.appendSlice(allocator, "<|im_end|>\n");
                    }
                }
                try dbuf.appendSlice(allocator, "<|im_start|>assistant\n<think>");
                if (effort == .off) {
                    try dbuf.appendSlice(allocator, "</think>\n");
                }
                const delta_ids = try session.tok.encode(allocator, dbuf.items);
                defer allocator.free(delta_ids);
                const combined = try allocator.alloc(u32, session.fed_tokens.items.len + delta_ids.len);
                @memcpy(combined[0..session.fed_tokens.items.len], session.fed_tokens.items);
                @memcpy(combined[session.fed_tokens.items.len..], delta_ids);
                prompt_ids = combined;
            } else {
                prompt_str = try formatChatPromptWithEffort(allocator, history.items, tools_slice, effort);
                prompt_ids = try session.tok.encode(allocator, prompt_str);
                try expandHistoricalImagePads(allocator, session.tok, history.items, &prompt_ids, session.max_ctx);
            }

            // Hysteresis auto-compaction: trigger at 82% of max_ctx, compact down to <=55% so we don't thrash every turn!
            const high_water: usize = (session.max_ctx * 82) / 100;
            const low_target: usize = (session.max_ctx * 55) / 100;
            if (prompt_ids.len >= high_water) {
                synced_hist_len = 0;
                need_close_assistant = false;
                interrupt_close_prefix = "";
                const before_toks = prompt_ids.len;
                // Stage 1: shrink old verbose tool outputs + large already-written `write_file` args
                _ = try compactHistoryStage(allocator, &history, false);
                if (prompt_str.len > 0) allocator.free(prompt_str);
                allocator.free(prompt_ids);
                prompt_str = try formatChatPromptWithEffort(allocator, history.items, tools_slice, effort);
                prompt_ids = try session.tok.encode(allocator, prompt_str);
                try expandHistoricalImagePads(allocator, session.tok, history.items, &prompt_ids, session.max_ctx);

                // Stage 2: drop oldest non-system turns until comfortable (<= low_target = 55% of max_ctx!)
                var drops: usize = 0;
                while (prompt_ids.len > low_target and drops < 16) : (drops += 1) {
                    const freed = try compactHistoryStage(allocator, &history, true);
                    if (freed == 0) break;
                    allocator.free(prompt_str);
                    allocator.free(prompt_ids);
                    prompt_str = try formatChatPromptWithEffort(allocator, history.items, tools_slice, effort);
                    prompt_ids = try session.tok.encode(allocator, prompt_str);
                    try expandHistoricalImagePads(allocator, session.tok, history.items, &prompt_ids, session.max_ctx);
                }
                if (prompt_ids.len < before_toks) {
                    std.debug.print("\n{s}[airmind-agent] Context auto-compacted: {d} -> {d}/{d} tok{s}\n", .{
                        th.dim, before_toks, prompt_ids.len, session.max_ctx, th.reset,
                    });
                }
            }
            defer if (prompt_str.len > 0) allocator.free(prompt_str);
            defer allocator.free(prompt_ids);

            if (prompt_ids.len + 32 >= session.max_ctx) {
                try out.print("[context full ({d}/{d}) even after compaction, use /clear to reset]\n", .{ prompt_ids.len, session.max_ctx });
                try out.flush();
                if (step_idx == 0) {
                    freeChatMessage(allocator, history.pop().?);
                }
                break;
            }

            // Expand single `<|image_pad|>` token into `N_img` tokens and bind VisionEncoder embeddings for step 0!
            var active_img_emb: if (builtin.os.tag == .macos) ?vision.VisionEmbedding else ?void = null;
            defer if (builtin.os.tag == .macos) {
                if (session.gpu_eng) |*gpu| gpu.clearEmbeddingOverride();
                if (active_img_emb) |*im| im.deinit(allocator);
            };
            if (builtin.os.tag == .macos and step_idx == 0) {
                if (pending_img) |emb| {
                    pending_img = null;
                    active_img_emb = emb;
                    const pad_toks = try session.tok.encode(allocator, "<|image_pad|>");
                    defer allocator.free(pad_toks);
                    const img_pad_id: u32 = if (pad_toks.len == 1) pad_toks[0] else 248056;
                    if (std.mem.lastIndexOfScalar(u32, prompt_ids, img_pad_id)) |img_pos| {
                        const extra = emb.n_tokens - 1;
                        const expanded = try allocator.alloc(u32, prompt_ids.len + extra);
                        @memcpy(expanded[0..img_pos], prompt_ids[0..img_pos]);
                        @memset(expanded[img_pos .. img_pos + emb.n_tokens], img_pad_id);
                        @memcpy(expanded[img_pos + emb.n_tokens ..], prompt_ids[img_pos + 1 ..]);
                        allocator.free(prompt_ids);
                        prompt_ids = expanded;
                        if (turn_user_msg_idx < history.items.len) {
                            history.items[turn_user_msg_idx].image_pad_count = emb.n_tokens;
                        }
                        if (session.gpu_eng) |*gpu| {
                            gpu.setEmbeddingOverride(img_pos, emb.n_tokens, emb.data);
                        }
                    }
                }
            }

            var raw_reply: std.ArrayList(u8) = .empty;
            defer raw_reply.deinit(allocator);
            var streamed_len: usize = 0;
            var printed_visible: bool = false;
            var in_think: bool = (effort != .off);
            var think_chunks: usize = 0;
            var in_tool_call: bool = false;
            var tc_start_pos: usize = 0;
            var tc_chunks: usize = 0;
            var tc_spinner_shown: bool = false;
            var t_tc_start = Io.Clock.awake.now(io);

            var repl_params = base_params;
            repl_params.thermal_mode = thermal_mode;
            repl_params.show_progress = true;
            repl_params.check_interrupt = true;
            if (effort == .low and repl_params.think_budget == 0) {
                repl_params.think_budget = 384;
            } else if (effort == .off) {
                repl_params.think_budget = 0;
            }
            if (boost_repeat_penalty) {
                repl_params.repeat_penalty = @max(repl_params.repeat_penalty, @as(f32, 1.12));
            }

            const ReplCb = struct {
                out: *Io.Writer,
                io: Io,
                raw_reply: *std.ArrayList(u8),
                allocator: Allocator,
                has_tools: bool,
                show_details: *bool,
                key_watcher: *LiveKeyWatcher,
                think_header_printed: *bool,
                think_streamed: *usize,
                think_vis_start: *usize,
                think_screen_mark: *usize,
                tool_expanded_rows: *usize,
                tool_screen_mark: *usize,
                turn_screen_buf: *std.ArrayList(u8),
                turn_compact_buf: *std.ArrayList(u8),
                turn_had_inline_details: *bool,
                streamed_len: *usize,
                printed_visible: *bool,
                in_think: *bool,
                think_chunks: *usize,
                in_tool_call: *bool,
                tc_start_pos: *usize,
                tc_chunks: *usize,
                tc_spinner_shown: *bool,
                t_start: *Io.Timestamp,

                fn renderThinkSpinner(ctx: @This()) void {
                    const frames = [_][]const u8{ "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏" };
                    const frame = frames[ctx.think_chunks.* % frames.len];
                    const elapsed_s = @as(f64, @floatFromInt(ctx.t_start.*.durationTo(Io.Clock.awake.now(ctx.io)).nanoseconds)) / 1e9;
                    std.debug.print("\r\x1b[2m{s} Thinking ({d} tok, {d:.1}s, Ctrl-O for details)...\x1b[0m\x1b[K", .{
                        frame, ctx.think_chunks.*, elapsed_s,
                    });
                    ctx.tc_spinner_shown.* = true;
                }

                fn renderToolSpinner(ctx: @This()) void {
                    const frames = [_][]const u8{ "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏" };
                    const frame = frames[ctx.tc_chunks.* % frames.len];
                    const tc_slice = ctx.raw_reply.items[ctx.tc_start_pos.*..];
                    var fn_name: []const u8 = "tool";
                    if (std.mem.indexOf(u8, tc_slice, "<function=")) |fs| {
                        const ns = fs + "<function=".len;
                        if (std.mem.indexOfScalar(u8, tc_slice[ns..], '>')) |ne| {
                            if (ne > 0 and ne <= 32) fn_name = tc_slice[ns .. ns + ne];
                        }
                    }
                    const n_lines = std.mem.count(u8, tc_slice, "\n");
                    const elapsed_s = @as(f64, @floatFromInt(ctx.t_start.*.durationTo(Io.Clock.awake.now(ctx.io)).nanoseconds)) / 1e9;
                    std.debug.print("\r\x1b[2m{s} Preparing {s} ({d} bytes, {d} lines, {d:.1}s, Ctrl-O for details)...\x1b[0m\x1b[K", .{
                        frame, fn_name, tc_slice.len, n_lines, elapsed_s,
                    });
                    ctx.tc_spinner_shown.* = true;
                }

                fn handleLiveToggle(ctx: @This()) !void {
                    const desired = ctx.key_watcher.desiredDetails();
                    if (desired == ctx.show_details.*) return;
                    ctx.show_details.* = desired;
                    if (ctx.tc_spinner_shown.*) {
                        std.debug.print("\r\x1b[K", .{});
                        ctx.tc_spinner_shown.* = false;
                    }
                    const ts = getTerminalSize();
                    const is_tty_out = (builtin.os.tag != .windows and std.c.isatty(1) != 0);
                    if (ctx.show_details.*) {
                        if (ctx.in_think.*) {
                            // Immediately flush all accumulated thinking from start and stream the rest live!
                            if (!ctx.think_header_printed.*) {
                                ctx.think_screen_mark.* = ctx.turn_screen_buf.items.len;
                                try ctx.out.writeAll("\x1b[2m[thinking] ");
                                try ctx.turn_screen_buf.appendSlice(ctx.allocator, "\x1b[2m[thinking] ");
                                ctx.think_header_printed.* = true;
                                ctx.turn_had_inline_details.* = true;
                                ctx.think_streamed.* = 0;
                                ctx.think_vis_start.* = 0;
                            }
                            const hold_t: usize = "</think>".len;
                            if (ctx.raw_reply.items.len > ctx.think_streamed.* + hold_t) {
                                const safe_t = validUtf8PrefixLen(ctx.raw_reply.items[ctx.think_streamed.* .. ctx.raw_reply.items.len - hold_t]);
                                if (safe_t > 0) {
                                    const s = ctx.raw_reply.items[ctx.think_streamed.* .. ctx.think_streamed.* + safe_t];
                                    try ctx.out.writeAll(s);
                                    try ctx.turn_screen_buf.appendSlice(ctx.allocator, s);
                                    ctx.think_streamed.* += safe_t;
                                }
                            }
                            try ctx.out.flush();
                        } else if (ctx.in_tool_call.*) {
                            ctx.tool_screen_mark.* = ctx.turn_screen_buf.items.len;
                            const tc_slice = ctx.raw_reply.items[ctx.tc_start_pos.*..];
                            var tw: Io.Writer.Allocating = .init(ctx.allocator);
                            defer tw.deinit();
                            try tw.writer.print("\x1b[2m[details expanded — preparing tool]\n{s}\x1b[0m\n", .{tc_slice});
                            try ctx.out.writeAll(tw.written());
                            try ctx.turn_screen_buf.appendSlice(ctx.allocator, tw.written());
                            ctx.turn_had_inline_details.* = true;
                            try ctx.out.flush();
                            const vr = calcVisualPos(0, tw.written(), ts.cols).row;
                            ctx.tool_expanded_rows.* = if (is_tty_out and vr + 2 < ts.rows) vr else 0;
                        } else {
                            std.debug.print("\x1b[38;5;81m[details: expanded]\x1b[0m\n", .{});
                            try ctx.turn_screen_buf.appendSlice(ctx.allocator, "[details: expanded]\n");
                        }
                    } else {
                        if (ctx.in_think.* and ctx.think_header_printed.*) {
                            // In-place collapse: erase the streamed `[thinking] ...` block (clamped to viewport height)
                            const printed = ctx.raw_reply.items[ctx.think_vis_start.*..ctx.think_streamed.*];
                            const vp = calcVisualPos("[thinking] ".len, printed, ts.cols);
                            if (is_tty_out) {
                                const up = @min(vp.row, if (ts.rows > 2) ts.rows - 2 else 0);
                                try ctx.out.writeAll("\x1b[0m");
                                if (up > 0) try ctx.out.print("\x1b[{d}A", .{up});
                                try ctx.out.writeAll("\r\x1b[J");
                                ctx.turn_screen_buf.shrinkRetainingCapacity(ctx.think_screen_mark.*);
                            } else {
                                try ctx.out.writeAll("\x1b[0m\n\x1b[38;5;81m[details: collapsed]\x1b[0m\n");
                                try ctx.turn_screen_buf.appendSlice(ctx.allocator, "\n[details: collapsed]\n");
                            }
                            try ctx.out.flush();
                            ctx.think_header_printed.* = false;
                            ctx.renderThinkSpinner();
                        } else if (ctx.in_tool_call.*) {
                            if (ctx.tool_expanded_rows.* > 0 and is_tty_out) {
                                try ctx.out.print("\x1b[{d}A\r\x1b[J", .{ctx.tool_expanded_rows.*});
                                ctx.tool_expanded_rows.* = 0;
                                ctx.turn_screen_buf.shrinkRetainingCapacity(ctx.tool_screen_mark.*);
                            } else {
                                try ctx.out.writeAll("\x1b[38;5;81m[details: collapsed]\x1b[0m\n");
                                try ctx.turn_screen_buf.appendSlice(ctx.allocator, "[details: collapsed]\n");
                            }
                            try ctx.out.flush();
                            ctx.renderToolSpinner();
                        } else {
                            std.debug.print("\x1b[38;5;81m[details: collapsed]\x1b[0m\n", .{});
                            try ctx.turn_screen_buf.appendSlice(ctx.allocator, "[details: collapsed]\n");
                        }
                    }
                }

                fn onChunk(ctx: @This(), chunk: []const u8) !void {
                    if (!ctx.key_watcher.in_stream_flag.load(.acquire)) {
                        ctx.key_watcher.setStreaming(true);
                    }
                    try ctx.raw_reply.appendSlice(ctx.allocator, chunk);
                    try ctx.handleLiveToggle();
                    if (ctx.in_think.*) {
                        ctx.think_chunks.* += 1;
                        if (ctx.think_chunks.* == 1) {
                            ctx.t_start.* = Io.Clock.awake.now(ctx.io);
                        }
                        const full_t = ctx.raw_reply.items;
                        if (std.mem.indexOf(u8, full_t, "</think>")) |end_idx| {
                            if (ctx.show_details.*) {
                                if (!ctx.think_header_printed.* and end_idx > 0) {
                                    ctx.think_screen_mark.* = ctx.turn_screen_buf.items.len;
                                    try ctx.out.writeAll("\x1b[2m[thinking] ");
                                    try ctx.turn_screen_buf.appendSlice(ctx.allocator, "\x1b[2m[thinking] ");
                                    ctx.think_header_printed.* = true;
                                    ctx.turn_had_inline_details.* = true;
                                }
                                if (end_idx > ctx.think_streamed.*) {
                                    const s = full_t[ctx.think_streamed.*..end_idx];
                                    try ctx.out.writeAll(s);
                                    try ctx.turn_screen_buf.appendSlice(ctx.allocator, s);
                                    ctx.think_streamed.* = end_idx;
                                }
                                if (ctx.think_header_printed.*) {
                                    try ctx.out.writeAll("\x1b[0m\n");
                                    try ctx.turn_screen_buf.appendSlice(ctx.allocator, "\x1b[0m\n");
                                    try ctx.out.flush();
                                }
                            } else if (ctx.tc_spinner_shown.*) {
                                std.debug.print("\r\x1b[K", .{});
                                ctx.tc_spinner_shown.* = false;
                            }
                            ctx.in_think.* = false;
                            var after = end_idx + "</think>".len;
                            while (after < full_t.len and (full_t[after] == '\r' or full_t[after] == '\n')) : (after += 1) {}
                            ctx.streamed_len.* = after;
                        } else {
                            if (ctx.show_details.*) {
                                if (!ctx.think_header_printed.*) {
                                    ctx.think_screen_mark.* = ctx.turn_screen_buf.items.len;
                                    try ctx.out.writeAll("\x1b[2m[thinking] ");
                                    try ctx.turn_screen_buf.appendSlice(ctx.allocator, "\x1b[2m[thinking] ");
                                    ctx.think_header_printed.* = true;
                                    ctx.turn_had_inline_details.* = true;
                                }
                                // Hold back up to 8 bytes so a split `</think>` tag isn't printed raw
                                const hold_t: usize = "</think>".len;
                                if (full_t.len > ctx.think_streamed.* + hold_t) {
                                    const safe_t = validUtf8PrefixLen(full_t[ctx.think_streamed.* .. full_t.len - hold_t]);
                                    if (safe_t > 0) {
                                        const s = full_t[ctx.think_streamed.* .. ctx.think_streamed.* + safe_t];
                                        try ctx.out.writeAll(s);
                                        try ctx.turn_screen_buf.appendSlice(ctx.allocator, s);
                                        try ctx.out.flush();
                                        ctx.think_streamed.* += safe_t;
                                    }
                                }
                            } else if (ctx.think_chunks.* == 1 or (ctx.think_chunks.* % 3 == 0)) {
                                ctx.renderThinkSpinner();
                            }
                            return;
                        }
                    }
                    if (!ctx.in_tool_call.* and ctx.tc_spinner_shown.*) {
                        std.debug.print("\r\x1b[K", .{});
                        ctx.tc_spinner_shown.* = false;
                    }
                    if (!ctx.has_tools) {
                        const tail_p = ctx.raw_reply.items[ctx.streamed_len.*..];
                        if (tail_p.len > 0) {
                            try ctx.out.writeAll(tail_p);
                            try ctx.turn_screen_buf.appendSlice(ctx.allocator, tail_p);
                            try ctx.turn_compact_buf.appendSlice(ctx.allocator, tail_p);
                            try ctx.out.flush();
                            ctx.streamed_len.* = ctx.raw_reply.items.len;
                            ctx.printed_visible.* = true;
                        }
                        return;
                    }
                    if (ctx.in_tool_call.*) {
                        ctx.tc_chunks.* += 1;
                        if (ctx.tc_chunks.* == 1 or (ctx.tc_chunks.* % 3 == 0)) {
                            ctx.renderToolSpinner();
                        }
                        return;
                    }
                    const full = ctx.raw_reply.items;
                    const tail = full[ctx.streamed_len.*..];
                    if (findRealToolCallTag(full, ctx.streamed_len.*)) |tc_abs| {
                        const tc_rel = tc_abs - ctx.streamed_len.*;
                        if (tc_rel > 0) {
                            try ctx.out.writeAll(tail[0..tc_rel]);
                            try ctx.turn_screen_buf.appendSlice(ctx.allocator, tail[0..tc_rel]);
                            try ctx.turn_compact_buf.appendSlice(ctx.allocator, tail[0..tc_rel]);
                            try ctx.out.flush();
                            ctx.streamed_len.* += tc_rel;
                            ctx.printed_visible.* = true;
                        }
                        if (ctx.printed_visible.* and ctx.streamed_len.* > 0 and ctx.raw_reply.items[ctx.streamed_len.* - 1] != '\n') {
                            try ctx.out.writeAll("\n");
                            try ctx.turn_screen_buf.appendSlice(ctx.allocator, "\n");
                            try ctx.turn_compact_buf.appendSlice(ctx.allocator, "\n");
                            try ctx.out.flush();
                        }
                        ctx.in_tool_call.* = true;
                        ctx.tc_start_pos.* = ctx.streamed_len.*;
                        ctx.tc_chunks.* = 1;
                        ctx.t_start.* = Io.Clock.awake.now(ctx.io);
                        ctx.renderToolSpinner();
                        return;
                    }
                    const hold: usize = "<tool_call>".len + 2;
                    if (tail.len > hold) {
                        const safe = validUtf8PrefixLen(tail[0 .. tail.len - hold]);
                        if (safe > 0) {
                            try ctx.out.writeAll(tail[0..safe]);
                            try ctx.turn_screen_buf.appendSlice(ctx.allocator, tail[0..safe]);
                            try ctx.turn_compact_buf.appendSlice(ctx.allocator, tail[0..safe]);
                            try ctx.out.flush();
                            ctx.streamed_len.* += safe;
                            ctx.printed_visible.* = true;
                        }
                    }
                }
            };

            var think_header_printed: bool = false;
            var think_streamed: usize = 0;
            var think_vis_start: usize = 0;
            var think_screen_mark: usize = 0;
            var tool_expanded_rows: usize = 0;
            var tool_screen_mark: usize = 0;
            show_details = key_watcher.desiredDetails();
            // Instant feedback right after Enter so short-prefill PLE lookups never look unresponsive!
            if (step_idx == 0 and !show_details) {
                std.debug.print("\r\x1b[2m⠋ {s}...\x1b[0m\x1b[K", .{if (effort != .off) "Thinking" else "Working"});
                tc_spinner_shown = true;
            }
            // Keep in_stream_flag=false during prefill so background thread gives <=20ms feedback!
            key_watcher.setStreaming(false);
            const st = try session.generate(io, prompt_ids, repl_params, ReplCb{
                .out = ui_out,
                .io = io,
                .raw_reply = &raw_reply,
                .allocator = allocator,
                .has_tools = agent_mode,
                .show_details = &show_details,
                .key_watcher = &key_watcher,
                .think_header_printed = &think_header_printed,
                .think_streamed = &think_streamed,
                .think_vis_start = &think_vis_start,
                .think_screen_mark = &think_screen_mark,
                .tool_expanded_rows = &tool_expanded_rows,
                .tool_screen_mark = &tool_screen_mark,
                .turn_screen_buf = &turn_screen_buf,
                .turn_compact_buf = &turn_compact_buf,
                .turn_had_inline_details = &turn_had_inline_details,
                .streamed_len = &streamed_len,
                .printed_visible = &printed_visible,
                .in_think = &in_think,
                .think_chunks = &think_chunks,
                .in_tool_call = &in_tool_call,
                .tc_start_pos = &tc_start_pos,
                .tc_chunks = &tc_chunks,
                .tc_spinner_shown = &tc_spinner_shown,
                .t_start = &t_tc_start,
            }, ReplCb.onChunk);
            key_watcher.setStreaming(false);
            show_details = key_watcher.desiredDetails();
            if (tc_spinner_shown) {
                std.debug.print("\r\x1b[K", .{});
            }
            if (show_details and think_header_printed and in_think) {
                try out.writeAll("\x1b[0m\n");
                try out.flush();
            }
            // Capture thinking trace for Ctrl-O instant expand/collapse!
            if (std.mem.indexOf(u8, raw_reply.items, "</think>")) |th_end| {
                const th_txt = std.mem.trim(u8, raw_reply.items[0..th_end], " \t\r\n");
                if (th_txt.len > 0) {
                    const cap = @min(th_txt.len, 1500);
                    const safe_c = validUtf8PrefixLen(th_txt[0..cap]);
                    try last_turn_trace.appendSlice(allocator, "\x1b[2m[thinking]\n");
                    try last_turn_trace.appendSlice(allocator, th_txt[0..safe_c]);
                    if (safe_c < th_txt.len) try last_turn_trace.appendSlice(allocator, " ...");
                    try last_turn_trace.appendSlice(allocator, "\x1b[0m\n");
                }
            }
            last_stats = st;

            if (std.mem.eql(u8, st.finish_reason, "interrupted") or isReplInterrupted()) {
                const is_steer = !is_headless and key_watcher.takeSteer();
                g_repl_interrupted.store(false, .release);
                if (!in_tool_call and streamed_len < raw_reply.items.len) {
                    try ui_out.writeAll(raw_reply.items[streamed_len..]);
                }
                const prefill_finished = (session.fed_tokens.items.len >= prompt_ids.len);
                if (!prefill_finished and session.fed_tokens.items.len == pre_fed_len) {
                    // Interrupted before a single new token entered the GPU: drop unsubmitted user msg & keep 100% cache intact!
                    if (!is_steer and step_idx == 0 and history.items.len > 1) {
                        freeChatMessage(allocator, history.pop().?);
                    }
                } else {
                    const partial_vis = if (in_tool_call)
                        std.mem.trim(u8, raw_reply.items[0..@min(tc_start_pos, raw_reply.items.len)], " \t\r\n")
                    else
                        std.mem.trim(u8, raw_reply.items, " \t\r\n");
                    const saved_reply = if (partial_vis.len > 0)
                        try std.fmt.allocPrint(allocator, "{s}\n[interrupted by user]", .{partial_vis})
                    else
                        try allocator.dupe(u8, "[interrupted by user]");
                    try history.append(allocator, .{ .role = "assistant", .content = saved_reply });

                    // Preserve 100% of GPU KV+GDN cache across Ctrl-C / Tab steer!
                    if (prefill_finished) {
                        synced_hist_len = history.items.len;
                        need_close_assistant = true;
                        interrupt_close_prefix = if (in_think)
                            "</think>\n[interrupted by user]"
                        else if (in_tool_call)
                            "</function>\n</tool_call>\n[interrupted by user]"
                        else
                            "\n[interrupted by user]";
                    } else {
                        synced_hist_len = history.items.len;
                        need_close_assistant = true;
                        interrupt_close_prefix = "\n[interrupted by user]<|im_end|>\n<|im_start|>assistant\n<think></think>\nInterrupted.";
                    }
                }
                if (is_steer) {
                    key_watcher.pause();
                    defer key_watcher.resumeWatch();
                    try out.print("\n{s}Steer>{s} ", .{ th.gold_b, th.reset });
                    try out.flush();
                    var steer_buf: std.ArrayList(u8) = .empty;
                    defer steer_buf.deinit(allocator);
                    const eof_s = try readLineRaw(allocator, stdin, &steer_buf);
                    const steer_txt = std.mem.trim(u8, steer_buf.items, " \t\r\n");
                    if (!eof_s and steer_txt.len > 0) {
                        const steer_msg = try std.fmt.allocPrint(allocator, "[User steering instruction mid-turn]: {s}", .{steer_txt});
                        try history.append(allocator, .{ .role = "user", .content = steer_msg });
                        try out.print("{s}[steering applied — continuing on warm KV cache]{s}\n", .{ th.cyan, th.reset });
                        try out.flush();
                        continue;
                    }
                    try out.print("{s}[steer cancelled — back to prompt]{s}\n", .{ th.dim, th.reset });
                    try out.flush();
                    break;
                }
                try ui_out.print("\n{s}[interrupted — back to prompt]{s}\n", .{ th.gold_b, th.reset });
                try ui_out.flush();
                break;
            }
            // Normal non-interrupted completion clears any prior interrupt closing prefix
            interrupt_close_prefix = "";
            if (step_idx == 0) turn_cached = st.cached_tokens;
            turn_prefill += st.prefill_tokens;
            turn_prefill_ms += st.prefill_ms;
            turn_completion += st.completion_tokens;
            turn_decode_ms += st.decode_ms;
            turn_spec += st.spec_accepted;

            if (!agent_mode) {
                try history.append(allocator, .{ .role = "assistant", .content = try allocator.dupe(u8, raw_reply.items) });
                if (std.mem.eql(u8, st.finish_reason, "stop")) {
                    synced_hist_len = history.items.len;
                    need_close_assistant = true;
                } else {
                    synced_hist_len = 0;
                    need_close_assistant = false;
                }
                const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) / (st.prefill_ms / 1000.0) else 0.0;
                const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.completion_tokens)) / (st.decode_ms / 1000.0) else 0.0;
                const stats_line = try std.fmt.allocPrint(allocator, "\n{s}[cached {d} | prefill {d} tok @ {d:.1} tok/s | decode {d} tok @ {d:.1} tok/s | ctx {d}/{d}]{s}\n", .{
                    th.dim, st.cached_tokens, st.prefill_tokens, pre_tps, st.completion_tokens, dec_tps, session.currentPos(), session.max_ctx, th.reset,
                });
                defer allocator.free(stats_line);
                try out.writeAll(stats_line);
                try turn_screen_buf.appendSlice(allocator, stats_line);
                try turn_compact_buf.appendSlice(allocator, stats_line);
                if (turn_had_inline_details) {
                    last_turn_inline_rows = calcVisualPos(0, turn_screen_buf.items, getTerminalSize().cols).row;
                }
                try out.flush();
                break;
            }

            // Only parse tool calls AFTER `</think>` so any example `<tool_call>` mentioned inside
            // thinking scratchpad (especially if closed mid-thought by `think_budget`) is never executed!
            const split_repl = splitThinkReply(raw_reply.items, effort != .off);
            var parsed_reply = try parseQwen4ToolCalls(allocator, split_repl.visible);
            defer parsed_reply.deinit(allocator);

            if (parsed_reply.tool_calls.len == 0) {
                const hit_repeat = std.mem.eql(u8, st.finish_reason, "repeat_loop");
                if ((parsed_reply.truncated_tool_call or hit_repeat) and retry_used < 1 and step_idx + 1 < max_tool_steps) {
                    retry_used += 1;
                    if (hit_repeat) {
                        boost_repeat_penalty = true;
                        try out.print("\n{s}[retry] detected repetition loop at {d} tokens; retrying once (repeat_penalty=1.12)...{s}\n", .{
                            th.gold_b, st.completion_tokens, th.reset,
                        });
                    } else {
                        try out.print("\n{s}[retry] tool_call truncated at {d}/{d} tokens (max_tokens); retrying once cleanly...{s}\n", .{
                            th.gold_b, st.completion_tokens, repl_params.max_tokens, th.reset,
                        });
                    }
                    try out.flush();
                    try history.append(allocator, .{
                        .role = "assistant",
                        .content = try allocator.dupe(u8, if (hit_repeat)
                            "(previous attempt got stuck in a repetition loop and was cancelled)"
                        else
                            "(previous tool_call was truncated by the single-turn token limit before closing)"),
                    });
                    try history.append(allocator, .{
                        .role = "user",
                        .content = try allocator.dupe(u8, if (hit_repeat)
                            "Your previous response got stuck repeating itself. Please answer my previous request directly and concisely in the same language, without repetitive lists or patterns."
                        else
                            "Your previous tool_call hit the single-turn output token limit before closing </tool_call>. Please write a complete, self-contained version that fits cleanly within one tool call (or split into smaller files)."),
                    });
                    synced_hist_len = 0;
                    need_close_assistant = false;
                    interrupt_close_prefix = "";
                    continue;
                }
                if (in_tool_call and (std.mem.eql(u8, st.finish_reason, "length") or hit_repeat)) {
                    try ui_out.print("\n{s}[warning] tool_call stopped ({s}); try default mode or split the file into smaller steps.{s}\n", .{
                        th.red_b, st.finish_reason, th.reset,
                    });
                } else if (!in_tool_call and streamed_len < raw_reply.items.len) {
                    const rem = raw_reply.items[streamed_len..];
                    const clean_rem = if (in_think) std.mem.trim(u8, rem, " \t\r\n") else rem;
                    if (clean_rem.len > 0) {
                        try ui_out.writeAll(clean_rem);
                        try turn_screen_buf.appendSlice(allocator, clean_rem);
                        try turn_compact_buf.appendSlice(allocator, clean_rem);
                    }
                }
                if (is_headless) {
                    // Emit clean final assistant response ONLY on stdout so `airmind -p "..."` is pipe-friendly!
                    const final_vis = std.mem.trim(u8, parsed_reply.visible_text, " \t\r\n");
                    if (final_vis.len > 0) {
                        try out.writeAll(final_vis);
                        try out.writeAll("\n");
                        try out.flush();
                    }
                }
                try history.append(allocator, .{ .role = "assistant", .content = try allocator.dupe(u8, raw_reply.items) });
                if (std.mem.eql(u8, st.finish_reason, "stop")) {
                    synced_hist_len = history.items.len;
                    need_close_assistant = true;
                } else {
                    synced_hist_len = 0;
                    need_close_assistant = false;
                }
                // Persist completed turn to `~/.airmind/sessions/<cwd-hash>/<id>.jsonl` for `--continue` / `/resume`!
                saveSessionJsonl(allocator, io, session_dir, current_session_id, cwd_str, current_session_created, history.items, current_session_title) catch {};
                const pre_tps = if (turn_prefill_ms > 0) @as(f64, @floatFromInt(turn_prefill)) / (turn_prefill_ms / 1000.0) else 0.0;
                const dec_tps = if (turn_decode_ms > 0) @as(f64, @floatFromInt(turn_completion)) / (turn_decode_ms / 1000.0) else 0.0;
                var st_aw: Io.Writer.Allocating = .init(allocator);
                defer st_aw.deinit();
                try st_aw.writer.print("\n{s}[cached {d} | prefill {d} tok @ {d:.1} tok/s | decode {d} tok @ {d:.1} tok/s", .{
                    th.dim, turn_cached, turn_prefill, pre_tps, turn_completion, dec_tps,
                });
                if (turn_spec > 0) {
                    try st_aw.writer.print(" {s}(+{d} spec){s}", .{ th.cyan, turn_spec, th.dim });
                }
                try st_aw.writer.print(" | tools {d} | ctx {d}/{d}]{s}\n", .{
                    total_tool_calls, session.currentPos(), session.max_ctx, th.reset,
                });
                try ui_out.writeAll(st_aw.written());
                try turn_screen_buf.appendSlice(allocator, st_aw.written());
                try turn_compact_buf.appendSlice(allocator, st_aw.written());
                if (turn_had_inline_details and !is_headless) {
                    last_turn_inline_rows = calcVisualPos(0, turn_screen_buf.items, getTerminalSize().cols).row;
                }
                try ui_out.flush();
                break;
            }

            // Record assistant message with structured tool_calls (matches exact Qwen4 template for 100% prefix cache hit!)
            var tc_msgs = try allocator.alloc(ToolCallMsg, parsed_reply.tool_calls.len);
            errdefer allocator.free(tc_msgs);
            for (parsed_reply.tool_calls, 0..) |tc, ti| {
                tc_msgs[ti] = .{
                    .name = try allocator.dupe(u8, tc.name),
                    .arguments_json = try allocator.dupe(u8, tc.arguments_json),
                };
            }
            try history.append(allocator, .{
                .role = "assistant",
                .content = try allocator.dupe(u8, std.mem.trimEnd(u8, parsed_reply.visible_text, " \t\r\n")),
                .tool_calls = tc_msgs,
            });
            if (std.mem.eql(u8, st.finish_reason, "stop")) {
                synced_hist_len = history.items.len;
                need_close_assistant = true;
            } else {
                synced_hist_len = 0;
                need_close_assistant = false;
            }

            if (printed_visible) {
                try out.writeAll("\n");
                try turn_screen_buf.appendSlice(allocator, "\n");
                try turn_compact_buf.appendSlice(allocator, "\n");
            }

            // Execute each tool call and append `role: "tool"` result
            var interrupted_in_tools = false;
            for (parsed_reply.tool_calls, 0..) |tc, tc_i| {
                if (isReplInterrupted()) {
                    interrupted_in_tools = true;
                    break;
                }
                total_tool_calls += 1;
                if (!agent.isMutatingTool(tc.name)) readonly_calls += 1;
                const preview = try agent.formatToolPreview(allocator, tc.name, tc.arguments_json);
                defer allocator.free(preview);

                var approved = true;
                var headless_declined = false;
                if (agent.isMutatingTool(tc.name) and !yolo_mode) {
                    if (is_headless) {
                        approved = false;
                        headless_declined = true;
                        const tool_hdr = try std.fmt.allocPrint(allocator, "{s}[blocked]{s} {s} (pass --yolo for writes/shell in -p mode)\n", .{ th.gold_b, th.reset, preview });
                        defer allocator.free(tool_hdr);
                        try ui_out.writeAll(tool_hdr);
                        try ui_out.flush();
                    } else {
                        key_watcher.pause();
                        defer key_watcher.resumeWatch();
                        const diff_prev = agent.formatToolDiffPreview(allocator, io, tc.name, tc.arguments_json, th) catch null;
                        defer if (diff_prev) |dp| allocator.free(dp);
                        const app_hdr = try std.fmt.allocPrint(allocator, "{s}[approve]{s} {s}\n{s}  {s}Allow? [y]es / [n]o / [a]lways:{s} ", .{
                            th.gold_b, th.reset, preview, diff_prev orelse "", th.cyan, th.reset,
                        });
                        defer allocator.free(app_hdr);
                        try out.writeAll(app_hdr);
                        try out.flush();
                        var ans_buf: std.ArrayList(u8) = .empty;
                        defer ans_buf.deinit(allocator);
                        const eof_ans = try readLineRaw(allocator, stdin, &ans_buf);
                        const ans = std.mem.trim(u8, ans_buf.items, " \t\r\n");
                        try turn_screen_buf.appendSlice(allocator, app_hdr);
                        try turn_screen_buf.appendSlice(allocator, ans);
                        try turn_screen_buf.appendSlice(allocator, "\n");
                        try turn_compact_buf.appendSlice(allocator, app_hdr);
                        try turn_compact_buf.appendSlice(allocator, ans);
                        try turn_compact_buf.appendSlice(allocator, "\n");
                        if (!eof_ans and ans.len > 0 and (ans[0] == 'a' or ans[0] == 'A')) {
                            yolo_mode = true;
                            approved = true;
                        } else if (!eof_ans and ans.len > 0 and (ans[0] == 'y' or ans[0] == 'Y')) {
                            approved = true;
                        } else {
                            approved = false;
                        }
                    }
                } else {
                    const tool_hdr = try std.fmt.allocPrint(allocator, "{s}[tool]{s} {s}\n", .{ th.gold_b, th.reset, preview });
                    defer allocator.free(tool_hdr);
                    try ui_out.writeAll(tool_hdr);
                    try turn_screen_buf.appendSlice(allocator, tool_hdr);
                    try turn_compact_buf.appendSlice(allocator, tool_hdr);
                    try ui_out.flush();
                }

                if (!approved) {
                    const dec_ln = try std.fmt.allocPrint(allocator, "  {s}-> {s}{s}\n", .{
                        th.red_b,
                        if (headless_declined) "declined (pass --yolo in -p mode)" else "declined by user",
                        th.reset,
                    });
                    defer allocator.free(dec_ln);
                    try ui_out.writeAll(dec_ln);
                    try turn_screen_buf.appendSlice(allocator, dec_ln);
                    try turn_compact_buf.appendSlice(allocator, dec_ln);
                    try ui_out.flush();
                    try history.append(allocator, .{
                        .role = "tool",
                        .content = try allocator.dupe(u8, if (headless_declined)
                            "Error: mutating tool declined in headless -p mode (re-run with --yolo to allow writes/shell)."
                        else
                            "Error: tool execution declined by user."),
                    });
                } else {
                    if (yolo_mode and (std.mem.eql(u8, tc.name, "edit_file") or std.mem.eql(u8, tc.name, "write_file"))) {
                        if (agent.formatToolDiffPreview(allocator, io, tc.name, tc.arguments_json, th) catch null) |dp| {
                            defer allocator.free(dp);
                            try ui_out.writeAll(dp);
                            try turn_screen_buf.appendSlice(allocator, dp);
                            try ui_out.flush();
                        }
                    }
                    var res = try agent.executeToolWithOpts(allocator, io, tc.name, tc.arguments_json, .{
                        .cancel_flag = &g_repl_interrupted,
                        .live_out = if (std.mem.eql(u8, tc.name, "run_shell")) ui_out else null,
                        .live_theme = th,
                        .undo_turn = &turn_undo,
                    });
                    defer res.deinit(allocator);
                    // Sync any live Ctrl-O toggle that fired while the tool was running!
                    if (!is_headless) show_details = key_watcher.desiredDetails();
                    const res_ln = try std.fmt.allocPrint(allocator, "  {s}-> {s}:{s} {s}{s}{s}\n", .{
                        if (res.ok) th.green_b else th.red_b,
                        if (res.ok) "ok" else "err",
                        th.reset,
                        th.dim,
                        res.summary,
                        th.reset,
                    });
                    defer allocator.free(res_ln);
                    try ui_out.writeAll(res_ln);
                    try turn_screen_buf.appendSlice(allocator, res_ln);
                    try turn_compact_buf.appendSlice(allocator, res_ln);
                    // Record full tool call + output into `last_turn_trace` for Ctrl-O toggle, and print inline if expanded!
                    {
                        const cap_args = validUtf8PrefixLen(tc.arguments_json[0..@min(tc.arguments_json.len, 600)]);
                        const cap_out = validUtf8PrefixLen(res.output[0..@min(res.output.len, 1800)]);
                        const trace_entry = try std.fmt.allocPrint(allocator, "{s}[tool] {s}({s}{s}) -> {s}{s}\n{s}{s}{s}\n", .{
                            th.cyan,
                            tc.name,
                            tc.arguments_json[0..cap_args],
                            if (cap_args < tc.arguments_json.len) "..." else "",
                            res.summary,
                            th.reset,
                            th.dim,
                            res.output[0..cap_out],
                            if (cap_out < res.output.len) "\n... (truncated)\x1b[0m" else "\x1b[0m",
                        });
                        defer allocator.free(trace_entry);
                        try last_turn_trace.appendSlice(allocator, trace_entry);
                        if (show_details and res.output.len > 0) {
                            turn_had_inline_details = true;
                            const ts_box = getTerminalSize();
                            const max_box_lines: usize = @min(@as(usize, 18), if (ts_box.rows > 16) ts_box.rows / 2 else 8);
                            var box_aw: Io.Writer.Allocating = .init(allocator);
                            defer box_aw.deinit();
                            try box_aw.writer.print("{s}  ┌─ tool output ({s}) ─{s}\n", .{ th.dim, tc.name, th.reset });
                            var line_it = std.mem.splitScalar(u8, res.output[0..cap_out], '\n');
                            var shown_lines: usize = 0;
                            while (line_it.next()) |ln| {
                                if (shown_lines >= max_box_lines) {
                                    try box_aw.writer.print("{s}  │ ... (truncated; {d} bytes total){s}\n", .{ th.dim, res.output.len, th.reset });
                                    break;
                                }
                                try box_aw.writer.print("{s}  │ {s}{s}\n", .{ th.dim, ln, th.reset });
                                shown_lines += 1;
                            }
                            try box_aw.writer.print("{s}  └────────────────────{s}\n", .{ th.dim, th.reset });
                            try out.writeAll(box_aw.written());
                            try turn_screen_buf.appendSlice(allocator, box_aw.written());
                        }
                    }
                    if (res.display) |disp| {
                        try ui_out.writeAll("\n");
                        try ui_out.writeAll(disp);
                        try ui_out.writeAll("\n");
                        try turn_screen_buf.appendSlice(allocator, "\n");
                        try turn_screen_buf.appendSlice(allocator, disp);
                        try turn_screen_buf.appendSlice(allocator, "\n");
                        try turn_compact_buf.appendSlice(allocator, "\n");
                        try turn_compact_buf.appendSlice(allocator, disp);
                        try turn_compact_buf.appendSlice(allocator, "\n");
                    }
                    try ui_out.flush();
                    // FreeHand-style resource meter + soft read-loop guard on the final tool result of each step
                    const is_last_tc = (tc_i + 1 == parsed_reply.tool_calls.len);
                    const readonly_cap: usize = if (session.max_ctx >= 32768) 18 else 8;
                    const cur_pos = session.currentPos();
                    const ctx_pct: usize = if (session.max_ctx > 0) (cur_pos * 100) / session.max_ctx else 0;
                    const tool_content = if (is_last_tc and readonly_calls >= readonly_cap and !agent.isMutatingTool(tc.name))
                        try std.fmt.allocPrint(allocator, "{s}\n[meter: step {d}/{d} | ctx {d}/{d} ({d}%)]\n[Note: You have already read {d} items in this turn. Synthesize your answer or proceed to edits/verification now.]", .{
                            res.output, step_idx + 1, max_tool_steps, cur_pos, session.max_ctx, ctx_pct, readonly_calls,
                        })
                    else if (is_last_tc)
                        try std.fmt.allocPrint(allocator, "{s}\n[meter: step {d}/{d} | ctx {d}/{d} ({d}%)]", .{
                            res.output, step_idx + 1, max_tool_steps, cur_pos, session.max_ctx, ctx_pct,
                        })
                    else
                        try allocator.dupe(u8, res.output);
                    try history.append(allocator, .{
                        .role = "tool",
                        .content = tool_content,
                    });
                }
            }
            if (interrupted_in_tools or isReplInterrupted()) {
                g_repl_interrupted.store(false, .release);
                try out.print("\n{s}[interrupted — back to prompt]{s}\n", .{ th.gold_b, th.reset });
                try out.flush();
                break;
            }
        }
    }
}

// ============================================================================
// Resident OpenAI-Compatible HTTP/1.1 Server (`airmind serve`)
// ============================================================================

const HttpRequest = struct {
    method: []const u8,
    path: []const u8,
    body: []const u8,
    raw_buf: []u8,

    fn deinit(self: *HttpRequest, allocator: Allocator) void {
        allocator.free(self.raw_buf);
    }
};

fn readHttpRequest(allocator: Allocator, reader: *Io.Reader) !?HttpRequest {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);

    // 1. Read until "\r\n\r\n" (cap headers at 64 KiB)
    var header_end: ?usize = null;
    while (buf.items.len < 65536) {
        const b = reader.takeByte() catch |err| switch (err) {
            error.EndOfStream => {
                if (buf.items.len == 0) {
                    buf.deinit(allocator);
                    return null;
                }
                break;
            },
            else => return err,
        };
        try buf.append(allocator, b);
        if (buf.items.len >= 4 and std.mem.eql(u8, buf.items[buf.items.len - 4 ..], "\r\n\r\n")) {
            header_end = buf.items.len;
            break;
        }
    }
    const hdr_end = header_end orelse return error.InvalidHttpHeaders;

    // 2. Parse request line: METHOD PATH HTTP/1.x
    const header_text = buf.items[0..hdr_end];
    const line_end = std.mem.indexOf(u8, header_text, "\r\n") orelse return error.InvalidHttpRequest;
    const req_line = header_text[0..line_end];
    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method_slice = parts.next() orelse return error.InvalidHttpRequest;
    const path_raw = parts.next() orelse return error.InvalidHttpRequest;
    const method_off = @intFromPtr(method_slice.ptr) - @intFromPtr(buf.items.ptr);
    const method_len = method_slice.len;
    const path_off = @intFromPtr(path_raw.ptr) - @intFromPtr(buf.items.ptr);
    const path_no_q = if (std.mem.indexOfScalar(u8, path_raw, '?')) |q| path_raw[0..q] else path_raw;
    const path_len = path_no_q.len;

    // 3. Parse Content-Length / Transfer-Encoding: chunked (case-insensitive)
    var content_len: usize = 0;
    var is_chunked = false;
    var lines = std.mem.splitSequence(u8, header_text[line_end + 2 ..], "\r\n");
    while (lines.next()) |ln| {
        if (ln.len == 0) break;
        if (std.mem.indexOfScalar(u8, ln, ':')) |colon| {
            const name = std.mem.trim(u8, ln[0..colon], " \t");
            const val = std.mem.trim(u8, ln[colon + 1 ..], " \t");
            if (std.ascii.eqlIgnoreCase(name, "content-length")) {
                content_len = std.fmt.parseInt(usize, val, 10) catch 0;
            } else if (std.ascii.eqlIgnoreCase(name, "transfer-encoding")) {
                if (std.ascii.eqlIgnoreCase(val, "chunked") or std.mem.indexOf(u8, val, "chunked") != null) is_chunked = true;
            }
        }
    }
    if (content_len > 24 * 1024 * 1024) return error.BodyTooLarge;

    // 4. Read exact body bytes (supporting both Content-Length and Transfer-Encoding: chunked!)
    const body_start = buf.items.len;
    if (is_chunked) {
        var total_read: usize = 0;
        while (true) {
            var sz_buf: [32]u8 = undefined;
            var sz_len: usize = 0;
            while (true) {
                const b = try reader.takeByte();
                if (b == '\n') break;
                if (b != '\r' and sz_len < sz_buf.len) {
                    sz_buf[sz_len] = b;
                    sz_len += 1;
                }
            }
            const hex_str = std.mem.trim(u8, std.mem.sliceTo(sz_buf[0..sz_len], ';'), " \t");
            const chunk_sz = std.fmt.parseInt(usize, hex_str, 16) catch return error.InvalidHttpRequest;
            if (chunk_sz == 0) {
                // Consume trailing CRLF after 0-length terminator
                _ = reader.takeByte() catch {};
                _ = reader.takeByte() catch {};
                break;
            }
            if (total_read + chunk_sz > 24 * 1024 * 1024) return error.BodyTooLarge;
            try buf.ensureUnusedCapacity(allocator, chunk_sz);
            for (0..chunk_sz) |_| {
                try buf.append(allocator, try reader.takeByte());
            }
            total_read += chunk_sz;
            // Consume chunk trailing CRLF
            _ = try reader.takeByte();
            _ = try reader.takeByte();
        }
        content_len = total_read;
    } else {
        try buf.ensureTotalCapacity(allocator, body_start + content_len);
        for (0..content_len) |_| {
            const b = try reader.takeByte();
            try buf.append(allocator, b);
        }
    }

    const raw = try buf.toOwnedSlice(allocator);
    return HttpRequest{
        .method = raw[method_off .. method_off + method_len],
        .path = raw[path_off .. path_off + path_len],
        .body = raw[body_start .. body_start + content_len],
        .raw_buf = raw,
    };
}

fn sendJsonResponse(w: *Io.Writer, status_line: []const u8, body: []const u8) !void {
    try w.print(
        "HTTP/1.1 {s}\r\n" ++
            "Content-Type: application/json; charset=utf-8\r\n" ++
            "Content-Length: {d}\r\n" ++
            "Access-Control-Allow-Origin: *\r\n" ++
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n" ++
            "Connection: close\r\n\r\n",
        .{ status_line, body.len },
    );
    try w.writeAll(body);
    try w.flush();
}

fn sendSseHeaders(w: *Io.Writer) !void {
    try w.writeAll(
        "HTTP/1.1 200 OK\r\n" ++
            "Content-Type: text/event-stream; charset=utf-8\r\n" ++
            "Cache-Control: no-cache\r\n" ++
            "Access-Control-Allow-Origin: *\r\n" ++
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n" ++
            "Connection: close\r\n\r\n",
    );
    try w.flush();
}

/// Decode a raw base64 string or `data:image/...;base64,...` data URI into image bytes.
pub fn decodeBase64Image(allocator: Allocator, raw_in: []const u8) !?[]u8 {
    var src = std.mem.trim(u8, raw_in, " \t\r\n");
    if (std.mem.startsWith(u8, src, "data:")) {
        const comma = std.mem.indexOfScalar(u8, src, ',') orelse return null;
        if (std.mem.indexOf(u8, src[0..comma], ";base64") == null) return null;
        src = src[comma + 1 ..];
    }
    if (src.len == 0) return null;
    // Strip embedded whitespace/newlines (some HTTP clients wrap base64 at 76 cols)
    var clean: std.ArrayList(u8) = .empty;
    defer clean.deinit(allocator);
    try clean.ensureTotalCapacity(allocator, src.len);
    for (src) |ch| {
        if (ch != ' ' and ch != '\t' and ch != '\r' and ch != '\n') {
            try clean.append(allocator, ch);
        }
    }
    if (clean.items.len == 0) return null;
    const dec_len = std.base64.standard.Decoder.calcSizeForSlice(clean.items) catch return null;
    if (dec_len == 0 or dec_len > 20 * 1024 * 1024) return null;
    const out = try allocator.alloc(u8, dec_len);
    errdefer allocator.free(out);
    std.base64.standard.Decoder.decode(out, clean.items) catch {
        allocator.free(out);
        return null;
    };
    return out;
}

/// Lazy native Metal VisionEncoder shared across HTTP `serve` requests (0 RAM until first image arrives!).
const ServeVision = struct {
    enc: if (builtin.os.tag == .macos) ?vision.VisionEncoder else ?void = null,

    fn deinit(self: *ServeVision) void {
        if (builtin.os.tag == .macos) {
            if (self.enc) |*ve| ve.deinit();
            self.enc = null;
        }
    }

    fn encodeAndBind(
        self: *ServeVision,
        allocator: Allocator,
        io: Io,
        session: *Session,
        img_bytes: []const u8,
        prompt_ids_ptr: *[]u32,
    ) if (builtin.os.tag == .macos) ?vision.VisionEmbedding else ?void {
        if (builtin.os.tag != .macos or !session.use_gpu or session.gpu_eng == null) return null;
        if (self.enc == null) {
            if (vision.discoverMmprojPath(allocator, io)) |mpath| {
                defer allocator.free(mpath);
                if (vision.VisionEncoder.init(allocator, io, &session.gpu_eng.?, mpath)) |ve| {
                    self.enc = ve;
                    std.debug.print("[airmind-serve] Native VisionEncoder ready ({s})\n", .{mpath});
                } else |err| {
                    std.debug.print("[airmind-serve] VisionEncoder init failed: {s}\n", .{@errorName(err)});
                }
            } else {
                std.debug.print("[airmind-serve] Image received, but complete mmproj-F16.gguf not found (run `airmind setup --mmproj`)\n", .{});
            }
        }
        if (self.enc) |*ve| {
            // Crisp Retina-readable pixel budgets: 1.05M px (~1248x832, 1014 tok) on 16K-24K ctx,
            // 1.57M px (~1568x992, 1519 tok) on >=32K ctx so UI/code screenshots stay sharp!
            const max_px: u32 = if (session.max_ctx >= 32768) 1_572_864 else 1_048_576;
            const emb = ve.encodeImageBytes(img_bytes, max_px) catch |err| {
                std.debug.print("[airmind-serve] Image encode failed: {s}\n", .{@errorName(err)});
                return null;
            };
            const pad_toks = session.tok.encode(allocator, "<|image_pad|>") catch {
                var tmp = emb;
                tmp.deinit(allocator);
                return null;
            };
            defer allocator.free(pad_toks);
            const img_pad_id: u32 = if (pad_toks.len == 1) pad_toks[0] else 248056;
            const cur_ids = prompt_ids_ptr.*;
            if (std.mem.lastIndexOfScalar(u32, cur_ids, img_pad_id)) |img_pos| {
                const extra = emb.n_tokens - 1;
                if (cur_ids.len + extra < session.max_ctx) {
                    const expanded = allocator.alloc(u32, cur_ids.len + extra) catch {
                        var tmp = emb;
                        tmp.deinit(allocator);
                        return null;
                    };
                    @memcpy(expanded[0..img_pos], cur_ids[0..img_pos]);
                    @memset(expanded[img_pos .. img_pos + emb.n_tokens], img_pad_id);
                    @memcpy(expanded[img_pos + emb.n_tokens ..], cur_ids[img_pos + 1 ..]);
                    allocator.free(cur_ids);
                    prompt_ids_ptr.* = expanded;
                    if (session.gpu_eng) |*gpu| {
                        // Never reuse cached KV states covering an old image's `<|image_pad|>` positions
                        if (session.fed_tokens.items.len > img_pos) {
                            session.reset();
                        }
                        gpu.setEmbeddingOverride(img_pos, emb.n_tokens, emb.data);
                    }
                    std.debug.print("[airmind-serve] Encoded HTTP image ({d}x{d} -> {d} vision tokens)\n", .{ emb.img_w, emb.img_h, emb.n_tokens });
                    return emb;
                }
            }
            var tmp = emb;
            tmp.deinit(allocator);
        }
        return null;
    }
};

fn extractMessageContentWithImage(allocator: Allocator, val: std.json.Value, latest_img: *?[]u8) ![]u8 {
    switch (val) {
        .string => |s| return allocator.dupe(u8, s),
        .array => |arr| {
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(allocator);
            for (arr.items) |item| {
                if (item != .object) continue;
                const btype = if (item.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                if (std.mem.eql(u8, btype, "image_url") or std.mem.eql(u8, btype, "input_image")) {
                    const url_str: ?[]const u8 = blk_u: {
                        if (item.object.get("image_url")) |iv| {
                            if (iv == .string) break :blk_u iv.string;
                            if (iv == .object) {
                                if (iv.object.get("url")) |uv| if (uv == .string) break :blk_u uv.string;
                            }
                        }
                        break :blk_u null;
                    };
                    if (url_str) |us| {
                        if (try decodeBase64Image(allocator, us)) |raw_bytes| {
                            if (latest_img.*) |old| allocator.free(old);
                            latest_img.* = raw_bytes;
                            try out.appendSlice(allocator, "<|vision_start|><|image_pad|><|vision_end|>");
                        }
                    }
                } else if (std.mem.eql(u8, btype, "image")) {
                    if (item.object.get("source")) |sv| {
                        if (sv == .object) {
                            if (sv.object.get("data")) |dv| {
                                if (dv == .string) {
                                    if (try decodeBase64Image(allocator, dv.string)) |raw_bytes| {
                                        if (latest_img.*) |old| allocator.free(old);
                                        latest_img.* = raw_bytes;
                                        try out.appendSlice(allocator, "<|vision_start|><|image_pad|><|vision_end|>");
                                    }
                                }
                            }
                        }
                    }
                } else if (item.object.get("text")) |tv| {
                    if (tv == .string) {
                        if (out.items.len > 0) try out.append(allocator, '\n');
                        try out.appendSlice(allocator, tv.string);
                    }
                }
            }
            return out.toOwnedSlice(allocator);
        },
        else => return allocator.dupe(u8, ""),
    }
}

fn extractMessageContent(allocator: Allocator, val: std.json.Value) ![]u8 {
    var dummy_img: ?[]u8 = null;
    defer if (dummy_img) |d| allocator.free(d);
    return extractMessageContentWithImage(allocator, val, &dummy_img);
}

fn parseStopSeqs(allocator: Allocator, val: std.json.Value) ![]const []const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (list.items) |s| allocator.free(s);
        list.deinit(allocator);
    }
    switch (val) {
        .string => |s| if (s.len > 0) try list.append(allocator, try allocator.dupe(u8, s)),
        .array => |arr| {
            for (arr.items) |item| {
                if (item == .string and item.string.len > 0) {
                    try list.append(allocator, try allocator.dupe(u8, item.string));
                }
            }
        },
        else => {},
    }
    return list.toOwnedSlice(allocator);
}

fn jsonFloat(obj: std.json.ObjectMap, key: []const u8, default_val: f32) f32 {
    const v = obj.get(key) orelse return default_val;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => default_val,
    };
}

fn jsonUsize(obj: std.json.ObjectMap, key: []const u8, default_val: usize) usize {
    const v = obj.get(key) orelse return default_val;
    return switch (v) {
        .integer => |i| if (i > 0) @intCast(i) else default_val,
        .float => |f| if (f > 0) @intFromFloat(f) else default_val,
        else => default_val,
    };
}

fn jsonBool(obj: std.json.ObjectMap, key: []const u8, default_val: bool) bool {
    const v = obj.get(key) orelse return default_val;
    return switch (v) {
        .bool => |b| b,
        else => default_val,
    };
}

const WEB_UI_HTML = @embedFile("web/index.html");

extern "c" fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: *usize, newp: ?*const anyopaque, newlen: usize) c_int;
extern "c" fn system(cmd: [*:0]const u8) c_int;

fn detectHostRamGib() u64 {
    if (builtin.os.tag == .macos) {
        var mem: u64 = 0;
        var len: usize = @sizeOf(u64);
        if (sysctlbyname("hw.memsize", &mem, &len, null, 0) == 0 and mem > 0) {
            return mem / (1024 * 1024 * 1024);
        }
    }
    return 0;
}

pub fn runServe(
    allocator: Allocator,
    io: Io,
    session: *Session,
    host: []const u8,
    port: u16,
    base_params: GenParams,
    default_no_think: bool,
    model_name: []const u8,
) !void {
    return runServeWithOptions(allocator, io, session, host, port, base_params, default_no_think, model_name, false);
}

/// Fair FIFO Ticket Lock for GPU inference with cooperative multi-session time-slicing.
/// - Single active session: `hasWaiters()` is a single atomic load (`false`) -> ZERO overhead!
/// - Multiple concurrent sessions: `yieldSlice()` atomically queues at the tail of the FIFO
///   ticket line before handing off the GPU so every active browser tab / Claude Code subagent
///   gets fair round-robin turns with zero starvation and zero double-unlock risk.
const WebUndoStore = struct {
    locked: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    stack: agent.UndoStack = .{},

    fn acquire(self: *WebUndoStore) void {
        while (self.locked.cmpxchgWeak(false, true, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }
    fn release(self: *WebUndoStore) void {
        self.locked.store(false, .release);
    }
    fn depth(self: *WebUndoStore) usize {
        self.acquire();
        defer self.release();
        return self.stack.turns.items.len;
    }
    fn push(self: *WebUndoStore, allocator: Allocator, turn: *agent.TurnUndo) void {
        self.acquire();
        defer self.release();
        self.stack.pushTurn(allocator, turn) catch turn.deinit(allocator);
    }
    fn undoLast(self: *WebUndoStore, allocator: Allocator, io: Io) !?[]u8 {
        self.acquire();
        defer self.release();
        return try self.stack.undoLastTurn(allocator, io);
    }
};

var g_web_undo = WebUndoStore{};

const GpuLock = struct {
    next_ticket: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    serving_ticket: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    waiter_count: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

    fn hasWaiters(self: *const GpuLock) bool {
        return self.waiter_count.load(.acquire) > 0;
    }

    fn lock(self: *GpuLock) void {
        const my = self.next_ticket.fetchAdd(1, .acq_rel);
        _ = self.waiter_count.fetchAdd(1, .acq_rel);
        while (self.serving_ticket.load(.acquire) != my) {
            _ = usleep(2_000);
        }
        _ = self.waiter_count.fetchSub(1, .acq_rel);
    }

    /// Acquire the GPU execution lock while sending periodic SSE keepalive comments (`: keepalive\n\n`)
    /// every 2 seconds so concurrent queued subagents / browser tabs NEVER hit HTTP idle timeouts.
    /// Returns `false` if the client disconnects while waiting (cleanly releasing its ticket on turn).
    fn lockWithKeepalive(self: *GpuLock, w: *Io.Writer) bool {
        const my = self.next_ticket.fetchAdd(1, .acq_rel);
        _ = self.waiter_count.fetchAdd(1, .acq_rel);
        var disconnected = false;
        var wait_ms: u32 = 0;
        while (self.serving_ticket.load(.acquire) != my) {
            _ = usleep(5_000);
            wait_ms += 5;
            if (!disconnected and wait_ms >= 2000) {
                wait_ms = 0;
                w.writeAll(": keepalive\n\n") catch {
                    disconnected = true;
                };
                if (!disconnected) {
                    w.flush() catch {
                        disconnected = true;
                    };
                }
            }
        }
        _ = self.waiter_count.fetchSub(1, .acq_rel);
        if (disconnected) {
            self.unlock();
            return false;
        }
        return true;
    }

    /// Cooperatively yield the GPU to the next waiting session in strict FIFO round-robin order,
    /// then re-acquire the lock when our next turn arrives.
    /// INVARIANT: ALWAYS returns STILL HOLDING the lock so the caller's single `defer unlock()`
    /// remains 100% balanced. Returns `false` if the client SSE stream disconnected while waiting.
    fn yieldSlice(self: *GpuLock, w: ?*Io.Writer) bool {
        const my_next = self.next_ticket.fetchAdd(1, .acq_rel);
        _ = self.waiter_count.fetchAdd(1, .acq_rel);
        // Hand baton to the next ticket in FIFO order!
        _ = self.serving_ticket.fetchAdd(1, .release);

        var disconnected = false;
        var wait_ms: u32 = 0;
        while (self.serving_ticket.load(.acquire) != my_next) {
            _ = usleep(5_000);
            wait_ms += 5;
            if (w) |writer| {
                if (!disconnected and wait_ms >= 2000) {
                    wait_ms = 0;
                    writer.writeAll(": keepalive\n\n") catch {
                        disconnected = true;
                    };
                    if (!disconnected) {
                        writer.flush() catch {
                            disconnected = true;
                        };
                    }
                }
            }
        }
        _ = self.waiter_count.fetchSub(1, .acq_rel);
        return !disconnected;
    }

    fn unlock(self: *GpuLock) void {
        _ = self.serving_ticket.fetchAdd(1, .release);
    }
};

fn handleServeTerm(_: std.posix.SIG) callconv(.c) void {
    std.c._exit(130);
}

fn configureClientSocket(stream: Io.net.Stream) void {
    if (builtin.os.tag == .windows) return;
    const fd = stream.socket.handle;
    const rcv_tv = std.posix.timeval{ .sec = 30, .usec = 0 };
    std.posix.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.RCVTIMEO, std.mem.asBytes(&rcv_tv)) catch {};
    const snd_tv = std.posix.timeval{ .sec = 10, .usec = 0 };
    std.posix.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.SNDTIMEO, std.mem.asBytes(&snd_tv)) catch {};
    if (builtin.os.tag == .macos) {
        const one: c_int = 1;
        std.posix.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.NOSIGPIPE, std.mem.asBytes(&one)) catch {};
    }
}

pub fn runServeWithOptions(
    allocator: Allocator,
    io: Io,
    session: *Session,
    host: []const u8,
    port: u16,
    base_params: GenParams,
    default_no_think: bool,
    model_name: []const u8,
    open_browser: bool,
) !void {
    const addr = try Io.net.IpAddress.parseIp4(host, port);
    var server = try addr.listen(io, .{ .reuse_address = true });
    defer server.deinit(io);

    if (builtin.os.tag != .windows) {
        // Never let a closed client socket kill the server with SIGPIPE, and ensure Ctrl-C / SIGTERM
        // terminates immediately even if detached worker threads or GPU waits are active!
        const ign = std.posix.Sigaction{
            .handler = .{ .handler = std.posix.SIG.IGN },
            .mask = std.posix.sigemptyset(),
            .flags = 0,
        };
        std.posix.sigaction(std.posix.SIG.PIPE, &ign, null);
        const term_sa = std.posix.Sigaction{
            .handler = .{ .handler = handleServeTerm },
            .mask = std.posix.sigemptyset(),
            .flags = 0,
        };
        std.posix.sigaction(std.posix.SIG.INT, &term_sa, null);
        std.posix.sigaction(std.posix.SIG.TERM, &term_sa, null);
    }

    std.debug.print(
        "[airmind-serve] Listening on http://{s}:{d} (model={s}, backend={s}, ctx={d}, think={s})\n" ++
            "[airmind-serve] Web UI: http://{s}:{d}/  |  API: /v1/messages (Anthropic/Claude Code) · /v1/chat/completions (OpenAI)\n",
        .{
            host,
            port,
            model_name,
            if (session.use_gpu) "metal" else "cpu",
            session.max_ctx,
            if (default_no_think) "off" else "on",
            host,
            port,
        },
    );

    if (open_browser and builtin.os.tag == .macos) {
        var url_cmd: [160]u8 = @splat(0);
        if (std.fmt.bufPrint(url_cmd[0 .. url_cmd.len - 1], "open 'http://{s}:{d}/' >/dev/null 2>&1 &", .{ host, port })) |s| {
            url_cmd[s.len] = 0;
            _ = system(@ptrCast(&url_cmd));
        } else |_| {}
    }

    var req_counter = std.atomic.Value(u64).init(0);
    var active_workers = std.atomic.Value(u32).init(0);
    var gpu_lock: GpuLock = .{};
    var serve_vis: ServeVision = .{};
    defer serve_vis.deinit();

    const ConnTask = struct {
        allocator: Allocator,
        io: Io,
        session: *Session,
        serve_vis: *ServeVision,
        gpu_lock: *GpuLock,
        active_workers: *std.atomic.Value(u32),
        stream: Io.net.Stream,
        base_params: GenParams,
        default_no_think: bool,
        model_name: []const u8,
        req_id: u64,

        fn run(task: *@This()) void {
            defer {
                task.stream.close(task.io);
                _ = task.active_workers.fetchSub(1, .release);
                task.allocator.destroy(task);
            }
            handleConnection(
                task.allocator,
                task.io,
                task.session,
                task.serve_vis,
                task.gpu_lock,
                task.stream,
                task.base_params,
                task.default_no_think,
                task.model_name,
                task.req_id,
            ) catch |err| {
                std.debug.print("[airmind-serve] req #{d} error: {any}\n", .{ task.req_id, err });
            };
        }
    };

    while (true) {
        const stream = server.accept(io) catch |err| {
            std.debug.print("[airmind-serve] accept error: {any}\n", .{err});
            continue;
        };

        const req_id = req_counter.fetchAdd(1, .monotonic) + 1;
        // Spawn a lightweight worker per accepted connection so multiple concurrent subagents
        // immediately receive HTTP 200 + SSE keepalive pings while queued for the GPU (and fast
        // endpoints like /health, /, /api/status, /v1/messages/count_tokens return in <1ms!).
        if (active_workers.load(.acquire) < 64) {
            if (allocator.create(ConnTask)) |task| {
                task.* = .{
                    .allocator = allocator,
                    .io = io,
                    .session = session,
                    .serve_vis = &serve_vis,
                    .gpu_lock = &gpu_lock,
                    .active_workers = &active_workers,
                    .stream = stream,
                    .base_params = base_params,
                    .default_no_think = default_no_think,
                    .model_name = model_name,
                    .req_id = req_id,
                };
                _ = active_workers.fetchAdd(1, .acquire);
                if (std.Thread.spawn(.{}, ConnTask.run, .{task})) |th| {
                    th.detach();
                    continue;
                } else |_| {
                    _ = active_workers.fetchSub(1, .release);
                    allocator.destroy(task);
                }
            } else |_| {}
        }

        // Inline fallback when thread cap reached or spawn failed
        defer stream.close(io);
        handleConnection(allocator, io, session, &serve_vis, &gpu_lock, stream, base_params, default_no_think, model_name, req_id) catch |err| {
            std.debug.print("[airmind-serve] req #{d} error: {any}\n", .{ req_id, err });
        };
    }
}

const ToolChoiceMode = union(enum) {
    auto,
    none,
    only_name: []const u8,
};

/// Split a raw Qwen4 reply (when prompt ended with `<think>`) into `(thinking, visible_after_think)`.
/// If `</think>` is missing (e.g. hit max_tokens while still thinking), treats all text as thinking when `expect_think` is true.
fn splitThinkReply(raw: []const u8, expect_think: bool) struct { thinking: []const u8, visible: []const u8 } {
    if (!expect_think) return .{ .thinking = "", .visible = raw };
    if (std.mem.indexOf(u8, raw, "</think>")) |end_idx| {
        const th = std.mem.trim(u8, raw[0..end_idx], " \t\r\n");
        var after = end_idx + "</think>".len;
        while (after < raw.len and (raw[after] == '\r' or raw[after] == '\n')) : (after += 1) {}
        return .{ .thinking = th, .visible = raw[after..] };
    }
    return .{ .thinking = std.mem.trim(u8, raw, " \t\r\n"), .visible = "" };
}

fn parseToolChoice(obj: std.json.ObjectMap) ToolChoiceMode {
    const tcv = obj.get("tool_choice") orelse return .auto;
    switch (tcv) {
        .string => |s| {
            if (std.mem.eql(u8, s, "none")) return .none;
            return .auto;
        },
        .object => |tc_obj| {
            const typ = if (tc_obj.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
            if (std.mem.eql(u8, typ, "none")) return .none;
            // Anthropic: {"type": "tool", "name": "foo"}
            if (std.mem.eql(u8, typ, "tool")) {
                if (tc_obj.get("name")) |nv| {
                    if (nv == .string and nv.string.len > 0) return .{ .only_name = nv.string };
                }
            }
            // OpenAI: {"type": "function", "function": {"name": "foo"}}
            if (tc_obj.get("function")) |fv| {
                if (fv == .object) {
                    if (fv.object.get("name")) |nv| {
                        if (nv == .string and nv.string.len > 0) return .{ .only_name = nv.string };
                    }
                }
            }
            return .auto;
        },
        else => return .auto,
    }
}

fn openaiToolItemName(t_item: std.json.Value) []const u8 {
    if (t_item != .object) return "";
    if (t_item.object.get("function")) |fv| {
        if (fv == .object) {
            if (fv.object.get("name")) |nv| {
                if (nv == .string) return nv.string;
            }
        }
    }
    if (t_item.object.get("name")) |nv| {
        if (nv == .string) return nv.string;
    }
    return "";
}

fn handleConnection(
    allocator: Allocator,
    io: Io,
    session: *Session,
    serve_vis: *ServeVision,
    gpu_lock: *GpuLock,
    stream: Io.net.Stream,
    base_params: GenParams,
    default_no_think: bool,
    model_name: []const u8,
    req_id: u64,
) !void {
    configureClientSocket(stream);
    var rbuf: [8192]u8 = undefined;
    var wbuf: [8192]u8 = undefined;
    var reader_impl = Io.net.Stream.Reader.init(stream, io, &rbuf);
    var writer_impl = Io.net.Stream.Writer.init(stream, io, &wbuf);
    const r = &reader_impl.interface;
    const w = &writer_impl.interface;

    var req = (try readHttpRequest(allocator, r)) orelse return;
    defer req.deinit(allocator);

    if (std.mem.eql(u8, req.method, "OPTIONS")) {
        try w.writeAll(
            "HTTP/1.1 204 No Content\r\n" ++
                "Access-Control-Allow-Origin: *\r\n" ++
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" ++
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n" ++
                "Content-Length: 0\r\n" ++
                "Connection: close\r\n\r\n",
        );
        try w.flush();
        return;
    }

    if (std.mem.eql(u8, req.method, "GET") and (std.mem.eql(u8, req.path, "/") or std.mem.eql(u8, req.path, "/index.html"))) {
        try w.print(
            "HTTP/1.1 200 OK\r\n" ++
                "Content-Type: text/html; charset=utf-8\r\n" ++
                "Cache-Control: no-cache\r\n" ++
                "Content-Length: {d}\r\n" ++
                "Connection: close\r\n\r\n",
            .{WEB_UI_HTML.len},
        );
        try w.writeAll(WEB_UI_HTML);
        try w.flush();
        return;
    }

    if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/api/status")) {
        var cwd_buf: [512]u8 = undefined;
        const cwd_str = agent.getCwdBuf(&cwd_buf);
        const ram_gib = detectHostRamGib();
        var dev_name: []const u8 = if (session.use_gpu) "Apple Metal" else "CPU";
        var spec_str: []const u8 = "off";
        var mapped_gib: f64 = 0.0;
        if (builtin.os.tag == .macos and session.use_gpu) {
            if (session.gpu_eng) |*eng| {
                dev_name = eng.deviceName();
                mapped_gib = @as(f64, @floatFromInt(eng.total_gpu_bytes)) / (1024.0 * 1024.0 * 1024.0);
                if (eng.hasDFlash2()) {
                    spec_str = "DFlash2 Q8_0";
                } else if (eng.mtp != null) {
                    spec_str = "blk.40 MTP";
                }
            }
        }
        const def_think = if (default_no_think) "off" else if (base_params.think_budget > 0) "low" else "high";
        var aw: Io.Writer.Allocating = .init(allocator);
        defer aw.deinit();
        const jw = &aw.writer;
        try jw.writeAll("{\"status\":\"ok\",\"model\":");
        try writeJsonString(jw, model_name);
        try jw.writeAll(",\"backend\":");
        try writeJsonString(jw, if (session.use_gpu) "metal" else "cpu");
        try jw.writeAll(",\"device\":");
        try writeJsonString(jw, dev_name);
        try jw.print(",\"ram_gib\":{d},\"mapped_gib\":{d:.1},\"spec\":", .{ ram_gib, mapped_gib });
        try writeJsonString(jw, spec_str);
        try jw.print(",\"max_ctx\":{d},\"used_ctx\":{d},\"cwd\":", .{ session.max_ctx, session.currentPos() });
        try writeJsonString(jw, cwd_str);
        try jw.writeAll(",\"default_think\":");
        try writeJsonString(jw, def_think);
        try jw.writeAll(",\"default_power\":");
        try writeJsonString(jw, base_params.thermal_mode.label());
        try jw.writeAll(",\"thermal\":");
        try writeJsonString(jw, thermalLabel(currentThermalState()));
        try jw.print(",\"low_power\":{s},\"streaming\":{s},\"undo_depth\":{d}}}", .{
            if (currentLowPowerMode()) "true" else "false",
            if (session.isStreamingMode()) "true" else "false",
            g_web_undo.depth(),
        });
        try sendJsonResponse(w, "200 OK", aw.written());
        return;
    }

    if (std.mem.eql(u8, req.method, "POST") and std.mem.eql(u8, req.path, "/api/undo")) {
        const summary_opt = g_web_undo.undoLast(allocator, io) catch |err| {
            const em = try std.fmt.allocPrint(allocator, "{{\"ok\":false,\"error\":\"{s}\",\"undo_depth\":{d}}}", .{ @errorName(err), g_web_undo.depth() });
            defer allocator.free(em);
            try sendJsonResponse(w, "500 Internal Server Error", em);
            return;
        };
        defer if (summary_opt) |s| allocator.free(s);
        var aw: Io.Writer.Allocating = .init(allocator);
        defer aw.deinit();
        if (summary_opt) |s| {
            try aw.writer.writeAll("{\"ok\":true,\"summary\":");
            try writeJsonString(&aw.writer, s);
            try aw.writer.print(",\"undo_depth\":{d}}}", .{g_web_undo.depth()});
        } else {
            try aw.writer.writeAll("{\"ok\":false,\"summary\":\"Nothing to undo.\",\"undo_depth\":0}");
        }
        try sendJsonResponse(w, "200 OK", aw.written());
        return;
    }

    if (std.mem.eql(u8, req.method, "POST") and std.mem.eql(u8, req.path, "/api/reset")) {
        gpu_lock.lock();
        defer gpu_lock.unlock();
        session.reset();
        try sendJsonResponse(w, "200 OK", "{\"ok\":true}");
        return;
    }

    if (std.mem.eql(u8, req.method, "POST") and std.mem.eql(u8, req.path, "/api/agent")) {
        try handleWebAgent(allocator, io, session, serve_vis, gpu_lock, w, req.body, base_params, default_no_think, req_id);
        return;
    }

    if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/health")) {
        const body = try std.fmt.allocPrint(
            allocator,
            "{{\"status\":\"ok\",\"model\":\"{s}\",\"backend\":\"{s}\",\"ctx\":{d},\"cached_tokens\":{d}}}",
            .{ model_name, if (session.use_gpu) "metal" else "cpu", session.max_ctx, session.currentPos() },
        );
        defer allocator.free(body);
        try sendJsonResponse(w, "200 OK", body);
        return;
    }

    if (std.mem.eql(u8, req.method, "GET") and (std.mem.eql(u8, req.path, "/v1/models") or std.mem.eql(u8, req.path, "/models"))) {
        const body = try std.fmt.allocPrint(
            allocator,
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"airmind\"}}]}}",
            .{model_name},
        );
        defer allocator.free(body);
        try sendJsonResponse(w, "200 OK", body);
        return;
    }

    const is_anthropic_msg = std.mem.eql(u8, req.path, "/v1/messages") or std.mem.eql(u8, req.path, "/messages");
    const is_anthropic_count = std.mem.eql(u8, req.path, "/v1/messages/count_tokens") or std.mem.eql(u8, req.path, "/messages/count_tokens");
    if (std.mem.eql(u8, req.method, "POST") and (is_anthropic_msg or is_anthropic_count)) {
        try handleAnthropicMessages(allocator, io, session, serve_vis, gpu_lock, w, req.body, base_params, default_no_think, model_name, req_id, is_anthropic_count);
        return;
    }

    const is_chat = std.mem.eql(u8, req.path, "/v1/chat/completions") or std.mem.eql(u8, req.path, "/chat/completions");
    const is_comp = std.mem.eql(u8, req.path, "/v1/completions") or std.mem.eql(u8, req.path, "/completions");

    if (std.mem.eql(u8, req.method, "POST") and (is_chat or is_comp)) {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, req.body, .{}) catch {
            try sendJsonResponse(w, "400 Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}");
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            try sendJsonResponse(w, "400 Bad Request", "{\"error\":{\"message\":\"JSON root must be an object\",\"type\":\"invalid_request_error\"}}");
            return;
        }
        const obj = parsed.value.object;

        var params = base_params;
        params.max_tokens = jsonUsize(obj, "max_completion_tokens", jsonUsize(obj, "max_tokens", base_params.max_tokens));
        params.temperature = jsonFloat(obj, "temperature", base_params.temperature);
        params.top_p = jsonFloat(obj, "top_p", base_params.top_p);
        params.top_k = jsonUsize(obj, "top_k", base_params.top_k);
        const stream_mode = jsonBool(obj, "stream", false);
        var no_think = default_no_think;
        if (obj.get("enable_thinking")) |et| {
            if (et == .bool) no_think = !et.bool;
        }
        if (obj.get("reasoning_effort")) |rev| {
            if (rev == .string) {
                if (std.mem.eql(u8, rev.string, "none") or std.mem.eql(u8, rev.string, "off")) {
                    no_think = true;
                } else if (std.mem.eql(u8, rev.string, "low")) {
                    no_think = false;
                    params.think_budget = 384;
                } else if (std.mem.eql(u8, rev.string, "medium")) {
                    no_think = false;
                    params.think_budget = 1024;
                } else if (std.mem.eql(u8, rev.string, "high")) {
                    no_think = false;
                    params.think_budget = 2048;
                }
            }
        }
        if (no_think) params.think_budget = 0;

        var stop_owned: []const []const u8 = &.{};
        defer {
            for (stop_owned) |sq| allocator.free(sq);
            if (stop_owned.len > 0) allocator.free(stop_owned);
        }
        if (obj.get("stop")) |sv| {
            stop_owned = try parseStopSeqs(allocator, sv);
            params.stop_seqs = stop_owned;
        }

        var has_tools = false;
        var latest_img_bytes: ?[]u8 = null;
        defer if (latest_img_bytes) |ib| allocator.free(ib);
        const prompt_res = if (is_chat) blk: {
            const msgs_val = obj.get("messages") orelse {
                try sendJsonResponse(w, "400 Bad Request", "{\"error\":{\"message\":\"Missing 'messages' field\",\"type\":\"invalid_request_error\"}}");
                return;
            };
            if (msgs_val != .array) {
                try sendJsonResponse(w, "400 Bad Request", "{\"error\":{\"message\":\"'messages' must be an array\",\"type\":\"invalid_request_error\"}}");
                return;
            }
            var tools_list: std.ArrayList([]u8) = .empty;
            defer {
                for (tools_list.items) |tj| allocator.free(tj);
                tools_list.deinit(allocator);
            }
            const tool_choice = parseToolChoice(obj);
            if (tool_choice != .none) {
                if (obj.get("tools")) |tv| {
                    if (tv == .array) {
                        for (tv.array.items) |t_item| {
                            if (tool_choice == .only_name) {
                                const tname = openaiToolItemName(t_item);
                                if (!std.mem.eql(u8, tname, tool_choice.only_name)) continue;
                            }
                            var taw: Io.Writer.Allocating = .init(allocator);
                            defer taw.deinit();
                            try writeJsonValue(&taw.writer, t_item);
                            try tools_list.append(allocator, try allocator.dupe(u8, taw.written()));
                        }
                    }
                }
            }
            has_tools = (tool_choice != .none) and (tools_list.items.len > 0);

            var msgs: std.ArrayList(ChatMessage) = .empty;
            defer {
                for (msgs.items) |m| {
                    allocator.free(m.content);
                    for (m.tool_calls) |tc| {
                        allocator.free(tc.name);
                        allocator.free(tc.arguments_json);
                    }
                    if (m.tool_calls.len > 0) allocator.free(m.tool_calls);
                }
                msgs.deinit(allocator);
            }
            for (msgs_val.array.items) |item| {
                if (item != .object) continue;
                const role = if (item.object.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
                const content = if (item.object.get("content")) |cv| try extractMessageContentWithImage(allocator, cv, &latest_img_bytes) else try allocator.dupe(u8, "");
                var tcs: std.ArrayList(ToolCallMsg) = .empty;
                errdefer {
                    for (tcs.items) |tc| {
                        allocator.free(tc.name);
                        allocator.free(tc.arguments_json);
                    }
                    tcs.deinit(allocator);
                }
                if (item.object.get("tool_calls")) |tcv| {
                    if (tcv == .array) {
                        for (tcv.array.items) |tc_item| {
                            if (tc_item != .object) continue;
                            const fn_obj = if (tc_item.object.get("function")) |fv|
                                (if (fv == .object) fv.object else tc_item.object)
                            else
                                tc_item.object;
                            const fn_name = if (fn_obj.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                            if (fn_name.len == 0) continue;
                            var args_str: []u8 = undefined;
                            if (fn_obj.get("arguments")) |av| {
                                if (av == .string) {
                                    args_str = try allocator.dupe(u8, av.string);
                                } else {
                                    var aaw: Io.Writer.Allocating = .init(allocator);
                                    defer aaw.deinit();
                                    try writeJsonValue(&aaw.writer, av);
                                    args_str = try allocator.dupe(u8, aaw.written());
                                }
                            } else {
                                args_str = try allocator.dupe(u8, "{}");
                            }
                            try tcs.append(allocator, .{
                                .name = try allocator.dupe(u8, fn_name),
                                .arguments_json = args_str,
                            });
                        }
                    }
                }
                try msgs.append(allocator, .{
                    .role = role,
                    .content = content,
                    .tool_calls = try tcs.toOwnedSlice(allocator),
                });
            }
            const fitted = try fitHttpChatPromptToCtx(allocator, session.tok, msgs.items, tools_list.items, no_think, session.max_ctx);
            if (fitted.prompt_ids.len < fitted.orig_tokens) {
                // Never overwrite the last pure untrimmed snapshot slot with synthetic server-truncated tokens
                // (the client will send the untrimmed turn back on the next request, causing a full cache miss!).
                params.save_snapshot = false;
                std.debug.print(
                    "[airmind-serve] Auto-trimmed oversized tool/message payload: {d} -> {d}/{d} tok (kept head+tail)\n",
                    .{ fitted.orig_tokens, fitted.prompt_ids.len, session.max_ctx },
                );
            }
            break :blk fitted;
        } else blk: {
            const pv = obj.get("prompt") orelse {
                try sendJsonResponse(w, "400 Bad Request", "{\"error\":{\"message\":\"Missing 'prompt' field\",\"type\":\"invalid_request_error\"}}");
                return;
            };
            if (pv != .string) {
                try sendJsonResponse(w, "400 Bad Request", "{\"error\":{\"message\":\"'prompt' must be a string\",\"type\":\"invalid_request_error\"}}");
                return;
            }
            const ps = try allocator.dupe(u8, pv.string);
            errdefer allocator.free(ps);
            const pids = try session.tok.encode(allocator, ps);
            break :blk FittedHttpPrompt{ .prompt_str = ps, .prompt_ids = pids, .orig_tokens = pids.len };
        };
        const prompt_str = prompt_res.prompt_str;
        var prompt_ids = prompt_res.prompt_ids;
        defer allocator.free(prompt_str);
        defer allocator.free(prompt_ids);

        if (prompt_ids.len >= session.max_ctx) {
            try sendJsonResponse(w, "400 Bad Request", "{\"error\":{\"message\":\"Prompt exceeds context window\",\"type\":\"invalid_request_error\"}}");
            return;
        }

        if (stream_mode) {
            sendSseHeaders(w) catch return;
            w.writeAll(": connected\n\n") catch return;
            w.flush() catch return;
            if (!gpu_lock.lockWithKeepalive(w)) return;
        } else {
            gpu_lock.lock();
        }
        defer gpu_lock.unlock();
        params.gpu_lock = gpu_lock;
        if (stream_mode) params.prefill_ping_writer = w;

        // Auto-restore (or persist once) static system+tools prefix cache BEFORE binding any vision embedding
        // so static prefix restore never runs after image encoding or confuses turn logs!
        if (is_chat) {
            _ = session.ensureServePrefixCached(io, prompt_str, prompt_ids) catch {};
        }

        var active_img_emb: if (builtin.os.tag == .macos) ?vision.VisionEmbedding else ?void = null;
        defer if (builtin.os.tag == .macos) {
            if (session.gpu_eng) |*gpu| gpu.clearEmbeddingOverride();
            if (active_img_emb) |*im| im.deinit(allocator);
        };
        if (latest_img_bytes) |ib| {
            active_img_emb = serve_vis.encodeAndBind(allocator, io, session, ib, &prompt_ids);
        }

        const created: i64 = 1765000000 + @as(i64, @intCast(req_id));
        const cid = try std.fmt.allocPrint(allocator, "{s}-{d}", .{ if (is_chat) "chatcmpl-airmind" else "cmpl-airmind", req_id });
        defer allocator.free(cid);

        if (stream_mode) {
            if (is_chat) {
                try w.print(
                    "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n",
                    .{ cid, created, model_name },
                );
                try w.flush();
            }

            var raw_reply: std.ArrayList(u8) = .empty;
            defer raw_reply.deinit(allocator);
            var streamed_len: usize = 0;
            var think_streamed: usize = 0;
            var in_think: bool = is_chat and !no_think;
            var in_tool_call: bool = false;

            const SseCtx = struct {
                w: *Io.Writer,
                allocator: Allocator,
                cid: []const u8,
                created: i64,
                model_name: []const u8,
                is_chat: bool,
                has_tools: bool,
                raw_reply: *std.ArrayList(u8),
                streamed_len: *usize,
                think_streamed: *usize,
                in_think: *bool,
                in_tool_call: *bool,

                fn emitReasoning(ctx: @This(), text: []const u8) !void {
                    if (text.len == 0) return;
                    try ctx.w.print(
                        "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":",
                        .{ ctx.cid, ctx.created, ctx.model_name },
                    );
                    try writeJsonString(ctx.w, text);
                    try ctx.w.writeAll("},\"finish_reason\":null}]}\n\n");
                    try ctx.w.flush();
                }

                fn emitText(ctx: @This(), text: []const u8) !void {
                    if (text.len == 0) return;
                    if (ctx.is_chat) {
                        try ctx.w.print(
                            "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":",
                            .{ ctx.cid, ctx.created, ctx.model_name },
                        );
                        try writeJsonString(ctx.w, text);
                        try ctx.w.writeAll("},\"finish_reason\":null}]}\n\n");
                    } else {
                        try ctx.w.print(
                            "data: {{\"id\":\"{s}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":",
                            .{ ctx.cid, ctx.created, ctx.model_name },
                        );
                        try writeJsonString(ctx.w, text);
                        try ctx.w.writeAll(",\"finish_reason\":null}]}\n\n");
                    }
                    try ctx.w.flush();
                }

                fn onChunk(ctx: @This(), chunk: []const u8) !void {
                    if (!ctx.is_chat or (!ctx.has_tools and !ctx.in_think.*)) {
                        try ctx.emitText(chunk);
                        return;
                    }
                    try ctx.raw_reply.appendSlice(ctx.allocator, chunk);
                    if (ctx.in_think.*) {
                        const full_t = ctx.raw_reply.items;
                        if (std.mem.indexOf(u8, full_t, "</think>")) |end_idx| {
                            if (end_idx > ctx.think_streamed.*) {
                                try ctx.emitReasoning(full_t[ctx.think_streamed.*..end_idx]);
                                ctx.think_streamed.* = end_idx;
                            }
                            ctx.in_think.* = false;
                            var after = end_idx + "</think>".len;
                            while (after < full_t.len and (full_t[after] == '\r' or full_t[after] == '\n')) : (after += 1) {}
                            ctx.streamed_len.* = after;
                            if (!ctx.has_tools) {
                                if (after < full_t.len) {
                                    try ctx.emitText(full_t[after..]);
                                    ctx.streamed_len.* = full_t.len;
                                }
                                return;
                            }
                        } else {
                            const hold_t: usize = "</think>".len;
                            if (full_t.len > ctx.think_streamed.* + hold_t) {
                                const safe_t = validUtf8PrefixLen(full_t[ctx.think_streamed.* .. full_t.len - hold_t]);
                                if (safe_t > 0) {
                                    try ctx.emitReasoning(full_t[ctx.think_streamed.* .. ctx.think_streamed.* + safe_t]);
                                    ctx.think_streamed.* += safe_t;
                                }
                            }
                            return;
                        }
                    }
                    if (!ctx.has_tools) {
                        const rem = ctx.raw_reply.items[ctx.streamed_len.*..];
                        if (rem.len > 0) {
                            try ctx.emitText(rem);
                            ctx.streamed_len.* = ctx.raw_reply.items.len;
                        }
                        return;
                    }
                    if (ctx.in_tool_call.*) return;

                    const full = ctx.raw_reply.items;
                    const tail = full[ctx.streamed_len.*..];
                    if (findRealToolCallTag(full, ctx.streamed_len.*)) |tc_abs| {
                        const tc_rel = tc_abs - ctx.streamed_len.*;
                        // Emit any remaining visible text strictly before `<tool_call>` and switch to tool buffering!
                        if (tc_rel > 0) {
                            try ctx.emitText(tail[0..tc_rel]);
                            ctx.streamed_len.* += tc_rel;
                        }
                        ctx.in_tool_call.* = true;
                        return;
                    }
                    // Keep 13-byte holdback ("<tool_call>".len + 2) so a split `<tool_call>` tag never leaks into content!
                    const hold: usize = "<tool_call>".len + 2;
                    if (tail.len > hold) {
                        const safe = validUtf8PrefixLen(tail[0 .. tail.len - hold]);
                        if (safe > 0) {
                            try ctx.emitText(tail[0..safe]);
                            ctx.streamed_len.* += safe;
                        }
                    }
                }
            };

            const sse_ctx = SseCtx{
                .w = w,
                .allocator = allocator,
                .cid = cid,
                .created = created,
                .model_name = model_name,
                .is_chat = is_chat,
                .has_tools = has_tools,
                .raw_reply = &raw_reply,
                .streamed_len = &streamed_len,
                .think_streamed = &think_streamed,
                .in_think = &in_think,
                .in_tool_call = &in_tool_call,
            };

            params.prefill_ping_writer = w;
            params.prefill_ping_payload = ": keepalive\n\n";
            const st = try session.generate(io, prompt_ids, params, sse_ctx, SseCtx.onChunk);
            if (std.mem.eql(u8, st.finish_reason, "disconnected")) return;

            var finish_reason = if (std.mem.eql(u8, st.finish_reason, "repeat_loop")) "length" else st.finish_reason;
            var n_tool_calls: usize = 0;

            if (in_think and think_streamed < raw_reply.items.len) {
                try sse_ctx.emitReasoning(raw_reply.items[think_streamed..]);
            } else if (is_chat and has_tools) {
                const split_s = splitThinkReply(raw_reply.items, !no_think);
                var parsed_reply = try parseQwen4ToolCalls(allocator, split_s.visible);
                defer parsed_reply.deinit(allocator);
                if (parsed_reply.tool_calls.len > 0) {
                    n_tool_calls = parsed_reply.tool_calls.len;
                    finish_reason = "tool_calls";
                    for (parsed_reply.tool_calls, 0..) |tc, tci| {
                        try w.print(
                            "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{d},\"id\":\"call_airmind_{d}_{d}\",\"type\":\"function\",\"function\":{{\"name\":",
                            .{ cid, created, model_name, tci, req_id, tci },
                        );
                        try writeJsonString(w, tc.name);
                        try w.writeAll(",\"arguments\":");
                        try writeJsonString(w, tc.arguments_json);
                        try w.writeAll("}}]},\"finish_reason\":null}]}\n\n");
                        try w.flush();
                    }
                } else if (streamed_len < raw_reply.items.len) {
                    // Safety net: if `in_tool_call` tripped on prose mentioning `<tool_call>` with 0 valid
                    // tool calls parsed, NEVER silently drop the rest of the reply—flush it as normal text!
                    try sse_ctx.emitText(raw_reply.items[streamed_len..]);
                }
            }

            if (is_chat) {
                try w.print(
                    "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n\n",
                    .{ cid, created, model_name, finish_reason, st.prompt_tokens, st.completion_tokens, st.prompt_tokens + st.completion_tokens },
                );
            } else {
                try w.print(
                    "data: {{\"id\":\"{s}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{s}\"}}]}}\n\n",
                    .{ cid, created, model_name, finish_reason },
                );
            }
            try w.writeAll("data: [DONE]\n\n");
            try w.flush();

            const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) / (st.prefill_ms / 1000.0) else 0.0;
            const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.completion_tokens)) / (st.decode_ms / 1000.0) else 0.0;
            std.debug.print(
                "[airmind-serve] #{d} POST {s} (stream) | cached={d} prefill={d} tok ({d:.1} tok/s) | decode={d} tok ({d:.1} tok/s) | tool_calls={d}\n",
                .{ req_id, req.path, st.cached_tokens, st.prefill_tokens, pre_tps, st.completion_tokens, dec_tps, n_tool_calls },
            );
            return;
        } else {
            var reply: std.ArrayList(u8) = .empty;
            defer reply.deinit(allocator);

            const CollectCtx = struct {
                reply: *std.ArrayList(u8),
                allocator: Allocator,

                fn onChunk(ctx: @This(), chunk: []const u8) !void {
                    try ctx.reply.appendSlice(ctx.allocator, chunk);
                }
            };

            const st = try session.generate(io, prompt_ids, params, CollectCtx{
                .reply = &reply,
                .allocator = allocator,
            }, CollectCtx.onChunk);

            var aw: Io.Writer.Allocating = .init(allocator);
            defer aw.deinit();
            const jw = &aw.writer;

            const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) / (st.prefill_ms / 1000.0) else 0.0;
            const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.completion_tokens)) / (st.decode_ms / 1000.0) else 0.0;

            if (is_chat) {
                const split_r = splitThinkReply(reply.items, !no_think);
                var parsed_reply = if (has_tools)
                    try parseQwen4ToolCalls(allocator, split_r.visible)
                else
                    ParsedAssistantReply{
                        .visible_text = try allocator.dupe(u8, split_r.visible),
                        .tool_calls = try allocator.alloc(ParsedToolCall, 0),
                    };
                defer parsed_reply.deinit(allocator);

                const finish_reason = if (parsed_reply.tool_calls.len > 0) "tool_calls" else st.finish_reason;
                try jw.print(
                    "{{\"id\":\"{s}\",\"object\":\"chat.completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",",
                    .{ cid, created, model_name },
                );
                if (split_r.thinking.len > 0) {
                    try jw.writeAll("\"reasoning_content\":");
                    try writeJsonString(jw, split_r.thinking);
                    try jw.writeByte(',');
                }
                try jw.writeAll("\"content\":");
                try writeJsonString(jw, std.mem.trimEnd(u8, parsed_reply.visible_text, " \t\r\n"));
                if (parsed_reply.tool_calls.len > 0) {
                    try jw.writeAll(",\"tool_calls\":[");
                    for (parsed_reply.tool_calls, 0..) |tc, tci| {
                        if (tci > 0) try jw.writeByte(',');
                        try jw.print("{{\"id\":\"call_airmind_{d}_{d}\",\"type\":\"function\",\"function\":{{\"name\":", .{ req_id, tci });
                        try writeJsonString(jw, tc.name);
                        try jw.writeAll(",\"arguments\":");
                        try writeJsonString(jw, tc.arguments_json);
                        try jw.writeAll("}}");
                    }
                    try jw.writeByte(']');
                }
                try jw.print(
                    "}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}},\"timings\":{{\"cached_tokens\":{d},\"prefill_ms\":{d:.2},\"prefill_tok_per_sec\":{d:.2},\"decode_ms\":{d:.2},\"decode_tok_per_sec\":{d:.2}}}}}",
                    .{ finish_reason, st.prompt_tokens, st.completion_tokens, st.prompt_tokens + st.completion_tokens, st.cached_tokens, st.prefill_ms, pre_tps, st.decode_ms, dec_tps },
                );
            } else {
                try jw.print(
                    "{{\"id\":\"{s}\",\"object\":\"text_completion\",\"created\":{d},\"model\":\"{s}\",\"choices\":[{{\"index\":0,\"text\":",
                    .{ cid, created, model_name },
                );
                try writeJsonString(jw, reply.items);
                try jw.print(
                    ",\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
                    .{ st.finish_reason, st.prompt_tokens, st.completion_tokens, st.prompt_tokens + st.completion_tokens },
                );
            }

            try sendJsonResponse(w, "200 OK", aw.written());
            std.debug.print(
                "[airmind-serve] #{d} POST {s} | cached={d} prefill={d} tok ({d:.1} tok/s) | decode={d} tok ({d:.1} tok/s)\n",
                .{ req_id, req.path, st.cached_tokens, st.prefill_tokens, pre_tps, st.completion_tokens, dec_tps },
            );
            return;
        }
    }

    try sendJsonResponse(w, "404 Not Found", "{\"error\":{\"message\":\"Not found\",\"type\":\"invalid_request_error\"}}");
}

/// Native Anthropic Messages API (`POST /v1/messages` and `POST /v1/messages/count_tokens`)
/// so Claude Code (`ANTHROPIC_BASE_URL=http://127.0.0.1:8080`) connects directly with zero proxy!
fn handleAnthropicMessages(
    allocator: Allocator,
    io: Io,
    session: *Session,
    serve_vis: *ServeVision,
    gpu_lock: *GpuLock,
    w: *Io.Writer,
    req_body: []const u8,
    base_params: GenParams,
    default_no_think: bool,
    default_model_name: []const u8,
    req_id: usize,
    count_only: bool,
) !void {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, req_body, .{}) catch {
        try sendJsonResponse(w, "400 Bad Request", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Invalid JSON body\"}}");
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        try sendJsonResponse(w, "400 Bad Request", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"JSON body must be an object\"}}");
        return;
    }
    const obj = parsed.value.object;

    const resp_model = if (obj.get("model")) |mv| (if (mv == .string and mv.string.len > 0) mv.string else default_model_name) else default_model_name;
    var params = base_params;
    params.max_tokens = jsonUsize(obj, "max_tokens", base_params.max_tokens);
    params.temperature = jsonFloat(obj, "temperature", base_params.temperature);
    params.top_p = jsonFloat(obj, "top_p", base_params.top_p);
    params.top_k = jsonUsize(obj, "top_k", base_params.top_k);
    params.seed = @intCast(jsonUsize(obj, "seed", @intCast(base_params.seed)));
    const stream_mode = jsonBool(obj, "stream", false);

    var no_think = default_no_think;
    if (obj.get("thinking")) |thv| {
        if (thv == .object) {
            if (thv.object.get("type")) |tv| {
                if (tv == .string) {
                    if (std.mem.eql(u8, tv.string, "disabled")) {
                        no_think = true;
                        params.think_budget = 0;
                    } else if (std.mem.eql(u8, tv.string, "enabled") or std.mem.eql(u8, tv.string, "adaptive")) {
                        no_think = false;
                        const req_b = jsonUsize(thv.object, "budget_tokens", 0);
                        if (req_b > 0) {
                            // Keep sustained GPU heat/fan reasonable when running in default low-think mode;
                            // explicit unbounded `--think` (base_params.think_budget == 0) still allows up to 2048.
                            const max_cap: usize = if (base_params.think_budget > 0) 1024 else 2048;
                            params.think_budget = @min(req_b, max_cap);
                        } else if (params.think_budget == 0) {
                            params.think_budget = 384;
                        }
                    }
                }
            }
        }
    }
    if (no_think) params.think_budget = 0;
    // Heat-smart thinking cap under `Auto` power mode: keeps visible output streaming at 100% speed
    // while trimming hidden `<think>` token burn when the Mac warms up!
    if (params.thermal_mode == .auto and params.think_budget > 0) {
        const ts_b = currentThermalState();
        if (ts_b >= 2) {
            params.think_budget = @min(params.think_budget, @as(usize, 192));
        } else if (ts_b == 1) {
            params.think_budget = @min(params.think_budget, @as(usize, 384));
        }
    }

    var stop_seqs: []const []const u8 = &.{};
    defer {
        for (stop_seqs) |s| allocator.free(s);
        if (stop_seqs.len > 0) allocator.free(stop_seqs);
    }
    if (obj.get("stop_sequences")) |sv| {
        stop_seqs = try parseStopSeqs(allocator, sv);
        params.stop_seqs = stop_seqs;
    }

    // 1. Convert Anthropic `tools` (`{name, description, input_schema}`) -> Qwen4 OpenAI tool JSON specs
    var tools_list: std.ArrayList([]u8) = .empty;
    defer {
        for (tools_list.items) |tj| allocator.free(tj);
        tools_list.deinit(allocator);
    }
    var allowed_tool_names: std.ArrayList([]const u8) = .empty;
    defer allowed_tool_names.deinit(allocator);
    const tool_choice = parseToolChoice(obj);
    // Always preserve the request's `tools` declarations in the system prompt even when `tool_choice == .none`
    // so Claude Code background summary/progress calls (`tool_choice: none` on a 50K+ active conversation)
    // hit 100% of the conversation's KV/GDN cache instead of re-prefilling 50K tokens!
    if (obj.get("tools")) |tv| {
        if (tv == .array) {
            for (tv.array.items) |t_item| {
                if (t_item != .object) continue;
                const tname = if (t_item.object.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                if (tname.len == 0) continue;
                if (tool_choice == .only_name and !std.mem.eql(u8, tname, tool_choice.only_name)) continue;
                try allowed_tool_names.append(allocator, tname);
                var taw: Io.Writer.Allocating = .init(allocator);
                defer taw.deinit();
                try taw.writer.writeAll("{\"type\":\"function\",\"function\":{\"name\":");
                try writeJsonString(&taw.writer, tname);
                if (t_item.object.get("description")) |dv| {
                    if (dv == .string and dv.string.len > 0) {
                        try taw.writer.writeAll(",\"description\":");
                        // Preserve full descriptions for discovery/web tools (e.g. ToolSearch lists deferred WebSearch/WebFetch);
                        // relax cap for other tools now that 24K/32K/128K ctx + L1/L2 prefix caching are active.
                        const is_key_tool = std.mem.eql(u8, tname, "ToolSearch") or
                            std.mem.eql(u8, tname, "WebSearch") or
                            std.mem.eql(u8, tname, "WebFetch");
                        const max_desc_bytes: usize = if (is_key_tool)
                            4096
                        else if (session.max_ctx >= 32768)
                            1000
                        else
                            600;
                        const d_slice = dv.string[0..validUtf8PrefixLen(dv.string[0..@min(dv.string.len, max_desc_bytes)])];
                        try writeJsonString(&taw.writer, d_slice);
                    }
                }
                try taw.writer.writeAll(",\"parameters\":");
                if (t_item.object.get("input_schema")) |sv| {
                    try writeJsonValue(&taw.writer, sv);
                } else {
                    try taw.writer.writeAll("{\"type\":\"object\",\"properties\":{}}");
                }
                try taw.writer.writeAll("}}");
                try tools_list.append(allocator, try allocator.dupe(u8, taw.written()));
            }
        }
    }
    const has_tools = (tool_choice != .none) and (tools_list.items.len > 0);
    // One-off background helper/spinner requests (no tools, `tool_choice: none`, small `max_tokens < 1024`,
    // or `thinking: disabled` on a thinking-enabled server) READ from `snap_slots` for instant 40ms cache hits,
    // get fast-compacted if uncached by >=8K tok, and MUST NOT overwrite a real agent's snapshot slot!
    params.save_snapshot = has_tools and (default_no_think or !no_think) and (params.max_tokens >= 1024);

    // 2. Build ChatMessage list from Anthropic `system` + `messages`
    var msgs: std.ArrayList(ChatMessage) = .empty;
    defer {
        for (msgs.items) |m| {
            allocator.free(m.content);
            for (m.tool_calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments_json);
            }
            if (m.tool_calls.len > 0) allocator.free(m.tool_calls);
        }
        msgs.deinit(allocator);
    }

    if (obj.get("system")) |sysv| {
        // Strip Anthropic's internal `x-anthropic-billing-header:` blocks (they carry per-session `cch=` hashes
        // that would bust the 8,000+ token prefix cache across Claude Code restarts without adding any instructions!).
        const sys_text = switch (sysv) {
            .string => |s| if (std.mem.startsWith(u8, std.mem.trimStart(u8, s, " \t\r\n"), "x-anthropic-billing-header:"))
                try allocator.dupe(u8, "")
            else
                try allocator.dupe(u8, s),
            .array => |arr| blk_sys: {
                var sb: std.ArrayList(u8) = .empty;
                errdefer sb.deinit(allocator);
                for (arr.items) |blk| {
                    if (blk != .object) continue;
                    const tv = blk.object.get("text") orelse continue;
                    if (tv != .string) continue;
                    const trimmed_s = std.mem.trimStart(u8, tv.string, " \t\r\n");
                    if (std.mem.startsWith(u8, trimmed_s, "x-anthropic-billing-header:")) continue;
                    if (sb.items.len > 0) try sb.appendSlice(allocator, "\n\n");
                    try sb.appendSlice(allocator, tv.string);
                }
                break :blk_sys try sb.toOwnedSlice(allocator);
            },
            else => try allocator.dupe(u8, ""),
        };
        if (sys_text.len > 0) {
            try msgs.append(allocator, .{ .role = "system", .content = sys_text });
        } else {
            allocator.free(sys_text);
        }
    }

    const msgs_val = obj.get("messages") orelse {
        try sendJsonResponse(w, "400 Bad Request", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Missing 'messages' field\"}}");
        return;
    };
    if (msgs_val != .array) {
        try sendJsonResponse(w, "400 Bad Request", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"'messages' must be an array\"}}");
        return;
    }

    var latest_img_bytes: ?[]u8 = null;
    defer if (latest_img_bytes) |ib| allocator.free(ib);

    for (msgs_val.array.items) |item| {
        if (item != .object) continue;
        const role = if (item.object.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
        const content_val = item.object.get("content") orelse continue;

        if (content_val == .string) {
            try msgs.append(allocator, .{ .role = role, .content = try allocator.dupe(u8, content_val.string) });
            continue;
        }
        if (content_val != .array) continue;

        if (std.mem.eql(u8, role, "assistant")) {
            var text_buf: std.ArrayList(u8) = .empty;
            errdefer text_buf.deinit(allocator);
            var tcs: std.ArrayList(ToolCallMsg) = .empty;
            errdefer {
                for (tcs.items) |tc| {
                    allocator.free(tc.name);
                    allocator.free(tc.arguments_json);
                }
                tcs.deinit(allocator);
            }
            for (content_val.array.items) |blk| {
                if (blk != .object) continue;
                const btype = if (blk.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                // Omit historical `thinking` blocks from earlier assistant turns (matching Qwen4's official
                // multi-turn template) so both `thinking: enabled` turns and `thinking: disabled` background
                // progress/summary calls produce 100% identical token prefixes and never bust 50K+ KV cache!
                if (std.mem.eql(u8, btype, "text")) {
                    if (blk.object.get("text")) |tx| {
                        if (tx == .string) try text_buf.appendSlice(allocator, tx.string);
                    }
                } else if (std.mem.eql(u8, btype, "tool_use")) {
                    const tname = if (blk.object.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                    if (tname.len == 0) continue;
                    var aaw: Io.Writer.Allocating = .init(allocator);
                    defer aaw.deinit();
                    if (blk.object.get("input")) |iv| {
                        try writeJsonValue(&aaw.writer, iv);
                    } else {
                        try aaw.writer.writeAll("{}");
                    }
                    try tcs.append(allocator, .{
                        .name = try allocator.dupe(u8, tname),
                        .arguments_json = try allocator.dupe(u8, aaw.written()),
                    });
                }
            }
            try msgs.append(allocator, .{
                .role = "assistant",
                .content = try text_buf.toOwnedSlice(allocator),
                .tool_calls = try tcs.toOwnedSlice(allocator),
            });
        } else {
            // User turn may contain `tool_result`, `image`, and/or `text` blocks
            var text_buf: std.ArrayList(u8) = .empty;
            defer text_buf.deinit(allocator);
            for (content_val.array.items) |blk| {
                if (blk != .object) continue;
                const btype = if (blk.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                if (std.mem.eql(u8, btype, "tool_result")) {
                    const tr_text = if (blk.object.get("content")) |cv| try extractMessageContentWithImage(allocator, cv, &latest_img_bytes) else try allocator.dupe(u8, "");
                    try msgs.append(allocator, .{ .role = "tool", .content = tr_text });
                } else if (std.mem.eql(u8, btype, "image")) {
                    if (blk.object.get("source")) |sv| {
                        if (sv == .object) {
                            if (sv.object.get("data")) |dv| {
                                if (dv == .string) {
                                    if (try decodeBase64Image(allocator, dv.string)) |raw_bytes| {
                                        if (latest_img_bytes) |old| allocator.free(old);
                                        latest_img_bytes = raw_bytes;
                                        try text_buf.appendSlice(allocator, "<|vision_start|><|image_pad|><|vision_end|>");
                                    }
                                }
                            }
                        }
                    }
                } else if (std.mem.eql(u8, btype, "text")) {
                    if (blk.object.get("text")) |tx| {
                        if (tx == .string) {
                            if (text_buf.items.len > 0) try text_buf.append(allocator, '\n');
                            try text_buf.appendSlice(allocator, tx.string);
                        }
                    }
                }
            }
            if (text_buf.items.len > 0) {
                try msgs.append(allocator, .{ .role = role, .content = try allocator.dupe(u8, text_buf.items) });
            }
        }
    }

    // Claude Code v2.1+ places a ~9.6 KB static `role: "system"` (`# Environment`) block AFTER the first `user` message.
    // Hoist that leading static `system` message directly before the first `user` message (consistent across Turn 1, 2, 3+
    // and across restarts!) so BOTH tools+system AND `# Environment` (~8,400+ tok) get disk-cached for instant cold starts!
    if (msgs.items.len >= 3 and
        std.mem.eql(u8, msgs.items[0].role, "system") and
        std.mem.eql(u8, msgs.items[1].role, "user") and
        std.mem.eql(u8, msgs.items[2].role, "system"))
    {
        std.mem.swap(ChatMessage, &msgs.items[1], &msgs.items[2]);
    } else if (msgs.items.len >= 2 and
        std.mem.eql(u8, msgs.items[0].role, "user") and
        std.mem.eql(u8, msgs.items[1].role, "system"))
    {
        std.mem.swap(ChatMessage, &msgs.items[0], &msgs.items[1]);
    }

    if (count_only) {
        const ps = try formatChatPromptWithHeaderAndSuffix(allocator, msgs.items, tools_list.items, ReasoningEffort.fromNoThink(default_no_think), no_think);
        defer allocator.free(ps);
        const pids = try session.tok.encode(allocator, ps);
        defer allocator.free(pids);
        const body = try std.fmt.allocPrint(allocator, "{{\"input_tokens\":{d}}}", .{pids.len});
        defer allocator.free(body);
        try sendJsonResponse(w, "200 OK", body);
        return;
    }

    // Keep token #8 (`Reasoning effort is set to ...`) consistent with the server default so a
    // `thinking: disabled` + `tool_choice: none` helper turn on top of a 50K+ thinking conversation
    // still hits 100% KV cache while cleanly disabling thinking via the trailing `<think></think>\n` suffix!
    const header_effort = ReasoningEffort.fromNoThink(default_no_think);
    const fitted = try fitHttpChatPromptToCtxWithHeader(allocator, session.tok, msgs.items, tools_list.items, header_effort, no_think, session.max_ctx);
    var prompt_str = fitted.prompt_str;
    var prompt_ids = fitted.prompt_ids;
    defer allocator.free(prompt_str);
    defer allocator.free(prompt_ids);

    const is_bg_helper = !params.save_snapshot;
    if (prompt_ids.len < fitted.orig_tokens) {
        // Never overwrite the last pure untrimmed snapshot slot with synthetic server-truncated tokens!
        // On the next turn the client resends the original untrimmed history, so keeping the pure slot
        // intact prevents a 117K full re-prefill cache avalanche while preserving full context for this turn.
        params.save_snapshot = false;
        std.debug.print(
            "[airmind-serve] Auto-trimmed oversized Anthropic payload: {d} -> {d}/{d} tok (kept head+tail)\n",
            .{ fitted.orig_tokens, prompt_ids.len, session.max_ctx },
        );
    }
    if (prompt_ids.len >= session.max_ctx) {
        try sendJsonResponse(w, "400 Bad Request", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Prompt exceeds context window\"}}");
        return;
    }

    // For streaming requests, send SSE headers + liveness comment BEFORE acquiring GPU lock!
    // Queued concurrent subagents receive `: keepalive\n\n` every 2s so they NEVER hit HTTP timeouts;
    // if a client disconnects while waiting, we exit cleanly without ever touching GPU cache!
    if (stream_mode) {
        sendSseHeaders(w) catch return;
        w.writeAll(": connected\n\n") catch return;
        w.flush() catch return;
        if (!gpu_lock.lockWithKeepalive(w)) return;
    } else {
        gpu_lock.lock();
    }
    defer gpu_lock.unlock();
    params.gpu_lock = gpu_lock;

    // Fast-compact uncached one-off background helper/spinner requests (`is_bg_helper`, e.g.
    // Claude Code's 5-word activity description with `tool_choice: none` or `thinking: disabled`) when
    // they miss all warm in-RAM snapshot slots by >= 8,192 tokens: keep leading system/L2 prefix +
    // the most recent 4 messages so a 5-word spinner runs in ~2s instead of re-prefilling 73K tokens!
    if (is_bg_helper and latest_img_bytes == null and msgs.items.len > 4) {
        const best_ram = session.bestInRamPrefixLen(prompt_ids);
        if (prompt_ids.len > best_ram + 8192) {
            var sys_end: usize = 0;
            while (sys_end < msgs.items.len and std.mem.eql(u8, msgs.items[sys_end].role, "system")) : (sys_end += 1) {}
            const tail_start = @max(sys_end, msgs.items.len -| 4);
            if (tail_start > sys_end) {
                var cmsgs: std.ArrayList(ChatMessage) = .empty;
                var tmp_allocs: std.ArrayList([]u8) = .empty;
                defer {
                    for (tmp_allocs.items) |buf| allocator.free(buf);
                    tmp_allocs.deinit(allocator);
                    cmsgs.deinit(allocator);
                }
                for (msgs.items[0..sys_end]) |m| try cmsgs.append(allocator, m);
                for (msgs.items[tail_start..]) |m| {
                    if (m.content.len > 2048) {
                        const sh = try headTailTruncateUtf8(allocator, m.content, 2048);
                        try tmp_allocs.append(allocator, sh);
                        var m2 = m;
                        m2.content = sh;
                        try cmsgs.append(allocator, m2);
                    } else {
                        try cmsgs.append(allocator, m);
                    }
                }
                const new_ps = try formatChatPromptWithHeaderAndSuffix(allocator, cmsgs.items, tools_list.items, header_effort, no_think);
                const new_ids = session.tok.encode(allocator, new_ps) catch blk_e: {
                    allocator.free(new_ps);
                    break :blk_e null;
                };
                if (new_ids) |nids| {
                    if (nids.len + 2048 < prompt_ids.len) {
                        std.debug.print(
                            "[airmind-serve] Compacted uncached background helper: {d} -> {d} tok (saved {d} tok prefill)\n",
                            .{ prompt_ids.len, nids.len, prompt_ids.len - nids.len },
                        );
                        allocator.free(prompt_str);
                        allocator.free(prompt_ids);
                        prompt_str = new_ps;
                        prompt_ids = nids;
                    } else {
                        allocator.free(new_ps);
                        allocator.free(nids);
                    }
                }
            }
        }
    }

    _ = session.ensureServePrefixCached(io, prompt_str, prompt_ids) catch {};

    var active_img_emb: if (builtin.os.tag == .macos) ?vision.VisionEmbedding else ?void = null;
    defer if (builtin.os.tag == .macos) {
        if (session.gpu_eng) |*gpu| gpu.clearEmbeddingOverride();
        if (active_img_emb) |*im| im.deinit(allocator);
    };
    if (latest_img_bytes) |ib| {
        active_img_emb = serve_vis.encodeAndBind(allocator, io, session, ib, &prompt_ids);
    }

    const msg_id = try std.fmt.allocPrint(allocator, "msg_airmind_{d}", .{req_id});
    defer allocator.free(msg_id);

    if (stream_mode) {
        try w.print(
            "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"{s}\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":",
            .{msg_id},
        );
        try writeJsonString(w, resp_model);
        try w.print(
            ",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0}}}}}}\n\n",
            .{prompt_ids.len},
        );
        try w.flush();

        var raw_reply: std.ArrayList(u8) = .empty;
        defer raw_reply.deinit(allocator);
        var streamed_len: usize = 0;
        var think_streamed: usize = 0;
        var in_think: bool = !no_think;
        var think_block_open: bool = false;
        var in_tool_call: bool = false;
        var text_block_open: bool = false;
        var next_block_idx: usize = 0;

        const AnthSseCtx = struct {
            w: *Io.Writer,
            allocator: Allocator,
            has_tools: bool,
            raw_reply: *std.ArrayList(u8),
            streamed_len: *usize,
            think_streamed: *usize,
            in_think: *bool,
            think_block_open: *bool,
            in_tool_call: *bool,
            text_block_open: *bool,
            next_block_idx: *usize,

            fn emitThinking(ctx: @This(), text: []const u8) !void {
                if (text.len == 0) return;
                if (!ctx.think_block_open.*) {
                    try ctx.w.print(
                        "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}\n\n",
                        .{ctx.next_block_idx.*},
                    );
                    ctx.think_block_open.* = true;
                }
                try ctx.w.print(
                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":",
                    .{ctx.next_block_idx.*},
                );
                try writeJsonString(ctx.w, text);
                try ctx.w.writeAll("}}\n\n");
                try ctx.w.flush();
            }

            fn closeThinkingBlock(ctx: @This()) !void {
                if (!ctx.think_block_open.*) return;
                try ctx.w.print(
                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"airmind\"}}}}\n\n" ++
                        "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n",
                    .{ ctx.next_block_idx.*, ctx.next_block_idx.* },
                );
                try ctx.w.flush();
                ctx.think_block_open.* = false;
                ctx.next_block_idx.* += 1;
            }

            fn emitText(ctx: @This(), text: []const u8) !void {
                if (text.len == 0) return;
                if (!ctx.text_block_open.*) {
                    try ctx.w.print(
                        "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n",
                        .{ctx.next_block_idx.*},
                    );
                    ctx.text_block_open.* = true;
                }
                try ctx.w.print(
                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"text_delta\",\"text\":",
                    .{ctx.next_block_idx.*},
                );
                try writeJsonString(ctx.w, text);
                try ctx.w.writeAll("}}\n\n");
                try ctx.w.flush();
            }

            fn onChunk(ctx: @This(), chunk: []const u8) !void {
                if (!ctx.has_tools and !ctx.in_think.*) {
                    try ctx.emitText(chunk);
                    return;
                }
                try ctx.raw_reply.appendSlice(ctx.allocator, chunk);
                if (ctx.in_think.*) {
                    const full_t = ctx.raw_reply.items;
                    if (std.mem.indexOf(u8, full_t, "</think>")) |end_idx| {
                        if (end_idx > ctx.think_streamed.*) {
                            try ctx.emitThinking(full_t[ctx.think_streamed.*..end_idx]);
                            ctx.think_streamed.* = end_idx;
                        }
                        try ctx.closeThinkingBlock();
                        ctx.in_think.* = false;
                        var after = end_idx + "</think>".len;
                        while (after < full_t.len and (full_t[after] == '\r' or full_t[after] == '\n')) : (after += 1) {}
                        ctx.streamed_len.* = after;
                        if (!ctx.has_tools) {
                            if (after < full_t.len) {
                                try ctx.emitText(full_t[after..]);
                                ctx.streamed_len.* = full_t.len;
                            }
                            return;
                        }
                    } else {
                        const hold_t: usize = "</think>".len;
                        if (full_t.len > ctx.think_streamed.* + hold_t) {
                            const safe_t = validUtf8PrefixLen(full_t[ctx.think_streamed.* .. full_t.len - hold_t]);
                            if (safe_t > 0) {
                                try ctx.emitThinking(full_t[ctx.think_streamed.* .. ctx.think_streamed.* + safe_t]);
                                ctx.think_streamed.* += safe_t;
                            }
                        }
                        return;
                    }
                }
                if (!ctx.has_tools) {
                    const rem = ctx.raw_reply.items[ctx.streamed_len.*..];
                    if (rem.len > 0) {
                        try ctx.emitText(rem);
                        ctx.streamed_len.* = ctx.raw_reply.items.len;
                    }
                    return;
                }
                if (ctx.in_tool_call.*) return;

                const full = ctx.raw_reply.items;
                const tail = full[ctx.streamed_len.*..];
                if (findRealToolCallTag(full, ctx.streamed_len.*)) |tc_abs| {
                    const tc_rel = tc_abs - ctx.streamed_len.*;
                    if (tc_rel > 0) {
                        try ctx.emitText(tail[0..tc_rel]);
                        ctx.streamed_len.* += tc_rel;
                    }
                    ctx.in_tool_call.* = true;
                    return;
                }
                const hold: usize = "<tool_call>".len + 2;
                if (tail.len > hold) {
                    const safe = validUtf8PrefixLen(tail[0 .. tail.len - hold]);
                    if (safe > 0) {
                        try ctx.emitText(tail[0..safe]);
                        ctx.streamed_len.* += safe;
                    }
                }
            }
        };

        const actx = AnthSseCtx{
            .w = w,
            .allocator = allocator,
            .has_tools = has_tools,
            .raw_reply = &raw_reply,
            .streamed_len = &streamed_len,
            .think_streamed = &think_streamed,
            .in_think = &in_think,
            .think_block_open = &think_block_open,
            .in_tool_call = &in_tool_call,
            .text_block_open = &text_block_open,
            .next_block_idx = &next_block_idx,
        };

        params.prefill_ping_writer = w;
        params.prefill_ping_payload = "event: ping\ndata: {\"type\":\"ping\"}\n\n";
        const st = try session.generate(io, prompt_ids, params, actx, AnthSseCtx.onChunk);
        if (std.mem.eql(u8, st.finish_reason, "disconnected")) return;

        var stop_reason: []const u8 = if (std.mem.eql(u8, st.finish_reason, "length") or std.mem.eql(u8, st.finish_reason, "repeat_loop"))
            "max_tokens"
        else
            "end_turn";
        var n_tool_calls: usize = 0;

        if (in_think) {
            if (think_streamed < raw_reply.items.len) {
                try actx.emitThinking(raw_reply.items[think_streamed..]);
            }
            try actx.closeThinkingBlock();
        } else if (has_tools) {
            const split_a = splitThinkReply(raw_reply.items, !no_think);
            var parsed_reply = try parseQwen4ToolCalls(allocator, split_a.visible);
            defer parsed_reply.deinit(allocator);
            // Count declared valid tool calls FIRST so if `in_tool_call` was a false positive on prose
            // mentioning `<tool_call>` (0 valid declared tools), we flush the held tail as normal text
            // instead of silently truncating the reply!
            var valid_tool_count: usize = 0;
            for (parsed_reply.tool_calls) |tc| {
                if (allowed_tool_names.items.len == 0) {
                    valid_tool_count += 1;
                    continue;
                }
                for (allowed_tool_names.items) |an| {
                    if (std.mem.eql(u8, an, tc.name)) {
                        valid_tool_count += 1;
                        break;
                    }
                }
            }
            if ((!in_tool_call or valid_tool_count == 0) and streamed_len < raw_reply.items.len) {
                try actx.emitText(raw_reply.items[streamed_len..]);
            }
            if (text_block_open) {
                try w.print("event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n", .{next_block_idx});
                text_block_open = false;
                next_block_idx += 1;
            }
            if (valid_tool_count > 0) {
                for (parsed_reply.tool_calls, 0..) |tc, tci| {
                    if (allowed_tool_names.items.len > 0) {
                        var declared = false;
                        for (allowed_tool_names.items) |an| {
                            if (std.mem.eql(u8, an, tc.name)) {
                                declared = true;
                                break;
                            }
                        }
                        if (!declared) continue;
                    }
                    n_tool_calls += 1;
                    stop_reason = "tool_use";
                    const bidx = next_block_idx;
                    next_block_idx += 1;
                    try w.print(
                        "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{{\"type\":\"tool_use\",\"id\":\"toolu_airmind_{d}_{d}\",\"name\":",
                        .{ bidx, req_id, tci },
                    );
                    try writeJsonString(w, tc.name);
                    try w.writeAll(",\"input\":{}}}\n\n");
                    try w.print(
                        "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":",
                        .{bidx},
                    );
                    try writeJsonString(w, tc.arguments_json);
                    try w.writeAll("}}\n\n");
                    try w.print("event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n", .{bidx});
                    try w.flush();
                }
            }
        } else if (text_block_open) {
            try w.print("event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{d}}}\n\n", .{next_block_idx});
        }

        try w.print(
            "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{s}\",\"stop_sequence\":null}},\"usage\":{{\"output_tokens\":{d}}}}}\n\n" ++
                "event: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
            .{ stop_reason, st.completion_tokens },
        );
        try w.flush();

        const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) / (st.prefill_ms / 1000.0) else 0.0;
        const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.completion_tokens)) / (st.decode_ms / 1000.0) else 0.0;
        std.debug.print(
            "[airmind-serve] #{d} POST /v1/messages (stream) | cached={d} prefill={d} tok ({d:.1} tok/s) | decode={d} tok ({d:.1} tok/s) | tool_calls={d} | stop={s} ({s})\n",
            .{ req_id, st.cached_tokens, st.prefill_tokens, pre_tps, st.completion_tokens, dec_tps, n_tool_calls, stop_reason, st.finish_reason },
        );
    } else {
        var full_text: std.ArrayList(u8) = .empty;
        defer full_text.deinit(allocator);
        const CapCtx = struct {
            allocator: Allocator,
            buf: *std.ArrayList(u8),
            fn onChunk(ctx: @This(), chunk: []const u8) !void {
                try ctx.buf.appendSlice(ctx.allocator, chunk);
            }
        };
        const st = try session.generate(io, prompt_ids, params, CapCtx{ .allocator = allocator, .buf = &full_text }, CapCtx.onChunk);

        const split_ns = splitThinkReply(full_text.items, !no_think);
        var stop_reason: []const u8 = if (std.mem.eql(u8, st.finish_reason, "length") or std.mem.eql(u8, st.finish_reason, "repeat_loop"))
            "max_tokens"
        else
            "end_turn";
        var parsed_opt: ?ParsedAssistantReply = null;
        defer if (parsed_opt) |*p| p.deinit(allocator);
        if (has_tools) {
            parsed_opt = try parseQwen4ToolCalls(allocator, split_ns.visible);
            for (parsed_opt.?.tool_calls) |tc| {
                var declared = (allowed_tool_names.items.len == 0);
                for (allowed_tool_names.items) |an| {
                    if (std.mem.eql(u8, an, tc.name)) {
                        declared = true;
                        break;
                    }
                }
                if (declared) {
                    stop_reason = "tool_use";
                    break;
                }
            }
        }
        const vis_text = if (parsed_opt) |p| p.visible_text else split_ns.visible;

        var aw: Io.Writer.Allocating = .init(allocator);
        defer aw.deinit();
        const jw = &aw.writer;
        try jw.print("{{\"id\":\"{s}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":", .{msg_id});
        try writeJsonString(jw, resp_model);
        try jw.writeAll(",\"content\":[");
        var wrote_block = false;
        if (split_ns.thinking.len > 0) {
            try jw.writeAll("{\"type\":\"thinking\",\"thinking\":");
            try writeJsonString(jw, split_ns.thinking);
            try jw.writeAll(",\"signature\":\"airmind\"}");
            wrote_block = true;
        }
        if (vis_text.len > 0 or (!wrote_block and (parsed_opt == null or parsed_opt.?.tool_calls.len == 0))) {
            if (wrote_block) try jw.writeAll(",");
            try jw.writeAll("{\"type\":\"text\",\"text\":");
            try writeJsonString(jw, vis_text);
            try jw.writeAll("}");
            wrote_block = true;
        }
        if (parsed_opt) |p| {
            for (p.tool_calls, 0..) |tc, tci| {
                if (allowed_tool_names.items.len > 0) {
                    var declared = false;
                    for (allowed_tool_names.items) |an| {
                        if (std.mem.eql(u8, an, tc.name)) {
                            declared = true;
                            break;
                        }
                    }
                    if (!declared) continue;
                }
                if (wrote_block) try jw.writeAll(",");
                try jw.print("{{\"type\":\"tool_use\",\"id\":\"toolu_airmind_{d}_{d}\",\"name\":", .{ req_id, tci });
                try writeJsonString(jw, tc.name);
                try jw.writeAll(",\"input\":");
                if (std.json.parseFromSlice(std.json.Value, allocator, tc.arguments_json, .{})) |pv| {
                    defer pv.deinit();
                    try writeJsonValue(jw, pv.value);
                } else |_| {
                    try jw.writeAll("{}");
                }
                try jw.writeAll("}");
                wrote_block = true;
            }
        }
        try jw.print(
            "],\"stop_reason\":\"{s}\",\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{d},\"output_tokens\":{d}}}}}",
            .{ stop_reason, st.prompt_tokens, st.completion_tokens },
        );
        try sendJsonResponse(w, "200 OK", aw.written());

        const pre_tps = if (st.prefill_ms > 0) @as(f64, @floatFromInt(st.prefill_tokens)) / (st.prefill_ms / 1000.0) else 0.0;
        const dec_tps = if (st.decode_ms > 0) @as(f64, @floatFromInt(st.completion_tokens)) / (st.decode_ms / 1000.0) else 0.0;
        std.debug.print(
            "[airmind-serve] #{d} POST /v1/messages | cached={d} prefill={d} tok ({d:.1} tok/s) | decode={d} tok ({d:.1} tok/s)\n",
            .{ req_id, st.cached_tokens, st.prefill_tokens, pre_tps, st.completion_tokens, dec_tps },
        );
    }
}

/// Built-in Web UI Agent SSE endpoint (`POST /api/agent`):
/// Runs AirMind's native multi-step coding agent (or pure chat when `tools: false`),
/// with optional native 27-layer Metal ViT image encoding (`image_base64`),
/// live `<think>` / Markdown / tool execution SSE streaming, and instant disconnect abort.
fn handleWebAgent(
    allocator: Allocator,
    io: Io,
    session: *Session,
    serve_vis: *ServeVision,
    gpu_lock: *GpuLock,
    w: *Io.Writer,
    req_body: []const u8,
    base_params: GenParams,
    default_no_think: bool,
    req_id: u64,
) !void {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, req_body, .{}) catch {
        try sendJsonResponse(w, "400 Bad Request", "{\"error\":\"Invalid JSON body\"}");
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        try sendJsonResponse(w, "400 Bad Request", "{\"error\":\"JSON root must be an object\"}");
        return;
    }
    const obj = parsed.value.object;
    const msgs_val = obj.get("messages") orelse {
        try sendJsonResponse(w, "400 Bad Request", "{\"error\":\"Missing messages\"}");
        return;
    };
    if (msgs_val != .array) {
        try sendJsonResponse(w, "400 Bad Request", "{\"error\":\"messages must be an array\"}");
        return;
    }

    const use_tools = jsonBool(obj, "tools", true);
    const allow_write = jsonBool(obj, "allow_write", false);
    const write_just_enabled = jsonBool(obj, "write_just_enabled", false);
    const max_steps: usize = @min(jsonUsize(obj, "max_steps", 20), 32);

    var params = base_params;
    if (obj.get("power")) |pv| {
        if (pv == .string) {
            if (ThermalMode.parse(pv.string)) |tm| params.thermal_mode = tm;
        }
    }
    var effort: ReasoningEffort = if (default_no_think) .off else if (base_params.think_budget > 0) .low else .high;
    if (obj.get("think")) |tv| {
        if (tv == .string) {
            if (std.mem.eql(u8, tv.string, "off")) {
                effort = .off;
                params.think_budget = 0;
            } else if (std.mem.eql(u8, tv.string, "low")) {
                effort = .low;
                params.think_budget = if (base_params.think_budget > 0) base_params.think_budget else 384;
            } else if (std.mem.eql(u8, tv.string, "high")) {
                effort = .high;
                params.think_budget = 1024;
            }
        }
    }
    if (effort == .off) params.think_budget = 0;
    const no_think = (effort == .off);

    var msgs: std.ArrayList(ChatMessage) = .empty;
    defer {
        for (msgs.items) |m| {
            allocator.free(m.content);
            for (m.tool_calls) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments_json);
            }
            if (m.tool_calls.len > 0) allocator.free(m.tool_calls);
        }
        msgs.deinit(allocator);
    }

    if (use_tools) {
        const web_hint = if (allow_write)
            "Web UI note: You are running inside the AirMind Web UI with Write/Shell mode ON. You HAVE full access to `write_file`, `edit_file`, and `run_shell`—use `run_shell` to compile, build, test, or run shell commands (e.g. xmake, zig build, make, pytest); never claim you lack shell access even if an earlier turn ran in read-only mode. Use `plot_chart` ONLY for numeric time-series/price/metric charts requested by the current turn (NEVER re-call `plot_chart` from earlier turns). For illustrations, scenes, diagrams, or animations (e.g. animals, bikes, interactive demos), output a fenced ```svg or ```html code block directly—do not call `plot_chart` or create files unless the user explicitly asks to save a file."
        else
            "Web UI note: You are running inside the AirMind Web UI with Write/Shell mode OFF (read-only). `write_file`, `edit_file`, and `run_shell` are disabled until the user clicks `Write/Shell · Off` in the bottom bar to turn it On. Use `plot_chart` ONLY for numeric time-series/price/metric charts requested by the current turn (NEVER re-call `plot_chart` from earlier turns). For illustrations, scenes, diagrams, or animations (e.g. animals, bikes, interactive demos), output a fenced ```svg or ```html code block directly.";
        const apr = try agent.buildAgentSystemPromptWithDocs(allocator, io, web_hint);
        allocator.free(apr.loaded_docs);
        try msgs.append(allocator, .{ .role = "system", .content = apr.prompt });
    }

    var latest_img_bytes: ?[]u8 = null;
    defer if (latest_img_bytes) |ib| allocator.free(ib);
    var latest_img_msg_idx: ?usize = null;

    for (msgs_val.array.items) |item| {
        if (item != .object) continue;
        const rval = item.object.get("role") orelse continue;
        if (rval != .string) continue;
        const role: []const u8 = if (std.mem.eql(u8, rval.string, "assistant"))
            "assistant"
        else if (std.mem.eql(u8, rval.string, "tool"))
            "tool"
        else if (std.mem.eql(u8, rval.string, "system"))
            "system"
        else
            "user";
        const ctext = if (item.object.get("content")) |cv| (if (cv == .string) cv.string else "") else "";
        const hist_img_tokens = jsonUsize(item.object, "image_tokens", 0);
        var content_buf: std.ArrayList(u8) = .empty;
        errdefer content_buf.deinit(allocator);
        var has_fresh_img = false;
        if (item.object.get("image_base64")) |iv| {
            if (iv == .string and iv.string.len > 0) {
                if (try decodeBase64Image(allocator, iv.string)) |raw_bytes| {
                    if (latest_img_bytes) |old| allocator.free(old);
                    latest_img_bytes = raw_bytes;
                    has_fresh_img = true;
                    try content_buf.appendSlice(allocator, "<|vision_start|><|image_pad|><|vision_end|>\n");
                }
            }
        }
        try content_buf.appendSlice(allocator, ctext);

        var tcs_in: std.ArrayList(ToolCallMsg) = .empty;
        errdefer {
            for (tcs_in.items) |tc| {
                allocator.free(tc.name);
                allocator.free(tc.arguments_json);
            }
            tcs_in.deinit(allocator);
        }
        if (item.object.get("tool_calls")) |tcv| {
            if (tcv == .array) {
                for (tcv.array.items) |tci| {
                    if (tci != .object) continue;
                    const tn = if (tci.object.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                    const ta = if (tci.object.get("arguments_json")) |av| (if (av == .string) av.string else "{}") else "{}";
                    if (tn.len == 0) continue;
                    try tcs_in.append(allocator, .{
                        .name = try allocator.dupe(u8, tn),
                        .arguments_json = try allocator.dupe(u8, ta),
                    });
                }
            }
        }
        if (has_fresh_img) latest_img_msg_idx = msgs.items.len;
        try msgs.append(allocator, .{
            .role = role,
            .content = try content_buf.toOwnedSlice(allocator),
            .tool_calls = try tcs_in.toOwnedSlice(allocator),
            .image_pad_count = if (has_fresh_img) 0 else hist_img_tokens,
        });
    }

    // If the user switched Write/Shell ON mid-conversation (or a prior assistant turn refused due to read-only mode),
    // prepend a crisp 1-line runtime note to the latest user turn so the model overrides its earlier refusal and uses `run_shell`/`write_file` immediately!
    if (use_tools and allow_write and msgs.items.len >= 3) {
        const last_m = &msgs.items[msgs.items.len - 1];
        if (std.mem.eql(u8, last_m.role, "user")) {
            var prior_refusal = write_just_enabled;
            if (!prior_refusal) {
                for (msgs.items[0 .. msgs.items.len - 1]) |pm| {
                    if (std.mem.eql(u8, pm.role, "assistant") and
                        (std.mem.indexOf(u8, pm.content, "shell") != null or
                            std.mem.indexOf(u8, pm.content, "Write/Shell") != null or
                            std.mem.indexOf(u8, pm.content, "run_shell") != null))
                    {
                        prior_refusal = true;
                        break;
                    }
                }
            }
            if (prior_refusal and std.mem.indexOf(u8, last_m.content, "[System: Write/Shell mode is NOW ON") == null) {
                const updated = try std.fmt.allocPrint(
                    allocator,
                    "[System: Write/Shell mode is NOW ON — `write_file`, `edit_file`, and `run_shell` are enabled. Use `run_shell` directly for commands/builds.]\n{s}",
                    .{last_m.content},
                );
                allocator.free(last_m.content);
                last_m.content = updated;
            }
        }
    }

    // When Write/Shell is OFF, expose ONLY the 7 read-only tools (omit write_file/edit_file/run_shell)
    // so the model never wastes time generating blocked mutating calls!
    const tools_slice: []const []const u8 = if (!use_tools)
        &.{}
    else if (allow_write)
        &agent.AGENT_TOOLS_JSON
    else
        agent.AGENT_TOOLS_JSON[0..7];

    try sendSseHeaders(w);
    w.writeAll(": connected\n\n") catch return;
    w.flush() catch return;
    var holds_gpu_lock = false;
    defer if (holds_gpu_lock) gpu_lock.unlock();
    if (!gpu_lock.lockWithKeepalive(w)) return;
    holds_gpu_lock = true;

    var total_cached: usize = 0;
    var total_prefill: usize = 0;
    var total_prefill_ms: f64 = 0.0;
    var total_completion: usize = 0;
    var total_decode_ms: f64 = 0.0;
    var total_spec: usize = 0;
    var total_tools: usize = 0;
    var any_thermal_paced = false;
    var peak_thermal: u8 = currentThermalState();
    var last_finish: []const u8 = "stop";

    const WebSseCtx = struct {
        w: *Io.Writer,
        allocator: Allocator,
        has_tools: bool,
        raw_reply: *std.ArrayList(u8),
        streamed_len: *usize,
        think_streamed: *usize,
        in_think: *bool,
        in_tool_call: *bool,
        tool_bytes_ping: *usize,

        fn emitEvent(ctx: @This(), ev_name: []const u8, delta: []const u8) !void {
            if (delta.len == 0) return;
            try ctx.w.print("event: {s}\ndata: {{\"delta\":", .{ev_name});
            try writeJsonString(ctx.w, delta);
            try ctx.w.writeAll("}\n\n");
            try ctx.w.flush();
        }

        fn onChunk(ctx: @This(), chunk: []const u8) !void {
            try ctx.raw_reply.appendSlice(ctx.allocator, chunk);
            if (!ctx.has_tools and !ctx.in_think.*) {
                try ctx.emitEvent("text", chunk);
                ctx.streamed_len.* = ctx.raw_reply.items.len;
                return;
            }
            if (ctx.in_think.*) {
                const full_t = ctx.raw_reply.items;
                if (std.mem.indexOf(u8, full_t, "</think>")) |end_idx| {
                    if (end_idx > ctx.think_streamed.*) {
                        try ctx.emitEvent("think", full_t[ctx.think_streamed.*..end_idx]);
                        ctx.think_streamed.* = end_idx;
                    }
                    ctx.in_think.* = false;
                    var after = end_idx + "</think>".len;
                    while (after < full_t.len and (full_t[after] == '\r' or full_t[after] == '\n')) : (after += 1) {}
                    ctx.streamed_len.* = after;
                    if (!ctx.has_tools) {
                        if (after < full_t.len) {
                            try ctx.emitEvent("text", full_t[after..]);
                            ctx.streamed_len.* = full_t.len;
                        }
                        return;
                    }
                } else {
                    const hold_t: usize = "</think>".len + 2;
                    if (full_t.len > ctx.think_streamed.* + hold_t) {
                        const avail = full_t[ctx.think_streamed.* .. full_t.len - hold_t];
                        const safe = validUtf8PrefixLen(avail);
                        if (safe > 0) {
                            try ctx.emitEvent("think", avail[0..safe]);
                            ctx.think_streamed.* += safe;
                        }
                    }
                    return;
                }
            }
            if (!ctx.has_tools) {
                const rem = ctx.raw_reply.items[ctx.streamed_len.*..];
                if (rem.len > 0) {
                    try ctx.emitEvent("text", rem);
                    ctx.streamed_len.* = ctx.raw_reply.items.len;
                }
                return;
            }
            if (ctx.in_tool_call.*) {
                // Keep UI visibly alive while model drafts long tool arguments!
                if (ctx.raw_reply.items.len >= ctx.tool_bytes_ping.* + 48) {
                    ctx.tool_bytes_ping.* = ctx.raw_reply.items.len;
                    const tc_chars = ctx.raw_reply.items.len -| ctx.streamed_len.*;
                    try ctx.w.print("event: status\ndata: {{\"text\":\"Preparing tool call ({d} chars)...\"}}\n\n", .{tc_chars});
                    try ctx.w.flush();
                }
                return;
            }

            const full = ctx.raw_reply.items;
            const tail = full[ctx.streamed_len.*..];
            if (findRealToolCallTag(full, ctx.streamed_len.*)) |tc_abs| {
                const tc_rel = tc_abs - ctx.streamed_len.*;
                if (tc_rel > 0) {
                    try ctx.emitEvent("text", tail[0..tc_rel]);
                    ctx.streamed_len.* += tc_rel;
                }
                ctx.in_tool_call.* = true;
                return;
            }
            const hold: usize = "<tool_call>".len + 2;
            if (tail.len > hold) {
                const safe = validUtf8PrefixLen(tail[0 .. tail.len - hold]);
                if (safe > 0) {
                    try ctx.emitEvent("text", tail[0..safe]);
                    ctx.streamed_len.* += safe;
                }
            }
        }
    };

    const initial_msgs_len = msgs.items.len;
    var web_turn_undo = agent.TurnUndo{};
    defer g_web_undo.push(allocator, &web_turn_undo);
    var step_i: usize = 0;
    while (step_i < max_steps) : (step_i += 1) {
        const fitted = try fitHttpChatPromptToCtxWithEffort(allocator, session.tok, msgs.items, tools_slice, effort, session.max_ctx);
        const prompt_str = fitted.prompt_str;
        var prompt_ids = fitted.prompt_ids;
        defer allocator.free(prompt_str);
        defer allocator.free(prompt_ids);

        // Expand any prior turn / step `<|image_pad|>` tokens to their exact vision token counts
        // so `Session.fed_tokens` matches 100% with ZERO cache invalidation or repeated `Restored`!
        try expandHistoricalImagePads(allocator, session.tok, msgs.items, &prompt_ids, session.max_ctx);

        // Restore static prefix BEFORE encoding any fresh image so Turn 1 never logs `Restored` after
        // image encode, and Turn 2+/Step 1+ hits `active_will_reuse == true` with ZERO disk restore!
        _ = session.ensureServePrefixCached(io, prompt_str, prompt_ids) catch {};

        var active_img_emb: if (builtin.os.tag == .macos) ?vision.VisionEmbedding else ?void = null;
        defer if (builtin.os.tag == .macos) {
            if (holds_gpu_lock) {
                if (session.gpu_eng) |*gpu| gpu.clearEmbeddingOverride();
            }
            if (active_img_emb) |*im| im.deinit(allocator);
        };
        if (step_i == 0) {
            if (latest_img_bytes) |ib| {
                const tv0 = Io.Clock.awake.now(io);
                active_img_emb = serve_vis.encodeAndBind(allocator, io, session, ib, &prompt_ids);
                const tv1 = Io.Clock.awake.now(io);
                const vis_ms = @as(f64, @floatFromInt(tv0.durationTo(tv1).nanoseconds)) / 1e6;
                if (builtin.os.tag == .macos) {
                    if (active_img_emb) |emb| {
                        if (latest_img_msg_idx) |idx| {
                            msgs.items[idx].image_pad_count = emb.n_tokens;
                        }
                        try w.print(
                            "event: vision\ndata: {{\"ms\":{d:.1},\"w\":{d},\"h\":{d},\"tokens\":{d}}}\n\n",
                            .{ vis_ms, emb.img_w, emb.img_h, emb.n_tokens },
                        );
                        try w.flush();
                    } else {
                        try w.writeAll("event: error\ndata: {\"message\":\"Vision encoder unavailable: mmproj-F16.gguf is missing or incomplete. Run `airmind setup --mmproj` to finish downloading it, then retry.\"}\n\n");
                        try w.flush();
                        return;
                    }
                }
            }
        }
        if (prompt_ids.len >= session.max_ctx) {
            try w.writeAll("event: error\ndata: {\"message\":\"Prompt exceeds context window\"}\n\n");
            try w.flush();
            return;
        }

        var raw_reply: std.ArrayList(u8) = .empty;
        defer raw_reply.deinit(allocator);
        var streamed_len: usize = 0;
        var think_streamed: usize = 0;
        var in_think: bool = !no_think;
        var in_tool_call: bool = false;
        var tool_bytes_ping: usize = 0;

        const wctx = WebSseCtx{
            .w = w,
            .allocator = allocator,
            .has_tools = use_tools,
            .raw_reply = &raw_reply,
            .streamed_len = &streamed_len,
            .think_streamed = &think_streamed,
            .in_think = &in_think,
            .in_tool_call = &in_tool_call,
            .tool_bytes_ping = &tool_bytes_ping,
        };

        var step_params = params;
        step_params.prefill_ping_writer = w;
        step_params.prefill_ping_payload = "event: ping\ndata: {\"type\":\"ping\"}\n\n";
        step_params.gpu_lock = gpu_lock;
        step_params.save_post_decode_snapshot = true;

        const st = session.generate(io, prompt_ids, step_params, wctx, WebSseCtx.onChunk) catch |err| {
            // Client disconnected (BrokenPipe / ConnectionResetByPeer) -> stop cleanly!
            std.debug.print("[airmind-ui] #{d} stream aborted ({s})\n", .{ req_id, @errorName(err) });
            return;
        };
        if (std.mem.eql(u8, st.finish_reason, "disconnected")) return;

        if (step_i == 0) total_cached = st.cached_tokens;
        total_prefill += st.prefill_tokens;
        total_prefill_ms += st.prefill_ms;
        total_completion += st.completion_tokens;
        total_decode_ms += st.decode_ms;
        total_spec += st.spec_accepted;
        if (st.thermal_paced) any_thermal_paced = true;
        if (st.peak_thermal_state > peak_thermal) peak_thermal = st.peak_thermal_state;
        last_finish = st.finish_reason;

        // Flush any remaining held-back thinking or visible text
        if (in_think) {
            if (think_streamed < raw_reply.items.len) {
                try wctx.emitEvent("think", raw_reply.items[think_streamed..]);
            }
        } else if (use_tools and !in_tool_call and streamed_len < raw_reply.items.len) {
            try wctx.emitEvent("text", raw_reply.items[streamed_len..]);
        }

        // Preserve the EXACT generated `raw_reply.items` byte-for-byte in history (just like `runRepl`),
        // so `Session.fed_tokens` matches the next step/turn 100% with ZERO prefix-cache invalidation
        // and ZERO repeated disk `Restored` / full re-prefill even when `enable_snapshots == false`!
        const exact_asst = if (!no_think and std.mem.indexOf(u8, raw_reply.items, "</think>") == null)
            try std.fmt.allocPrint(allocator, "<think>{s}", .{raw_reply.items})
        else
            try allocator.dupe(u8, raw_reply.items);

        if (!use_tools) {
            try msgs.append(allocator, .{ .role = "assistant", .content = exact_asst });
            break;
        }

        const split_a = splitThinkReply(raw_reply.items, !no_think);
        var parsed_reply = try parseQwen4ToolCalls(allocator, split_a.visible);
        defer parsed_reply.deinit(allocator);
        if (parsed_reply.tool_calls.len == 0) {
            // Safety net: if `in_tool_call` tripped on prose mentioning `<tool_call>` with 0 valid tool calls,
            // flush the held-back remainder to the browser so nothing is silently truncated!
            if (!in_think and in_tool_call and streamed_len < raw_reply.items.len) {
                try wctx.emitEvent("text", raw_reply.items[streamed_len..]);
            }
            try msgs.append(allocator, .{ .role = "assistant", .content = exact_asst });
            break;
        }

        // Exact raw_reply already contains the verbatim `<tool_call>...</tool_call>` block,
        // so keep `tool_calls = &.{}` in `msgs` to avoid re-serializing XML in different whitespace/key order.
        try msgs.append(allocator, .{
            .role = "assistant",
            .content = exact_asst,
        });

        // Release `gpu_lock` while executing network/shell/file tools (`web_search`, `web_fetch`, `run_shell`)
        // so other concurrent browser tabs or Claude Code subagents use 100% of the GPU during tool I/O!
        if (builtin.os.tag == .macos) {
            if (session.gpu_eng) |*gpu| gpu.clearEmbeddingOverride();
        }
        if (session.enable_snapshots and session.fed_tokens.items.len >= 512) {
            session.saveCurrentToSnapPool();
        }
        gpu_lock.unlock();
        holds_gpu_lock = false;

        // Execute each tool call and stream `tool_start` / `tool_result` SSE events!
        for (parsed_reply.tool_calls) |tc| {
            total_tools += 1;
            const preview = try agent.formatToolPreview(allocator, tc.name, tc.arguments_json);
            defer allocator.free(preview);

            try w.writeAll("event: tool_start\ndata: {\"name\":");
            try writeJsonString(w, tc.name);
            try w.writeAll(",\"preview\":");
            try writeJsonString(w, preview);
            try w.writeAll("}\n\n");
            try w.flush();

            const tt0 = Io.Clock.awake.now(io);
            var tool_ok = false;
            var tool_summary: []u8 = undefined;
            var tool_output: []u8 = undefined;
            var tool_diff: ?[]u8 = null;
            defer if (tool_diff) |td| allocator.free(td);

            if (agent.isMutatingTool(tc.name) and !allow_write) {
                tool_ok = false;
                tool_summary = try allocator.dupe(u8, "blocked (Write: Off)");
                tool_output = try std.fmt.allocPrint(
                    allocator,
                    "Tool `{s}` was blocked because Write/Shell mode is OFF in the Web UI. Explain what you intended to change, or ask the user to toggle `Write · On`.",
                    .{tc.name},
                );
            } else {
                if (std.mem.eql(u8, tc.name, "edit_file") or std.mem.eql(u8, tc.name, "write_file")) {
                    tool_diff = agent.formatToolDiffPreview(allocator, io, tc.name, tc.arguments_json, .{}) catch null;
                }
                const res = try agent.executeToolWithOpts(allocator, io, tc.name, tc.arguments_json, .{
                    .undo_turn = &web_turn_undo,
                });
                tool_ok = res.ok;
                tool_summary = res.summary;
                tool_output = res.output;
            }
            defer allocator.free(tool_summary);
            defer allocator.free(tool_output);

            const tt1 = Io.Clock.awake.now(io);
            const tool_ms: usize = @intFromFloat(@as(f64, @floatFromInt(tt0.durationTo(tt1).nanoseconds)) / 1e6);

            const out_cap = validUtf8PrefixLen(tool_output[0..@min(tool_output.len, 1200)]);
            try w.writeAll("event: tool_result\ndata: {\"name\":");
            try writeJsonString(w, tc.name);
            try w.print(",\"ok\":{s},\"ms\":{d},\"summary\":", .{ if (tool_ok) "true" else "false", tool_ms });
            try writeJsonString(w, tool_summary);
            try w.writeAll(",\"output\":");
            try writeJsonString(w, tool_output[0..out_cap]);
            if (tool_diff) |td| {
                const diff_cap = validUtf8PrefixLen(td[0..@min(td.len, 4000)]);
                try w.writeAll(",\"diff\":");
                try writeJsonString(w, td[0..diff_cap]);
            }
            try w.writeAll("}\n\n");
            try w.flush();

            // Emit structured chart data for inline interactive SVG rendering in Web UI!
            // Guard against accidental replay of an identical `plot_chart` from an earlier turn.
            if (tool_ok and std.mem.eql(u8, tc.name, "plot_chart")) {
                if (std.json.parseFromSlice(std.json.Value, allocator, tc.arguments_json, .{})) |pv| {
                    defer pv.deinit();
                    const chart_title: ?[]const u8 = if (pv.value == .object)
                        (if (pv.value.object.get("title")) |tv| (if (tv == .string) tv.string else null) else null)
                    else
                        null;
                    if (hasPriorPlotChart(msgs.items[0..initial_msgs_len], chart_title, tc.arguments_json)) {
                        allocator.free(tool_output);
                        tool_output = try allocator.dupe(u8, "Note: This exact chart was already rendered in an earlier turn, so it was not duplicated. Proceed directly to answer the user's latest request.");
                    } else {
                        try w.writeAll("event: chart\ndata: ");
                        const has_explicit_type = (pv.value == .object) and
                            (pv.value.object.get("chart_type") != null or pv.value.object.get("type") != null);
                        if (pv.value == .object and !has_explicit_type and promptRequestsBarChart(msgs.items[0..initial_msgs_len])) {
                            try w.writeAll("{\"chart_type\":\"bar\"");
                            var it_c = pv.value.object.iterator();
                            while (it_c.next()) |kv| {
                                try w.writeByte(',');
                                try writeJsonString(w, kv.key_ptr.*);
                                try w.writeByte(':');
                                try writeJsonValue(w, kv.value_ptr.*);
                            }
                            try w.writeByte('}');
                        } else {
                            try writeJsonValue(w, pv.value);
                        }
                        try w.writeAll("\n\n");
                        try w.flush();
                    }
                } else |_| {}
            }

            // Keep tool outputs bounded in history (~8 KiB) so one huge JSON API doesn't flood 10K+ tokens
            const store_cap = validUtf8PrefixLen(tool_output[0..@min(tool_output.len, 8192)]);
            try msgs.append(allocator, .{
                .role = "tool",
                .content = try allocator.dupe(u8, tool_output[0..store_cap]),
            });
        }

        // Re-acquire the FIFO GPU lock for the next reasoning step (or final stats read)
        if (!gpu_lock.lockWithKeepalive(w)) return;
        holds_gpu_lock = true;
    }

    // Emit full wire message history (excluding system prompt at index 0 when tools enabled)
    // so the next turn preserves 100% KV/GDN prefix cache AND keeps all tool results in context!
    {
        const start_m: usize = if (use_tools and msgs.items.len > 0 and std.mem.eql(u8, msgs.items[0].role, "system")) 1 else 0;
        var haw: Io.Writer.Allocating = .init(allocator);
        defer haw.deinit();
        const hw = &haw.writer;
        try hw.writeAll("{\"messages\":[");
        for (msgs.items[start_m..], 0..) |m, mi| {
            if (mi > 0) try hw.writeByte(',');
            try hw.writeAll("{\"role\":");
            try writeJsonString(hw, m.role);
            try hw.writeAll(",\"content\":");
            try writeJsonString(hw, m.content);
            if (m.image_pad_count > 1) {
                try hw.print(",\"image_tokens\":{d}", .{m.image_pad_count});
            }
            if (m.tool_calls.len > 0) {
                try hw.writeAll(",\"tool_calls\":[");
                for (m.tool_calls, 0..) |tc, ti| {
                    if (ti > 0) try hw.writeByte(',');
                    try hw.writeAll("{\"name\":");
                    try writeJsonString(hw, tc.name);
                    try hw.writeAll(",\"arguments_json\":");
                    try writeJsonString(hw, tc.arguments_json);
                    try hw.writeByte('}');
                }
                try hw.writeByte(']');
            }
            try hw.writeByte('}');
        }
        try hw.writeAll("]}");
        try w.writeAll("event: wire_msgs\ndata: ");
        try w.writeAll(haw.written());
        try w.writeAll("\n\n");
        try w.flush();
    }

    const pre_tps = if (total_prefill_ms > 0) @as(f64, @floatFromInt(total_prefill)) / (total_prefill_ms / 1000.0) else 0.0;
    const dec_tps = if (total_decode_ms > 0) @as(f64, @floatFromInt(total_completion)) / (total_decode_ms / 1000.0) else 0.0;
    const cur_ts = @max(peak_thermal, currentThermalState());
    const undo_depth_now = g_web_undo.depth() + @as(usize, if (web_turn_undo.entries.items.len > 0) 1 else 0);
    try w.print(
        "event: stats\ndata: {{\"cached\":{d},\"prefill_tokens\":{d},\"prefill_tps\":{d:.1},\"completion_tokens\":{d},\"decode_tps\":{d:.1},\"spec_accepted\":{d},\"ctx_used\":{d},\"max_ctx\":{d},\"tools_run\":{d},\"thermal\":\"{s}\",\"thermal_paced\":{s},\"low_power\":{s},\"undo_depth\":{d}}}\n\n" ++
            "event: done\ndata: {{\"finish_reason\":\"{s}\"}}\n\n",
        .{
            total_cached,
            total_prefill,
            pre_tps,
            total_completion,
            dec_tps,
            total_spec,
            session.currentPos(),
            session.max_ctx,
            total_tools,
            thermalLabel(cur_ts),
            if (any_thermal_paced) "true" else "false",
            if (currentLowPowerMode()) "true" else "false",
            undo_depth_now,
            last_finish,
        },
    );
    try w.flush();

    std.debug.print(
        "[airmind-ui] #{d} POST /api/agent | cached={d} prefill={d} ({d:.1} tok/s) | decode={d} ({d:.1} tok/s) | tools={d}{s}\n",
        .{
            req_id,
            total_cached,
            total_prefill,
            pre_tps,
            total_completion,
            dec_tps,
            total_tools,
            if (any_thermal_paced) " | thermal=paced" else "",
        },
    );
}

// ============================================================================
// Unit Tests
// ============================================================================

test "validUtf8PrefixLen holds back partial multi-byte UTF-8 sequences" {
    // "你好" = E4 BD A0 E5 A5 BD
    const full = "你好";
    try std.testing.expectEqual(@as(usize, 6), validUtf8PrefixLen(full));
    try std.testing.expectEqual(@as(usize, 3), validUtf8PrefixLen(full[0..4]));
    try std.testing.expectEqual(@as(usize, 3), validUtf8PrefixLen(full[0..5]));
    try std.testing.expectEqual(@as(usize, 0), validUtf8PrefixLen(full[0..2]));
    try std.testing.expectEqual(@as(usize, 5), validUtf8PrefixLen("hello"));
}

test "writeJsonString escapes quotes, backslashes, and control characters" {
    var aw: Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try writeJsonString(&aw.writer, "hi \"zig\"\n\\ok\t");
    try std.testing.expectEqualStrings("\"hi \\\"zig\\\"\\n\\\\ok\\t\"", aw.written());
}

test "formatChatPrompt renders Qwen4 ChatML with and without thinking" {
    const msgs = [_]ChatMessage{
        .{ .role = "user", .content = "1+1=?" },
    };
    const p1 = try formatChatPrompt(std.testing.allocator, &msgs, true);
    defer std.testing.allocator.free(p1);
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n1+1=?<|im_end|>\n<|im_start|>assistant\n<think></think>\n",
        p1,
    );
    const p2 = try formatChatPrompt(std.testing.allocator, &msgs, false);
    defer std.testing.allocator.free(p2);
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n1+1=?<|im_end|>\n<|im_start|>assistant\n<think>",
        p2,
    );
}

test "parseQwen4ToolCalls parses XML function calls and typed parameters" {
    const raw =
        "Let me inspect the workspace.\n" ++
        "<tool_call>\n<function=glob_files>\n<parameter=pattern>\n**/*.zig\n</parameter>\n" ++
        "<parameter=limit>\n20\n</parameter>\n<parameter=recursive>\ntrue\n</parameter>\n</function>\n</tool_call>";
    var res = try parseQwen4ToolCalls(std.testing.allocator, raw);
    defer res.deinit(std.testing.allocator);

    try std.testing.expectEqualStrings("Let me inspect the workspace.\n", res.visible_text);
    try std.testing.expectEqual(@as(usize, 1), res.tool_calls.len);
    try std.testing.expectEqualStrings("glob_files", res.tool_calls[0].name);
    try std.testing.expectEqualStrings("{\"pattern\":\"**/*.zig\",\"limit\":20,\"recursive\":true}", res.tool_calls[0].arguments_json);
    try std.testing.expect(!res.truncated_tool_call);

    // Malformed `<function=...` missing `>` must NOT emit garbage tool names like `B grep` or `B/src/build.zig\n</parameter`
    const bad1 = "<tool_call>\n<function=B/src/metal_bridge.h\n</parameter>\n</function>\n</tool_call>";
    var bres1 = try parseQwen4ToolCalls(std.testing.allocator, bad1);
    defer bres1.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 0), bres1.tool_calls.len);

    const bad2 = "<tool_call>\n<function=B grep>\n</function>\n</tool_call>";
    var bres2 = try parseQwen4ToolCalls(std.testing.allocator, bad2);
    defer bres2.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 0), bres2.tool_calls.len);

    // Truncated write_file missing </tool_call> must NOT execute a partial call missing content!
    const trunc = "<tool_call>\n<function=write_file>\n<parameter=path>\na.html\n</parameter>\n<parameter=content>\n<html>...";
    var tres = try parseQwen4ToolCalls(std.testing.allocator, trunc);
    defer tres.deinit(std.testing.allocator);
    try std.testing.expect(tres.truncated_tool_call);
    try std.testing.expectEqual(@as(usize, 0), tres.tool_calls.len);

    // Inline-code prose mention of `<tool_call>` must NOT be misclassified as a tool call!
    const prose = "It parses `<tool_call>` tags cleanly in streaming mode.";
    var pres = try parseQwen4ToolCalls(std.testing.allocator, prose);
    defer pres.deinit(std.testing.allocator);
    try std.testing.expect(!pres.truncated_tool_call);
    try std.testing.expectEqual(@as(usize, 0), pres.tool_calls.len);
    try std.testing.expectEqualStrings(prose, pres.visible_text);

    // Static system+tools prefix extraction covers multi-block system+tools and stops before `<fx-turn-context>`
    const fx_prompt = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nStatic instructions...\n<fx-turn-context>\ncwd: /tmp\n</fx-turn-context><|im_end|>\n<|im_start|>user\nhello<|im_end|>\n";
    const cut = Session.findStaticSystemPrefixEnd(fx_prompt).?;
    try std.testing.expectEqualStrings("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nStatic instructions...\n", fx_prompt[0..cut]);

    // L2 extended prefix extraction covers `<env>` and leading `<system-reminder>` blocks before user text
    const cc_prompt = "<|im_start|>system\nStatic tools...\n<env>cwd=/repo</env><|im_end|>\n<|im_start|>user\n<system-reminder>CLAUDE.md here</system-reminder>\n<system-reminder>git status</system-reminder>\nhello<|im_end|>\n";
    const cut_l1 = Session.findStaticSystemPrefixEnd(cc_prompt).?;
    try std.testing.expectEqualStrings("<|im_start|>system\nStatic tools...\n", cc_prompt[0..cut_l1]);
    const cut_l2 = Session.findExtendedSystemPrefixEnd(cc_prompt).?;
    try std.testing.expectEqualStrings("<|im_start|>system\nStatic tools...\n<env>cwd=/repo</env><|im_end|>\n<|im_start|>user\n<system-reminder>CLAUDE.md here</system-reminder>\n<system-reminder>git status</system-reminder>", cc_prompt[0..cut_l2]);

    // Head+tail truncation preserves start schema AND most recent tail entries!
    const mid_pad: [2000]u8 = @splat('x');
    const huge = "HEADER_JSON:" ++ &mid_pad ++ ":LATEST_10MIN_46259";
    const trimmed = try headTailTruncateUtf8(std.testing.allocator, huge, 400);
    defer std.testing.allocator.free(trimmed);
    try std.testing.expect(std.mem.startsWith(u8, trimmed, "HEADER_JSON:"));
    try std.testing.expect(std.mem.endsWith(u8, trimmed, ":LATEST_10MIN_46259"));
    try std.testing.expect(std.mem.indexOf(u8, trimmed, "truncated") != null);

    // Degenerate repeat loop detection (4x consecutive 5-token pattern)
    const loop_toks = [_]u32{ 1, 2, 3, 10, 20, 30, 40, 50, 10, 20, 30, 40, 50, 10, 20, 30, 40, 50, 10, 20, 30, 40, 50 };
    try std.testing.expect(hasDegenerateRepeatLoop(&loop_toks));
    const clean_toks = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };
    try std.testing.expect(!hasDegenerateRepeatLoop(&clean_toks));
}

test "utf8PopLastCodepoint, utf8DisplayWidth, and cursor boundaries handle CJK + ASCII" {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(std.testing.allocator);
    try buf.appendSlice(std.testing.allocator, "你a好");
    try std.testing.expectEqual(@as(usize, 5), utf8DisplayWidth(buf.items)); // 2 + 1 + 2
    try std.testing.expectEqual(@as(usize, 7), utf8DisplayWidth("\x1b[1;38;5;183mAgent> \x1b[0m"));
    const p1 = utf8PrevBoundary(buf.items, buf.items.len);
    try std.testing.expectEqualStrings("你a", buf.items[0..p1]);
    const p2 = utf8PrevBoundary(buf.items, p1);
    try std.testing.expectEqualStrings("你", buf.items[0..p2]);
    try std.testing.expectEqual(p1, utf8NextBoundary(buf.items, p2));

    try std.testing.expect(utf8PopLastCodepoint(&buf));
    try std.testing.expectEqualStrings("你a", buf.items);
    try std.testing.expect(utf8PopLastCodepoint(&buf));
    try std.testing.expectEqualStrings("你", buf.items);
    try std.testing.expect(utf8PopLastCodepoint(&buf));
    try std.testing.expectEqualStrings("", buf.items);
    try std.testing.expect(!utf8PopLastCodepoint(&buf));
}

test "compactHistoryStage shrinks old tool outputs and drops oldest turns" {
    const allocator = std.testing.allocator;
    var hist: std.ArrayList(ChatMessage) = .empty;
    defer {
        freeChatHistory(allocator, &hist);
        hist.deinit(allocator);
    }
    try hist.append(allocator, .{ .role = "system", .content = try allocator.dupe(u8, "sys") });
    try hist.append(allocator, .{ .role = "user", .content = try allocator.dupe(u8, "turn1") });
    const big = try allocator.alloc(u8, 600);
    @memset(big, 'x');
    try hist.append(allocator, .{ .role = "tool", .content = big });
    try hist.append(allocator, .{ .role = "tool", .content = try allocator.dupe(u8, "recent1") });
    try hist.append(allocator, .{ .role = "tool", .content = try allocator.dupe(u8, "recent2") });
    try hist.append(allocator, .{ .role = "user", .content = try allocator.dupe(u8, "turn2") });
    try hist.append(allocator, .{ .role = "assistant", .content = try allocator.dupe(u8, "ans2") });

    const freed1 = try compactHistoryStage(allocator, &hist, false);
    try std.testing.expect(freed1 > 300);
    try std.testing.expect(std.mem.startsWith(u8, hist.items[2].content, "[compacted earlier tool output"));
    try std.testing.expectEqualStrings("recent2", hist.items[4].content);

    const before_len = hist.items.len;
    _ = try compactHistoryStage(allocator, &hist, true);
    try std.testing.expect(hist.items.len < before_len);
    try std.testing.expectEqualStrings("sys", hist.items[0].content);
}

test "calcVisualPos tracks explicit newlines, CJK widths, and deferred wrap accurately" {
    // Prompt "Agent> " (width 7) + 3 explicit lines on 80-col terminal
    const p1 = calcVisualPos(7, "line1\n你好\nend", 80);
    try std.testing.expectEqual(@as(usize, 2), p1.row);
    try std.testing.expectEqual(@as(usize, 3), p1.col);
    try std.testing.expect(!p1.deferred_wrap);

    // Exact fill of 10-col row sets deferred_wrap on row 0, and following '\n' moves only 1 row to row 1 col 0
    const p2 = calcVisualPos(2, "12345678", 10);
    try std.testing.expectEqual(@as(usize, 0), p2.row);
    try std.testing.expectEqual(@as(usize, 10), p2.col);
    try std.testing.expect(p2.deferred_wrap);

    const p3 = calcVisualPos(2, "12345678\nab", 10);
    try std.testing.expectEqual(@as(usize, 1), p3.row);
    try std.testing.expectEqual(@as(usize, 2), p3.col);
    try std.testing.expect(!p3.deferred_wrap);

    const s1 = splitThinkReply("step 1\n</think>\n\nFinal answer", true);
    try std.testing.expectEqualStrings("step 1", s1.thinking);
    try std.testing.expectEqualStrings("Final answer", s1.visible);
    const s2 = splitThinkReply("Direct answer", false);
    try std.testing.expectEqualStrings("", s2.thinking);
    try std.testing.expectEqualStrings("Direct answer", s2.visible);
}

test "parseToolChoice handles OpenAI and Anthropic tool_choice modes" {
    const allocator = std.testing.allocator;

    const cases = [_]struct { json: []const u8, expect: []const u8 }{
        .{ .json = "{}", .expect = "auto" },
        .{ .json = "{\"tool_choice\":\"none\"}", .expect = "none" },
        .{ .json = "{\"tool_choice\":\"auto\"}", .expect = "auto" },
        .{ .json = "{\"tool_choice\":\"required\"}", .expect = "auto" },
        .{ .json = "{\"tool_choice\":{\"type\":\"none\"}}", .expect = "none" },
        .{ .json = "{\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}}", .expect = "only:get_weather" },
        .{ .json = "{\"tool_choice\":{\"type\":\"tool\",\"name\":\"web_fetch\"}}", .expect = "only:web_fetch" },
    };
    for (cases) |tc| {
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, tc.json, .{});
        defer parsed.deinit();
        const mode = parseToolChoice(parsed.value.object);
        if (std.mem.eql(u8, tc.expect, "auto")) {
            try std.testing.expect(mode == .auto);
        } else if (std.mem.eql(u8, tc.expect, "none")) {
            try std.testing.expect(mode == .none);
        } else if (std.mem.startsWith(u8, tc.expect, "only:")) {
            try std.testing.expect(mode == .only_name);
            try std.testing.expectEqualStrings(tc.expect[5..], mode.only_name);
        }
    }
}

test "decodeBase64Image handles raw base64 and data URIs with embedded whitespace" {
    const allocator = std.testing.allocator;
    const raw_b64 = (try decodeBase64Image(allocator, "data:image/png;base64,aGVs\nbG8=")).?;
    defer allocator.free(raw_b64);
    try std.testing.expectEqualStrings("hello", raw_b64);
    const plain = (try decodeBase64Image(allocator, "aGVsbG8=")).?;
    defer allocator.free(plain);
    try std.testing.expectEqualStrings("hello", plain);
}

test "promptRequestsBarChart detects Chinese and English bar chart requests" {
    const m_zh_bar = [_]ChatMessage{.{ .role = "user", .content = "把这三个季度销量画个柱状图" }};
    const m_en_bar = [_]ChatMessage{.{ .role = "user", .content = "Plot a Bar Chart of language speeds" }};
    const m_line = [_]ChatMessage{.{ .role = "user", .content = "画一下 BTC 近 7 天走势折线图" }};
    try std.testing.expect(promptRequestsBarChart(&m_zh_bar));
    try std.testing.expect(promptRequestsBarChart(&m_en_bar));
    try std.testing.expect(!promptRequestsBarChart(&m_line));
}

test "findRealToolCallTag ignores <tool_call> inside inline backticks and fenced code blocks" {
    const inline_span = "- 工具调用解析：parseQwen4ToolCalls 从 `XML <tool_call><function=NAME>...</tool_call>` 解析。";
    try std.testing.expect(findRealToolCallTag(inline_span, 0) == null);

    const fenced = "Example:\n```xml\n<tool_call>\n<function=Read>\n</tool_call>\n```\nDone reading.";
    try std.testing.expect(findRealToolCallTag(fenced, 0) == null);

    const fenced_then_real = "Example:\n```xml\n<tool_call>\n<function=Fake>\n</tool_call>\n```\nNow calling:\n<tool_call>\n<function=Read>\n<parameter=path>\na.zig\n</parameter>\n</function>\n</tool_call>";
    const pos = findRealToolCallTag(fenced_then_real, 0).?;
    try std.testing.expect(std.mem.startsWith(u8, fenced_then_real[pos..], "<tool_call>\n<function=Read>"));

    // Unclosed code fence or inline backtick inside `<think>...</think>` must NEVER mask a real `<tool_call>` after `</think>`!
    const think_unclosed_fence = "Let me check:\n```html\n<svg></think>\n<tool_call>\n<function=read_file>\n</function>\n</tool_call>";
    const after_think = std.mem.indexOf(u8, think_unclosed_fence, "</think>").? + "</think>".len;
    const tc_pos = findRealToolCallTag(think_unclosed_fence, after_think).?;
    try std.testing.expect(std.mem.startsWith(u8, think_unclosed_fence[tc_pos..], "<tool_call>"));

    const think_unclosed_tick = "check `pelican-bike/index.html</think><tool_call>\n<function=read_file>\n</function>\n</tool_call>";
    const after_think2 = std.mem.indexOf(u8, think_unclosed_tick, "</think>").? + "</think>".len;
    const tc_pos2 = findRealToolCallTag(think_unclosed_tick, after_think2).?;
    try std.testing.expect(std.mem.startsWith(u8, think_unclosed_tick[tc_pos2..], "<tool_call>"));
}

test "JSONL session persistence round-trips messages, tool_calls, title, and newest-first listing" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const test_dir = "/tmp/airmind_test_sessions_p1";
    Io.Dir.cwd().deleteTree(io, test_dir) catch {};
    defer Io.Dir.cwd().deleteTree(io, test_dir) catch {};

    const tc_arr = [_]ToolCallMsg{
        .{ .name = "read_file", .arguments_json = "{\"path\":\"src/main.zig\"}" },
    };
    const msgs_a = [_]ChatMessage{
        .{ .role = "system", .content = "system prompt skipped on disk" },
        .{ .role = "user", .content = "Fix the bug in src/main.zig\n\n<attached_file path=\"a.zig\">...</attached_file>" },
        .{ .role = "assistant", .content = "Inspecting file...", .tool_calls = &tc_arr },
        .{ .role = "tool", .content = "1:const x = 1;" },
        .{ .role = "assistant", .content = "Fixed cleanly!" },
    };
    try saveSessionJsonl(allocator, io, test_dir, "1700000100-aaaa", "/tmp/ws", 1700000100, &msgs_a, null);

    const msgs_b = [_]ChatMessage{
        .{ .role = "user", .content = "Second newer session" },
        .{ .role = "assistant", .content = "Ready!" },
    };
    try saveSessionJsonl(allocator, io, test_dir, "1700000200-bbbb", "/tmp/ws", 1700000200, &msgs_b, null);

    const listed = try listSessionsForDir(allocator, io, test_dir);
    defer {
        for (listed) |*s| s.deinit(allocator);
        allocator.free(listed);
    }
    try std.testing.expectEqual(@as(usize, 2), listed.len);
    // Newest session must come first!
    try std.testing.expectEqualStrings("1700000200-bbbb", listed[0].id);
    try std.testing.expectEqual(@as(usize, 2), listed[0].msg_count);
    try std.testing.expectEqualStrings("1700000100-aaaa", listed[1].id);
    try std.testing.expectEqual(@as(usize, 4), listed[1].msg_count);
    try std.testing.expectEqualStrings("Fix the bug in src/main.zig", listed[1].title);

    var loaded_hist: std.ArrayList(ChatMessage) = .empty;
    defer {
        freeChatHistory(allocator, &loaded_hist);
        loaded_hist.deinit(allocator);
    }
    var meta = try loadSessionJsonl(allocator, io, listed[1].file_path, &loaded_hist);
    defer meta.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 4), loaded_hist.items.len);
    try std.testing.expectEqualStrings("user", loaded_hist.items[0].role);
    try std.testing.expectEqual(@as(usize, 1), loaded_hist.items[1].tool_calls.len);
    try std.testing.expectEqualStrings("read_file", loaded_hist.items[1].tool_calls[0].name);
    try std.testing.expectEqualStrings("Fixed cleanly!", loaded_hist.items[3].content);
}

test "hasPriorPlotChart detects duplicate chart replay across earlier turns" {
    const prior = [_]ChatMessage{
        .{ .role = "user", .content = "画一个btc的价格走势" },
        .{
            .role = "assistant",
            .content = "<think>ok</think>\n<tool_call>\n<function=plot_chart>\n<parameter=title>\nBTC/USDT 7D Trend\n</parameter>\n</function>\n</tool_call>",
        },
        .{ .role = "tool", .content = "Chart rendered." },
    };
    try std.testing.expect(hasPriorPlotChart(&prior, "BTC/USDT 7D Trend", "{\"title\":\"BTC/USDT 7D Trend\"}"));
    try std.testing.expect(!hasPriorPlotChart(&prior, "ETH/USDT 7D Trend", "{\"title\":\"ETH/USDT 7D Trend\"}"));
}

test "headTailTruncateUtf8 strictly respects target_bytes without marker bloat" {
    const allocator = std.testing.allocator;
    var ascii_buf: std.ArrayList(u8) = .empty;
    defer ascii_buf.deinit(allocator);
    for (0..400) |_| try ascii_buf.appendSlice(allocator, "0123456789abcdef");
    var cjk_buf: std.ArrayList(u8) = .empty;
    defer cjk_buf.deinit(allocator);
    for (0..120) |_| try cjk_buf.appendSlice(allocator, "量子抗性比特币源码分析与共识验证测试数据");

    for ([_]usize{ 1024, 512, 256, 128, 64 }) |lim| {
        const a = try headTailTruncateUtf8(allocator, ascii_buf.items, lim);
        defer allocator.free(a);
        try std.testing.expect(a.len <= lim);
        try std.testing.expect(std.unicode.utf8ValidateSlice(a));

        const c = try headTailTruncateUtf8(allocator, cjk_buf.items, lim);
        defer allocator.free(c);
        try std.testing.expect(c.len <= lim);
        try std.testing.expect(std.unicode.utf8ValidateSlice(c));
    }
}

test "parseQwen4ToolCalls tolerates dropped <function prefix like <tool_call>=Bash>" {
    const allocator = std.testing.allocator;
    const raw =
        \\Checking main.zig:
        \\<tool_call>=Bash>
        \\<parameter=command>
        \\grep -n "serve" src/main.zig
        \\</parameter>
        \\<parameter=description>
        \\Find CLI dispatch
        \\</parameter>
        \\</function>
        \\</tool_call>
    ;
    var parsed = try parseQwen4ToolCalls(allocator, raw);
    defer parsed.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), parsed.tool_calls.len);
    try std.testing.expectEqualStrings("Bash", parsed.tool_calls[0].name);
    try std.testing.expect(std.mem.indexOf(u8, parsed.tool_calls[0].arguments_json, "grep -n") != null);
    try std.testing.expectEqualStrings("Checking main.zig:", std.mem.trim(u8, parsed.visible_text, " \t\r\n"));
}
