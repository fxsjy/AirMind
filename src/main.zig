const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const airmind = @import("airmind");

const AIRMIND_VERSION = "0.4.2";

extern "c" fn system(command: [*:0]const u8) c_int;
extern "c" fn usleep(usec: u32) c_int;

/// Live 12-fps terminal spinner + phase progress bar shown on stderr during cold boot
/// (GGUF parsing -> Metal shader compile & mmap -> GPU warmup/paging). Automatically no-op on non-TTY.
const BootSpinner = struct {
    phase: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
    done: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    io: Io,
    t0: Io.Timestamp,
    thread: ?std.Thread = null,

    fn start(self: *BootSpinner) void {
        if (builtin.os.tag == .windows or std.c.isatty(2) == 0) return;
        self.thread = std.Thread.spawn(.{}, run, .{self}) catch null;
    }

    fn setPhase(self: *BootSpinner, p: u8) void {
        self.phase.store(p, .release);
    }

    fn stop(self: *BootSpinner) void {
        self.done.store(true, .release);
        if (self.thread) |th| {
            th.join();
            self.thread = null;
            std.debug.print("\r\x1b[K", .{});
        }
    }

    fn run(self: *BootSpinner) void {
        const frames = [_][]const u8{ "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏" };
        const labels = [_][]const u8{
            "[1/3] [████░░░░░░░░] Loading GGUF metadata & tokenizer",
            "[2/3] [████████░░░░] Compiling Metal GPU kernels & mapping weights",
            "[3/3] [███████████░] Warming up Metal GPU & paging weights into RAM",
        };
        var tick: usize = 0;
        while (!self.done.load(.acquire)) : (tick += 1) {
            const p = @min(@as(usize, self.phase.load(.acquire)), labels.len - 1);
            const elapsed_s = @as(f64, @floatFromInt(self.t0.durationTo(Io.Clock.awake.now(self.io)).nanoseconds)) / 1e9;
            std.debug.print("\r\x1b[2m{s} {s} ({d:.1}s)...\x1b[0m\x1b[K", .{
                frames[tick % frames.len], labels[p], elapsed_s,
            });
            _ = usleep(80_000);
        }
    }
};

fn getEnvSlice(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.sliceTo(raw, 0);
    return if (s.len > 0) s else null;
}

/// Global model storage directory for Homebrew / system-wide installs (`$AIRMIND_HOME/models` or `~/.airmind/models`).
fn resolveGlobalModelsDir(arena: std.mem.Allocator) !?[]const u8 {
    if (getEnvSlice("AIRMIND_HOME")) |ah| {
        const trimmed = std.mem.trimEnd(u8, ah, "/");
        return try std.fmt.allocPrint(arena, "{s}/models", .{trimmed});
    }
    if (getEnvSlice("HOME")) |home| {
        const trimmed = std.mem.trimEnd(u8, home, "/");
        return try std.fmt.allocPrint(arena, "{s}/.airmind/models", .{trimmed});
    }
    return null;
}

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
            .default_ctx = if (mem_gib <= 18) 24576 else if (mem_gib < 36) 65536 else if (mem_gib < 40) 131072 else 262144,
            .default_max_tokens_chat = if (mem_gib <= 18) 512 else 1024,
            .default_max_tokens_serve = if (mem_gib < 36) 8192 else 16384,
            // Auto-enable native blk.40 MTP speculative decoding on all Apple Silicon Macs (16G/24G/48G+):
            // With zero-RAM ~90K frequency shortlist LM Head + confidence-gated adaptive k=1..3 + F16 routers,
            // both 16G IQ2 (40-50 tok/s, +20%..+46%) and 48G IQ4 (65-85+ tok/s) get major lossless decode speedups!
            // (Automatically bypassed in NVMe stream_mode to keep 16G --iq4 memory budget safe.)
            .default_use_spec = true,
        };
        prof.chip_len = readSysctlStr("machdep.cpu.brand_string", &prof.chip_buf);
        prof.os_len = readSysctlStr("kern.osproductversion", &prof.os_buf);
        return prof;
    }
};

const DirScanResult = enum {
    not_dir,
    incomplete,
    empty,
    ok,
};

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (haystack.len < needle.len) return false;
    for (0..haystack.len - needle.len + 1) |i| {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn isAuxiliaryGguf(name: []const u8) bool {
    return containsIgnoreCase(name, "mmproj") or
        containsIgnoreCase(name, "dflash2");
}

fn collectShardsFromDir(arena: std.mem.Allocator, io: Io, dir_path: []const u8, out_paths: *std.ArrayList([]const u8)) !DirScanResult {
    var dir = Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return .not_dir;
    defer dir.close(io);

    var it0 = dir.iterate();
    while (try it0.next(io)) |entry| {
        if (std.mem.endsWith(u8, entry.name, ".aria2")) {
            return .incomplete;
        }
    }

    const start_len = out_paths.items.len;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if ((entry.kind == .file or entry.kind == .sym_link) and
            std.mem.endsWith(u8, entry.name, ".gguf") and
            !isAuxiliaryGguf(entry.name))
        {
            const full = try std.fmt.allocPrint(arena, "{s}/{s}", .{ dir_path, entry.name });
            try out_paths.append(arena, full);
        }
    }
    if (out_paths.items.len == start_len) return .empty;

    std.mem.sort([]const u8, out_paths.items[start_len..], {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);

    // Support ISTA-DASLab GSQ-RCO layout where Shard 2 (`per_layer_token_embd.weight`) sits inside
    // `<dir>/ngram/Qwen4-35B-A3B-ngram-{BF16,Q8_0}.gguf` without requiring manual symlinking!
    if (out_paths.items.len - start_len == 1 and containsIgnoreCase(out_paths.items[start_len], "-00001-of-00002")) {
        const ngram_dir_path = try std.fmt.allocPrint(arena, "{s}/ngram", .{dir_path});
        if (Io.Dir.cwd().openDir(io, ngram_dir_path, .{ .iterate = true })) |ng_dir_val| {
            var ng_dir = ng_dir_val;
            defer ng_dir.close(io);
            var best_ng: ?[]const u8 = null;
            var best_rank: u8 = 0;
            var ng_it = ng_dir.iterate();
            while (try ng_it.next(io)) |entry| {
                if ((entry.kind == .file or entry.kind == .sym_link) and
                    std.mem.endsWith(u8, entry.name, ".gguf") and
                    !isAuxiliaryGguf(entry.name))
                {
                    const rank: u8 = if (containsIgnoreCase(entry.name, "bf16"))
                        3
                    else if (containsIgnoreCase(entry.name, "q8_0"))
                        2
                    else
                        1;
                    if (rank > best_rank) {
                        best_rank = rank;
                        best_ng = try std.fmt.allocPrint(arena, "{s}/{s}", .{ ngram_dir_path, entry.name });
                    }
                }
            }
            if (best_ng) |ng_path| {
                try out_paths.append(arena, ng_path);
            }
        } else |_| {}
    }
    return .ok;
}

/// Resolve a `-m` / `--model` argument into one or more GGUF shard paths:
/// 1. Existing `.gguf` file path -> appended directly (repeatable for manual multi-shard).
/// 2. Existing directory path -> loads all sorted `.gguf` shards inside.
/// 3. Subdirectory name -> searches `./models/<name>` and `~/.airmind/models/<name>`.
fn resolveModelArg(arena: std.mem.Allocator, io: Io, raw_arg: []const u8, out_paths: *std.ArrayList([]const u8)) !bool {
    const trimmed = std.mem.trimEnd(u8, raw_arg, "/");
    if (trimmed.len == 0) {
        std.debug.print("Error: empty model path.\n", .{});
        return false;
    }

    // 1. Direct file path (or symlink to file)
    if (Io.Dir.cwd().statFile(io, trimmed, .{})) |st| {
        if (st.kind != .directory) {
            try out_paths.append(arena, trimmed);
            return true;
        }
    } else |_| {}

    // 2. Direct directory path
    switch (try collectShardsFromDir(arena, io, trimmed, out_paths)) {
        .ok => return true,
        .incomplete => {
            std.debug.print("Error: incomplete download (.aria2 marker found) in '{s}'.\n", .{trimmed});
            return false;
        },
        .empty => {
            std.debug.print("Error: no .gguf files found in directory '{s}'.\n", .{trimmed});
            return false;
        },
        .not_dir => {},
    }

    // 3. Subdirectory name under `./models/<name>` or `~/.airmind/models/<name>`
    if (!std.fs.path.isAbsolute(trimmed)) {
        var roots: [2][]const u8 = undefined;
        var n_roots: usize = 0;
        roots[n_roots] = "models";
        n_roots += 1;
        if (try resolveGlobalModelsDir(arena)) |global_dir| {
            roots[n_roots] = global_dir;
            n_roots += 1;
        }
        for (roots[0..n_roots]) |root| {
            const cand = try std.fmt.allocPrint(arena, "{s}/{s}", .{ root, trimmed });
            if (std.mem.endsWith(u8, trimmed, ".gguf")) {
                if (Io.Dir.cwd().statFile(io, cand, .{})) |st| {
                    if (st.kind != .directory) {
                        try out_paths.append(arena, cand);
                        return true;
                    }
                } else |_| {}
            }
            switch (try collectShardsFromDir(arena, io, cand, out_paths)) {
                .ok => return true,
                .incomplete => {
                    std.debug.print("Error: incomplete download (.aria2 marker found) in '{s}'.\n", .{cand});
                    return false;
                },
                .empty => {
                    std.debug.print("Error: no .gguf files found in directory '{s}'.\n", .{cand});
                    return false;
                },
                .not_dir => {},
            }
        }
    }

    std.debug.print("Error: model '{s}' not found as a .gguf file, directory, or subdirectory under ./models or ~/.airmind/models.\n", .{raw_arg});
    return false;
}

const ModelPref = enum { gsq, iq4, iq2 };

/// Auto-discover local GGUF shards under `./models/` and global `~/.airmind/models/` when `-m`/`--model` is omitted.
/// - `<= 18 GiB`: prefers full-resident `UD-IQ2_XXS` (10.33 GiB GPU, zero swap)
/// - `>= 24 GiB`: prefers `GSQ-RCO-IQ3_XXS` (14.34 GiB GPU, 100.2% BF16 recovery), seamlessly falling back to
///   existing `UD-IQ4_XS` installs so upgrading never forces a re-download!
fn discoverDefaultShards(arena: std.mem.Allocator, io: Io, out_paths: *std.ArrayList([]const u8), pref: ModelPref) !void {
    var roots: std.ArrayList([]const u8) = .empty;
    try roots.append(arena, "models");
    if (try resolveGlobalModelsDir(arena)) |global_dir| {
        try roots.append(arena, global_dir);
    }

    const subdirs_gsq = [_][]const u8{
        "GSQ-RCO-IQ3_XXS",
        "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS",
        "Qwen4-35B-A3B-UD-IQ4_XS",
        "Qwen4-35B-A3B-UD-IQ2_XXS",
        "",
    };
    const subdirs_iq4 = [_][]const u8{
        "Qwen4-35B-A3B-UD-IQ4_XS",
        "GSQ-RCO-IQ3_XXS",
        "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS",
        "Qwen4-35B-A3B-UD-IQ2_XXS",
        "",
    };
    const subdirs_iq2 = [_][]const u8{
        "Qwen4-35B-A3B-UD-IQ2_XXS",
        "GSQ-RCO-IQ3_XXS",
        "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS",
        "Qwen4-35B-A3B-UD-IQ4_XS",
        "",
    };
    const subdirs: []const []const u8 = switch (pref) {
        .gsq => &subdirs_gsq,
        .iq4 => &subdirs_iq4,
        .iq2 => &subdirs_iq2,
    };

    for (roots.items) |root| {
        for (subdirs) |sub| {
            const dir_path = if (sub.len == 0)
                root
            else
                try std.fmt.allocPrint(arena, "{s}/{s}", .{ root, sub });

            if (try collectShardsFromDir(arena, io, dir_path, out_paths) == .ok) {
                return;
            }
        }
    }
}

fn appendShellSingleQuoted(arena: std.mem.Allocator, dst: *std.ArrayList(u8), s: []const u8) !void {
    try dst.append(arena, '\'');
    for (s) |ch| {
        if (ch == '\'') {
            try dst.appendSlice(arena, "'\\''");
        } else {
            try dst.append(arena, ch);
        }
    }
    try dst.append(arena, '\'');
}

fn isShardReady(io: Io, path: []const u8, min_bytes: u64, arena: std.mem.Allocator) bool {
    const partial = std.fmt.allocPrint(arena, "{s}.aria2", .{path}) catch return false;
    if (Io.Dir.cwd().statFile(io, partial, .{})) |_| return false else |_| {}
    const st = Io.Dir.cwd().statFile(io, path, .{}) catch return false;
    return st.size >= min_bytes;
}

fn fetchShardWithTool(arena: std.mem.Allocator, io: Io, out: *Io.Writer, url: []const u8, dst: []const u8, min_bytes: u64, dry_run: bool) !void {
    if (isShardReady(io, dst, min_bytes, arena)) {
        const st = Io.Dir.cwd().statFile(io, dst, .{}) catch unreachable;
        try out.print("[AirMind] Already present, skipping: {s} ({d} MiB)\n", .{ dst, st.size / (1024 * 1024) });
        try out.flush();
        return;
    }
    if (dry_run) {
        try out.print("[AirMind] [dry-run] Would download: {s} <- {s}\n", .{ dst, url });
        try out.flush();
        return;
    }

    const parent = std.fs.path.dirname(dst) orelse ".";
    const base = std.fs.path.basename(dst);
    try Io.Dir.cwd().createDirPath(io, parent);

    try out.print("[AirMind] Downloading: {s}\n", .{dst});
    try out.flush();

    var cmd: std.ArrayList(u8) = .empty;
    try cmd.appendSlice(arena, "if command -v aria2c >/dev/null 2>&1; then aria2c -c -x 16 -s 16 -k 16M --summary-interval=5 -d ");
    try appendShellSingleQuoted(arena, &cmd, parent);
    try cmd.appendSlice(arena, " -o ");
    try appendShellSingleQuoted(arena, &cmd, base);
    try cmd.append(arena, ' ');
    try appendShellSingleQuoted(arena, &cmd, url);
    try cmd.appendSlice(arena, "; else curl -fL -C - --progress-bar -o ");
    try appendShellSingleQuoted(arena, &cmd, dst);
    try cmd.append(arena, ' ');
    try appendShellSingleQuoted(arena, &cmd, url);
    try cmd.appendSlice(arena, "; fi");
    try cmd.append(arena, 0);

    const rc = system(@ptrCast(cmd.items.ptr));
    if (rc != 0) {
        try out.print("[AirMind] Error: download failed (exit={d}). You can re-run `airmind setup` to resume.\n", .{rc});
        try out.flush();
        return error.DownloadFailed;
    }
}

fn hardlinkOrFetchShard2(
    arena: std.mem.Allocator,
    io: Io,
    out: *Io.Writer,
    src_other: []const u8,
    dst: []const u8,
    url: []const u8,
    min_bytes: u64,
    dry_run: bool,
) !void {
    if (isShardReady(io, dst, min_bytes, arena)) {
        const st = Io.Dir.cwd().statFile(io, dst, .{}) catch unreachable;
        try out.print("[AirMind] Already present, skipping: {s} ({d} MiB)\n", .{ dst, st.size / (1024 * 1024) });
        try out.flush();
        return;
    }
    if (isShardReady(io, src_other, min_bytes, arena)) {
        if (dry_run) {
            try out.print("[AirMind] [dry-run] Would hardlink identical Shard 2: {s} -> {s}\n", .{ dst, src_other });
            try out.flush();
            return;
        }
        const parent = std.fs.path.dirname(dst) orelse ".";
        try Io.Dir.cwd().createDirPath(io, parent);
        var cmd: std.ArrayList(u8) = .empty;
        try cmd.appendSlice(arena, "ln -f ");
        try appendShellSingleQuoted(arena, &cmd, src_other);
        try cmd.append(arena, ' ');
        try appendShellSingleQuoted(arena, &cmd, dst);
        try cmd.append(arena, 0);
        if (system(@ptrCast(cmd.items.ptr)) == 0) {
            try out.print("[AirMind] Hardlinked identical Shard 2 (Engram PLE table): {s}\n", .{dst});
            try out.flush();
            return;
        }
    }
    try fetchShardWithTool(arena, io, out, url, dst, min_bytes, dry_run);
}

fn runBuiltinSetup(
    arena: std.mem.Allocator,
    io: Io,
    out: *Io.Writer,
    host_prof: HostProfile,
    mode_arg: []const u8,
    dry_run: bool,
    dir_override: ?[]const u8,
) !void {
    const models_dir = if (dir_override) |d|
        std.mem.trimEnd(u8, d, "/")
    else
        (try resolveGlobalModelsDir(arena)) orelse "models";

    const hf_base = std.mem.trimEnd(u8, getEnvSlice("HF_ENDPOINT") orelse "https://huggingface.co", "/");
    const want_iq2 = std.mem.eql(u8, mode_arg, "iq2") or std.mem.eql(u8, mode_arg, "all") or
        (std.mem.eql(u8, mode_arg, "auto") and host_prof.mem_gib <= 18);
    const want_gsq = std.mem.eql(u8, mode_arg, "gsq") or std.mem.eql(u8, mode_arg, "all") or
        (std.mem.eql(u8, mode_arg, "auto") and host_prof.mem_gib > 18);
    const want_iq4 = std.mem.eql(u8, mode_arg, "iq4") or std.mem.eql(u8, mode_arg, "all");
    const want_mmproj = std.mem.eql(u8, mode_arg, "mmproj") or std.mem.eql(u8, mode_arg, "all") or
        std.mem.eql(u8, mode_arg, "auto");
    const want_dflash2 = std.mem.eql(u8, mode_arg, "dflash2") or std.mem.eql(u8, mode_arg, "all") or
        std.mem.eql(u8, mode_arg, "auto");

    try out.print("[AirMind] Detected {d} GiB unified memory ({s}) | preset: {s} | target dir: {s}\n", .{
        host_prof.mem_gib,
        host_prof.chipName(),
        if (want_iq2 and want_gsq and want_iq4)
            "gsq + iq2 + iq4 + vision mmproj + DFlash2"
        else if (want_gsq)
            (if (want_mmproj and want_dflash2) "GSQ-RCO-IQ3_XXS (3.25 bpw, 14.3 GiB GPU / ~37 GB disk) + vision mmproj (858 MiB) + DFlash2 (411 MiB)" else "GSQ-RCO-IQ3_XXS (3.25 bpw, 14.3 GiB GPU / ~37 GB disk)")
        else if (want_iq2)
            (if (want_mmproj and want_dflash2) "UD-IQ2_XXS (2-bit, ~21 GiB) + vision mmproj (858 MiB) + DFlash2 (411 MiB)" else "UD-IQ2_XXS (2-bit, ~21 GiB)")
        else if (want_iq4)
            (if (want_mmproj and want_dflash2) "UD-IQ4_XS (4-bit, ~30 GiB) + vision mmproj (858 MiB) + DFlash2 (411 MiB)" else "UD-IQ4_XS (4-bit, ~30 GiB)")
        else if (want_dflash2)
            "DFlash2 drafter Qwen4-35B-A3B-DFlash2-Q8_0.gguf (411 MiB)"
        else
            "vision mmproj-F16.gguf (858 MiB)",
        models_dir,
    });
    try out.flush();

    const gsq_s1_dst = try std.fmt.allocPrint(arena, "{s}/GSQ-RCO-IQ3_XXS/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", .{models_dir});
    const gsq_s2_dst = try std.fmt.allocPrint(arena, "{s}/GSQ-RCO-IQ3_XXS/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", .{models_dir});
    const iq2_s1_dst = try std.fmt.allocPrint(arena, "{s}/Qwen4-35B-A3B-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", .{models_dir});
    const iq2_s2_dst = try std.fmt.allocPrint(arena, "{s}/Qwen4-35B-A3B-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf", .{models_dir});
    const iq4_s1_dst = try std.fmt.allocPrint(arena, "{s}/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", .{models_dir});
    const iq4_s2_dst = try std.fmt.allocPrint(arena, "{s}/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", .{models_dir});
    const mmproj_dst = try std.fmt.allocPrint(arena, "{s}/mmproj-F16.gguf", .{models_dir});
    const dflash2_dst = try std.fmt.allocPrint(arena, "{s}/Qwen4-35B-A3B-DFlash2-Q8_0.gguf", .{models_dir});

    const gsq_s1_url = try std.fmt.allocPrint(arena, "{s}/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", .{hf_base});
    const gsq_s2_url = try std.fmt.allocPrint(arena, "{s}/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", .{hf_base});
    const iq2_s1_url = try std.fmt.allocPrint(arena, "{s}/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", .{hf_base});
    const iq2_s2_url = try std.fmt.allocPrint(arena, "{s}/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf", .{hf_base});
    const iq4_s1_url = try std.fmt.allocPrint(arena, "{s}/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", .{hf_base});
    const iq4_s2_url = try std.fmt.allocPrint(arena, "{s}/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", .{hf_base});
    const mmproj_url = try std.fmt.allocPrint(arena, "{s}/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-F16.gguf", .{hf_base});
    const dflash2_url = try std.fmt.allocPrint(arena, "{s}/ji-farthing/Qwen4-35B-A3B-ik-llama-GGUF/resolve/main/Qwen4-35B-A3B-ik_llama-DFlash2-Q8_0.gguf", .{hf_base});

    if (want_gsq) {
        try fetchShardWithTool(arena, io, out, gsq_s1_url, gsq_s1_dst, 15_000_000_000, dry_run);
        try fetchShardWithTool(arena, io, out, gsq_s2_url, gsq_s2_dst, 21_000_000_000, dry_run);
    }
    if (want_iq2) {
        try fetchShardWithTool(arena, io, out, iq2_s1_url, iq2_s1_dst, 10_000_000_000, dry_run);
        try hardlinkOrFetchShard2(arena, io, out, iq4_s2_dst, iq2_s2_dst, iq2_s2_url, 10_000_000_000, dry_run);
    }
    if (want_iq4) {
        try fetchShardWithTool(arena, io, out, iq4_s1_url, iq4_s1_dst, 18_000_000_000, dry_run);
        try hardlinkOrFetchShard2(arena, io, out, iq2_s2_dst, iq4_s2_dst, iq4_s2_url, 10_000_000_000, dry_run);
    }
    if (want_mmproj) {
        try fetchShardWithTool(arena, io, out, mmproj_url, mmproj_dst, 850_000_000, dry_run);
    }
    if (want_dflash2) {
        try fetchShardWithTool(arena, io, out, dflash2_url, dflash2_dst, 420_000_000, dry_run);
    }

    if (!dry_run) {
        try out.print("[AirMind] Setup complete! Run `airmind` anywhere to launch the local coding agent.\n", .{});
        try out.flush();
    }
}

fn requireArgValue(args: []const []const u8, i: *usize, flag: []const u8) ?[]const u8 {
    if (i.* + 1 >= args.len) {
        std.debug.print("Error: option '{s}' requires a value.\nRun `airmind --help` for usage.\n", .{flag});
        return null;
    }
    i.* += 1;
    return args[i.*];
}

fn parseIntFlag(comptime T: type, flag: []const u8, raw: []const u8) ?T {
    return std.fmt.parseInt(T, raw, 10) catch {
        std.debug.print("Error: invalid integer '{s}' for option '{s}'.\n", .{ raw, flag });
        return null;
    };
}

fn parseFloatFlag(comptime T: type, flag: []const u8, raw: []const u8) ?T {
    return std.fmt.parseFloat(T, raw) catch {
        std.debug.print("Error: invalid number '{s}' for option '{s}'.\n", .{ raw, flag });
        return null;
    };
}

fn rejectInvalidArg(cmd: []const u8, arg: []const u8) u8 {
    if (std.mem.startsWith(u8, arg, "-")) {
        std.debug.print("Error: unknown option '{s}' for '{s}'.\nRun `airmind --help` for usage.\n", .{ arg, cmd });
    } else {
        std.debug.print("Error: unexpected argument '{s}' for '{s}'.\nRun `airmind --help` for usage.\n", .{ arg, cmd });
    }
    return 2;
}

// Single-shot Metal commands know the complete prompt and output budget before
// allocating KV/indexer buffers. Leave room for the profiler's four-token verify.
fn singleTurnCapacity(limit: usize, prompt_len: usize, output_budget: usize, profile: bool) usize {
    const needed = prompt_len +| (if (profile) @as(usize, 4) else output_budget);
    if (needed >= limit) return limit;
    return @min(limit, (needed +| 255) & ~@as(usize, 255));
}

pub fn main(init: std.process.Init) !u8 {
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
        return 0;
    } else if (std.mem.eql(u8, args[1], "-v") or std.mem.eql(u8, args[1], "--version") or std.mem.eql(u8, args[1], "version")) {
        try out.print("airmind {s}\n", .{AIRMIND_VERSION});
        return 0;
    } else if (std.mem.startsWith(u8, args[1], "-")) {
        cmd = "agent";
        arg_start = 1;
    } else {
        cmd = args[1];
        arg_start = 2;
    }

    if (std.mem.eql(u8, cmd, "setup")) {
        const host_prof = HostProfile.detect();
        var mode_arg: []const u8 = "auto";
        var dry_run = false;
        var dir_override: ?[]const u8 = null;
        var si: usize = arg_start;
        while (si < args.len) : (si += 1) {
            const a = args[si];
            if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
                try out.print("Usage: airmind setup [--gsq|--iq2|--iq4|--mmproj|--dflash2|--all] [--dry-run] [--dir <models-dir>]\n", .{});
                return 0;
            } else if (std.mem.eql(u8, a, "--gsq") or std.mem.eql(u8, a, "gsq")) {
                mode_arg = "gsq";
            } else if (std.mem.eql(u8, a, "--iq2") or std.mem.eql(u8, a, "iq2")) {
                mode_arg = "iq2";
            } else if (std.mem.eql(u8, a, "--iq4") or std.mem.eql(u8, a, "iq4")) {
                mode_arg = "iq4";
            } else if (std.mem.eql(u8, a, "--mmproj") or std.mem.eql(u8, a, "mmproj") or std.mem.eql(u8, a, "vision")) {
                mode_arg = "mmproj";
            } else if (std.mem.eql(u8, a, "--dflash2") or std.mem.eql(u8, a, "dflash2")) {
                mode_arg = "dflash2";
            } else if (std.mem.eql(u8, a, "--all") or std.mem.eql(u8, a, "all")) {
                mode_arg = "all";
            } else if (std.mem.eql(u8, a, "auto")) {
                mode_arg = "auto";
            } else if (std.mem.eql(u8, a, "--dry-run")) {
                dry_run = true;
            } else if (std.mem.eql(u8, a, "--dir")) {
                dir_override = requireArgValue(args, &si, a) orelse return 2;
            } else {
                _ = rejectInvalidArg("setup", a);
                std.debug.print("Usage: airmind setup [--gsq|--iq2|--iq4|--mmproj|--dflash2|--all] [--dry-run] [--dir <models-dir>]\n", .{});
                return 2;
            }
        }
        try runBuiltinSetup(arena, io, out, host_prof, mode_arg, dry_run, dir_override);
        return 0;
    }

    if (std.mem.eql(u8, cmd, "inspect")) {
        if (args.len < 3) {
            std.debug.print("Error: inspect requires at least one .gguf file path.\n", .{});
            return 2;
        }
        var model = airmind.gguf.GgufModel.init(gpa);
        defer model.deinit(io);
        for (args[2..]) |path| try model.addFile(io, path);
        try airmind.gguf.printSummary(&model, out);
        return 0;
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
        return 0;
    }

    if (std.mem.eql(u8, cmd, "tokenize")) {
        if (args.len < 4) {
            std.debug.print("Usage: airmind tokenize <shard1.gguf> <text>\n", .{});
            return 2;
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
        return 0;
    }

    if (std.mem.eql(u8, cmd, "run") or std.mem.eql(u8, cmd, "chat")) {
        const is_chat = std.mem.eql(u8, cmd, "chat");
        const host_prof = HostProfile.detect();
        var shard_paths: std.ArrayList([]const u8) = .empty;
        defer shard_paths.deinit(arena);

        var prompt: []const u8 = "Hello";
        var max_tokens: usize = host_prof.default_max_tokens_chat;
        var max_ctx: usize = host_prof.default_ctx;
        var explicit_ctx = false;
        var n_threads: usize = host_prof.p_cores;
        var temp: f32 = 0.0;
        var top_k: usize = 20;
        var top_p: f32 = 0.95;
        var seed: u64 = 0; // 0 = auto fresh entropy seed when temp > 0; pass --seed <N> for reproducibility
        var debug_logits = false;
        var no_think = true;
        var profile_gpu = false;
        var model_pref: ModelPref = if (host_prof.mem_gib <= 18) .iq2 else .gsq;
        var use_spec = host_prof.default_use_spec;
        var mtp_k: usize = 2;
        var use_gpu = (builtin.os.tag == .macos);
        var cache_mb: usize = 0;
        var turbo_mode = false;

        var i: usize = 2;
        while (i < args.len) : (i += 1) {
            const a = args[i];
            if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
                try printUsage(out);
                return 0;
            } else if (std.mem.eql(u8, a, "-m") or std.mem.eql(u8, a, "--model")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                if (!(try resolveModelArg(arena, io, v, &shard_paths))) return 2;
            } else if (std.mem.eql(u8, a, "-p")) {
                prompt = requireArgValue(args, &i, a) orelse return 2;
            } else if (std.mem.eql(u8, a, "-n")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                max_tokens = parseIntFlag(usize, a, v) orelse return 2;
            } else if (std.mem.eql(u8, a, "-c")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                max_ctx = parseIntFlag(usize, a, v) orelse return 2;
                explicit_ctx = true;
            } else if (std.mem.eql(u8, a, "-t")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                n_threads = parseIntFlag(usize, a, v) orelse return 2;
            } else if (std.mem.eql(u8, a, "--temp")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                temp = parseFloatFlag(f32, a, v) orelse return 2;
            } else if (std.mem.eql(u8, a, "--top-k")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                top_k = parseIntFlag(usize, a, v) orelse return 2;
            } else if (std.mem.eql(u8, a, "--top-p")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                top_p = parseFloatFlag(f32, a, v) orelse return 2;
            } else if (std.mem.eql(u8, a, "--seed")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                seed = parseIntFlag(u64, a, v) orelse return 2;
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
            } else if (std.mem.eql(u8, a, "--mtp-k")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                mtp_k = parseIntFlag(usize, a, v) orelse return 2;
                use_spec = (mtp_k > 0);
            } else if (std.mem.eql(u8, a, "--gsq")) {
                model_pref = .gsq;
            } else if (std.mem.eql(u8, a, "--iq2")) {
                model_pref = .iq2;
            } else if (std.mem.eql(u8, a, "--iq4")) {
                model_pref = .iq4;
            } else if (std.mem.eql(u8, a, "--turbo")) {
                turbo_mode = true;
            } else if (std.mem.eql(u8, a, "--cache-mb")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                cache_mb = parseIntFlag(usize, a, v) orelse return 2;
            } else if (std.mem.eql(u8, a, "--cpu")) {
                use_gpu = false;
            } else if (std.mem.eql(u8, a, "--gpu")) {
                use_gpu = true;
            } else if (std.mem.startsWith(u8, a, "-")) {
                return rejectInvalidArg(cmd, a);
            } else {
                if (!(try resolveModelArg(arena, io, a, &shard_paths))) return 2;
            }
        }

        if (shard_paths.items.len == 0) {
            try discoverDefaultShards(arena, io, &shard_paths, model_pref);
        }
        if (shard_paths.items.len == 0) {
            try out.print("No GGUF model found in ./models or ~/.airmind/models.\nRun `airmind setup` to download the recommended model for this Mac (or pass -m/--model <path|name>).\n", .{});
            return 1;
        }

        const t_load_start = Io.Clock.awake.now(io);
        var gguf_model = airmind.gguf.GgufModel.init(gpa);
        defer gguf_model.deinit(io);
        for (shard_paths.items) |sp| try gguf_model.addFile(io, sp);

        const cfg = try airmind.qwen4.Config.fromGguf(&gguf_model);
        var tok = try airmind.tokenizer.Tokenizer.fromGguf(gpa, &gguf_model);
        defer tok.deinit();

        const eff_run_seed: u64 = if (seed != 0) seed else blk_rs: {
            const ns: u64 = @bitCast(@as(i64, @truncate(Io.Clock.awake.now(io).nanoseconds)));
            var z: u64 = ns ^ 0x9e3779b97f4a7c15;
            z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
            z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
            break :blk_rs z ^ (z >> 31);
        };
        var samp = airmind.sampler.Sampler.init(.{
            .temperature = temp,
            .top_k = top_k,
            .top_p = top_p,
            .seed = eff_run_seed,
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
                try formatted_buf.appendSlice(gpa, "</think>\n");
            }
            break :blk formatted_buf.items;
        } else prompt;

        const prompt_ids = try tok.encode(gpa, full_prompt);
        defer gpa.free(prompt_ids);
        if (prompt_ids.len == 0) return error.EmptyPrompt;

        if (builtin.os.tag == .macos and use_gpu) {
            if (!explicit_ctx) max_ctx = singleTurnCapacity(max_ctx, prompt_ids.len, max_tokens, profile_gpu);
            const dflash2_path = if (use_spec) airmind.dflash2.findDefaultModelPath(gpa) else null;
            defer if (dflash2_path) |p| gpa.free(p);
            // Skip loading blk.40 MTP (~305-550 MiB) when DFlash2 is present so 16 GiB Macs never double-pay!
            const enable_mtp = (use_spec and mtp_k > 0 and dflash2_path == null);
            var eng = try airmind.metal.MetalEngine.init(gpa, &gguf_model, cfg, max_ctx, enable_mtp, prompt_ids.len, cache_mb);
            defer eng.deinit();
            if (turbo_mode and eng.exp_cache != null) {
                eng.setTurboMode(true);
            }
            if (eng.exp_cache == null and (enable_mtp or dflash2_path != null)) try eng.initMtpShortlist(&tok);
            if (dflash2_path) |df_path| {
                if (eng.exp_cache == null) {
                    eng.loadDFlash2(io, df_path) catch |err| {
                        std.debug.print("[airmind-dflash2] Failed to load {s}: {s}\n", .{ df_path, @errorName(err) });
                    };
                }
            }
            const load_ms = @as(f64, @floatFromInt(t_load_start.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
            std.debug.print(
                "[airmind-metal] Ready in {d:.1}ms: {d} layers ({d} GDN + {d} QSA), ctx={d}, prompt_tokens={d}\n",
                .{ load_ms, cfg.n_layer, cfg.n_recr_layers, cfg.n_qsa_layers, max_ctx, prompt_ids.len },
            );

            const greedy = (temp <= 0.0);
            const t0 = Io.Clock.awake.now(io);

            // Hardware simdgroup_matrix batched prefill, capped by memory and thermal state.
            // For ultra-short prompts (<= 8 tokens), use FP32 M<=4 forwardBatch.
            var first_next_id: u32 = 0;
            var last_logits: []const f32 = &.{};
            var gpu_prefill_s: f64 = 0.0;
            {
                var p_off: usize = 0;
                while (p_off < prompt_ids.len) {
                    const chunk = eng.nextPrefillChunk(prompt_ids.len - p_off);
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
                    } else if (chunk <= airmind.metal.MAX_BATCH) {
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
                        if (use_spec and eng.hasDFlash2()) eng.commitDFlash2Taps(chunk, p_off);
                    } else {
                        const rem_after = prompt_ids.len - (p_off + chunk);
                        const pr = try eng.forwardPrefillChunkOpt(prompt_ids[p_off .. p_off + chunk], is_last_chunk, rem_after < 2048);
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
                if (eng.exp_cache != null or max_ctx -| eng.pos < 4) {
                    std.debug.print("--profile requires resident weights and four free context slots.\n", .{});
                    return 2;
                }
                var verify_tokens: [4]u32 = @splat(first_next_id);
                if (eng.hasDFlash2()) _ = try eng.draftDFlash2(first_next_id, verify_tokens[1..]);
                const pb4 = try eng.profileBatch4(verify_tokens);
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
                    \\  LM Head ({s})    : {d:6.2} ms
                    \\  PLE Proj (1x)     : {d:6.2} ms
                    \\
                , .{
                    tot1, 1000.0 / tot1,
                    pb1.hc_ms, pb1.gdn_proj_ms, pb1.gdn_rec_ms, pb1.qsa_proj_ms, pb1.qsa_attn_ms,
                    pb1.moe_router_ms, pb1.moe_gate_up_ms, pb1.moe_shexp_ms, pb1.moe_down_ms, @tagName(eng.output.ggml_type), pb1.lm_head_ms, pb1.ple_ms,
                });
                const tot4 = pb4.hc_ms + pb4.gdn_proj_ms + pb4.gdn_rec_ms + pb4.qsa_proj_ms + pb4.qsa_attn_ms +
                    pb4.moe_router_ms + pb4.moe_gate_up_ms + pb4.moe_shexp_ms + pb4.moe_down_ms + pb4.lm_head_ms + pb4.ple_ms;
                std.debug.print(
                    \\[airmind-metal] GPU Speculative Verify (M=4) isolated stages (sum {d:.2} ms):
                    \\  HC Mix (81x)      : {d:6.2} ms
                    \\  GDN Proj (30x)    : {d:6.2} ms
                    \\  GDN Rec+Conv (30x): {d:6.2} ms
                    \\  QSA Proj (10x)    : {d:6.2} ms
                    \\  QSA Attn (10x)    : {d:6.2} ms
                    \\  MoE Router (40x)  : {d:6.2} ms
                    \\  MoE Gate+Up (40x) : {d:6.2} ms
                    \\  MoE ShExp GU (40x): {d:6.2} ms
                    \\  MoE Down+HC (40x) : {d:6.2} ms
                    \\  PLE               : {d:6.2} ms
                    \\  LM Head + Argmax  : {d:6.2} ms
                    \\
                , .{
                    tot4,
                    pb4.hc_ms, pb4.gdn_proj_ms, pb4.gdn_rec_ms, pb4.qsa_proj_ms, pb4.qsa_attn_ms,
                    pb4.moe_router_ms, pb4.moe_gate_up_ms, pb4.moe_shexp_ms, pb4.moe_down_ms, pb4.ple_ms, pb4.lm_head_ms,
                });
                std.debug.print("  MoE distinct layer/expert pairs: {d}/{d} slots ({s})\n", .{
                    pb4.unique_experts, pb4.expert_slots, if (eng.hasDFlash2()) "DFlash2 draft" else "repeated token",
                });
                std.debug.print("  MoE adjacent-token matches: {d}/{d} possible (all formats)\n", .{ pb4.adjacent_matches, pb4.expert_slots / 2 });
                const M_prof = @min(prompt_ids.len, eng.maxPrefillChunk());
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
                    M_prof, tot,
                    @as(f64, @floatFromInt(M_prof)) / (tot / 1000.0),
                    pb.hc_ms, pb.gdn_proj_ms, pb.gdn_rec_ms, pb.qsa_proj_ms, pb.qsa_attn_ms,
                    pb.moe_router_ms, pb.moe_gate_up_ms, pb.moe_shexp_ms, pb.moe_down_ms,
                });
                std.debug.print("  MoE prefill: {d}/{d} rows in experts with >=128 rows, peak {d}; 64-row tiles: {d} full, {d} partial\n", .{
                    pb.hot_rows, pb.expert_slots, pb.max_expert_rows, pb.full_tiles, pb.partial_tiles,
                });
                return 0;
            }

            var gen_count: usize = 0;
            var gpu_dec_s: f64 = 0.0;
            var gpu_draft_s: f64 = 0.0;
            var gpu_verify_s: f64 = 0.0;
            var gpu_rollback_s: f64 = 0.0;
            var spec_cycles: usize = 0;
            var history_cycles: usize = 0;
            var spec_drafted: usize = 0;
            var spec_accepted: usize = 0;
            var tok_bytes: std.ArrayList(u8) = .empty;
            defer tok_bytes.deinit(gpa);

            const t_dec_start = Io.Clock.awake.now(io);
            var cur_tok: u32 = if (greedy) first_next_id else try samp.sample(gpa, last_logits);
            var dflash_al_ema: f32 = 4.5;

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
                var used_dflash = false;
                if (use_spec and eng.hasDFlash2() and max_d >= 2) {
                    const draft = try eng.draftAdaptive(cur_tok, draft_buf[1 .. 1 + max_d], gen_count, dflash_al_ema, greedy);
                    n_draft = draft.count;
                    if (draft.from_history) history_cycles += 1;
                    gpu_draft_s += draft.gpu_seconds;
                    gpu_dec_s += draft.gpu_seconds;
                    used_dflash = true;
                } else if (use_spec and max_d > 0 and (greedy or (mtp_k > 0 and eng.mtp != null))) {
                    // Hybrid strong N-gram (min 3-gram when MTP is active so noisy 2-grams don't preempt blk.40!) + Confidence-gated Adaptive blk.40 MTP (k=1..3)!
                    const min_ng: usize = if (mtp_k > 0 and eng.mtp != null) 3 else 2;
                    const max_mtp_d: usize = @min(max_d, 3);
                    const n_ng = eng.draftNgramMin(cur_tok, draft_buf[1 .. 1 + max_mtp_d], min_ng);
                    if (n_ng >= 2) {
                        n_draft = n_ng;
                        used_ngram = true;
                    } else if (mtp_k > 0 and eng.mtp != null) {
                        const adaptive_max: usize = @min(max_mtp_d, if (mtp_k == 2) 3 else mtp_k);
                        const mr = eng.draftMtpAdaptive(cur_tok, draft_buf[1 .. 1 + adaptive_max], adaptive_max, mtp_k >= 2);
                        gpu_draft_s += mr.gpu_seconds;
                        gpu_dec_s += mr.gpu_seconds;
                        n_draft = mr.n_draft;
                    } else if (greedy and n_ng > 0) {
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
                    var next_after_batch: u32 = 0;
                    if (greedy) {
                        while (n_match < n_draft) : (n_match += 1) {
                            if (br.argmax_ids[n_match] != draft_buf[1 + n_match]) break;
                        }
                        next_after_batch = br.argmax_ids[n_match];
                    } else {
                        // Exact distribution-preserving Leviathan verification on GPU batch logits[0..M]!
                        var rejected = false;
                        while (n_match < n_draft) : (n_match += 1) {
                            const vr = samp.verifyDraftRow(eng.batchLogits(n_match), &.{}, draft_buf[1 + n_match]);
                            if (!vr.accepted) {
                                next_after_batch = vr.token;
                                rejected = true;
                                break;
                            }
                        }
                        if (!rejected) {
                            next_after_batch = samp.sampleRow(eng.batchLogits(n_draft), &.{});
                        }
                    }
                    spec_accepted += n_match;

                    // Keep DFlash2 KV ring / blk.40 MTP KV cache & trunk hidden state synced for next round!
                    const n_consumed = 1 + n_match;
                    if (used_dflash) {
                        eng.commitDFlash2Taps(n_consumed, pre_pos);
                        dflash_al_ema = dflash_al_ema * 0.75 + @as(f32, @floatFromInt(n_consumed)) * 0.25;
                    } else if (used_ngram and eng.mtp != null) {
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

                    cur_tok = next_after_batch;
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
            if (history_cycles > 0) {
                std.debug.print("[airmind-metal] History drafts: {d}/{d} cycles\n", .{ history_cycles, spec_cycles });
            }
            if (eng.exp_cache) |ec| {
                std.debug.print(
                    "[airmind-cache] Expert LRU hits={d}, misses={d} (hit_rate={d:.1}%), NVMe read={d:.1} MiB\n",
                    .{ ec.total_hits, ec.total_misses, ec.hitRatePct(), @as(f64, @floatFromInt(ec.total_bytes_read)) / (1024.0 * 1024.0) },
                );
            }
            return 0;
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
        return 0;
    }

    if (std.mem.eql(u8, cmd, "repl") or std.mem.eql(u8, cmd, "agent") or std.mem.eql(u8, cmd, "serve") or std.mem.eql(u8, cmd, "ui")) {
        const is_ui = std.mem.eql(u8, cmd, "ui");
        const is_serve = std.mem.eql(u8, cmd, "serve") or is_ui;
        const host_prof = HostProfile.detect();
        var model_paths: std.ArrayList([]const u8) = .empty;
        defer model_paths.deinit(arena);
        var system_prompt: ?[]const u8 = null;
        var host: []const u8 = "127.0.0.1";
        var port: u16 = 8080;
        var model_name: []const u8 = "qwen4-35b-a3b";
        var max_tokens: usize = host_prof.default_max_tokens_serve;
        var max_ctx: usize = if (is_ui and host_prof.mem_gib <= 18)
            @min(host_prof.default_ctx, @as(usize, 16384))
        else if (is_serve)
            host_prof.default_ctx
        else
            @max(host_prof.default_ctx, @as(usize, 12288));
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
        var seed: u64 = 0; // 0 = auto fresh entropy seed per turn/restart; pass --seed <N> for reproducibility
        // Consistent smart+fast default across ALL Macs (16G/24G/48G+) in BOTH interactive REPL and HTTP `serve`:
        // Qwen4 native balanced `low` reasoning effort (256-tok budget on <=18 GiB, 384-tok on >=24 GiB) + `blk.40` MTP!
        // Override anytime via `/think`, `--think`, `--no-think`, or HTTP `thinking: {type: "disabled"}`.
        var effort: airmind.server.ReasoningEffort = .low;
        var effort_explicit = false;
        var model_pref: ModelPref = if (host_prof.mem_gib <= 18) .iq2 else .gsq;
        var use_spec = host_prof.default_use_spec;
        var mtp_k: usize = 2;
        var use_gpu = (builtin.os.tag == .macos);
        var do_warmup = true;
        var deep_mode = false;
        var cache_mb: usize = 0;
        // Enable Zero-Amputation Soft-Threshold `--turbo` by default in interactive `repl`/`agent`/`ui` (only activates on 4-bit streaming)
        var turbo_mode = !is_serve or is_ui;
        var agent_mode = !is_serve;
        var yolo_mode = false;
        var thermal_mode: airmind.server.ThermalMode = .auto;
        var resume_latest = false;
        var resume_id: ?[]const u8 = null;
        var headless_prompt: ?[]const u8 = null;
        var max_tool_steps: usize = 40;

        var i: usize = arg_start;
        while (i < args.len) : (i += 1) {
            const a = args[i];
            if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
                try printUsage(out);
                return 0;
            } else if (std.mem.eql(u8, a, "-m") or std.mem.eql(u8, a, "--model")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                if (!(try resolveModelArg(arena, io, v, &model_paths))) return 2;
            } else if (std.mem.eql(u8, a, "--system") or std.mem.eql(u8, a, "-s")) {
                system_prompt = requireArgValue(args, &i, a) orelse return 2;
            } else if (std.mem.eql(u8, a, "--host")) {
                host = requireArgValue(args, &i, a) orelse return 2;
            } else if (std.mem.eql(u8, a, "--port") or std.mem.eql(u8, a, "-P")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                port = parseIntFlag(u16, a, v) orelse return 2;
            } else if (std.mem.eql(u8, a, "--model-name")) {
                model_name = requireArgValue(args, &i, a) orelse return 2;
            } else if (std.mem.eql(u8, a, "-n")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                max_tokens = parseIntFlag(usize, a, v) orelse return 2;
            } else if (std.mem.eql(u8, a, "-c")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                max_ctx = parseIntFlag(usize, a, v) orelse return 2;
            } else if (std.mem.eql(u8, a, "-t")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                n_threads = parseIntFlag(usize, a, v) orelse return 2;
            } else if (std.mem.eql(u8, a, "--temp")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                temp = parseFloatFlag(f32, a, v) orelse return 2;
                temp_explicit = true;
            } else if (std.mem.eql(u8, a, "--top-k")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                top_k = parseIntFlag(usize, a, v) orelse return 2;
            } else if (std.mem.eql(u8, a, "--top-p")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                top_p = parseFloatFlag(f32, a, v) orelse return 2;
            } else if (std.mem.eql(u8, a, "--seed")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                seed = parseIntFlag(u64, a, v) orelse return 2;
            } else if (std.mem.eql(u8, a, "--think")) {
                effort = .high;
                effort_explicit = true;
            } else if (std.mem.eql(u8, a, "--low-think")) {
                effort = .low;
                effort_explicit = true;
            } else if (std.mem.eql(u8, a, "--no-think")) {
                effort = .off;
                effort_explicit = true;
            } else if (std.mem.eql(u8, a, "--spec")) {
                use_spec = true;
            } else if (std.mem.eql(u8, a, "--no-spec")) {
                use_spec = false;
            } else if (std.mem.eql(u8, a, "--mtp-k")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                mtp_k = parseIntFlag(usize, a, v) orelse return 2;
                use_spec = (mtp_k > 0);
            } else if (std.mem.eql(u8, a, "--gsq")) {
                model_pref = .gsq;
            } else if (std.mem.eql(u8, a, "--iq2")) {
                model_pref = .iq2;
            } else if (std.mem.eql(u8, a, "--iq4")) {
                model_pref = .iq4;
            } else if (std.mem.eql(u8, a, "--deep")) {
                deep_mode = true;
            } else if (std.mem.eql(u8, a, "--min-p")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                min_p = parseFloatFlag(f32, a, v) orelse return 2;
                min_p_explicit = true;
            } else if (std.mem.eql(u8, a, "--repeat-penalty")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                repeat_penalty = parseFloatFlag(f32, a, v) orelse return 2;
                repeat_explicit = true;
            } else if (std.mem.eql(u8, a, "--presence-penalty")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                presence_penalty = parseFloatFlag(f32, a, v) orelse return 2;
            } else if (std.mem.eql(u8, a, "--think-budget")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                think_budget = parseIntFlag(usize, a, v) orelse return 2;
                if (!effort_explicit and effort == .off) effort = .low;
            } else if (std.mem.eql(u8, a, "--turbo")) {
                turbo_mode = true;
            } else if (std.mem.eql(u8, a, "--no-turbo")) {
                turbo_mode = false;
            } else if (std.mem.eql(u8, a, "--max-power")) {
                thermal_mode = .max;
            } else if (std.mem.eql(u8, a, "--agent")) {
                agent_mode = true;
            } else if (std.mem.eql(u8, a, "--no-agent")) {
                agent_mode = false;
            } else if (std.mem.eql(u8, a, "--yolo")) {
                yolo_mode = true;
            } else if (std.mem.eql(u8, a, "--continue")) {
                resume_latest = true;
            } else if (std.mem.eql(u8, a, "--resume")) {
                if (i + 1 < args.len and !std.mem.startsWith(u8, args[i + 1], "-")) {
                    i += 1;
                    resume_id = args[i];
                } else {
                    resume_latest = true;
                }
            } else if (std.mem.eql(u8, a, "-p") or std.mem.eql(u8, a, "--prompt")) {
                headless_prompt = requireArgValue(args, &i, a) orelse return 2;
            } else if (std.mem.eql(u8, a, "--max-steps")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                max_tool_steps = @max(@as(usize, 1), parseIntFlag(usize, a, v) orelse return 2);
            } else if (std.mem.eql(u8, a, "--no-warmup")) {
                do_warmup = false;
            } else if (std.mem.eql(u8, a, "--cache-mb")) {
                const v = requireArgValue(args, &i, a) orelse return 2;
                cache_mb = parseIntFlag(usize, a, v) orelse return 2;
            } else if (std.mem.eql(u8, a, "--cpu")) {
                use_gpu = false;
            } else if (std.mem.eql(u8, a, "--gpu")) {
                use_gpu = true;
            } else {
                return rejectInvalidArg(cmd, a);
            }
        }
        if (model_paths.items.len == 0) {
            try discoverDefaultShards(arena, io, &model_paths, model_pref);
        }
        if (model_paths.items.len == 0) {
            const global_dir = (try resolveGlobalModelsDir(arena)) orelse "models";
            const rec_label: []const u8 = switch (model_pref) {
                .iq2 => "UD-IQ2_XXS (2-bit, ~21 GiB) + vision mmproj + DFlash2",
                .iq4 => "UD-IQ4_XS (4-bit, ~30 GiB) + vision mmproj + DFlash2",
                .gsq => "GSQ-RCO-IQ3_XXS (3.25 bpw, 14.3 GiB GPU / ~37 GB disk) + vision mmproj + DFlash2",
            };
            if (builtin.os.tag != .windows and std.c.isatty(0) != 0) {
                try out.print(
                    "No Qwen4-35B-A3B model shards found in ./models or {s}.\n" ++
                        "Detected {d} GiB RAM ({s}) -> recommended model: {s}\n" ++
                        "Download it now into {s}? [Y/n]: ",
                    .{ global_dir, host_prof.mem_gib, host_prof.chipName(), rec_label, global_dir },
                );
                try out.flush();
                var in_buf: [64]u8 = undefined;
                var in_r: Io.File.Reader = .init(.stdin(), io, &in_buf);
                const r = &in_r.interface;
                var first_b: u8 = '\n';
                while (true) {
                    const b = r.takeByte() catch break;
                    if (b == '\n') break;
                    if (first_b == '\n' and b != ' ' and b != '\t' and b != '\r') first_b = b;
                }
                if (first_b == '\n' or first_b == 'y' or first_b == 'Y') {
                    try runBuiltinSetup(arena, io, out, host_prof, "auto", false, null);
                    try discoverDefaultShards(arena, io, &model_paths, model_pref);
                }
            }
            if (model_paths.items.len == 0) {
                try out.print(
                    "No GGUF model found under ./models or {s}.\n" ++
                        "Run `airmind setup` to automatically download {s} for this Mac (or pass -m/--model <path|name>).\n",
                    .{ global_dir, rec_label },
                );
                return 1;
            }
        }

        const is_iq2_model = std.mem.indexOf(u8, model_paths.items[0], "IQ2") != null or
            std.mem.indexOf(u8, model_paths.items[0], "iq2") != null;
        // Model-tuned sampling defaults (for both `--spec` and `--no-spec`, since blk.40 MTP & N-gram
        // both use exact distribution-preserving Leviathan verification under temp > 0!):
        // - 4-bit (IQ4 on 24GB/48GB+): lively & intelligent Qwen4 sweet spot (`temp=0.60, min_p=0.05, repeat_penalty=1.02`)
        // - 2-bit (IQ2 on 16GB): tighter anti-noise guard (`temp=0.45, min_p=0.05, repeat_penalty=1.05`)
        if (!min_p_explicit) min_p = 0.05;
        if (!repeat_explicit) repeat_penalty = if (is_iq2_model) 1.05 else 1.02;
        if (!temp_explicit) temp = if (is_iq2_model) 0.45 else 0.60;
        if (effort == .low and think_budget == 0) {
            think_budget = if (host_prof.mem_gib <= 18) 256 else 384;
        }
        if (deep_mode) {
            effort = .high;
            if (think_budget == 0) think_budget = 512;
            if (!temp_explicit) temp = 0.60;
            if (!min_p_explicit) min_p = 0.05;
            if (!repeat_explicit) repeat_penalty = if (is_iq2_model) 1.05 else 1.02;
        }

        const t_boot0 = Io.Clock.awake.now(io);
        const th_err = airmind.agent.Theme.detect(2);
        const first_model_base = std.fs.path.basename(model_paths.items[0]);
        std.debug.print(
            "{s}╭─ AirMind {s} ────────────────────────────────────────────────────{s}\n" ++
                "{s}│{s} {s}System :{s} {s} | {d} cores ({d}P + {d}E) | {d} GiB Unified RAM | macOS {s} ({s})\n" ++
                "{s}│{s} {s}Model  :{s} {s} ({d} shard{s})\n",
            .{
                th_err.cyan_b,
                if (is_ui) "Web UI" else if (is_serve) "OpenAI Server" else if (agent_mode) "Local Coding Agent" else "Interactive REPL",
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
            "{s}│{s} {s}Engine :{s} {s} | ctx={d} | think={s} | temp={d:.2} | min_p={d:.2}\n" ++
                "{s}╰──────────────────────────────────────────────────────────────────{s}\n",
            .{
                th_err.cyan, th_err.reset, th_err.dim, th_err.reset,
                if (use_gpu) "Metal GPU" else "CPU",
                max_ctx,
                effort.label(),
                temp,
                min_p,
                th_err.cyan_b, th_err.reset,
            },
        );

        var boot_spin = BootSpinner{ .io = io, .t0 = t_boot0 };
        boot_spin.start();
        errdefer boot_spin.stop();

        var gguf_model = airmind.gguf.GgufModel.init(gpa);
        defer gguf_model.deinit(io);
        for (model_paths.items) |mp| try gguf_model.addFile(io, mp);

        const cfg = try airmind.qwen4.Config.fromGguf(&gguf_model);
        var tok = try airmind.tokenizer.Tokenizer.fromGguf(gpa, &gguf_model);
        defer tok.deinit();

        const has_dflash2_file = if (use_spec and builtin.os.tag == .macos) blk: {
            if (airmind.dflash2.findDefaultModelPath(gpa)) |p| {
                gpa.free(p);
                break :blk true;
            }
            break :blk false;
        } else false;
        // Skip loading blk.40 MTP (~305-550 MiB) when DFlash2 is present so 16 GiB Macs never double-pay!
        const enable_mtp = (use_spec and mtp_k > 0 and !has_dflash2_file);
        boot_spin.setPhase(1);
        var session = try airmind.server.Session.init(gpa, &gguf_model, &tok, cfg, max_ctx, use_gpu, n_threads, enable_mtp, cache_mb, turbo_mode);
        defer session.deinit();
        if (use_spec and has_dflash2_file) session.tryLoadDFlash2(io);

        // When constrained memory forces NVMe streaming mode (15-18 tok/s), disable <think> in interactive REPL/UI by default
        // unless the user explicitly passed `--think` / `--low-think` / `--deep` / `--think-budget`.
        if ((!is_serve or is_ui) and !effort_explicit and session.isStreamingMode()) {
            effort = .off;
            think_budget = 0;
        }

        if (do_warmup) {
            boot_spin.setPhase(2);
            try session.warmup();
        }
        boot_spin.stop();
        const boot_ms = @as(f64, @floatFromInt(t_boot0.durationTo(Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
        const spec_label: []const u8 = if (session.hasDFlash2()) "dflash2" else if (enable_mtp) "mtp" else "off";
        std.debug.print(
            "[airmind] Host: {d} GiB RAM, {d} P-cores | auto-config: ctx={d}, max_tokens={d}, spec={s}, think={s}{s}, shards={d}\n" ++
                "[airmind] Resident engine ready in {d:.1}ms (warmed={any}, ctx={d}, mtp={any}, dflash2={any})\n",
            .{
                host_prof.mem_gib, host_prof.p_cores, max_ctx, max_tokens,
                spec_label, effort.label(),
                if ((!is_serve or is_ui) and !effort_explicit and session.isStreamingMode()) " (streaming)" else "",
                model_paths.items.len,
                boot_ms, do_warmup, max_ctx, enable_mtp, session.hasDFlash2(),
            },
        );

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
            .thermal_mode = thermal_mode,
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
            // `airmind ui` is a single-user notebook with a compact ~1.2K system prompt (restored from
            // L1 disk cache in ~30ms), so skipping in-RAM `prompt_snap`/`saved_snap` saves 200-600 MiB
            // and per-turn memcpy latency on ALL Macs (and prevents mmap weight eviction on 16 GiB Air).
            // Keep in-RAM snapshots enabled for `airmind serve` where Claude Code sends interleaved
            // background helper requests against 10K-100K+ conversations.
            // Enable 8-slot multi-agent / multi-tab LRU KV/GDN snapshot pool in `serve` AND in `ui` on >=24 GiB Macs!
            // Keeps 16 GiB Air lean in `ui` while allowing instant multi-tab concurrency on 24G-128G Macs.
            session.enable_snapshots = (!is_ui) or (host_prof.mem_gib >= 24);
            session.model_fp = model_fp;
            var serve_params = params;
            if (effort == .low and serve_params.think_budget == 0) {
                serve_params.think_budget = 384;
            }
            try airmind.server.runServeWithOptions(gpa, io, &session, host, port, serve_params, effort == .off, model_name, is_ui);
        } else {
            try airmind.server.runReplWithOpts(gpa, io, &session, out, params, effort, system_prompt, agent_mode, yolo_mode, model_fp, .{
                .resume_latest = resume_latest,
                .resume_id = resume_id,
                .headless_prompt = headless_prompt,
                .max_tool_steps = max_tool_steps,
            });
        }
        return 0;
    }

    std.debug.print("Error: unknown command '{s}'.\n", .{cmd});
    try printUsage(out);
    return 2;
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
        \\AirMind {s} - From-scratch Zig + Metal GPU inference engine for Qwen4-35B-A3B
        \\
        \\Usage (auto-detects Apple Silicon RAM/P-cores and ./models or ~/.airmind/models shards):
        \\  airmind [options]                     Launch built-in local coding agent directly (default!)
        \\  airmind -p "<task>" [--yolo]          Headless single-shot coding agent (progress on stderr, clean answer on stdout)
        \\  airmind --continue / --resume [id]    Resume the last (or named) saved session for the current workspace
        \\  airmind setup [--gsq|--iq2|--iq4|--dry-run] Download optimal Qwen4-35B-A3B shards for this Mac into ~/.airmind/models
        \\  airmind agent / repl [options]        Same as bare `airmind` (interactive agent REPL)
        \\  airmind ui    [--port 8080] [options] Launch local Web UI in browser (zero-dep embedded HTML + Agent)
        \\  airmind serve [--port 8080] [options] OpenAI & Anthropic (/v1/messages) HTTP server + Web UI on /
        \\  airmind chat  -p "<message>" [options] Single-turn chat
        \\  airmind run   -p "<prompt>"  [options] Raw text completion
        \\  airmind inspect <shard1.gguf> [shard2.gguf ...]
        \\  airmind tokenize <shard1.gguf> <text>
        \\  airmind --version
        \\
        \\Common options (optional — sensible defaults chosen automatically for this machine):
        \\  -m, --model <path|name> Model .gguf shard, directory path, or subdir under ./models or ~/.airmind/models (repeatable)
        \\  -c <ctx>          Context window (auto: 24K on 16 GiB, 64K on 24-32 GiB, 128K on 36 GiB, 256K on >=40 GiB; Q8_0 KV)
        \\  -n <tokens>       Max tokens per turn (auto: 8192 on <=32 GiB, 16384 on >=36 GiB in repl/serve)
        \\  --gsq / --iq4 / --iq2 Select GSQ-RCO-IQ3_XXS (default >=24 GiB), Unsloth UD-IQ4_XS, or UD-IQ2_XXS (default <=18 GiB)
        \\  --low-think       Balanced Qwen4 low-effort thinking (default on all Macs: 256-tok 16G / 384-tok >=24G)
        \\  --think/--no-think Toggle full Qwen4 <think> reasoning on/off
        \\  --deep            Enable 512-token bounded high-effort <think> reasoning mode
        \\  --agent/--no-agent Toggle built-in agent tools in repl (default: on in repl/agent)
        \\  --yolo            Auto-approve mutating tools (write_file/edit_file/run_shell) in repl / -p mode
        \\  -p, --prompt <S>  Run one headless agent turn and print only the final answer to stdout
        \\  --continue        Resume the latest saved session in this workspace (~/.airmind/sessions/)
        \\  --resume [id]     Resume a specific session ID (or latest if omitted)
        \\  --max-steps <N>   Max tool-calling steps per turn (default: 40)
        \\  --think-budget <N> Cap <think> reasoning tokens before cleanly closing </think>
        \\  --min-p <f>       Min-P sampling noise filter (auto: 0.05)
        \\  --repeat-penalty <f> Sliding-window repetition penalty (auto: 1.05 on IQ2, 1.02 on IQ4)
        \\  --spec/--no-spec  Toggle blk.40 MTP speculative decoding (default: on)
        \\  --temp <f>        Sampling temperature (auto: 0.45 on IQ2, 0.60 on IQ4 in repl/serve)
        \\  --cache-mb <MiB>  Override GPU Expert LRU cache budget (auto-enabled for 4-bit models > RAM)
        \\  --turbo/--no-turbo Zero-Amputation soft-threshold 4-bit mode (default: on in repl/agent)
        \\  --max-power       Disable adaptive thermal pacing (default: auto paces gently only when warm/hot)
        \\  --gpu / --cpu     Select Metal GPU (default on macOS) or pure-Zig CPU backend
        \\
    , .{AIRMIND_VERSION});
}

test "single-turn capacity includes the prompt, output and profiling budget without exceeding the host limit" {
    try std.testing.expectEqual(256, singleTurnCapacity(262144, 39, 200, false));
    try std.testing.expectEqual(512, singleTurnCapacity(262144, 253, 1, true));
    try std.testing.expectEqual(256, singleTurnCapacity(262144, 252, 4, false));
    try std.testing.expectEqual(4096, singleTurnCapacity(4096, 4090, 100, false));
    try std.testing.expectEqual(24576, singleTurnCapacity(24576, 39, std.math.maxInt(usize), false));
}

test "collectShardsFromDir sorts .gguf files, skips auxiliary mmproj/dflash2, and rejects incomplete .aria2 directories" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Populate with auxiliary GGUFs first -> must report empty!
    const f_mm = try tmp.dir.createFile(io, "mmproj-F16.gguf", .{});
    f_mm.close(io);
    const f_df = try tmp.dir.createFile(io, "Qwen4-35B-A3B-DFlash2-Q8_0.gguf", .{});
    f_df.close(io);
    const readme = try tmp.dir.createFile(io, "README.md", .{});
    readme.close(io);

    const dir_path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer alloc.free(dir_path);

    var arena_impl = std.heap.ArenaAllocator.init(alloc);
    defer arena_impl.deinit();
    const arena = arena_impl.allocator();

    var paths: std.ArrayList([]const u8) = .empty;
    const res0 = try collectShardsFromDir(arena, io, dir_path, &paths);
    try std.testing.expectEqual(DirScanResult.empty, res0);
    try std.testing.expectEqual(@as(usize, 0), paths.items.len);

    // Add out-of-order model shards -> must sort shards and ignore auxiliary GGUFs
    const f2 = try tmp.dir.createFile(io, "model-00002-of-00002.gguf", .{});
    f2.close(io);
    const f1 = try tmp.dir.createFile(io, "model-00001-of-00002.gguf", .{});
    f1.close(io);

    const res = try collectShardsFromDir(arena, io, dir_path, &paths);
    try std.testing.expectEqual(DirScanResult.ok, res);
    try std.testing.expectEqual(@as(usize, 2), paths.items.len);
    try std.testing.expect(std.mem.endsWith(u8, paths.items[0], "model-00001-of-00002.gguf"));
    try std.testing.expect(std.mem.endsWith(u8, paths.items[1], "model-00002-of-00002.gguf"));

    // Adding an .aria2 marker should mark directory as incomplete
    const partial = try tmp.dir.createFile(io, "model-00002-of-00002.gguf.aria2", .{});
    partial.close(io);
    paths.clearRetainingCapacity();
    const res2 = try collectShardsFromDir(arena, io, dir_path, &paths);
    try std.testing.expectEqual(DirScanResult.incomplete, res2);
}
