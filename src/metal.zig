// Adapted from zfold/src/metal.zig (N283T/zfold).
//! Self-contained Apple Metal compute layer via Objective-C runtime (`dlopen` +
//! `objc_msgSend`). Requires no Xcode SDK, no `metal` CLI tool, and no extra
//! link flags beyond libSystem: MSL shaders are compiled from source at runtime
//! via `newLibraryWithSource:options:error:`.
//!
//! On non-Apple-silicon targets, `enabled` is `false` at comptime and all
//! operations cleanly fall back to CPU.

const std = @import("std");
const builtin = @import("builtin");

pub const enabled = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;

pub const nma_shader_source: [:0]const u8 = @embedFile("shaders/nma.metal");

/// Execution device selection for `--device auto|cuda|metal|cpu`.
pub const DeviceKind = enum {
    auto,
    metal,
    cuda,
    cpu,

    pub fn parse(s: []const u8) ?DeviceKind {
        if (std.ascii.eqlIgnoreCase(s, "auto")) return .auto;
        if (std.ascii.eqlIgnoreCase(s, "metal")) return .metal;
        if (std.ascii.eqlIgnoreCase(s, "cuda")) return .cuda;
        if (std.ascii.eqlIgnoreCase(s, "gpu")) return if (enabled) .metal else .cuda;
        if (std.ascii.eqlIgnoreCase(s, "cpu")) return .cpu;
        return null;
    }

    pub fn name(self: DeviceKind) []const u8 {
        return switch (self) {
            .auto => "auto",
            .metal => "metal",
            .cuda => "cuda",
            .cpu => "cpu",
        };
    }
};

/// Crossover thresholds used by `--device auto`.
/// Calibrated honestly from isolated + end-to-end benchmarks on Apple M5 Ultra
/// (one-time Metal init + MSL compile: 71.6 ms; see README.md):
/// - Hessian build (`pfanm_hessian` + FP32->FP64 widen for CPU `eigh`): Metal
///   beats CPU above ~800 nodes (574: 0.76x, 1000: 1.16x, 1200: 1.38x).
///   GPU-only FP32 `pfanm_hessian` already beats CPU at N>=256 (5.7x at N=1500).
/// - Dense symmetric matvec (`dense_symv`, persistent buffer): Metal beats CPU
///   at dim >= 768 (N=256: 1.19x, N=574: 6.05x, N=1200: 22.5x, N=1500: 24.4x).
/// - CSR SpMV (`csr_spmv` / `csr_spmv_simd`, persistent buffer): Metal beats
///   CPU above ~500k nonzeros (291k: 0.52x, 675k: 1.32x, 886k: 1.48x). Sparse
///   GNM stays on CPU because per-iteration dispatch latency dominates.
/// - DCCM accumulation (`dccm_accum`): Metal beats CPU when k * N^2 >= 1.5e6
///   (N=256,k=20: 0.95x; N=574,k=20: 2.55x; N=1500,k=100: 17.8x).
pub const auto_hessian_min_nodes: usize = 800;
pub const auto_symv_min_dim: usize = 768;
pub const auto_spmv_min_nnz: usize = 500_000;
pub const auto_dccm_min_work: usize = 1_500_000;

pub const Error = error{
    MetalUnavailable,
    ShaderCompileFailed,
    PipelineFailed,
    GpuOutOfMemory,
    GpuCommandFailed,
};

pub const Diag = struct {
    buf: [512]u8 = undefined,
    len: usize = 0,

    pub fn set(self: *Diag, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.buf, fmt, args) catch self.buf[0..];
        self.len = s.len;
    }

    pub fn message(self: *const Diag) []const u8 {
        return self.buf[0..self.len];
    }
};

pub const Size = extern struct {
    width: usize,
    height: usize = 1,
    depth: usize = 1,
};

pub const Id = *anyopaque;
pub const Sel = *anyopaque;

const Runtime = struct {
    msg_send: *const anyopaque,
    sel_register: *const fn ([*:0]const u8) callconv(.c) ?Sel,
    get_class: *const fn ([*:0]const u8) callconv(.c) ?Id,
    pool_push: *const fn () callconv(.c) ?*anyopaque,
    pool_pop: *const fn (?*anyopaque) callconv(.c) void,
    create_device: *const fn () callconv(.c) ?Id,
};

var runtime: ?Runtime = null;
var runtime_once: std.atomic.Value(u8) = .init(0);

fn load() ?*const Runtime {
    if (comptime !enabled) return null;
    switch (runtime_once.load(.acquire)) {
        1 => return null,
        2 => return &runtime.?,
        else => {},
    }
    runtime = loadNow();
    runtime_once.store(if (runtime == null) 1 else 2, .release);
    return if (runtime) |*r| r else null;
}

fn loadNow() ?Runtime {
    if (comptime !enabled) return null;
    const objc = std.c.dlopen("/usr/lib/libobjc.A.dylib", .{ .LAZY = true }) orelse return null;
    _ = std.c.dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", .{ .LAZY = true }) orelse return null;
    const mtl = std.c.dlopen("/System/Library/Frameworks/Metal.framework/Metal", .{ .LAZY = true }) orelse return null;
    return .{
        .msg_send = std.c.dlsym(objc, "objc_msgSend") orelse return null,
        .sel_register = @ptrCast(@alignCast(std.c.dlsym(objc, "sel_registerName") orelse return null)),
        .get_class = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_getClass") orelse return null)),
        .pool_push = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_autoreleasePoolPush") orelse return null)),
        .pool_pop = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_autoreleasePoolPop") orelse return null)),
        .create_device = @ptrCast(@alignCast(std.c.dlsym(mtl, "MTLCreateSystemDefaultDevice") orelse return null)),
    };
}

fn rt() *const Runtime {
    return &runtime.?;
}

pub inline fn send(comptime F: type) *const F {
    return @ptrCast(@alignCast(rt().msg_send));
}

pub fn sel(comptime name: [:0]const u8) Sel {
    const S = struct {
        const key = name;
        var cached: std.atomic.Value(?Sel) = .init(null);
    };
    comptime std.debug.assert(S.key.ptr == name.ptr);
    if (S.cached.load(.monotonic)) |s| return s;
    const s = rt().sel_register(name.ptr).?;
    S.cached.store(s, .monotonic);
    return s;
}

pub fn class(comptime name: [:0]const u8) ?Id {
    return rt().get_class(name.ptr);
}

pub fn release(obj: Id) void {
    if (comptime !enabled) return;
    send(fn (Id, Sel) callconv(.c) void)(obj, sel("release"));
}

fn nsText(s: ?Id) []const u8 {
    if (comptime !enabled) return "";
    const obj = s orelse return "";
    const p = send(fn (Id, Sel) callconv(.c) ?[*:0]const u8)(obj, sel("UTF8String")) orelse return "";
    return std.mem.span(p);
}

fn nsString(text: [*:0]const u8) ?Id {
    if (comptime !enabled) return null;
    const cls = class("NSString") orelse return null;
    return send(fn (Id, Sel, [*:0]const u8) callconv(.c) ?Id)(cls, sel("stringWithUTF8String:"), text);
}

fn errorText(err: ?Id) []const u8 {
    if (comptime !enabled) return "";
    const e = err orelse return "no error object";
    return nsText(send(fn (Id, Sel) callconv(.c) ?Id)(e, sel("localizedDescription")));
}

pub const AutoreleasePool = struct {
    token: ?*anyopaque,

    pub fn push() AutoreleasePool {
        if (comptime !enabled) return .{ .token = null };
        if (runtime_once.load(.acquire) != 2) return .{ .token = null };
        return .{ .token = rt().pool_push() };
    }

    pub fn pop(self: AutoreleasePool) void {
        if (comptime !enabled) return;
        if (self.token) |tok| rt().pool_pop(tok);
    }
};

pub const Buffer = struct {
    obj: ?Id = null,
    ptr: [*]u8,
    len: usize,
    base_off: usize = 0,
    is_sub: bool = false,

    pub fn deinit(self: Buffer) void {
        if (self.is_sub) return;
        if (self.obj) |o| {
            if (comptime enabled) release(o);
        }
    }

    pub fn slice(self: Buffer, comptime T: type) []T {
        const p: [*]T = @ptrCast(@alignCast(self.ptr + self.base_off));
        return p[0 .. self.len / @sizeOf(T)];
    }

    pub fn bytes(self: Buffer) []u8 {
        return (self.ptr + self.base_off)[0..self.len];
    }
};

pub const Pipeline = struct {
    obj: ?Id = null,
    max_threads: usize = 0,
    simd_width: usize = 0,

    pub fn deinit(self: Pipeline) void {
        if (self.obj) |o| {
            if (comptime enabled) release(o);
        }
    }
};

pub const Device = struct {
    obj: ?Id = null,
    queue: ?Id = null,
    library: ?Id = null,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,
    max_buffer: usize = 0,
    working_set: usize = 0,

    pub fn open(source: [:0]const u8, diag: *Diag) Error!Device {
        if (comptime !enabled) {
            diag.set("Metal requires Apple silicon macOS (aarch64-macos)", .{});
            return error.MetalUnavailable;
        }
        if (load() == null) {
            diag.set("cannot load Metal.framework or libobjc", .{});
            return error.MetalUnavailable;
        }
        const pool = AutoreleasePool.push();
        defer pool.pop();

        const dev = rt().create_device() orelse {
            diag.set("MTLCreateSystemDefaultDevice returned nil", .{});
            return error.MetalUnavailable;
        };
        errdefer release(dev);

        var self: Device = .{
            .obj = dev,
            .max_buffer = send(fn (Id, Sel) callconv(.c) usize)(dev, sel("maxBufferLength")),
            .working_set = @intCast(send(fn (Id, Sel) callconv(.c) u64)(dev, sel("recommendedMaxWorkingSetSize"))),
        };
        const dev_name = nsText(send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("name")));
        self.name_len = @min(dev_name.len, self.name_buf.len);
        @memcpy(self.name_buf[0..self.name_len], dev_name[0..self.name_len]);

        const queue = send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("newCommandQueue")) orelse {
            diag.set("cannot create Metal command queue", .{});
            return error.MetalUnavailable;
        };
        self.queue = queue;
        errdefer release(queue);

        const opts_cls = class("MTLCompileOptions") orelse return error.MetalUnavailable;
        const opts = send(fn (Id, Sel) callconv(.c) ?Id)(send(fn (Id, Sel) callconv(.c) ?Id)(opts_cls, sel("alloc")).?, sel("init")) orelse return error.MetalUnavailable;
        defer release(opts);
        // Disable fast-math so divisions, sqrt, and Kahan reductions remain IEEE FP32.
        send(fn (Id, Sel, bool) callconv(.c) void)(opts, sel("setFastMathEnabled:"), false);

        const src = nsString(source.ptr) orelse {
            diag.set("cannot construct NSString for shader source", .{});
            return error.ShaderCompileFailed;
        };
        var err: ?Id = null;
        self.library = send(fn (Id, Sel, Id, Id, *?Id) callconv(.c) ?Id)(dev, sel("newLibraryWithSource:options:error:"), src, opts, &err) orelse {
            diag.set("Metal shader compile failed: {s}", .{errorText(err)});
            return error.ShaderCompileFailed;
        };
        return self;
    }

    pub fn deinit(self: *Device) void {
        if (comptime !enabled) return;
        if (self.library) |lib| release(lib);
        if (self.queue) |q| release(q);
        if (self.obj) |o| release(o);
        self.* = undefined;
    }

    pub fn name(self: *const Device) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn pipeline(self: *Device, comptime kernel: [:0]const u8, diag: *Diag) Error!Pipeline {
        if (comptime !enabled) return error.MetalUnavailable;
        const pool = AutoreleasePool.push();
        defer pool.pop();
        const fname = nsString(kernel.ptr) orelse return error.PipelineFailed;
        const func = send(fn (Id, Sel, Id) callconv(.c) ?Id)(self.library.?, sel("newFunctionWithName:"), fname) orelse {
            diag.set("Metal kernel '{s}' not found", .{kernel});
            return error.PipelineFailed;
        };
        defer release(func);
        var err: ?Id = null;
        const p = send(fn (Id, Sel, Id, *?Id) callconv(.c) ?Id)(self.obj.?, sel("newComputePipelineStateWithFunction:error:"), func, &err) orelse {
            diag.set("cannot create pipeline '{s}': {s}", .{ kernel, errorText(err) });
            return error.PipelineFailed;
        };
        return .{
            .obj = p,
            .max_threads = send(fn (Id, Sel) callconv(.c) usize)(p, sel("maxTotalThreadsPerThreadgroup")),
            .simd_width = send(fn (Id, Sel) callconv(.c) usize)(p, sel("threadExecutionWidth")),
        };
    }

    pub fn bufferUninit(self: *Device, len: usize, diag: *Diag) Error!Buffer {
        if (comptime !enabled) return error.MetalUnavailable;
        const n = @max(len, 16);
        if (n > self.max_buffer) {
            diag.set("buffer of {d} bytes exceeds maxBufferLength ({d})", .{ n, self.max_buffer });
            return error.GpuOutOfMemory;
        }
        // MTLResourceStorageModeShared = 0 (CPU+GPU unified memory).
        const obj = send(fn (Id, Sel, usize, usize) callconv(.c) ?Id)(self.obj.?, sel("newBufferWithLength:options:"), n, 0) orelse {
            diag.set("cannot allocate Metal buffer of {d} bytes", .{n});
            return error.GpuOutOfMemory;
        };
        const p = send(fn (Id, Sel) callconv(.c) ?[*]u8)(obj, sel("contents")) orelse {
            release(obj);
            return error.GpuOutOfMemory;
        };
        return .{ .obj = obj, .ptr = p, .len = n };
    }

    pub fn buffer(self: *Device, len: usize, diag: *Diag) Error!Buffer {
        const b = try self.bufferUninit(len, diag);
        @memset(b.ptr[0..b.len], 0);
        return b;
    }

    pub fn commandBuffer(self: *Device, diag: *Diag) Error!CommandBuffer {
        if (comptime !enabled) return error.MetalUnavailable;
        const cb = send(fn (Id, Sel) callconv(.c) ?Id)(self.queue.?, sel("commandBufferWithUnretainedReferences")) orelse {
            diag.set("cannot create Metal command buffer", .{});
            return error.GpuCommandFailed;
        };
        return .{ .obj = cb };
    }
};

pub const CommandBuffer = struct {
    obj: ?Id = null,

    pub const Status = enum(usize) { not_enqueued = 0, enqueued = 1, committed = 2, scheduled = 3, completed = 4, @"error" = 5, _ };

    pub fn encoder(self: CommandBuffer, diag: *Diag) Error!Encoder {
        const o = self.obj orelse return .{ .obj = null };
        if (comptime !enabled) return .{ .obj = null };
        const e = send(fn (Id, Sel) callconv(.c) ?Id)(o, sel("computeCommandEncoder")) orelse {
            diag.set("cannot create Metal compute encoder", .{});
            return error.GpuCommandFailed;
        };
        return .{ .obj = e };
    }

    pub fn commit(self: CommandBuffer) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel) callconv(.c) void)(o, sel("commit"));
    }

    pub fn status(self: CommandBuffer) Status {
        const o = self.obj orelse return .completed;
        if (comptime !enabled) return .completed;
        return @fromBackingInt(@intCast(send(fn (Id, Sel) callconv(.c) usize)(o, sel("status"))));
    }

    pub fn wait(self: CommandBuffer, diag: *Diag) Error!void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel) callconv(.c) void)(o, sel("waitUntilCompleted"));
        const st = self.status();
        if (st == .completed) return;
        const err = send(fn (Id, Sel) callconv(.c) ?Id)(o, sel("error"));
        const code: isize = if (err) |e| send(fn (Id, Sel) callconv(.c) isize)(e, sel("code")) else 0;
        diag.set("Metal command buffer failed (status {d}, code {d}: {s})", .{ @backingInt(st), code, errorText(err) });
        return error.GpuCommandFailed;
    }
};

pub const Encoder = struct {
    obj: ?Id = null,

    pub fn setPipeline(self: *const Encoder, p: Pipeline) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel, Id) callconv(.c) void)(o, sel("setComputePipelineState:"), p.obj.?);
    }

    pub fn setBuffer(self: *const Encoder, b: Buffer, offset: usize, index: usize) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        std.debug.assert(offset <= b.len);
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(o, sel("setBuffer:offset:atIndex:"), b.obj.?, b.base_off + offset, index);
    }

    pub fn setBytes(self: *const Encoder, raw: []const u8, index: usize) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        std.debug.assert(raw.len <= 4096);
        send(fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void)(o, sel("setBytes:length:atIndex:"), raw.ptr, raw.len, index);
    }

    pub fn setValue(self: *const Encoder, val: anytype, index: usize) void {
        self.setBytes(std.mem.asBytes(&val), index);
    }

    pub fn dispatchGroups(self: *const Encoder, groups: Size, threads: Size) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel, Size, Size) callconv(.c) void)(o, sel("dispatchThreadgroups:threadsPerThreadgroup:"), groups, threads);
    }

    pub fn dispatchThreads(self: *const Encoder, n: Size, threads: Size) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel, Size, Size) callconv(.c) void)(o, sel("dispatchThreads:threadsPerThreadgroup:"), n, threads);
    }

    pub fn end(self: *const Encoder) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel) callconv(.c) void)(o, sel("endEncoding"));
    }
};

// ============================================================================
// High-Level NMA Metal Compute Context
// ============================================================================

const HessianParams = extern struct {
    n: u32,
    cutoff_sq: f32,
    gamma: f32,
    pfanm: u32,
};

const SymvParams = extern struct {
    dim: u32,
    sigma: f32,
};

const SpMvParams = extern struct {
    n: u32,
    sigma: f32,
};

const DccmParams = extern struct {
    n: u32,
    k: u32,
    dof: u32,
    dim: u32,
};

/// Persistent Metal context holding the compiled `nma.metal` library and
/// compute pipelines so repeated dispatches (e.g. Lanczos/PCG or `overlap`)
/// avoid recompiling shaders.
pub const NmaContext = struct {
    dev: Device,
    p_hessian: Pipeline,
    p_hessian_diag: Pipeline,
    p_dense_symv: Pipeline,
    p_csr_spmv: Pipeline,
    p_csr_spmv_simd: Pipeline,
    p_dccm_accum: Pipeline,

    pub fn init(diag: *Diag) Error!NmaContext {
        var dev = try Device.open(nma_shader_source, diag);
        errdefer dev.deinit();

        const p_hessian = try dev.pipeline("pfanm_hessian", diag);
        errdefer p_hessian.deinit();
        const p_hessian_diag = try dev.pipeline("pfanm_hessian_diag", diag);
        errdefer p_hessian_diag.deinit();
        const p_dense_symv = try dev.pipeline("dense_symv", diag);
        errdefer p_dense_symv.deinit();
        const p_csr_spmv = try dev.pipeline("csr_spmv", diag);
        errdefer p_csr_spmv.deinit();
        const p_csr_spmv_simd = try dev.pipeline("csr_spmv_simd", diag);
        errdefer p_csr_spmv_simd.deinit();
        const p_dccm_accum = try dev.pipeline("dccm_accum", diag);

        return .{
            .dev = dev,
            .p_hessian = p_hessian,
            .p_hessian_diag = p_hessian_diag,
            .p_dense_symv = p_dense_symv,
            .p_csr_spmv = p_csr_spmv,
            .p_csr_spmv_simd = p_csr_spmv_simd,
            .p_dccm_accum = p_dccm_accum,
        };
    }

    pub fn deinit(self: *NmaContext) void {
        self.p_dccm_accum.deinit();
        self.p_csr_spmv_simd.deinit();
        self.p_csr_spmv.deinit();
        self.p_dense_symv.deinit();
        self.p_hessian_diag.deinit();
        self.p_hessian.deinit();
        self.dev.deinit();
    }

    pub fn deviceName(self: *const NmaContext) []const u8 {
        return self.dev.name();
    }

    /// Build a 3N x 3N ANM or pfANM Hessian on GPU in FP32 and widen to FP64.
    /// Recomputes each node's 3x3 diagonal block directly on GPU with Kahan
    /// summation. `out_f64` must have length `(3 * n) * (3 * n)`.
    pub fn buildAnmHessian(
        self: *NmaContext,
        coords: anytype,
        cutoff: f64,
        gamma: f64,
        pfanm: bool,
        out_f64: []f64,
        diag: *Diag,
    ) Error!void {
        const n = coords.len;
        const dim = 3 * n;
        std.debug.assert(out_f64.len == dim * dim);

        const pool = AutoreleasePool.push();
        defer pool.pop();

        const b_coords = try self.dev.bufferUninit(n * 4 * @sizeOf(f32), diag);
        defer b_coords.deinit();
        const c_dst = b_coords.slice(f32);
        for (coords, 0..) |p, i| {
            c_dst[4 * i + 0] = @floatCast(p.x);
            c_dst[4 * i + 1] = @floatCast(p.y);
            c_dst[4 * i + 2] = @floatCast(p.z);
            c_dst[4 * i + 3] = 0.0;
        }

        const b_hess = try self.dev.bufferUninit(dim * dim * @sizeOf(f32), diag);
        defer b_hess.deinit();

        const cutoff_sq: f32 = if (cutoff > 0.0) @floatCast(cutoff * cutoff) else 0.0;
        const params: HessianParams = .{
            .n = @intCast(n),
            .cutoff_sq = cutoff_sq,
            .gamma = @floatCast(gamma),
            .pfanm = if (pfanm) 1 else 0,
        };

        const cb = try self.dev.commandBuffer(diag);
        const enc = try cb.encoder(diag);
        enc.setPipeline(self.p_hessian);
        enc.setBuffer(b_coords, 0, 0);
        enc.setBuffer(b_hess, 0, 1);
        enc.setValue(params, 2);
        enc.dispatchThreads(.{ .width = n, .height = n }, .{ .width = 16, .height = 16 });

        enc.setPipeline(self.p_hessian_diag);
        enc.setBuffer(b_coords, 0, 0);
        enc.setBuffer(b_hess, 0, 1);
        enc.setValue(params, 2);
        const tg_diag: usize = @min(n, 128);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @max(tg_diag, 1) });
        enc.end();
        cb.commit();
        try cb.wait(diag);

        const h_src = b_hess.slice(f32);
        for (out_f64, h_src[0 .. dim * dim]) |*dst, src| {
            dst.* = @floatCast(src);
        }
    }

    /// Build a 3N x 3N ANM or pfANM Hessian directly into an FP32 Metal buffer
    /// (for zero-copy reuse by `denseSymvBuf`).
    pub fn buildAnmHessianBufferF32(
        self: *NmaContext,
        coords: anytype,
        cutoff: f64,
        gamma: f64,
        pfanm: bool,
        diag: *Diag,
    ) Error!Buffer {
        const n = coords.len;
        const dim = 3 * n;

        const pool = AutoreleasePool.push();
        defer pool.pop();

        const b_coords = try self.dev.bufferUninit(n * 4 * @sizeOf(f32), diag);
        defer b_coords.deinit();
        const c_dst = b_coords.slice(f32);
        for (coords, 0..) |p, i| {
            c_dst[4 * i + 0] = @floatCast(p.x);
            c_dst[4 * i + 1] = @floatCast(p.y);
            c_dst[4 * i + 2] = @floatCast(p.z);
            c_dst[4 * i + 3] = 0.0;
        }

        const b_hess = try self.dev.bufferUninit(dim * dim * @sizeOf(f32), diag);
        errdefer b_hess.deinit();

        const cutoff_sq: f32 = if (cutoff > 0.0) @floatCast(cutoff * cutoff) else 0.0;
        const params: HessianParams = .{
            .n = @intCast(n),
            .cutoff_sq = cutoff_sq,
            .gamma = @floatCast(gamma),
            .pfanm = if (pfanm) 1 else 0,
        };

        const cb = try self.dev.commandBuffer(diag);
        const enc = try cb.encoder(diag);
        enc.setPipeline(self.p_hessian);
        enc.setBuffer(b_coords, 0, 0);
        enc.setBuffer(b_hess, 0, 1);
        enc.setValue(params, 2);
        enc.dispatchThreads(.{ .width = n, .height = n }, .{ .width = 16, .height = 16 });

        enc.setPipeline(self.p_hessian_diag);
        enc.setBuffer(b_coords, 0, 0);
        enc.setBuffer(b_hess, 0, 1);
        enc.setValue(params, 2);
        const tg_diag: usize = @min(n, 128);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @max(tg_diag, 1) });
        enc.end();
        cb.commit();
        try cb.wait(diag);

        return b_hess;
    }

    /// Tiled dense symmetric matvec: `y = (H + sigma * I) * x` using a
    /// persistent FP32 matrix buffer `b_mat` and scratch vector buffers `b_x`, `b_y`.
    pub fn denseSymvBuf(
        self: *NmaContext,
        b_mat: Buffer,
        b_x: Buffer,
        b_y: Buffer,
        dim: usize,
        sigma: f64,
        diag: *Diag,
    ) Error!void {
        const pool = AutoreleasePool.push();
        defer pool.pop();

        const params: SymvParams = .{
            .dim = @intCast(dim),
            .sigma = @floatCast(sigma),
        };

        const cb = try self.dev.commandBuffer(diag);
        const enc = try cb.encoder(diag);
        enc.setPipeline(self.p_dense_symv);
        enc.setBuffer(b_mat, 0, 0);
        enc.setBuffer(b_x, 0, 1);
        enc.setBuffer(b_y, 0, 2);
        enc.setValue(params, 3);
        const rows_per_tg: usize = 8;
        const groups = (dim + rows_per_tg - 1) / rows_per_tg;
        enc.dispatchGroups(.{ .width = groups }, .{ .width = 256 });
        enc.end();
        cb.commit();
        try cb.wait(diag);
    }

    /// One-shot dense symmetric matvec from FP64 slices (useful for tests/benchmarks).
    pub fn denseSymv(
        self: *NmaContext,
        mat_f64: []const f64,
        x_f64: []const f64,
        y_f64: []f64,
        dim: usize,
        sigma: f64,
        diag: *Diag,
    ) Error!void {
        std.debug.assert(mat_f64.len == dim * dim);
        std.debug.assert(x_f64.len == dim and y_f64.len == dim);

        const b_mat = try self.dev.bufferUninit(dim * dim * @sizeOf(f32), diag);
        defer b_mat.deinit();
        for (b_mat.slice(f32)[0 .. dim * dim], mat_f64) |*d, s| d.* = @floatCast(s);

        const b_x = try self.dev.bufferUninit(dim * @sizeOf(f32), diag);
        defer b_x.deinit();
        const b_y = try self.dev.bufferUninit(dim * @sizeOf(f32), diag);
        defer b_y.deinit();
        for (b_x.slice(f32)[0..dim], x_f64) |*d, s| d.* = @floatCast(s);

        try self.denseSymvBuf(b_mat, b_x, b_y, dim, sigma, diag);
        for (y_f64, b_y.slice(f32)[0..dim]) |*d, s| d.* = @floatCast(s);
    }

    /// Sparse CSR matvec using pre-uploaded FP32 CSR buffers: `y = (A + sigma * I) * x`.
    pub fn csrSpmvBuf(
        self: *NmaContext,
        b_row_ptr: Buffer,
        b_col_idx: Buffer,
        b_vals: Buffer,
        b_x: Buffer,
        b_y: Buffer,
        n: usize,
        nnz: usize,
        sigma: f64,
        diag: *Diag,
    ) Error!void {
        const pool = AutoreleasePool.push();
        defer pool.pop();

        const params: SpMvParams = .{
            .n = @intCast(n),
            .sigma = @floatCast(sigma),
        };
        const use_simd = nnz >= n * 24;

        const cb = try self.dev.commandBuffer(diag);
        const enc = try cb.encoder(diag);
        enc.setPipeline(if (use_simd) self.p_csr_spmv_simd else self.p_csr_spmv);
        enc.setBuffer(b_row_ptr, 0, 0);
        enc.setBuffer(b_col_idx, 0, 1);
        enc.setBuffer(b_vals, 0, 2);
        enc.setBuffer(b_x, 0, 3);
        enc.setBuffer(b_y, 0, 4);
        enc.setValue(params, 5);
        if (use_simd) {
            const rows_per_tg: usize = 8;
            enc.dispatchGroups(.{ .width = (n + rows_per_tg - 1) / rows_per_tg }, .{ .width = 256 });
        } else {
            const tg: usize = @max(@min(n, 128), 1);
            enc.dispatchThreads(.{ .width = n }, .{ .width = tg });
        }
        enc.end();
        cb.commit();
        try cb.wait(diag);
    }

    /// Parallel N x N raw covariance accumulation for DCCM:
    /// `cov[i, j] = sum_m weights[m] * dot(v_{m,i}, v_{m,j})`.
    /// `modes_f64` has length `k * dim` (`dim = n * dof`); `weights_f64` has length `k`.
    /// Caller normalizes `cov_f64` in FP64 so diagonal is exact 1.0.
    pub fn dccmAccum(
        self: *NmaContext,
        modes_f64: []const f64,
        weights_f64: []const f64,
        n: usize,
        k: usize,
        dof: usize,
        cov_f64: []f64,
        diag: *Diag,
    ) Error!void {
        const dim = n * dof;
        std.debug.assert(cov_f64.len == n * n);
        if (k == 0) {
            @memset(cov_f64, 0.0);
            return;
        }
        std.debug.assert(modes_f64.len >= k * dim);
        std.debug.assert(weights_f64.len >= k);

        const pool = AutoreleasePool.push();
        defer pool.pop();

        const b_modes = try self.dev.bufferUninit(k * dim * @sizeOf(f32), diag);
        defer b_modes.deinit();
        for (b_modes.slice(f32)[0 .. k * dim], modes_f64[0 .. k * dim]) |*d, s| d.* = @floatCast(s);

        const b_w = try self.dev.bufferUninit(k * @sizeOf(f32), diag);
        defer b_w.deinit();
        for (b_w.slice(f32)[0..k], weights_f64[0..k]) |*d, s| d.* = @floatCast(s);

        const b_cov = try self.dev.bufferUninit(n * n * @sizeOf(f32), diag);
        defer b_cov.deinit();

        const params: DccmParams = .{
            .n = @intCast(n),
            .k = @intCast(k),
            .dof = @intCast(dof),
            .dim = @intCast(dim),
        };

        const cb = try self.dev.commandBuffer(diag);
        const enc = try cb.encoder(diag);
        enc.setPipeline(self.p_dccm_accum);
        enc.setBuffer(b_modes, 0, 0);
        enc.setBuffer(b_w, 0, 1);
        enc.setBuffer(b_cov, 0, 2);
        enc.setValue(params, 3);
        enc.dispatchThreads(.{ .width = n, .height = n }, .{ .width = 16, .height = 16 });
        enc.end();
        cb.commit();
        try cb.wait(diag);

        for (cov_f64, b_cov.slice(f32)[0 .. n * n]) |*d, s| d.* = @floatCast(s);
    }
};

// Process-wide lazy Metal context cache so repeated calls (e.g. `overlap`
// solving 2 structures or `dccm` after `solve`) pay shader compile cost once.
var shared_ctx_state: std.atomic.Value(u8) = .init(0); // 0=uninit, 1=init, 2=ready, 3=failed
var shared_ctx: ?NmaContext = null;

/// Return a cached process-wide Metal context (or null if unavailable).
/// Thread-safe via atomic init guard; compiles `nma.metal` at most once.
pub fn getSharedContext(diag: *Diag) ?*NmaContext {
    if (comptime !enabled) return null;
    while (true) {
        switch (shared_ctx_state.load(.acquire)) {
            2 => return &shared_ctx.?,
            3 => return null,
            0 => {
                if (shared_ctx_state.cmpxchgWeak(0, 1, .acq_rel, .acquire) == null) {
                    shared_ctx = NmaContext.init(diag) catch {
                        shared_ctx_state.store(3, .release);
                        return null;
                    };
                    shared_ctx_state.store(2, .release);
                    return &shared_ctx.?;
                }
            },
            else => std.atomic.spinLoopHint(),
        }
    }
}

test "Metal NmaContext executes pfanm_hessian, dense_symv, csr_spmv, and dccm_accum" {
    if (comptime !enabled) return error.SkipZigTest;
    var diag: Diag = .{};
    var ctx = NmaContext.init(&diag) catch |err| {
        if (err == error.MetalUnavailable) return error.SkipZigTest;
        std.debug.print("Metal init error: {s}\n", .{diag.message()});
        return err;
    };
    defer ctx.deinit();

    const alloc = std.testing.allocator;
    const Vec3 = struct { x: f64, y: f64, z: f64 };
    const coords = [_]Vec3{
        .{ .x = 0.0, .y = 0.0, .z = 0.0 },
        .{ .x = 3.8, .y = 0.0, .z = 0.0 },
        .{ .x = 7.0, .y = 2.0, .z = 0.0 },
        .{ .x = 9.5, .y = 4.5, .z = 1.8 },
    };
    const n = coords.len;
    const dim = 3 * n;

    // 1. pfanm_hessian
    const h = try alloc.alloc(f64, dim * dim);
    defer alloc.free(h);
    try ctx.buildAnmHessian(&coords, 0.0, 1.0, true, h, &diag);

    // Verify translation row sums are near zero and matrix is symmetric.
    for (0..dim) |r| {
        var s: [3]f64 = .{ 0, 0, 0 };
        for (0..n) |j| {
            s[0] += h[r * dim + 3 * j + 0];
            s[1] += h[r * dim + 3 * j + 1];
            s[2] += h[r * dim + 3 * j + 2];
        }
        try std.testing.expect(@abs(s[0]) < 1e-6);
        try std.testing.expect(@abs(s[1]) < 1e-6);
        try std.testing.expect(@abs(s[2]) < 1e-6);
        for (0..dim) |c| {
            try std.testing.expectApproxEqAbs(h[r * dim + c], h[c * dim + r], 1e-7);
        }
    }

    // 2. dense_symv matches CPU matvec
    var x: [dim]f64 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f64, @floatFromInt(i + 1)) * 0.25;
    var y_gpu: [dim]f64 = undefined;
    try ctx.denseSymv(h, &x, &y_gpu, dim, 0.1, &diag);
    for (0..dim) |r| {
        var acc: f64 = 0.1 * x[r];
        for (0..dim) |c| acc += h[r * dim + c] * x[c];
        try std.testing.expectApproxEqAbs(acc, y_gpu[r], 1e-5);
    }

    // 3. csr_spmv matches dense_symv
    var rp = std.ArrayList(u32).empty;
    defer rp.deinit(alloc);
    var ci = std.ArrayList(u32).empty;
    defer ci.deinit(alloc);
    var vals = std.ArrayList(f32).empty;
    defer vals.deinit(alloc);
    try rp.append(alloc, 0);
    for (0..dim) |r| {
        for (0..dim) |c| {
            if (h[r * dim + c] != 0.0) {
                try ci.append(alloc, @intCast(c));
                try vals.append(alloc, @floatCast(h[r * dim + c]));
            }
        }
        try rp.append(alloc, @intCast(ci.items.len));
    }
    const b_rp = try ctx.dev.bufferUninit(rp.items.len * @sizeOf(u32), &diag);
    defer b_rp.deinit();
    @memcpy(b_rp.slice(u32)[0..rp.items.len], rp.items);
    const b_ci = try ctx.dev.bufferUninit(ci.items.len * @sizeOf(u32), &diag);
    defer b_ci.deinit();
    @memcpy(b_ci.slice(u32)[0..ci.items.len], ci.items);
    const b_vals = try ctx.dev.bufferUninit(vals.items.len * @sizeOf(f32), &diag);
    defer b_vals.deinit();
    @memcpy(b_vals.slice(f32)[0..vals.items.len], vals.items);
    const b_x = try ctx.dev.bufferUninit(dim * @sizeOf(f32), &diag);
    defer b_x.deinit();
    for (b_x.slice(f32)[0..dim], &x) |*d, s| d.* = @floatCast(s);
    const b_y = try ctx.dev.bufferUninit(dim * @sizeOf(f32), &diag);
    defer b_y.deinit();
    try ctx.csrSpmvBuf(b_rp, b_ci, b_vals, b_x, b_y, dim, ci.items.len, 0.1, &diag);
    for (0..dim) |r| {
        try std.testing.expectApproxEqAbs(y_gpu[r], @as(f64, @floatCast(b_y.slice(f32)[r])), 1e-5);
    }

    // 4. dccm_accum matches CPU
    const k: usize = 2;
    var modes: [k * dim]f64 = undefined;
    for (&modes, 0..) |*v, i| v.* = @sin(@as(f64, @floatFromInt(i + 1)) * 0.37);
    const weights = [_]f64{ 2.0, 0.5 };
    var cov_gpu: [n * n]f64 = undefined;
    try ctx.dccmAccum(&modes, &weights, n, k, 3, &cov_gpu, &diag);
    for (0..n) |i| {
        for (0..n) |j| {
            var acc: f64 = 0.0;
            for (0..k) |m| {
                const base = m * dim;
                acc += weights[m] * (modes[base + 3 * i + 0] * modes[base + 3 * j + 0] +
                    modes[base + 3 * i + 1] * modes[base + 3 * j + 1] +
                    modes[base + 3 * i + 2] * modes[base + 3 * j + 2]);
            }
            try std.testing.expectApproxEqAbs(acc, cov_gpu[i * n + j], 1e-5);
        }
    }
}
