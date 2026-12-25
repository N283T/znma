// Adapted from zprop/src/cuda.zig and zafdb/src/cuda.zig (N283T).
//! Self-contained NVIDIA CUDA compute layer via Driver API + NVRTC (`dlopen` at
//! run time). Requires no CUDA SDK, no `nvcc`, and links only libc on GNU Linux:
//! CUDA kernels are compiled to PTX from source via NVRTC with an on-disk PTX
//! cache and executed using pure device VRAM allocations (`cuMemAlloc`).

const std = @import("std");
const builtin = @import("builtin");
const metal = @import("metal.zig");

pub const enabled = builtin.os.tag == .linux and builtin.link_libc;

pub const nma_shader_source: [:0]const u8 = if (enabled) @embedFile("shaders/nma.cu") else "";

pub const Diag = metal.Diag;

pub const Error = error{
    CudaUnavailable,
    ShaderCompileFailed,
    PipelineFailed,
    GpuOutOfMemory,
    GpuCommandFailed,
};

const CUresult = c_int;
const CUdevice = c_int;
const CUcontext = *anyopaque;
const CUmodule = *anyopaque;
const CUfunction = *anyopaque;
const CUstream = *anyopaque;
const CUdeviceptr = u64;
const nvrtcProgram = *anyopaque;
const nvrtcResult = c_int;

const CU_SUCCESS: CUresult = 0;
const NVRTC_SUCCESS: nvrtcResult = 0;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_JIT_ERROR_LOG_BUFFER: c_uint = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_uint = 6;

const Runtime = struct {
    cuInit: *const fn (c_uint) callconv(.c) CUresult,
    cuDeviceGet: *const fn (*CUdevice, c_int) callconv(.c) CUresult,
    cuDeviceGetCount: *const fn (*c_int) callconv(.c) CUresult,
    cuDeviceGetName: *const fn ([*]u8, c_int, CUdevice) callconv(.c) CUresult,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRetain: *const fn (*?CUcontext, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRelease: *const fn (CUdevice) callconv(.c) CUresult,
    cuCtxSetCurrent: *const fn (?CUcontext) callconv(.c) CUresult,
    cuModuleLoadDataEx: *const fn (*?CUmodule, *const anyopaque, c_uint, [*]c_uint, [*]?*anyopaque) callconv(.c) CUresult,
    cuModuleUnload: *const fn (CUmodule) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (*?CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult,
    cuMemAlloc: *const fn (*CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemFree: *const fn (CUdeviceptr) callconv(.c) CUresult,
    cuMemcpyHtoDAsync: *const fn (CUdeviceptr, *const anyopaque, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyDtoHAsync: *const fn (*anyopaque, CUdeviceptr, usize, CUstream) callconv(.c) CUresult,
    cuStreamCreate: *const fn (*?CUstream, c_uint) callconv(.c) CUresult,
    cuStreamDestroy: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamSynchronize: *const fn (CUstream) callconv(.c) CUresult,
    cuLaunchKernel: *const fn (CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, [*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) CUresult,
    cuGetErrorString: *const fn (CUresult, *[*:0]const u8) callconv(.c) CUresult,
    nvrtcVersion: ?*const fn (*c_int, *c_int) callconv(.c) nvrtcResult,
    nvrtcCreateProgram: *const fn (*?nvrtcProgram, [*:0]const u8, [*:0]const u8, c_int, ?[*][*:0]const u8, ?[*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcDestroyProgram: *const fn (*?nvrtcProgram) callconv(.c) nvrtcResult,
    nvrtcCompileProgram: *const fn (nvrtcProgram, c_int, [*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcGetPTXSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetPTX: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetProgramLogSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetProgramLog: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetErrorString: *const fn (nvrtcResult) callconv(.c) [*:0]const u8,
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

fn dlopenAny(names: []const [:0]const u8) ?*anyopaque {
    for (names) |name| {
        if (std.c.dlopen(name.ptr, .{ .LAZY = true })) |h| return h;
    }
    return null;
}

fn sym(comptime T: type, handle: *anyopaque, name: [:0]const u8) ?T {
    const p = std.c.dlsym(handle, name.ptr) orelse return null;
    return @ptrCast(@alignCast(p));
}

fn loadNow() ?Runtime {
    const cu = dlopenAny(&.{
        "libcuda.so.1",
        "libcuda.so",
        "/usr/lib/wsl/lib/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
    }) orelse return null;
    const nvrtc = dlopenAny(&.{
        "libnvrtc.so",
        "libnvrtc.so.13",
        "libnvrtc.so.12",
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so.13",
        "/usr/local/cuda/lib64/libnvrtc.so.12",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so",
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so",
        "/usr/lib/aarch64-linux-gnu/libnvrtc.so",
    }) orelse return null;
    for ([_][:0]const u8{
        "libnvrtc-builtins.so",
        "libnvrtc-builtins.so.13.1",
        "libnvrtc-builtins.so.13",
        "libnvrtc-builtins.so.12",
        "/usr/local/cuda/lib64/libnvrtc-builtins.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc-builtins.so",
    }) |bname| {
        if (std.c.dlopen(bname.ptr, .{ .LAZY = true, .GLOBAL = true }) != null) break;
    }
    return .{
        .cuInit = sym(@FieldType(Runtime, "cuInit"), cu, "cuInit") orelse return null,
        .cuDeviceGet = sym(@FieldType(Runtime, "cuDeviceGet"), cu, "cuDeviceGet") orelse return null,
        .cuDeviceGetCount = sym(@FieldType(Runtime, "cuDeviceGetCount"), cu, "cuDeviceGetCount") orelse return null,
        .cuDeviceGetName = sym(@FieldType(Runtime, "cuDeviceGetName"), cu, "cuDeviceGetName") orelse return null,
        .cuDeviceGetAttribute = sym(@FieldType(Runtime, "cuDeviceGetAttribute"), cu, "cuDeviceGetAttribute") orelse return null,
        .cuDevicePrimaryCtxRetain = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRetain"), cu, "cuDevicePrimaryCtxRetain") orelse return null,
        .cuDevicePrimaryCtxRelease = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRelease"), cu, "cuDevicePrimaryCtxRelease_v2") orelse return null,
        .cuCtxSetCurrent = sym(@FieldType(Runtime, "cuCtxSetCurrent"), cu, "cuCtxSetCurrent") orelse return null,
        .cuModuleLoadDataEx = sym(@FieldType(Runtime, "cuModuleLoadDataEx"), cu, "cuModuleLoadDataEx") orelse return null,
        .cuModuleUnload = sym(@FieldType(Runtime, "cuModuleUnload"), cu, "cuModuleUnload") orelse return null,
        .cuModuleGetFunction = sym(@FieldType(Runtime, "cuModuleGetFunction"), cu, "cuModuleGetFunction") orelse return null,
        .cuMemAlloc = sym(@FieldType(Runtime, "cuMemAlloc"), cu, "cuMemAlloc_v2") orelse return null,
        .cuMemFree = sym(@FieldType(Runtime, "cuMemFree"), cu, "cuMemFree_v2") orelse return null,
        .cuMemcpyHtoDAsync = sym(@FieldType(Runtime, "cuMemcpyHtoDAsync"), cu, "cuMemcpyHtoDAsync_v2") orelse return null,
        .cuMemcpyDtoHAsync = sym(@FieldType(Runtime, "cuMemcpyDtoHAsync"), cu, "cuMemcpyDtoHAsync_v2") orelse return null,
        .cuStreamCreate = sym(@FieldType(Runtime, "cuStreamCreate"), cu, "cuStreamCreate") orelse return null,
        .cuStreamDestroy = sym(@FieldType(Runtime, "cuStreamDestroy"), cu, "cuStreamDestroy_v2") orelse return null,
        .cuStreamSynchronize = sym(@FieldType(Runtime, "cuStreamSynchronize"), cu, "cuStreamSynchronize") orelse return null,
        .cuLaunchKernel = sym(@FieldType(Runtime, "cuLaunchKernel"), cu, "cuLaunchKernel") orelse return null,
        .cuGetErrorString = sym(@FieldType(Runtime, "cuGetErrorString"), cu, "cuGetErrorString") orelse return null,
        .nvrtcVersion = sym(*const fn (*c_int, *c_int) callconv(.c) nvrtcResult, nvrtc, "nvrtcVersion"),
        .nvrtcCreateProgram = sym(@FieldType(Runtime, "nvrtcCreateProgram"), nvrtc, "nvrtcCreateProgram") orelse return null,
        .nvrtcDestroyProgram = sym(@FieldType(Runtime, "nvrtcDestroyProgram"), nvrtc, "nvrtcDestroyProgram") orelse return null,
        .nvrtcCompileProgram = sym(@FieldType(Runtime, "nvrtcCompileProgram"), nvrtc, "nvrtcCompileProgram") orelse return null,
        .nvrtcGetPTXSize = sym(@FieldType(Runtime, "nvrtcGetPTXSize"), nvrtc, "nvrtcGetPTXSize") orelse return null,
        .nvrtcGetPTX = sym(@FieldType(Runtime, "nvrtcGetPTX"), nvrtc, "nvrtcGetPTX") orelse return null,
        .nvrtcGetProgramLogSize = sym(@FieldType(Runtime, "nvrtcGetProgramLogSize"), nvrtc, "nvrtcGetProgramLogSize") orelse return null,
        .nvrtcGetProgramLog = sym(@FieldType(Runtime, "nvrtcGetProgramLog"), nvrtc, "nvrtcGetProgramLog") orelse return null,
        .nvrtcGetErrorString = sym(@FieldType(Runtime, "nvrtcGetErrorString"), nvrtc, "nvrtcGetErrorString") orelse return null,
    };
}

fn rt() *const Runtime {
    return &runtime.?;
}

fn cuErrText(res: CUresult) []const u8 {
    var s: [*:0]const u8 = "unknown CUDA error";
    _ = rt().cuGetErrorString(res, &s);
    return std.mem.span(s);
}

pub const Buffer = struct {
    ptr: CUdeviceptr = 0,
    len: usize = 0,

    pub fn deinit(self: Buffer) void {
        if (comptime !enabled) return;
        if (self.ptr != 0) _ = rt().cuMemFree(self.ptr);
    }
};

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

pub const NmaContext = struct {
    dev: CUdevice = 0,
    cu_ctx: ?CUcontext = null,
    module: ?CUmodule = null,
    stream: ?CUstream = null,
    fn_hessian: ?CUfunction = null,
    fn_hessian_diag: ?CUfunction = null,
    fn_dense_symv: ?CUfunction = null,
    fn_csr_spmv: ?CUfunction = null,
    fn_csr_spmv_simd: ?CUfunction = null,
    fn_dccm_accum: ?CUfunction = null,
    cc_major: c_int = 0,
    cc_minor: c_int = 0,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,

    pub fn init(diag: *Diag) Error!NmaContext {
        if (comptime !enabled) {
            diag.set("CUDA requires GNU Linux (linux-gnu)", .{});
            return error.CudaUnavailable;
        }
        const r = load() orelse {
            diag.set("cannot load libcuda.so.1 or libnvrtc.so", .{});
            return error.CudaUnavailable;
        };
        var res = r.cuInit(0);
        if (res != CU_SUCCESS) {
            diag.set("cuInit failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        var count: c_int = 0;
        res = r.cuDeviceGetCount(&count);
        if (res != CU_SUCCESS or count <= 0) {
            diag.set("no CUDA device found (count={d})", .{count});
            return error.CudaUnavailable;
        }
        var dev: CUdevice = 0;
        res = r.cuDeviceGet(&dev, 0);
        if (res != CU_SUCCESS) {
            diag.set("cuDeviceGet(0) failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        var cu_ctx: ?CUcontext = null;
        res = r.cuDevicePrimaryCtxRetain(&cu_ctx, dev);
        if (res != CU_SUCCESS or cu_ctx == null) {
            diag.set("cuDevicePrimaryCtxRetain failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        errdefer _ = r.cuDevicePrimaryCtxRelease(dev);

        res = r.cuCtxSetCurrent(cu_ctx);
        if (res != CU_SUCCESS) {
            diag.set("cuCtxSetCurrent failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }

        var cc_major: c_int = 8;
        var cc_minor: c_int = 0;
        _ = r.cuDeviceGetAttribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        _ = r.cuDeviceGetAttribute(&cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);

        const gpa = std.heap.smp_allocator;
        const ptx = try compilePtx(r, gpa, nma_shader_source, cc_major, cc_minor, diag);
        defer gpa.free(ptx);

        var err_log: [2048]u8 = undefined;
        var opts = [_]c_uint{ CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
        var vals = [_]?*anyopaque{ &err_log, @ptrFromInt(err_log.len) };
        var module: ?CUmodule = null;
        res = r.cuModuleLoadDataEx(&module, ptx.ptr, 2, &opts, &vals);
        if (res != CU_SUCCESS or module == null) {
            const log_len = @min(@intFromPtr(vals[1]), err_log.len);
            diag.set("CUDA PTX load failed ({s}): {s}", .{ cuErrText(res), std.mem.sliceTo(err_log[0..log_len], 0) });
            return error.ShaderCompileFailed;
        }
        errdefer _ = r.cuModuleUnload(module.?);

        var stream: ?CUstream = null;
        res = r.cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING);
        if (res != CU_SUCCESS or stream == null) {
            diag.set("cuStreamCreate failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        errdefer _ = r.cuStreamDestroy(stream.?);

        var self: NmaContext = .{
            .dev = dev,
            .cu_ctx = cu_ctx,
            .module = module,
            .stream = stream,
            .fn_hessian = try getFunc(r, module.?, "pfanm_hessian", diag),
            .fn_hessian_diag = try getFunc(r, module.?, "pfanm_hessian_diag", diag),
            .fn_dense_symv = try getFunc(r, module.?, "dense_symv", diag),
            .fn_csr_spmv = try getFunc(r, module.?, "csr_spmv", diag),
            .fn_csr_spmv_simd = try getFunc(r, module.?, "csr_spmv_simd", diag),
            .fn_dccm_accum = try getFunc(r, module.?, "dccm_accum", diag),
            .cc_major = cc_major,
            .cc_minor = cc_minor,
        };
        var raw_name: [96]u8 = @splat(0);
        const gpu_name: []const u8 = if (r.cuDeviceGetName(&raw_name, raw_name.len, dev) == CU_SUCCESS)
            std.mem.sliceTo(&raw_name, 0)
        else
            "CUDA GPU";
        const label = std.fmt.bufPrint(&self.name_buf, "{s} (CUDA sm_{d}{d})", .{ gpu_name, cc_major, cc_minor }) catch gpu_name;
        self.name_len = label.len;
        return self;
    }

    fn getFunc(r: *const Runtime, module: CUmodule, name: [:0]const u8, diag: *Diag) Error!CUfunction {
        var f: ?CUfunction = null;
        const res = r.cuModuleGetFunction(&f, module, name.ptr);
        if (res != CU_SUCCESS or f == null) {
            diag.set("CUDA kernel '{s}' not found: {s}", .{ name, cuErrText(res) });
            return error.PipelineFailed;
        }
        return f.?;
    }

    pub fn deinit(self: *NmaContext) void {
        if (comptime !enabled) return;
        const r = rt();
        if (self.stream) |s| {
            _ = r.cuStreamSynchronize(s);
            _ = r.cuStreamDestroy(s);
        }
        if (self.module) |m| _ = r.cuModuleUnload(m);
        if (self.cu_ctx != null) _ = r.cuDevicePrimaryCtxRelease(self.dev);
        self.* = undefined;
    }

    pub fn deviceName(self: *const NmaContext) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn makeCurrent(self: *const NmaContext, diag: *Diag) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        const res = rt().cuCtxSetCurrent(self.cu_ctx);
        if (res != CU_SUCCESS) {
            diag.set("cuCtxSetCurrent failed: {s}", .{cuErrText(res)});
            return error.GpuCommandFailed;
        }
    }

    pub fn allocBuffer(_: *const NmaContext, len: usize, diag: *Diag) Error!Buffer {
        if (comptime !enabled) return error.CudaUnavailable;
        const n = @max(len, 16);
        var ptr: CUdeviceptr = 0;
        const res = rt().cuMemAlloc(&ptr, n);
        if (res != CU_SUCCESS) {
            diag.set("cuMemAlloc({d} bytes) failed: {s}", .{ n, cuErrText(res) });
            return error.GpuOutOfMemory;
        }
        return .{ .ptr = ptr, .len = n };
    }

    pub fn uploadBytes(self: *const NmaContext, dst: Buffer, src: []const u8, diag: *Diag) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        if (src.len == 0) return;
        const res = rt().cuMemcpyHtoDAsync(dst.ptr, src.ptr, src.len, self.stream.?);
        if (res != CU_SUCCESS) {
            diag.set("cuMemcpyHtoDAsync failed: {s}", .{cuErrText(res)});
            return error.GpuCommandFailed;
        }
    }

    pub fn downloadBytes(self: *const NmaContext, dst: []u8, src: Buffer, diag: *Diag) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        if (dst.len == 0) return;
        const res = rt().cuMemcpyDtoHAsync(dst.ptr, src.ptr, dst.len, self.stream.?);
        if (res != CU_SUCCESS) {
            diag.set("cuMemcpyDtoHAsync failed: {s}", .{cuErrText(res)});
            return error.GpuCommandFailed;
        }
    }

    pub fn sync(self: *const NmaContext, diag: *Diag) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        const res = rt().cuStreamSynchronize(self.stream.?);
        if (res != CU_SUCCESS) {
            diag.set("cuStreamSynchronize failed: {s}", .{cuErrText(res)});
            return error.GpuCommandFailed;
        }
    }

    fn launch(self: *const NmaContext, func: CUfunction, gx: c_uint, gy: c_uint, bx: c_uint, by: c_uint, args: []?*anyopaque, diag: *Diag) Error!void {
        const res = rt().cuLaunchKernel(func, gx, gy, 1, bx, by, 1, 0, self.stream.?, args.ptr, null);
        if (res != CU_SUCCESS) {
            diag.set("cuLaunchKernel failed: {s}", .{cuErrText(res)});
            return error.GpuCommandFailed;
        }
    }

    pub fn buildAnmHessianBufferF32(
        self: *NmaContext,
        coords: anytype,
        cutoff: f64,
        gamma: f64,
        pfanm: bool,
        diag: *Diag,
    ) Error!Buffer {
        if (comptime !enabled) return error.CudaUnavailable;
        try self.makeCurrent(diag);
        const n = coords.len;
        const dim = 3 * n;
        const gpa = std.heap.smp_allocator;

        const h_coords = gpa.alloc(f32, n * 4) catch return error.GpuOutOfMemory;
        defer gpa.free(h_coords);
        for (coords, 0..) |p, i| {
            h_coords[4 * i + 0] = @floatCast(p.x);
            h_coords[4 * i + 1] = @floatCast(p.y);
            h_coords[4 * i + 2] = @floatCast(p.z);
            h_coords[4 * i + 3] = 0.0;
        }

        const b_coords = try self.allocBuffer(n * 4 * @sizeOf(f32), diag);
        defer b_coords.deinit();
        const b_hess = try self.allocBuffer(dim * dim * @sizeOf(f32), diag);
        errdefer b_hess.deinit();

        try self.uploadBytes(b_coords, std.mem.sliceAsBytes(h_coords), diag);

        const cutoff_sq: f32 = if (cutoff > 0.0) @floatCast(cutoff * cutoff) else 0.0;
        var params: HessianParams = .{
            .n = @intCast(n),
            .cutoff_sq = cutoff_sq,
            .gamma = @floatCast(gamma),
            .pfanm = if (pfanm) 1 else 0,
        };
        var p_coords = b_coords.ptr;
        var p_hess = b_hess.ptr;
        var args = [_]?*anyopaque{ &p_coords, &p_hess, &params };
        const gx: c_uint = @intCast((n + 15) / 16);
        try self.launch(self.fn_hessian.?, gx, gx, 16, 16, &args, diag);

        const gd: c_uint = @intCast((n + 127) / 128);
        try self.launch(self.fn_hessian_diag.?, gd, 1, 128, 1, &args, diag);
        try self.sync(diag);
        return b_hess;
    }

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

        const b_hess = try self.buildAnmHessianBufferF32(coords, cutoff, gamma, pfanm, diag);
        defer b_hess.deinit();

        const gpa = std.heap.smp_allocator;
        const h_f32 = gpa.alloc(f32, dim * dim) catch return error.GpuOutOfMemory;
        defer gpa.free(h_f32);
        try self.downloadBytes(std.mem.sliceAsBytes(h_f32), b_hess, diag);
        try self.sync(diag);

        for (out_f64, h_f32) |*dst, src| dst.* = @floatCast(src);
    }

    pub fn denseSymvBuf(
        self: *NmaContext,
        b_mat: Buffer,
        b_x: Buffer,
        b_y: Buffer,
        dim: usize,
        sigma: f64,
        diag: *Diag,
    ) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        try self.makeCurrent(diag);
        var params: SymvParams = .{
            .dim = @intCast(dim),
            .sigma = @floatCast(sigma),
        };
        var p_mat = b_mat.ptr;
        var p_x = b_x.ptr;
        var p_y = b_y.ptr;
        var args = [_]?*anyopaque{ &p_mat, &p_x, &p_y, &params };
        const groups: c_uint = @intCast((dim + 7) / 8);
        try self.launch(self.fn_dense_symv.?, groups, 1, 256, 1, &args, diag);
    }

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
        try self.makeCurrent(diag);

        const gpa = std.heap.smp_allocator;
        const hm = gpa.alloc(f32, dim * dim) catch return error.GpuOutOfMemory;
        defer gpa.free(hm);
        for (hm, mat_f64) |*d, s| d.* = @floatCast(s);
        const hx = gpa.alloc(f32, dim) catch return error.GpuOutOfMemory;
        defer gpa.free(hx);
        for (hx, x_f64) |*d, s| d.* = @floatCast(s);
        const hy = gpa.alloc(f32, dim) catch return error.GpuOutOfMemory;
        defer gpa.free(hy);

        const b_mat = try self.allocBuffer(dim * dim * @sizeOf(f32), diag);
        defer b_mat.deinit();
        const b_x = try self.allocBuffer(dim * @sizeOf(f32), diag);
        defer b_x.deinit();
        const b_y = try self.allocBuffer(dim * @sizeOf(f32), diag);
        defer b_y.deinit();

        try self.uploadBytes(b_mat, std.mem.sliceAsBytes(hm), diag);
        try self.uploadBytes(b_x, std.mem.sliceAsBytes(hx), diag);
        try self.denseSymvBuf(b_mat, b_x, b_y, dim, sigma, diag);
        try self.downloadBytes(std.mem.sliceAsBytes(hy), b_y, diag);
        try self.sync(diag);
        for (y_f64, hy) |*d, s| d.* = @floatCast(s);
    }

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
        if (comptime !enabled) return error.CudaUnavailable;
        try self.makeCurrent(diag);
        var params: SpMvParams = .{
            .n = @intCast(n),
            .sigma = @floatCast(sigma),
        };
        var p_rp = b_row_ptr.ptr;
        var p_ci = b_col_idx.ptr;
        var p_vals = b_vals.ptr;
        var p_x = b_x.ptr;
        var p_y = b_y.ptr;
        var args = [_]?*anyopaque{ &p_rp, &p_ci, &p_vals, &p_x, &p_y, &params };
        const use_simd = nnz >= n * 24;
        if (use_simd) {
            const groups: c_uint = @intCast((n + 7) / 8);
            try self.launch(self.fn_csr_spmv_simd.?, groups, 1, 256, 1, &args, diag);
        } else {
            const groups: c_uint = @intCast((n + 127) / 128);
            try self.launch(self.fn_csr_spmv.?, groups, 1, 128, 1, &args, diag);
        }
    }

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
        try self.makeCurrent(diag);
        const gpa = std.heap.smp_allocator;

        const hm = gpa.alloc(f32, k * dim) catch return error.GpuOutOfMemory;
        defer gpa.free(hm);
        for (hm, modes_f64[0 .. k * dim]) |*d, s| d.* = @floatCast(s);
        const hw = gpa.alloc(f32, k) catch return error.GpuOutOfMemory;
        defer gpa.free(hw);
        for (hw, weights_f64[0..k]) |*d, s| d.* = @floatCast(s);
        const hc = gpa.alloc(f32, n * n) catch return error.GpuOutOfMemory;
        defer gpa.free(hc);

        const b_modes = try self.allocBuffer(k * dim * @sizeOf(f32), diag);
        defer b_modes.deinit();
        const b_w = try self.allocBuffer(k * @sizeOf(f32), diag);
        defer b_w.deinit();
        const b_cov = try self.allocBuffer(n * n * @sizeOf(f32), diag);
        defer b_cov.deinit();

        try self.uploadBytes(b_modes, std.mem.sliceAsBytes(hm), diag);
        try self.uploadBytes(b_w, std.mem.sliceAsBytes(hw), diag);

        var params: DccmParams = .{
            .n = @intCast(n),
            .k = @intCast(k),
            .dof = @intCast(dof),
            .dim = @intCast(dim),
        };
        var p_modes = b_modes.ptr;
        var p_w = b_w.ptr;
        var p_cov = b_cov.ptr;
        var args = [_]?*anyopaque{ &p_modes, &p_w, &p_cov, &params };
        const gx: c_uint = @intCast((n + 15) / 16);
        try self.launch(self.fn_dccm_accum.?, gx, gx, 16, 16, &args, diag);

        try self.downloadBytes(std.mem.sliceAsBytes(hc), b_cov, diag);
        try self.sync(diag);
        for (cov_f64, hc) |*d, s| d.* = @floatCast(s);
    }
};

var shared_ctx_state: std.atomic.Value(u8) = .init(0);
var shared_ctx: ?NmaContext = null;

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

fn compilePtx(r: *const Runtime, gpa: std.mem.Allocator, source: [:0]const u8, cc_major: c_int, cc_minor: c_int, diag: *Diag) Error![:0]u8 {
    var nvrtc_maj: c_int = 0;
    var nvrtc_min: c_int = 0;
    if (r.nvrtcVersion) |vf| _ = vf(&nvrtc_maj, &nvrtc_min);

    var cache_dir_buf: [512]u8 = undefined;
    var cache_path_buf: [640]u8 = undefined;
    var cache_dir: ?[:0]const u8 = null;
    var cache_path: ?[:0]const u8 = null;

    var hasher = std.hash.Wyhash.init(0);
    hasher.update(source);
    hasher.update(std.mem.asBytes(&cc_major));
    hasher.update(std.mem.asBytes(&cc_minor));
    hasher.update(std.mem.asBytes(&nvrtc_maj));
    hasher.update(std.mem.asBytes(&nvrtc_min));
    const h = hasher.final();

    const dir_slice: ?[]const u8 = blk: {
        if (std.c.getenv("XDG_CACHE_HOME")) |p| {
            const s = std.mem.span(p);
            if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/znma\x00", .{s}) catch null;
        }
        if (std.c.getenv("HOME")) |p| {
            const s = std.mem.span(p);
            if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/.cache/znma\x00", .{s}) catch null;
        }
        break :blk null;
    };
    if (dir_slice) |ds| {
        cache_dir = ds[0 .. ds.len - 1 :0];
        if (std.fmt.bufPrint(&cache_path_buf, "{s}/ptx_{x:0>16}_sm{d}{d}.ptx\x00", .{ cache_dir.?, h, cc_major, cc_minor })) |ps| {
            cache_path = ps[0 .. ps.len - 1 :0];
            if (readCachedPtx(gpa, cache_path.?)) |cached| return cached;
        } else |_| {}
    }

    var arch_buf: [48]u8 = @splat(0);
    const arch_s = std.fmt.bufPrint(arch_buf[0 .. arch_buf.len - 1], "--gpu-architecture=compute_{d}{d}", .{ cc_major, cc_minor }) catch "--gpu-architecture=compute_80";
    const arch_flag: [*:0]const u8 = @ptrCast(arch_s.ptr);
    const attempts = [_][1][*:0]const u8{ .{arch_flag}, .{"--gpu-architecture=compute_80"} };
    for (attempts, 0..) |flags, idx| {
        var prog: ?nvrtcProgram = null;
        if (r.nvrtcCreateProgram(&prog, source.ptr, "nma.cu", 0, null, null) != NVRTC_SUCCESS or prog == null) {
            diag.set("nvrtcCreateProgram failed", .{});
            return error.ShaderCompileFailed;
        }
        defer _ = r.nvrtcDestroyProgram(&prog);

        var fp = [_][*:0]const u8{flags[0]};
        const comp = r.nvrtcCompileProgram(prog.?, 1, &fp);
        if (comp != NVRTC_SUCCESS) {
            if (idx == 0 and comp == 5) continue;
            var log_sz: usize = 0;
            _ = r.nvrtcGetProgramLogSize(prog.?, &log_sz);
            const lb = gpa.alloc(u8, @max(log_sz, 1)) catch return error.ShaderCompileFailed;
            defer gpa.free(lb);
            if (log_sz > 0) _ = r.nvrtcGetProgramLog(prog.?, lb.ptr);
            diag.set("CUDA NVRTC compile failed: {s}", .{if (log_sz > 0) std.mem.sliceTo(lb[0..log_sz], 0) else std.mem.span(r.nvrtcGetErrorString(comp))});
            return error.ShaderCompileFailed;
        }

        var ptx_sz: usize = 0;
        if (r.nvrtcGetPTXSize(prog.?, &ptx_sz) != NVRTC_SUCCESS or ptx_sz == 0) {
            diag.set("nvrtcGetPTXSize failed", .{});
            return error.ShaderCompileFailed;
        }
        const ptx = gpa.allocSentinel(u8, ptx_sz - 1, 0) catch return error.GpuOutOfMemory;
        errdefer gpa.free(ptx);
        if (r.nvrtcGetPTX(prog.?, ptx.ptr) != NVRTC_SUCCESS) {
            diag.set("nvrtcGetPTX failed", .{});
            return error.ShaderCompileFailed;
        }
        if (cache_dir != null and cache_path != null) writeCachedPtx(cache_dir.?, cache_path.?, ptx);
        return ptx;
    }
    unreachable;
}

fn readCachedPtx(gpa: std.mem.Allocator, path: [:0]const u8) ?[:0]u8 {
    const S = struct {
        extern "c" fn open(p: [*:0]const u8, flags: c_int) c_int;
        extern "c" fn lseek(fd: c_int, offset: isize, whence: c_int) isize;
        extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
        extern "c" fn close(fd: c_int) c_int;
    };
    const fd = S.open(path.ptr, 0);
    if (fd < 0) return null;
    defer _ = S.close(fd);
    const end = S.lseek(fd, 0, 2);
    if (end <= 0 or end > 16 * 1024 * 1024) return null;
    if (S.lseek(fd, 0, 0) != 0) return null;
    const sz: usize = @intCast(end);
    const buf = gpa.allocSentinel(u8, sz, 0) catch return null;
    var off: usize = 0;
    while (off < sz) {
        const n = S.read(fd, buf.ptr + off, sz - off);
        if (n <= 0) {
            gpa.free(buf);
            return null;
        }
        off += @intCast(n);
    }
    return buf;
}

fn writeCachedPtx(dir: [:0]const u8, path: [:0]const u8, ptx: [:0]const u8) void {
    const S = struct {
        extern "c" fn mkdir(p: [*:0]const u8, mode: c_uint) c_int;
        extern "c" fn open(p: [*:0]const u8, flags: c_int, mode: c_uint) c_int;
        extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
        extern "c" fn close(fd: c_int) c_int;
        extern "c" fn rename(old: [*:0]const u8, new: [*:0]const u8) c_int;
        extern "c" fn unlink(p: [*:0]const u8) c_int;
        extern "c" fn getpid() c_int;
    };
    var parent_buf: [512]u8 = undefined;
    if (std.mem.lastIndexOfScalar(u8, dir, '/')) |slash| if (slash > 0) {
        if (slash < parent_buf.len) {
            @memcpy(parent_buf[0..slash], dir[0..slash]);
            parent_buf[slash] = 0;
            _ = S.mkdir(@ptrCast(&parent_buf), 0o755);
        }
    };
    _ = S.mkdir(dir.ptr, 0o755);
    var tmp_buf: [700]u8 = undefined;
    const tmp_s = std.fmt.bufPrint(&tmp_buf, "{s}.tmp.{d}\x00", .{ path, S.getpid() }) catch return;
    const tmp_z: [:0]const u8 = tmp_s[0 .. tmp_s.len - 1 :0];
    const fd = S.open(tmp_z.ptr, 577, 0o644);
    if (fd < 0) return;
    var off: usize = 0;
    var ok = true;
    while (off < ptx.len) {
        const n = S.write(fd, ptx.ptr + off, ptx.len - off);
        if (n <= 0) {
            ok = false;
            break;
        }
        off += @intCast(n);
    }
    _ = S.close(fd);
    if (ok) {
        if (S.rename(tmp_z.ptr, path.ptr) != 0) _ = S.unlink(tmp_z.ptr);
    } else {
        _ = S.unlink(tmp_z.ptr);
    }
}

test "CUDA NmaContext executes pfanm_hessian, dense_symv, csr_spmv, and dccm_accum" {
    if (comptime !enabled) return error.SkipZigTest;
    var diag: Diag = .{};
    var ctx = NmaContext.init(&diag) catch |err| {
        if (err == error.CudaUnavailable) return error.SkipZigTest;
        std.debug.print("CUDA init error: {s}\n", .{diag.message()});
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
    const b_rp = try ctx.allocBuffer(rp.items.len * @sizeOf(u32), &diag);
    defer b_rp.deinit();
    try ctx.uploadBytes(b_rp, std.mem.sliceAsBytes(rp.items), &diag);
    const b_ci = try ctx.allocBuffer(ci.items.len * @sizeOf(u32), &diag);
    defer b_ci.deinit();
    try ctx.uploadBytes(b_ci, std.mem.sliceAsBytes(ci.items), &diag);
    const b_vals = try ctx.allocBuffer(vals.items.len * @sizeOf(f32), &diag);
    defer b_vals.deinit();
    try ctx.uploadBytes(b_vals, std.mem.sliceAsBytes(vals.items), &diag);

    var hx: [dim]f32 = undefined;
    for (&hx, &x) |*d, s| d.* = @floatCast(s);
    var hy: [dim]f32 = undefined;
    const b_x = try ctx.allocBuffer(dim * @sizeOf(f32), &diag);
    defer b_x.deinit();
    const b_y = try ctx.allocBuffer(dim * @sizeOf(f32), &diag);
    defer b_y.deinit();
    try ctx.uploadBytes(b_x, std.mem.sliceAsBytes(&hx), &diag);
    try ctx.csrSpmvBuf(b_rp, b_ci, b_vals, b_x, b_y, dim, ci.items.len, 0.1, &diag);
    try ctx.downloadBytes(std.mem.sliceAsBytes(&hy), b_y, &diag);
    try ctx.sync(&diag);
    for (0..dim) |r| {
        try std.testing.expectApproxEqAbs(y_gpu[r], @as(f64, @floatCast(hy[r])), 1e-5);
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
