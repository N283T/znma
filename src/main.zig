const std = @import("std");
const build_options = @import("build_options");
const znma = @import("znma");
const commons = @import("zbiokit_commons");

const jsonl = commons.io.jsonl;
const linalg = znma.linalg;
const enm = znma.enm;
const analysis = znma.analysis;
const prs = znma.prs;
const mechanics = znma.mechanics;
const io_struct = znma.io_struct;

const usage_text =
    \\znma {s} — pure-Zig Normal Mode Analysis & sparse symmetric eigensolver
    \\
    \\USAGE:
    \\  znma <command> [OPTIONS]
    \\
    \\COMMANDS:
    \\  anm <input>                     Anisotropic Network Model (default cutoff 15.0 A)
    \\  gnm <input>                     Gaussian Network Model (default cutoff 10.0 A)
    \\  rtb <input>                     Rotations-Translations of Blocks ENM
    \\  prs <input>                     Perturbation Response Scanning (LRT effectiveness & sensitivity)
    \\  mechanics <input>               Analytical force constants, LRT inflation, leverage & Fast-DPA
    \\  overlap <ref> <target>          Conformational overlap & RMSIP between two structures
    \\  animate <input>                 Write multi-model PDB/mmCIF animation along a mode
    \\  version                         Print version
    \\  help                            Print this help message
    \\
    \\SUPPORTED INPUTS:
    \\  .pdb, .cif/.mmcif, .bcif (optionally compressed with .gz, .zst, .lz4)
    \\
    \\OPTIONS:
    \\  --solver dense|lanczos          Eigensolver (default: dense)
    \\  --device auto|cuda|metal|cpu    Compute backend (default: auto)
    \\  --model anm|pfanm|gnm|rtb       Model override (e.g. --model pfanm with anm/prs)
    \\  --pfanm                         Use parameter-free ANM (gamma / r^2 spring weight)
    \\  --modes K                       Number of lowest non-trivial modes (default: 20; 0=all)
    \\  --cutoff R                      Contact cutoff in Angstrom (0=all-pairs for pfanm)
    \\  --gamma G                       Spring constant (default: 1.0)
    \\  --block-size N                  Residues per RTB block (default: 5)
    \\  --chain ID                      Filter to a single chain ID
    \\  --threads N                     CPU threads for PRS/mechanics computation (default: 0=auto)
    \\  --prs-norm prody|rmsd|none      PRS normalization mode (default: prody)
    \\  --lining I0,I1,...              0-based CA lining indices for mechanics cavity observables
    \\  --center X,Y,Z                  Cavity center for mechanics (default: lining centroid)
    \\  --probes X,Y,Z;...              Semicolon-separated probe coords for binding leverage
    \\  --probes-b X,Y,Z;...            Second probe set for leverage coupling
    \\  --shell-radius R                Shell cutoff for LRT local strain ratio (default: 10.0)
    \\  --target-dr D                   Target radial expansion for LRT inflation (default: 1.0)
    \\  --occl-dist D                   Occlusion distance for binding leverage (default: 3.5)
    \\  --pair-cutoff R                 Pair distance cutoff for binding leverage (default: 15.0)
    \\  --delta-k K                     Virtual spring stiffening for Fast-DPA (default: 1.0)
    \\  --dpa-cutoff R                  Pair distance cutoff for Fast-DPA (default: 15.0)
    \\  --emit-disp                     Include LRT dx* displacement in mechanics JSON output
    \\  --mode M                        1-based mode index for animate (default: 1)
    \\  --frames N                      Number of frames for animate (default: 20)
    \\  --amplitude A                   Peak RMSD displacement in Angstrom (default: 2.0)
    \\  --format pdb|cif                Output format for animate (default: pdb)
    \\  --emit-vectors                  Include eigenvectors in JSON output
    \\  --emit-dccm                     Include N x N DCCM matrix in JSON output
    \\  --emit-matrix                   Include N x N raw response & PRS matrices in prs JSON output
    \\  --json                          Emit machine-readable JSON
    \\  --csv                           Emit CSV table (for prs/mechanics)
    \\  --out PATH                      Write output to PATH instead of stdout
    \\  -h, --help                      Show help
    \\  -V, --version                   Show version
    \\
;

const Command = enum {
    anm,
    gnm,
    rtb,
    prs,
    mechanics,
    overlap,
    animate,
    version,
    help,
};

const CliConfig = struct {
    cmd: Command = .help,
    input1: ?[]const u8 = null,
    input2: ?[]const u8 = null,
    solver: enm.SolverKind = .dense,
    device: enm.DeviceKind = .auto,
    model_override: ?enm.ModelKind = null,
    pfanm: bool = false,
    n_modes: usize = 20,
    cutoff: f64 = -1.0,
    gamma: f64 = 1.0,
    block_size: usize = 5,
    chain: ?[]const u8 = null,
    n_threads: usize = 0,
    prs_norm: prs.Normalization = .row_prody,
    lining_spec: ?[]const u8 = null,
    center_spec: ?[]const u8 = null,
    probes_spec: ?[]const u8 = null,
    probes_b_spec: ?[]const u8 = null,
    shell_radius: f64 = 10.0,
    target_dr: f64 = 1.0,
    occl_dist: f64 = 3.5,
    pair_cutoff: f64 = 15.0,
    delta_k: f64 = 1.0,
    dpa_cutoff: f64 = 15.0,
    emit_disp: bool = false,
    mode_idx_1based: usize = 1,
    n_frames: usize = 20,
    amplitude: f64 = 2.0,
    anim_fmt: AnimFormat = .pdb,
    emit_vectors: bool = false,
    emit_dccm: bool = false,
    emit_matrix: bool = false,
    json: bool = false,
    csv: bool = false,
    out_path: ?[]const u8 = null,
};

const AnimFormat = enum { pdb, cif };

fn fail(comptime fmt: []const u8, args: anytype) noreturn {
    std.debug.print("Error: " ++ fmt ++ "\n", args);
    std.process.exit(2);
}

fn parseArgs(args: []const []const u8) CliConfig {
    if (args.len < 2) return .{ .cmd = .help };

    var cfg: CliConfig = .{};
    const first = args[1];
    if (std.mem.eql(u8, first, "anm")) {
        cfg.cmd = .anm;
    } else if (std.mem.eql(u8, first, "gnm")) {
        cfg.cmd = .gnm;
    } else if (std.mem.eql(u8, first, "rtb")) {
        cfg.cmd = .rtb;
    } else if (std.mem.eql(u8, first, "prs")) {
        cfg.cmd = .prs;
    } else if (std.mem.eql(u8, first, "mechanics")) {
        cfg.cmd = .mechanics;
    } else if (std.mem.eql(u8, first, "overlap")) {
        cfg.cmd = .overlap;
    } else if (std.mem.eql(u8, first, "animate")) {
        cfg.cmd = .animate;
    } else if (std.mem.eql(u8, first, "version") or std.mem.eql(u8, first, "-V") or std.mem.eql(u8, first, "--version")) {
        return .{ .cmd = .version };
    } else if (std.mem.eql(u8, first, "help") or std.mem.eql(u8, first, "-h") or std.mem.eql(u8, first, "--help")) {
        return .{ .cmd = .help };
    } else {
        fail("unknown command '{s}' (run 'znma help')", .{first});
    }

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        const nextVal = struct {
            fn get(list: []const []const u8, idx: *usize, flag: []const u8) []const u8 {
                idx.* += 1;
                if (idx.* >= list.len) fail("{s} requires a value", .{flag});
                return list[idx.*];
            }
        }.get;

        if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            return .{ .cmd = .help };
        } else if (std.mem.eql(u8, a, "-V") or std.mem.eql(u8, a, "--version")) {
            return .{ .cmd = .version };
        } else if (std.mem.eql(u8, a, "--solver")) {
            const v = nextVal(args, &i, a);
            cfg.solver = enm.SolverKind.parse(v) orelse fail("invalid --solver '{s}' (dense|lanczos)", .{v});
        } else if (std.mem.eql(u8, a, "--device")) {
            const v = nextVal(args, &i, a);
            cfg.device = enm.DeviceKind.parse(v) orelse fail("invalid --device '{s}' (auto|cuda|metal|cpu)", .{v});
        } else if (std.mem.eql(u8, a, "--model")) {
            const v = nextVal(args, &i, a);
            if (std.ascii.eqlIgnoreCase(v, "anm")) {
                cfg.model_override = .anm;
            } else if (std.ascii.eqlIgnoreCase(v, "pfanm")) {
                cfg.model_override = .pfanm;
            } else if (std.ascii.eqlIgnoreCase(v, "gnm")) {
                cfg.model_override = .gnm;
            } else if (std.ascii.eqlIgnoreCase(v, "rtb")) {
                cfg.model_override = .rtb;
            } else {
                fail("invalid --model '{s}' (anm|pfanm|gnm|rtb)", .{v});
            }
        } else if (std.mem.eql(u8, a, "--pfanm")) {
            cfg.pfanm = true;
        } else if (std.mem.eql(u8, a, "--modes") or std.mem.eql(u8, a, "-k")) {
            const v = nextVal(args, &i, a);
            cfg.n_modes = std.fmt.parseInt(usize, v, 10) catch fail("invalid --modes '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--cutoff") or std.mem.eql(u8, a, "-c")) {
            const v = nextVal(args, &i, a);
            cfg.cutoff = std.fmt.parseFloat(f64, v) catch fail("invalid --cutoff '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--gamma")) {
            const v = nextVal(args, &i, a);
            cfg.gamma = std.fmt.parseFloat(f64, v) catch fail("invalid --gamma '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--block-size") or std.mem.eql(u8, a, "-b")) {
            const v = nextVal(args, &i, a);
            cfg.block_size = std.fmt.parseInt(usize, v, 10) catch fail("invalid --block-size '{s}'", .{v});
            if (cfg.block_size == 0) fail("--block-size must be >= 1", .{});
        } else if (std.mem.eql(u8, a, "--chain")) {
            cfg.chain = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--threads") or std.mem.eql(u8, a, "-t")) {
            const v = nextVal(args, &i, a);
            cfg.n_threads = std.fmt.parseInt(usize, v, 10) catch fail("invalid --threads '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--prs-norm")) {
            const v = nextVal(args, &i, a);
            cfg.prs_norm = prs.Normalization.parse(v) orelse fail("invalid --prs-norm '{s}' (prody|rmsd|none)", .{v});
        } else if (std.mem.eql(u8, a, "--lining")) {
            cfg.lining_spec = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--center")) {
            cfg.center_spec = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--probes")) {
            cfg.probes_spec = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--probes-b")) {
            cfg.probes_b_spec = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--shell-radius")) {
            const v = nextVal(args, &i, a);
            cfg.shell_radius = std.fmt.parseFloat(f64, v) catch fail("invalid --shell-radius '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--target-dr")) {
            const v = nextVal(args, &i, a);
            cfg.target_dr = std.fmt.parseFloat(f64, v) catch fail("invalid --target-dr '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--occl-dist")) {
            const v = nextVal(args, &i, a);
            cfg.occl_dist = std.fmt.parseFloat(f64, v) catch fail("invalid --occl-dist '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--pair-cutoff")) {
            const v = nextVal(args, &i, a);
            cfg.pair_cutoff = std.fmt.parseFloat(f64, v) catch fail("invalid --pair-cutoff '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--delta-k")) {
            const v = nextVal(args, &i, a);
            cfg.delta_k = std.fmt.parseFloat(f64, v) catch fail("invalid --delta-k '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--dpa-cutoff")) {
            const v = nextVal(args, &i, a);
            cfg.dpa_cutoff = std.fmt.parseFloat(f64, v) catch fail("invalid --dpa-cutoff '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--emit-disp")) {
            cfg.emit_disp = true;
        } else if (std.mem.eql(u8, a, "--mode")) {
            const v = nextVal(args, &i, a);
            cfg.mode_idx_1based = std.fmt.parseInt(usize, v, 10) catch fail("invalid --mode '{s}'", .{v});
            if (cfg.mode_idx_1based == 0) fail("--mode is 1-based (>= 1)", .{});
        } else if (std.mem.eql(u8, a, "--frames")) {
            const v = nextVal(args, &i, a);
            cfg.n_frames = std.fmt.parseInt(usize, v, 10) catch fail("invalid --frames '{s}'", .{v});
            if (cfg.n_frames == 0) fail("--frames must be >= 1", .{});
        } else if (std.mem.eql(u8, a, "--amplitude")) {
            const v = nextVal(args, &i, a);
            cfg.amplitude = std.fmt.parseFloat(f64, v) catch fail("invalid --amplitude '{s}'", .{v});
        } else if (std.mem.eql(u8, a, "--format")) {
            const v = nextVal(args, &i, a);
            if (std.ascii.eqlIgnoreCase(v, "pdb")) {
                cfg.anim_fmt = .pdb;
            } else if (std.ascii.eqlIgnoreCase(v, "cif") or std.ascii.eqlIgnoreCase(v, "mmcif")) {
                cfg.anim_fmt = .cif;
            } else {
                fail("invalid --format '{s}' (pdb|cif)", .{v});
            }
        } else if (std.mem.eql(u8, a, "--emit-vectors")) {
            cfg.emit_vectors = true;
        } else if (std.mem.eql(u8, a, "--emit-dccm")) {
            cfg.emit_dccm = true;
        } else if (std.mem.eql(u8, a, "--emit-matrix")) {
            cfg.emit_matrix = true;
        } else if (std.mem.eql(u8, a, "--json")) {
            cfg.json = true;
        } else if (std.mem.eql(u8, a, "--csv")) {
            cfg.csv = true;
        } else if (std.mem.eql(u8, a, "--out") or std.mem.eql(u8, a, "-o")) {
            cfg.out_path = nextVal(args, &i, a);
        } else if (std.mem.startsWith(u8, a, "-")) {
            fail("unknown option '{s}'", .{a});
        } else {
            if (cfg.input1 == null) {
                cfg.input1 = a;
            } else if (cfg.input2 == null) {
                cfg.input2 = a;
            } else {
                fail("unexpected positional argument '{s}'", .{a});
            }
        }
    }
    return cfg;
}

fn writeOutput(io: std.Io, out_path: ?[]const u8, data: []const u8) !void {
    if (out_path) |p| {
        const f = std.Io.Dir.cwd().createFile(io, p, .{}) catch |err| {
            fail("cannot create '{s}': {s}", .{ p, @errorName(err) });
        };
        defer f.close(io);
        var buf: [64 * 1024]u8 = undefined;
        var fw = f.writerStreaming(io, &buf);
        try fw.interface.writeAll(data);
        try fw.interface.flush();
    } else {
        var buf: [64 * 1024]u8 = undefined;
        var stdout = std.Io.File.stdout().writer(io, &buf);
        try stdout.interface.writeAll(data);
        try stdout.interface.flush();
    }
}

fn writeJsonFloatArray(jw: *jsonl.JsonWriter, values: []const f64) !void {
    try jw.beginArray();
    for (values) |v| {
        try jw.writeFloat(v);
    }
    try jw.endArray();
}

fn runSingleModel(allocator: std.mem.Allocator, io: std.Io, cfg: CliConfig, base_model: enm.ModelKind) !void {
    const path = cfg.input1 orelse fail("{s} requires an input structure file", .{base_model.name()});
    const model: enm.ModelKind = if (cfg.model_override) |mo| mo else if (cfg.pfanm and base_model == .anm) .pfanm else base_model;

    var st = io_struct.loadCaNodes(allocator, io, path, .{ .chain = cfg.chain }) catch |err| {
        fail("{s}: {s}", .{ path, @errorName(err) });
    };
    defer st.deinit();

    const t0 = std.Io.Clock.awake.now(io);
    var res = enm.solve(allocator, st.coords, .{
        .model = model,
        .solver = cfg.solver,
        .device = cfg.device,
        .n_modes = cfg.n_modes,
        .cutoff = cfg.cutoff,
        .gamma = cfg.gamma,
        .block_size = cfg.block_size,
    }) catch |err| {
        fail("solve failed: {s}", .{@errorName(err)});
    };
    defer res.deinit();
    const t1 = std.Io.Clock.awake.now(io);
    const elapsed_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;

    const msf = try analysis.calcMsf(allocator, &res, 0);
    defer allocator.free(msf);
    const exp_b = try st.expBFactors(allocator);
    defer allocator.free(exp_b);
    var bf = try analysis.calcBFactors(allocator, msf, exp_b);
    defer bf.deinit();

    var collectivity = try allocator.alloc(f64, res.n_modes);
    defer allocator.free(collectivity);
    for (0..res.n_modes) |m| {
        collectivity[m] = try analysis.calcCollectivity(&res, m);
    }

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const w = &out.writer;

    if (cfg.json) {
        var dccm_buf: ?[]f64 = null;
        defer if (dccm_buf) |db| allocator.free(db);
        var dccm_dev: enm.DeviceKind = .cpu;
        if (cfg.emit_dccm) {
            dccm_buf = try analysis.calcDccmWithDevice(allocator, &res, 0, cfg.device, &dccm_dev);
        }

        var jw = jsonl.JsonWriter.init(w);
        try jw.beginObject();
        try jw.fieldString("model", res.model.name());
        try jw.fieldString("solver", res.solver.name());
        try jw.fieldString("device", res.device_used.name());
        if (cfg.emit_dccm) {
            try jw.fieldString("dccm_device", dccm_dev.name());
        }
        try jw.fieldString("input", path);
        try jw.fieldInt("n_nodes", res.n_nodes);
        try jw.fieldInt("dim", res.dim);
        try jw.fieldInt("reduced_dim", res.reduced_dim);
        try jw.fieldInt("zero_modes_skipped", res.zero_modes_skipped);
        try jw.fieldInt("n_components", res.n_components);
        try jw.fieldInt("n_modes", res.n_modes);
        try jw.fieldFloat("cutoff", res.cutoff);
        try jw.fieldFloat("gamma", res.gamma);
        if (res.model == .rtb) {
            try jw.fieldInt("block_size", res.block_size);
            try jw.fieldInt("n_blocks", res.n_blocks);
        }
        try jw.fieldFloat("bfactor_pearson_r", bf.pearson_r);
        try jw.fieldFloat("bfactor_scale", bf.scale);
        try jw.fieldFloat("elapsed_ms", elapsed_ms);

        try jw.fieldKey("eigenvalues");
        try writeJsonFloatArray(&jw, res.eigenvalues);
        try jw.fieldKey("zero_eigenvalues");
        try writeJsonFloatArray(&jw, res.zero_eigenvalues[0..res.zero_modes_skipped]);
        try jw.fieldKey("collectivity");
        try writeJsonFloatArray(&jw, collectivity);
        try jw.fieldKey("msf");
        try writeJsonFloatArray(&jw, msf);
        try jw.fieldKey("theo_bfactors");
        try writeJsonFloatArray(&jw, bf.theo_b);
        try jw.fieldKey("exp_bfactors");
        try writeJsonFloatArray(&jw, exp_b);

        if (cfg.emit_vectors) {
            try jw.fieldKey("eigenvectors");
            try jw.beginArray();
            for (0..res.n_modes) |m| {
                try writeJsonFloatArray(&jw, res.mode(m));
            }
            try jw.endArray();
        }
        if (dccm_buf) |dccm| {
            try jw.fieldKey("dccm");
            try jw.beginArray();
            for (0..res.n_nodes) |r| {
                try writeJsonFloatArray(&jw, dccm[r * res.n_nodes .. (r + 1) * res.n_nodes]);
            }
            try jw.endArray();
        }

        try jw.endObject();
        try w.writeByte('\n');
    } else {
        try w.print(
            "znma {s} ({s}, {s}) | nodes={d} dim={d} reduced={d} comps={d} cutoff={d:.2} A | modes={d} | bfactor_r={d:.4} | {d:.2} ms\n",
            .{ res.model.name(), res.solver.name(), res.device_used.name(), res.n_nodes, res.dim, res.reduced_dim, res.n_components, res.cutoff, res.n_modes, bf.pearson_r, elapsed_ms },
        );
        try w.writeAll("mode\teigenvalue\tcollectivity\n");
        for (0..res.n_modes) |m| {
            try w.print("{d}\t{d:.10}\t{d:.6}\n", .{ m + 1, res.eigenvalues[m], collectivity[m] });
        }
    }

    try writeOutput(io, cfg.out_path, out.written());
}

fn runPrs(allocator: std.mem.Allocator, io: std.Io, cfg: CliConfig) !void {
    const path = cfg.input1 orelse fail("prs requires an input structure file", .{});
    const model: enm.ModelKind = if (cfg.model_override) |mo| mo else if (cfg.pfanm) .pfanm else .anm;

    var st = io_struct.loadCaNodes(allocator, io, path, .{ .chain = cfg.chain }) catch |err| {
        fail("{s}: {s}", .{ path, @errorName(err) });
    };
    defer st.deinit();

    const t0 = std.Io.Clock.awake.now(io);
    var res = enm.solve(allocator, st.coords, .{
        .model = model,
        .solver = cfg.solver,
        .device = cfg.device,
        .n_modes = cfg.n_modes,
        .cutoff = cfg.cutoff,
        .gamma = cfg.gamma,
        .block_size = cfg.block_size,
    }) catch |err| {
        fail("solve failed: {s}", .{@errorName(err)});
    };
    defer res.deinit();

    var p = prs.calcPrs(allocator, &res, .{
        .n_modes = cfg.n_modes,
        .normalization = cfg.prs_norm,
        .n_threads = cfg.n_threads,
    }) catch |err| {
        fail("prs failed: {s}", .{@errorName(err)});
    };
    defer p.deinit();
    const t1 = std.Io.Clock.awake.now(io);
    const elapsed_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const w = &out.writer;

    if (cfg.json) {
        var jw = jsonl.JsonWriter.init(w);
        try jw.beginObject();
        try jw.fieldString("model", res.model.name());
        try jw.fieldString("solver", res.solver.name());
        try jw.fieldString("device", res.device_used.name());
        try jw.fieldString("prs_norm", p.normalization.name());
        try jw.fieldBool("exclude_diagonal", p.exclude_diagonal);
        try jw.fieldString("input", path);
        try jw.fieldInt("n_nodes", p.n_nodes);
        try jw.fieldInt("n_modes_used", p.n_modes_used);
        try jw.fieldFloat("cutoff", res.cutoff);
        try jw.fieldFloat("gamma", res.gamma);
        try jw.fieldFloat("elapsed_ms", elapsed_ms);

        try jw.fieldKey("eigenvalues");
        try writeJsonFloatArray(&jw, res.eigenvalues);
        try jw.fieldKey("effectiveness");
        try writeJsonFloatArray(&jw, p.effectiveness);
        try jw.fieldKey("sensitivity");
        try writeJsonFloatArray(&jw, p.sensitivity);
        try jw.fieldKey("effectiveness_minmax");
        try writeJsonFloatArray(&jw, p.effectiveness_minmax);
        try jw.fieldKey("sensitivity_minmax");
        try writeJsonFloatArray(&jw, p.sensitivity_minmax);
        try jw.fieldKey("effectiveness_zscore");
        try writeJsonFloatArray(&jw, p.effectiveness_zscore);
        try jw.fieldKey("sensitivity_zscore");
        try writeJsonFloatArray(&jw, p.sensitivity_zscore);
        try jw.fieldKey("raw_mean_response");
        try writeJsonFloatArray(&jw, p.raw_mean_response);
        try jw.fieldKey("compliance");
        try writeJsonFloatArray(&jw, p.compliance);

        if (cfg.emit_vectors) {
            try jw.fieldKey("eigenvectors");
            try jw.beginArray();
            for (0..res.n_modes) |m| {
                try writeJsonFloatArray(&jw, res.mode(m));
            }
            try jw.endArray();
        }
        if (cfg.emit_matrix) {
            try jw.fieldKey("response");
            try jw.beginArray();
            for (0..p.n_nodes) |r| {
                try writeJsonFloatArray(&jw, p.response[r * p.n_nodes .. (r + 1) * p.n_nodes]);
            }
            try jw.endArray();

            try jw.fieldKey("prs_matrix");
            try jw.beginArray();
            for (0..p.n_nodes) |r| {
                try writeJsonFloatArray(&jw, p.prs_matrix[r * p.n_nodes .. (r + 1) * p.n_nodes]);
            }
            try jw.endArray();
        }

        try jw.endObject();
        try w.writeByte('\n');
    } else if (cfg.csv) {
        try w.writeAll("index,chain,res_seq,res_name,effectiveness,sensitivity,effectiveness_minmax,sensitivity_minmax,effectiveness_zscore,sensitivity_zscore,raw_mean_response,compliance\n");
        for (st.nodes, 0..) |nd, i| {
            try w.print(
                "{d},{s},{d},{s},{d:.10},{d:.10},{d:.10},{d:.10},{d:.10},{d:.10},{d:.10},{d:.10}\n",
                .{
                    i,
                    nd.chainSlice(),
                    nd.res_seq,
                    nd.resNameSlice(),
                    p.effectiveness[i],
                    p.sensitivity[i],
                    p.effectiveness_minmax[i],
                    p.sensitivity_minmax[i],
                    p.effectiveness_zscore[i],
                    p.sensitivity_zscore[i],
                    p.raw_mean_response[i],
                    p.compliance[i],
                },
            );
        }
    } else {
        try w.print(
            "znma prs ({s}, {s}, norm={s}) | nodes={d} modes={d} cutoff={d:.2} A | {d:.2} ms\n",
            .{ res.model.name(), res.solver.name(), p.normalization.name(), p.n_nodes, p.n_modes_used, res.cutoff, elapsed_ms },
        );
        try w.writeAll("index\tchain\tres_seq\tres_name\teffectiveness\tsensitivity\tcompliance\n");
        for (st.nodes, 0..) |nd, i| {
            try w.print(
                "{d}\t{s}\t{d}\t{s}\t{d:.8}\t{d:.8}\t{d:.8}\n",
                .{ i, nd.chainSlice(), nd.res_seq, nd.resNameSlice(), p.effectiveness[i], p.sensitivity[i], p.compliance[i] },
            );
        }
    }

    try writeOutput(io, cfg.out_path, out.written());
}

fn parseIndexList(allocator: std.mem.Allocator, spec: []const u8) ![]usize {
    var list: std.ArrayList(usize) = .empty;
    errdefer list.deinit(allocator);
    var it = std.mem.tokenizeScalar(u8, spec, ',');
    while (it.next()) |tok| {
        const trimmed = std.mem.trim(u8, tok, " \t");
        if (trimmed.len == 0) continue;
        const idx = std.fmt.parseInt(usize, trimmed, 10) catch fail("invalid residue index '{s}'", .{trimmed});
        try list.append(allocator, idx);
    }
    if (list.items.len == 0) fail("empty residue index list '{s}'", .{spec});
    return list.toOwnedSlice(allocator);
}

fn parseVec3(spec: []const u8) commons.geom.Vec3 {
    var it = std.mem.tokenizeScalar(u8, spec, ',');
    const sx = it.next() orelse fail("invalid 3D coordinate '{s}' (expected X,Y,Z)", .{spec});
    const sy = it.next() orelse fail("invalid 3D coordinate '{s}' (expected X,Y,Z)", .{spec});
    const sz = it.next() orelse fail("invalid 3D coordinate '{s}' (expected X,Y,Z)", .{spec});
    if (it.next() != null) fail("invalid 3D coordinate '{s}' (expected X,Y,Z)", .{spec});
    const x = std.fmt.parseFloat(f64, std.mem.trim(u8, sx, " \t")) catch fail("invalid x coordinate '{s}'", .{sx});
    const y = std.fmt.parseFloat(f64, std.mem.trim(u8, sy, " \t")) catch fail("invalid y coordinate '{s}'", .{sy});
    const z = std.fmt.parseFloat(f64, std.mem.trim(u8, sz, " \t")) catch fail("invalid z coordinate '{s}'", .{sz});
    return commons.geom.Vec3.init(x, y, z);
}

fn parseVec3List(allocator: std.mem.Allocator, spec: []const u8) ![]commons.geom.Vec3 {
    var list: std.ArrayList(commons.geom.Vec3) = .empty;
    errdefer list.deinit(allocator);
    var it = std.mem.tokenizeScalar(u8, spec, ';');
    while (it.next()) |tok| {
        const trimmed = std.mem.trim(u8, tok, " \t");
        if (trimmed.len == 0) continue;
        try list.append(allocator, parseVec3(trimmed));
    }
    if (list.items.len == 0) fail("empty probe coordinate list '{s}'", .{spec});
    return list.toOwnedSlice(allocator);
}

fn writeRigidityJson(jw: *jsonl.JsonWriter, c: mechanics.WallRigidityContrast) !void {
    try jw.beginObject();
    try jw.fieldFloat("mean_k", c.mean_k);
    try jw.fieldFloat("std_k", c.std_k);
    try jw.fieldFloat("cv_k", c.cv_k);
    try jw.fieldFloat("max_k", c.max_k);
    try jw.fieldFloat("min_k", c.min_k);
    try jw.endObject();
}

fn writeLeverageJson(jw: *jsonl.JsonWriter, lev: *const mechanics.BindingLeverageResult) !void {
    try jw.beginObject();
    try jw.fieldString("weighting", lev.weighting.name());
    try jw.fieldInt("n_modes_used", lev.n_modes_used);
    try jw.fieldInt("n_occluded_pairs", lev.n_occluded_pairs);
    try jw.fieldFloat("leverage", lev.leverage);
    try jw.fieldKey("leverage_mode");
    try writeJsonFloatArray(jw, lev.leverage_mode);
    try jw.endObject();
}

fn runMechanics(allocator: std.mem.Allocator, io: std.Io, cfg: CliConfig) !void {
    const path = cfg.input1 orelse fail("mechanics requires an input structure file", .{});
    const model: enm.ModelKind = if (cfg.model_override) |mo| mo else if (cfg.pfanm) .pfanm else .anm;
    if (model == .gnm) fail("mechanics requires a 3D model (anm, pfanm, or rtb)", .{});

    var st = io_struct.loadCaNodes(allocator, io, path, .{ .chain = cfg.chain }) catch |err| {
        fail("{s}: {s}", .{ path, @errorName(err) });
    };
    defer st.deinit();

    const t0 = std.Io.Clock.awake.now(io);
    var res = enm.solve(allocator, st.coords, .{
        .model = model,
        .solver = cfg.solver,
        .device = cfg.device,
        .n_modes = cfg.n_modes,
        .cutoff = cfg.cutoff,
        .gamma = cfg.gamma,
        .block_size = cfg.block_size,
    }) catch |err| {
        fail("solve failed: {s}", .{@errorName(err)});
    };
    defer res.deinit();

    var fc = mechanics.residueForceConstants(allocator, &res, st.coords, .{
        .n_modes = cfg.n_modes,
        .n_threads = cfg.n_threads,
    }) catch |err| {
        fail("force constants failed: {s}", .{@errorName(err)});
    };
    defer fc.deinit();

    const all_idx = try allocator.alloc(usize, st.coords.len);
    defer allocator.free(all_idx);
    for (all_idx, 0..) |*slot, idx| slot.* = idx;
    const summary = try mechanics.wallRigidityContrast(fc.force_constants, all_idx);

    const lining_opt: ?[]usize = if (cfg.lining_spec) |s| try parseIndexList(allocator, s) else null;
    defer if (lining_opt) |l| allocator.free(l);

    var center_opt: ?commons.geom.Vec3 = if (cfg.center_spec) |s| parseVec3(s) else null;
    if (center_opt == null) {
        if (lining_opt) |lining| {
            var acc = commons.geom.Vec3.zero;
            for (lining) |idx| {
                if (idx >= st.coords.len) fail("lining index {d} out of bounds (n_nodes={d})", .{ idx, st.coords.len });
                acc = acc.add(st.coords[idx]);
            }
            center_opt = acc.scale(1.0 / @as(f64, @floatFromInt(lining.len)));
        }
    }

    const probes_owned: ?[]commons.geom.Vec3 = if (cfg.probes_spec) |s| try parseVec3List(allocator, s) else null;
    defer if (probes_owned) |p| allocator.free(p);
    var single_probe: [1]commons.geom.Vec3 = undefined;
    const probes_slice: ?[]const commons.geom.Vec3 = if (probes_owned) |p|
        p
    else if (center_opt) |c| blk: {
        single_probe[0] = c;
        break :blk single_probe[0..1];
    } else null;

    const probes_b_opt: ?[]commons.geom.Vec3 = if (cfg.probes_b_spec) |s| try parseVec3List(allocator, s) else null;
    defer if (probes_b_opt) |p| allocator.free(p);

    var disp_buf: ?[]f64 = null;
    defer if (disp_buf) |d| allocator.free(d);
    if (cfg.emit_disp and lining_opt != null) {
        disp_buf = try allocator.alloc(f64, res.dim);
    }

    const infl_opt: ?mechanics.LrtInflationResult = if (lining_opt) |lining|
        mechanics.directedLrtInflation(allocator, &res, st.coords, center_opt.?, lining, .{
            .shell_radius = cfg.shell_radius,
            .target_dr = cfg.target_dr,
            .n_modes = cfg.n_modes,
            .n_threads = cfg.n_threads,
            .out_disp = disp_buf,
        }) catch |err| fail("directedLrtInflation failed: {s}", .{@errorName(err)})
    else
        null;

    const wall_opt: ?mechanics.WallRigidityContrast = if (lining_opt) |lining|
        mechanics.wallRigidityContrast(fc.force_constants, lining) catch |err| fail("wallRigidityContrast failed: {s}", .{@errorName(err)})
    else
        null;

    const dpa_opt: ?mechanics.FastDpaResult = if (lining_opt) |lining|
        mechanics.fastDpaEntropy(allocator, &res, st.coords, lining, .{
            .delta_k = cfg.delta_k,
            .rc = cfg.dpa_cutoff,
            .n_modes = cfg.n_modes,
            .n_threads = cfg.n_threads,
        }) catch |err| fail("fastDpaEntropy failed: {s}", .{@errorName(err)})
    else
        null;

    var lev_unit_opt: ?mechanics.BindingLeverageResult = if (probes_slice) |probes|
        mechanics.bindingLeverage(allocator, &res, st.coords, probes, .{
            .occl_dist = cfg.occl_dist,
            .pair_cutoff = cfg.pair_cutoff,
            .weighting = .unit,
            .n_modes = cfg.n_modes,
            .n_threads = cfg.n_threads,
        }) catch |err| fail("bindingLeverage(unit) failed: {s}", .{@errorName(err)})
    else
        null;
    defer if (lev_unit_opt) |*lv| lv.deinit();

    var lev_therm_opt: ?mechanics.BindingLeverageResult = if (probes_slice) |probes|
        mechanics.bindingLeverage(allocator, &res, st.coords, probes, .{
            .occl_dist = cfg.occl_dist,
            .pair_cutoff = cfg.pair_cutoff,
            .weighting = .thermal,
            .n_modes = cfg.n_modes,
            .n_threads = cfg.n_threads,
        }) catch |err| fail("bindingLeverage(thermal) failed: {s}", .{@errorName(err)})
    else
        null;
    defer if (lev_therm_opt) |*lv| lv.deinit();

    var lc_unit_opt: ?f64 = null;
    var lc_therm_opt: ?f64 = null;
    if (probes_b_opt) |probes_b| {
        if (lev_unit_opt) |*lu| {
            var lu_b = mechanics.bindingLeverage(allocator, &res, st.coords, probes_b, .{
                .occl_dist = cfg.occl_dist,
                .pair_cutoff = cfg.pair_cutoff,
                .weighting = .unit,
                .n_modes = cfg.n_modes,
                .n_threads = cfg.n_threads,
            }) catch |err| fail("bindingLeverage(unit, probes-b) failed: {s}", .{@errorName(err)});
            defer lu_b.deinit();
            lc_unit_opt = try mechanics.leverageCoupling(lu.leverage_mode, lu_b.leverage_mode);
        }
        if (lev_therm_opt) |*lt| {
            var lt_b = mechanics.bindingLeverage(allocator, &res, st.coords, probes_b, .{
                .occl_dist = cfg.occl_dist,
                .pair_cutoff = cfg.pair_cutoff,
                .weighting = .thermal,
                .n_modes = cfg.n_modes,
                .n_threads = cfg.n_threads,
            }) catch |err| fail("bindingLeverage(thermal, probes-b) failed: {s}", .{@errorName(err)});
            defer lt_b.deinit();
            lc_therm_opt = try mechanics.leverageCoupling(lt.leverage_mode, lt_b.leverage_mode);
        }
    }

    const t1 = std.Io.Clock.awake.now(io);
    const elapsed_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const w = &out.writer;

    if (cfg.json) {
        var jw = jsonl.JsonWriter.init(w);
        try jw.beginObject();
        try jw.fieldString("model", res.model.name());
        try jw.fieldString("solver", res.solver.name());
        try jw.fieldString("device", res.device_used.name());
        try jw.fieldString("input", path);
        try jw.fieldInt("n_nodes", fc.n_nodes);
        try jw.fieldInt("n_modes_used", fc.n_modes_used);
        try jw.fieldFloat("cutoff", res.cutoff);
        try jw.fieldFloat("gamma", res.gamma);
        try jw.fieldFloat("elapsed_ms", elapsed_ms);

        try jw.fieldKey("stiffness_summary");
        try writeRigidityJson(&jw, summary);

        try jw.fieldKey("eigenvalues");
        try writeJsonFloatArray(&jw, res.eigenvalues);
        try jw.fieldKey("force_constants");
        try writeJsonFloatArray(&jw, fc.force_constants);
        try jw.fieldKey("variance");
        try writeJsonFloatArray(&jw, fc.variance);

        if (wall_opt) |wall| {
            try jw.fieldKey("wall_rigidity");
            try writeRigidityJson(&jw, wall);
        }
        if (infl_opt) |infl| {
            try jw.fieldKey("lrt_inflation");
            try jw.beginObject();
            try jw.fieldFloat("chi_open", infl.chi_open);
            try jw.fieldFloat("min_elastic_energy", infl.min_elastic_energy);
            try jw.fieldFloat("self_compliance", infl.self_compliance);
            try jw.fieldFloat("coop_ratio", infl.coop_ratio);
            try jw.fieldFloat("local_strain_ratio", infl.local_strain_ratio);
            try jw.fieldInt("dominant_mode", infl.dominant_mode);
            try jw.fieldFloat("dominant_mode_fraction", infl.dominant_mode_fraction);
            try jw.fieldInt("n_modes_used", infl.n_modes_used);
            if (disp_buf) |d| {
                try jw.fieldKey("disp");
                try writeJsonFloatArray(&jw, d);
            }
            try jw.endObject();
        }
        if (lev_unit_opt) |*lu| {
            try jw.fieldKey("binding_leverage_unit");
            try writeLeverageJson(&jw, lu);
        }
        if (lev_therm_opt) |*lt| {
            try jw.fieldKey("binding_leverage_thermal");
            try writeLeverageJson(&jw, lt);
        }
        if (lc_unit_opt) |lcu| {
            try jw.fieldFloat("leverage_coupling_unit", lcu);
        }
        if (lc_therm_opt) |lct| {
            try jw.fieldFloat("leverage_coupling_thermal", lct);
        }
        if (dpa_opt) |dpa| {
            try jw.fieldKey("fast_dpa");
            try jw.beginObject();
            try jw.fieldFloat("entropy", dpa.entropy);
            try jw.fieldInt("n_springs", dpa.n_springs);
            try jw.fieldInt("n_modes_used", dpa.n_modes_used);
            try jw.fieldFloat("total_dlam", dpa.total_dlam);
            try jw.fieldInt("dominant_mode", dpa.dominant_mode);
            try jw.fieldFloat("dominant_mode_entropy", dpa.dominant_mode_entropy);
            try jw.endObject();
        }
        if (cfg.emit_vectors) {
            try jw.fieldKey("eigenvectors");
            try jw.beginArray();
            for (0..res.n_modes) |m| {
                try writeJsonFloatArray(&jw, res.mode(m));
            }
            try jw.endArray();
        }

        try jw.endObject();
        try w.writeByte('\n');
    } else if (cfg.csv) {
        try w.writeAll("index,chain,res_seq,res_name,force_constant,variance\n");
        for (st.nodes, 0..) |nd, i| {
            try w.print(
                "{d},{s},{d},{s},{d:.10},{d:.10}\n",
                .{ i, nd.chainSlice(), nd.res_seq, nd.resNameSlice(), fc.force_constants[i], fc.variance[i] },
            );
        }
    } else {
        try w.print(
            "znma mechanics ({s}, {s}) | nodes={d} modes={d} cutoff={d:.2} A | mean_k={d:.4} std_k={d:.4} cv_k={d:.4} min_k={d:.4} max_k={d:.4} | {d:.2} ms\n",
            .{ res.model.name(), res.solver.name(), fc.n_nodes, fc.n_modes_used, res.cutoff, summary.mean_k, summary.std_k, summary.cv_k, summary.min_k, summary.max_k, elapsed_ms },
        );
        if (infl_opt) |infl| {
            try w.print(
                "lrt_inflation | chi_open={d:.6} min_E={d:.6} self_comp={d:.6} coop={d:.6} local_strain={d:.6} dom_mode={d}\n",
                .{ infl.chi_open, infl.min_elastic_energy, infl.self_compliance, infl.coop_ratio, infl.local_strain_ratio, infl.dominant_mode },
            );
        }
        if (lev_unit_opt) |lu| {
            try w.print(
                "binding_leverage | occluded_pairs={d} unit={d:.6} thermal={d:.6}\n",
                .{ lu.n_occluded_pairs, lu.leverage, if (lev_therm_opt) |lt| lt.leverage else 0.0 },
            );
        }
        if (dpa_opt) |dpa| {
            try w.print(
                "fast_dpa | springs={d} entropy={d:.6} total_dlam={d:.6} dom_mode={d}\n",
                .{ dpa.n_springs, dpa.entropy, dpa.total_dlam, dpa.dominant_mode },
            );
        }
        try w.writeAll("index\tchain\tres_seq\tres_name\tforce_constant\tvariance\n");
        for (st.nodes, 0..) |nd, i| {
            try w.print(
                "{d}\t{s}\t{d}\t{s}\t{d:.8}\t{d:.8}\n",
                .{ i, nd.chainSlice(), nd.res_seq, nd.resNameSlice(), fc.force_constants[i], fc.variance[i] },
            );
        }
    }

    try writeOutput(io, cfg.out_path, out.written());
}

fn runOverlap(allocator: std.mem.Allocator, io: std.Io, cfg: CliConfig) !void {
    const p1 = cfg.input1 orelse fail("overlap requires <ref> <target>", .{});
    const p2 = cfg.input2 orelse fail("overlap requires <ref> <target>", .{});

    var s1 = io_struct.loadCaNodes(allocator, io, p1, .{ .chain = cfg.chain }) catch |err| {
        fail("{s}: {s}", .{ p1, @errorName(err) });
    };
    defer s1.deinit();
    var s2 = io_struct.loadCaNodes(allocator, io, p2, .{ .chain = cfg.chain }) catch |err| {
        fail("{s}: {s}", .{ p2, @errorName(err) });
    };
    defer s2.deinit();

    if (s1.coords.len != s2.coords.len) {
        fail("CA count mismatch ({d} vs {d}); pass --chain to match a single chain", .{ s1.coords.len, s2.coords.len });
    }

    const model: enm.ModelKind = if (cfg.model_override) |mo| mo else if (cfg.pfanm) .pfanm else .anm;
    if (model == .gnm) fail("overlap requires a 3D model (anm, pfanm, or rtb)", .{});

    var r1 = try enm.solve(allocator, s1.coords, .{
        .model = model,
        .solver = cfg.solver,
        .device = cfg.device,
        .n_modes = cfg.n_modes,
        .cutoff = cfg.cutoff,
        .gamma = cfg.gamma,
        .block_size = cfg.block_size,
    });
    defer r1.deinit();

    var r2 = try enm.solve(allocator, s2.coords, .{
        .model = model,
        .solver = cfg.solver,
        .device = cfg.device,
        .n_modes = cfg.n_modes,
        .cutoff = cfg.cutoff,
        .gamma = cfg.gamma,
        .block_size = cfg.block_size,
    });
    defer r2.deinit();

    var ov = try analysis.calcConformationalOverlap(allocator, s1.coords, s2.coords, &r1, r1.n_modes);
    defer ov.deinit();

    // Superpose r2 coordinates frame? Align vectors via Kabsch rotation of s2->s1 for RMSIP.
    const fit = try commons.geom.kabsch(s2.coords, s1.coords);
    for (0..r2.n_modes) |m| {
        const v = r2.eigenvectors[m * r2.dim .. (m + 1) * r2.dim];
        for (0..r2.n_nodes) |i| {
            const rot_v = commons.geom.mat3MulVec(fit.rotation, commons.geom.Vec3.init(v[3 * i], v[3 * i + 1], v[3 * i + 2]));
            v[3 * i + 0] = rot_v.x;
            v[3 * i + 1] = rot_v.y;
            v[3 * i + 2] = rot_v.z;
        }
    }
    const rmsip = try analysis.calcRmsip(&r1, &r2, @min(r1.n_modes, 10), @min(r2.n_modes, 10));

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const w = &out.writer;

    if (cfg.json) {
        var jw = jsonl.JsonWriter.init(w);
        try jw.beginObject();
        try jw.fieldString("ref", p1);
        try jw.fieldString("target", p2);
        try jw.fieldString("model", model.name());
        try jw.fieldString("device", r1.device_used.name());
        try jw.fieldInt("n_nodes", s1.coords.len);
        try jw.fieldInt("n_modes", ov.n_modes);
        try jw.fieldFloat("rmsd", ov.rmsd);
        try jw.fieldFloat("disp_norm", ov.disp_norm);
        try jw.fieldInt("best_mode", ov.best_mode_idx + 1);
        try jw.fieldFloat("best_mode_overlap", ov.best_mode_overlap);
        try jw.fieldFloat("rmsip_10", rmsip);
        try jw.fieldKey("mode_overlaps");
        try writeJsonFloatArray(&jw, ov.mode_overlaps);
        try jw.fieldKey("cumulative_overlaps");
        try writeJsonFloatArray(&jw, ov.cumulative_overlaps);
        try jw.endObject();
        try w.writeByte('\n');
    } else {
        try w.print(
            "znma overlap ({s}) | nodes={d} | rmsd={d:.4} A | best_mode={d} (|overlap|={d:.4}) | rmsip_10={d:.4}\n",
            .{ model.name(), s1.coords.len, ov.rmsd, ov.best_mode_idx + 1, ov.best_mode_overlap, rmsip },
        );
        try w.writeAll("mode\toverlap\tcumulative\n");
        for (0..ov.n_modes) |m| {
            try w.print("{d}\t{d:.6}\t{d:.6}\n", .{ m + 1, ov.mode_overlaps[m], ov.cumulative_overlaps[m] });
        }
    }

    try writeOutput(io, cfg.out_path, out.written());
}

fn runAnimate(allocator: std.mem.Allocator, io: std.Io, cfg: CliConfig) !void {
    const path = cfg.input1 orelse fail("animate requires an input structure file", .{});
    const model: enm.ModelKind = if (cfg.model_override) |mo| mo else if (cfg.pfanm) .pfanm else .anm;
    if (model == .gnm) fail("animate requires a 3D model (anm, pfanm, or rtb)", .{});

    var st = io_struct.loadCaNodes(allocator, io, path, .{ .chain = cfg.chain }) catch |err| {
        fail("{s}: {s}", .{ path, @errorName(err) });
    };
    defer st.deinit();

    const k_solve = @max(cfg.n_modes, cfg.mode_idx_1based);
    var res = try enm.solve(allocator, st.coords, .{
        .model = model,
        .solver = cfg.solver,
        .device = cfg.device,
        .n_modes = k_solve,
        .cutoff = cfg.cutoff,
        .gamma = cfg.gamma,
        .block_size = cfg.block_size,
    });
    defer res.deinit();

    const mode_idx = cfg.mode_idx_1based - 1;
    if (mode_idx >= res.n_modes) fail("--mode {d} exceeds available modes ({d})", .{ cfg.mode_idx_1based, res.n_modes });

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();

    switch (cfg.anim_fmt) {
        .pdb => try analysis.writeModeAnimationPdb(&out.writer, st.nodes, res.mode(mode_idx), cfg.n_frames, cfg.amplitude),
        .cif => try analysis.writeModeAnimationCif(&out.writer, st.nodes, res.mode(mode_idx), cfg.n_frames, cfg.amplitude),
    }

    try writeOutput(io, cfg.out_path, out.written());
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const gpa = init.gpa;
    const io = init.io;

    const args = try init.minimal.args.toSlice(arena);
    const cfg = parseArgs(args);

    switch (cfg.cmd) {
        .help => {
            var buf: [4096]u8 = undefined;
            var stdout = std.Io.File.stdout().writer(io, &buf);
            try stdout.interface.print(usage_text, .{build_options.version});
            try stdout.interface.flush();
        },
        .version => {
            var buf: [64]u8 = undefined;
            var stdout = std.Io.File.stdout().writer(io, &buf);
            try stdout.interface.print("znma {s}\n", .{build_options.version});
            try stdout.interface.flush();
        },
        .anm => try runSingleModel(gpa, io, cfg, .anm),
        .gnm => try runSingleModel(gpa, io, cfg, .gnm),
        .rtb => try runSingleModel(gpa, io, cfg, .rtb),
        .prs => try runPrs(gpa, io, cfg),
        .mechanics => try runMechanics(gpa, io, cfg),
        .overlap => try runOverlap(gpa, io, cfg),
        .animate => try runAnimate(gpa, io, cfg),
    }
}

test "parseArgs parses subcommands and options" {
    const a1 = [_][]const u8{ "znma", "anm", "1crn.cif.gz", "--solver", "lanczos", "--modes", "12", "--cutoff", "14.5", "--json" };
    const c1 = parseArgs(&a1);
    try std.testing.expectEqual(Command.anm, c1.cmd);
    try std.testing.expectEqualStrings("1crn.cif.gz", c1.input1.?);
    try std.testing.expectEqual(enm.SolverKind.lanczos, c1.solver);
    try std.testing.expectEqual(@as(usize, 12), c1.n_modes);
    try std.testing.expectApproxEqAbs(@as(f64, 14.5), c1.cutoff, 1e-9);
    try std.testing.expect(c1.json);

    const a2 = [_][]const u8{ "znma", "overlap", "4ake.cif.gz", "1ake.cif.gz", "--chain", "A", "--pfanm", "--device", "metal" };
    const c2 = parseArgs(&a2);
    try std.testing.expectEqual(Command.overlap, c2.cmd);
    try std.testing.expectEqualStrings("4ake.cif.gz", c2.input1.?);
    try std.testing.expectEqualStrings("1ake.cif.gz", c2.input2.?);
    try std.testing.expectEqualStrings("A", c2.chain.?);
    try std.testing.expect(c2.pfanm);
    try std.testing.expectEqual(enm.DeviceKind.metal, c2.device);

    const a3 = [_][]const u8{ "znma", "prs", "1ubq.cif.gz", "--pfanm", "--prs-norm", "rmsd", "--threads", "4", "--emit-matrix", "--csv" };
    const c3 = parseArgs(&a3);
    try std.testing.expectEqual(Command.prs, c3.cmd);
    try std.testing.expectEqualStrings("1ubq.cif.gz", c3.input1.?);
    try std.testing.expect(c3.pfanm);
    try std.testing.expectEqual(prs.Normalization.row_rmsd, c3.prs_norm);
    try std.testing.expectEqual(@as(usize, 4), c3.n_threads);
    try std.testing.expect(c3.emit_matrix);
    try std.testing.expect(c3.csv);

    const a4 = [_][]const u8{
        "znma",
        "mechanics",
        "1crn.cif.gz",
        "--lining",
        "0,2,4",
        "--center",
        "1.0,2.0,3.0",
        "--shell-radius",
        "8.5",
        "--target-dr",
        "1.5",
        "--occl-dist",
        "4.0",
        "--delta-k",
        "2.5",
        "--emit-disp",
        "--json",
    };
    const c4 = parseArgs(&a4);
    try std.testing.expectEqual(Command.mechanics, c4.cmd);
    try std.testing.expectEqualStrings("1crn.cif.gz", c4.input1.?);
    try std.testing.expectEqualStrings("0,2,4", c4.lining_spec.?);
    try std.testing.expectEqualStrings("1.0,2.0,3.0", c4.center_spec.?);
    try std.testing.expectApproxEqAbs(@as(f64, 8.5), c4.shell_radius, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), c4.target_dr, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), c4.occl_dist, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), c4.delta_k, 1e-9);
    try std.testing.expect(c4.emit_disp);
    try std.testing.expect(c4.json);
}
