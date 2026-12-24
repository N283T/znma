//! Unified biomolecular structure loader for Normal Mode Analysis.
//! Supports `.pdb`, `.cif`/`.mmcif`, and `.bcif` transparently compressed
//! with `.gz`, `.zst`, or `.lz4` via `zbiokit_commons`.
//! Extracts protein C-alpha nodes from model 1 with altloc deduplication.

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const enm = @import("enm.zig");

pub const Error = error{
    UnsupportedFormat,
    NoAtomsFound,
    EmptyStructure,
} || Allocator.Error || commons.io.compress.Error || commons.io.pdb.Error || commons.io.cif_parser.Error || commons.io.bcif.column.Error;

pub const LoadOptions = struct {
    /// Optional chain filter (matches `label_asym_id` or `auth_asym_id` in CIF/BCIF,
    /// or column 22 chain char in PDB). Null keeps all chains.
    chain: ?[]const u8 = null,
    /// Maximum decompressed input size in bytes (default 256 MiB).
    max_bytes: usize = 256 * 1024 * 1024,
    /// Prefer `auth_asym_id` / `auth_seq_id` in mmCIF/BCIF (matches ProDy default).
    prefer_auth: bool = true,
};

pub const Structure = struct {
    allocator: Allocator,
    nodes: []enm.Node,
    coords: []commons.geom.Vec3,

    pub fn deinit(self: *Structure) void {
        self.allocator.free(self.nodes);
        self.allocator.free(self.coords);
        self.* = undefined;
    }

    pub fn expBFactors(self: *const Structure, allocator: Allocator) Allocator.Error![]f64 {
        const b = try allocator.alloc(f64, self.nodes.len);
        for (self.nodes, 0..) |nd, i| b[i] = nd.b_factor;
        return b;
    }
};

fn copyShort(comptime N: usize, src: []const u8, out_len: *u8) [N]u8 {
    var buf: [N]u8 = @splat(0);
    const n = @min(src.len, N);
    @memcpy(buf[0..n], src[0..n]);
    out_len.* = @intCast(n);
    return buf;
}

const ResKey = struct {
    chain: [4]u8,
    chain_len: u8,
    res_seq: i32,
    ins_code: u8,

    fn eql(a: ResKey, b: ResKey) bool {
        return a.chain_len == b.chain_len and
            a.res_seq == b.res_seq and
            a.ins_code == b.ins_code and
            std.mem.eql(u8, a.chain[0..a.chain_len], b.chain[0..b.chain_len]);
    }
};

fn shouldKeepAlt(alt: u8) bool {
    return alt == 0 or alt == ' ' or alt == 'A' or alt == 'a' or alt == '1';
}

pub fn loadCaNodes(allocator: Allocator, io: std.Io, path: []const u8, opts: LoadOptions) Error!Structure {
    const raw = try commons.io.compress.readFileMaybeCompressed(allocator, io, path, opts.max_bytes);
    defer allocator.free(raw);

    const det = commons.io.format.fromPath(path);
    const fmt = if (det.format != .unknown) det.format else commons.io.format.fromMagic(raw);

    return switch (fmt) {
        .pdb, .pqr => loadFromPdb(allocator, raw, opts),
        .mmcif => loadFromCif(allocator, raw, opts),
        .bcif => loadFromBcif(allocator, raw, opts),
        else => error.UnsupportedFormat,
    };
}

pub fn loadFromBytes(
    allocator: Allocator,
    data: []const u8,
    hint_path: ?[]const u8,
    opts: LoadOptions,
) Error!Structure {
    const raw = try commons.io.compress.decompressMaybeSlice(allocator, data, opts.max_bytes);
    defer allocator.free(raw);

    const fmt = blk: {
        if (hint_path) |p| {
            const det = commons.io.format.fromPath(p);
            if (det.format != .unknown) break :blk det.format;
        }
        break :blk commons.io.format.fromMagic(raw);
    };

    return switch (fmt) {
        .pdb, .pqr => loadFromPdb(allocator, raw, opts),
        .mmcif => loadFromCif(allocator, raw, opts),
        .bcif => loadFromBcif(allocator, raw, opts),
        else => error.UnsupportedFormat,
    };
}

fn loadFromPdb(allocator: Allocator, source: []const u8, opts: LoadOptions) Error!Structure {
    const atoms = try commons.io.pdb.parseAtoms(allocator, source, .{
        .model_num = null,
        .include_hetatm = false,
    });
    defer allocator.free(atoms);

    var nodes: std.ArrayList(enm.Node) = .empty;
    errdefer nodes.deinit(allocator);

    var first_model: ?i32 = null;
    var last_key: ?ResKey = null;

    for (atoms) |a| {
        if (first_model) |fm| {
            if (a.model_num != fm) break;
        } else {
            first_model = a.model_num;
        }
        if (!std.mem.eql(u8, a.name, "CA")) continue;
        if (!shouldKeepAlt(a.alt_loc)) continue;

        const ch_arr = [1]u8{a.chain_id};
        const ch_slice = std.mem.trim(u8, &ch_arr, " ");
        if (opts.chain) |want| {
            if (!std.mem.eql(u8, ch_slice, want)) continue;
        }

        var ch_len: u8 = 0;
        const ch_buf = copyShort(4, if (ch_slice.len > 0) ch_slice else "A", &ch_len);
        const key: ResKey = .{
            .chain = ch_buf,
            .chain_len = ch_len,
            .res_seq = a.res_seq,
            .ins_code = a.i_code,
        };
        if (last_key) |lk| {
            if (ResKey.eql(lk, key)) continue;
        }
        last_key = key;

        var res_len: u8 = 0;
        const res_buf = copyShort(4, a.res_name, &res_len);
        var an_len: u8 = 0;
        const an_buf = copyShort(4, a.name, &an_len);

        try nodes.append(allocator, .{
            .pos = commons.geom.Vec3.init(a.x, a.y, a.z),
            .chain_id = ch_buf,
            .chain_len = ch_len,
            .res_name = res_buf,
            .res_name_len = res_len,
            .atom_name = an_buf,
            .atom_name_len = an_len,
            .res_seq = a.res_seq,
            .ins_code = a.i_code,
            .b_factor = a.temp_factor,
            .occupancy = a.occupancy,
            .serial = a.serial,
        });
    }

    return finalizeNodes(allocator, &nodes);
}

fn loadFromCif(allocator: Allocator, source: []const u8, opts: LoadOptions) Error!Structure {
    var list = try commons.io.cif_parser.parseAtomSites(allocator, source, .{
        .first_model_only = true,
        .include_hetatm = false,
        .prefer_auth = opts.prefer_auth,
    });
    defer list.deinit();

    var nodes: std.ArrayList(enm.Node) = .empty;
    errdefer nodes.deinit(allocator);

    var last_key: ?ResKey = null;

    for (list.atoms) |a| {
        if (!std.mem.eql(u8, a.atom_name, "CA")) continue;
        if (!shouldKeepAlt(a.alt_id)) continue;

        const ch_src = if (opts.prefer_auth and a.auth_chain_id.len > 0) a.auth_chain_id else a.chain_id;
        if (opts.chain) |want| {
            if (!std.mem.eql(u8, ch_src, want) and !std.mem.eql(u8, a.chain_id, want)) continue;
        }

        const seq = if (opts.prefer_auth) a.auth_seq_id else a.seq_id;
        var ch_len: u8 = 0;
        const ch_buf = copyShort(4, if (ch_src.len > 0) ch_src else "A", &ch_len);
        const key: ResKey = .{
            .chain = ch_buf,
            .chain_len = ch_len,
            .res_seq = seq,
            .ins_code = a.ins_code,
        };
        if (last_key) |lk| {
            if (ResKey.eql(lk, key)) continue;
        }
        last_key = key;

        var res_len: u8 = 0;
        const res_buf = copyShort(4, a.comp_id, &res_len);
        var an_len: u8 = 0;
        const an_buf = copyShort(4, a.atom_name, &an_len);

        try nodes.append(allocator, .{
            .pos = commons.geom.Vec3.init(a.x, a.y, a.z),
            .chain_id = ch_buf,
            .chain_len = ch_len,
            .res_name = res_buf,
            .res_name_len = res_len,
            .atom_name = an_buf,
            .atom_name_len = an_len,
            .res_seq = seq,
            .ins_code = a.ins_code,
            .b_factor = a.b_factor,
            .occupancy = a.occupancy,
            .serial = a.id,
        });
    }

    return finalizeNodes(allocator, &nodes);
}

fn loadFromBcif(allocator: Allocator, source: []const u8, opts: LoadOptions) Error!Structure {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const scratch = arena_state.allocator();

    const container = try commons.io.bcif.column.Container.open(scratch, allocator, source);
    const block = container.firstBlock();
    const cat = (try block.category("atom_site")) orelse return error.NoAtomsFound;

    const c_group = try cat.column("group_PDB");
    const c_atom = try cat.column(if (opts.prefer_auth) "auth_atom_id" else "label_atom_id");
    const c_atom_fb = try cat.column(if (opts.prefer_auth) "label_atom_id" else "auth_atom_id");
    const c_alt = try cat.column("label_alt_id");
    const c_comp = try cat.column(if (opts.prefer_auth) "auth_comp_id" else "label_comp_id");
    const c_chain = try cat.column(if (opts.prefer_auth) "auth_asym_id" else "label_asym_id");
    const c_lchain = try cat.column("label_asym_id");
    const c_seq = try cat.column(if (opts.prefer_auth) "auth_seq_id" else "label_seq_id");
    const c_ins = try cat.column("pdbx_PDB_ins_code");
    const c_x = try cat.column("Cartn_x");
    const c_y = try cat.column("Cartn_y");
    const c_z = try cat.column("Cartn_z");
    const c_occ = try cat.column("occupancy");
    const c_b = try cat.column("B_iso_or_equiv");
    const c_model = try cat.column("pdbx_PDB_model_num");
    const c_id = try cat.column("id");

    var nodes: std.ArrayList(enm.Node) = .empty;
    errdefer nodes.deinit(allocator);

    var first_model: ?i32 = null;
    var last_key: ?ResKey = null;

    for (0..cat.rows) |row| {
        if (try c_group.str(row)) |g| {
            if (!std.mem.eql(u8, g, "ATOM")) continue;
        }
        if (c_model.int(row)) |mn| {
            if (first_model) |fm| {
                if (mn != fm) continue;
            } else {
                first_model = mn;
            }
        }
        const aname = (try c_atom.str(row)) orelse (try c_atom_fb.str(row)) orelse continue;
        if (!std.mem.eql(u8, aname, "CA")) continue;

        const alt_s = (try c_alt.str(row)) orelse "";
        const alt_ch: u8 = if (alt_s.len == 1 and alt_s[0] != '.' and alt_s[0] != '?') alt_s[0] else 0;
        if (!shouldKeepAlt(alt_ch)) continue;

        const ch_src = (try c_chain.str(row)) orelse (try c_lchain.str(row)) orelse "A";
        const lch = (try c_lchain.str(row)) orelse ch_src;
        if (opts.chain) |want| {
            if (!std.mem.eql(u8, ch_src, want) and !std.mem.eql(u8, lch, want)) continue;
        }

        const seq = c_seq.int(row) orelse @as(i32, @intCast(nodes.items.len + 1));
        const ins_s = (try c_ins.str(row)) orelse "";
        const ins_ch: u8 = if (ins_s.len == 1 and ins_s[0] != '.' and ins_s[0] != '?') ins_s[0] else 0;

        var ch_len: u8 = 0;
        const ch_buf = copyShort(4, ch_src, &ch_len);
        const key: ResKey = .{ .chain = ch_buf, .chain_len = ch_len, .res_seq = seq, .ins_code = ins_ch };
        if (last_key) |lk| {
            if (ResKey.eql(lk, key)) continue;
        }
        last_key = key;

        const x = c_x.float64(row) orelse continue;
        const y = c_y.float64(row) orelse continue;
        const z = c_z.float64(row) orelse continue;

        const comp = (try c_comp.str(row)) orelse "UNK";
        var res_len: u8 = 0;
        const res_buf = copyShort(4, comp, &res_len);
        var an_len: u8 = 0;
        const an_buf = copyShort(4, aname, &an_len);

        try nodes.append(allocator, .{
            .pos = commons.geom.Vec3.init(x, y, z),
            .chain_id = ch_buf,
            .chain_len = ch_len,
            .res_name = res_buf,
            .res_name_len = res_len,
            .atom_name = an_buf,
            .atom_name_len = an_len,
            .res_seq = seq,
            .ins_code = ins_ch,
            .b_factor = c_b.float64(row) orelse 0.0,
            .occupancy = c_occ.float64(row) orelse 1.0,
            .serial = c_id.int(row) orelse @as(i32, @intCast(nodes.items.len + 1)),
        });
    }

    return finalizeNodes(allocator, &nodes);
}

fn finalizeNodes(allocator: Allocator, nodes: *std.ArrayList(enm.Node)) Error!Structure {
    if (nodes.items.len == 0) {
        nodes.deinit(allocator);
        return error.NoAtomsFound;
    }
    const owned = try nodes.toOwnedSlice(allocator);
    errdefer allocator.free(owned);
    const coords = try allocator.alloc(commons.geom.Vec3, owned.len);
    for (owned, 0..) |nd, i| coords[i] = nd.pos;
    return .{
        .allocator = allocator,
        .nodes = owned,
        .coords = coords,
    };
}

test "loadFromBytes parses PDB and mmCIF CA atoms with altloc deduplication" {
    const alloc = std.testing.allocator;
    const pdb_sample =
        \\ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 10.00           N
        \\ATOM      2  CA AALA A   1       1.000   2.000   3.000  0.60 12.50           C
        \\ATOM      3  CA BALA A   1       1.100   2.100   3.100  0.40 13.00           C
        \\ATOM      4  CA  GLY A   2       4.800   2.000   3.000  1.00 15.00           C
        \\HETATM    5  O   HOH A  10       9.000   9.000   9.000  1.00 30.00           O
        \\
    ;
    var sp = try loadFromBytes(alloc, pdb_sample, "test.pdb", .{});
    defer sp.deinit();
    try std.testing.expectEqual(@as(usize, 2), sp.nodes.len);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), sp.coords[0].x, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 12.5), sp.nodes[0].b_factor, 1e-9);

    const cif_sample =
        \\data_TEST
        \\loop_
        \\_atom_site.group_PDB
        \\_atom_site.id
        \\_atom_site.type_symbol
        \\_atom_site.label_atom_id
        \\_atom_site.label_alt_id
        \\_atom_site.label_comp_id
        \\_atom_site.label_asym_id
        \\_atom_site.label_seq_id
        \\_atom_site.auth_seq_id
        \\_atom_site.auth_asym_id
        \\_atom_site.Cartn_x
        \\_atom_site.Cartn_y
        \\_atom_site.Cartn_z
        \\_atom_site.occupancy
        \\_atom_site.B_iso_or_equiv
        \\_atom_site.pdbx_PDB_model_num
        \\ATOM 1 C CA . ALA A 1 1 A 1.0 2.0 3.0 1.0 11.0 1
        \\ATOM 2 C CA . GLY A 2 2 A 4.8 2.0 3.0 1.0 14.0 1
        \\ATOM 3 C CA . VAL A 1 1 A 9.0 9.0 9.0 1.0 20.0 2
        \\
    ;
    var sc = try loadFromBytes(alloc, cif_sample, "test.cif", .{});
    defer sc.deinit();
    try std.testing.expectEqual(@as(usize, 2), sc.nodes.len);
    try std.testing.expectApproxEqAbs(@as(f64, 4.8), sc.coords[1].x, 1e-9);
}
