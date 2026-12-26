//! znma — clean-room pure-Zig Normal Mode Analysis & Sparse Symmetric Eigensolver.

pub const metal = @import("metal.zig");
pub const cuda = @import("cuda.zig");
pub const linalg = @import("linalg.zig");
pub const enm = @import("enm.zig");
pub const analysis = @import("analysis.zig");
pub const prs = @import("prs.zig");
pub const mechanics = @import("mechanics.zig");
pub const io_struct = @import("io_struct.zig");

test {
    _ = metal;
    _ = cuda;
    _ = linalg;
    _ = enm;
    _ = analysis;
    _ = prs;
    _ = mechanics;
    _ = io_struct;
}
