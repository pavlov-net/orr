//! Tests that lose or hang the device on purpose. Every one is ignored by default and skips
//! itself unless `ORR_GPU_EXPECT_FAULT=1`, so a broad `--ignored` run never loses the device.
//! Each has a target of its own that sets it.

mod asserts;
mod device;
