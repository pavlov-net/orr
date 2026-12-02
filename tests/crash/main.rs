//! Tests that lose or hang the device on purpose. Every one is ignored by default and skips
//! itself unless `ORR_GPU_EXPECT_FAULT=1`, so a broad `--ignored` run never loses the device.
//! Each runs alone: `ORR_GPU_EXPECT_FAULT=1 cargo test -p tests --test crash -- --ignored <name>`.

mod asserts;
mod device;
