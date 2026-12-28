//! orr_terrain on the GPU: its field of grass and its ground.

mod grass;
mod ground;
mod ground_points;
mod height_map;
mod height_tiles;

use orr_gpu::{Allocation, MemoryKind};
use orr_scene::testing::device;

/// `data` where kernels can read it.
fn upload<T: bytemuck::Pod>(data: &[T]) -> Allocation<T> {
    let mut a = device()
        .gpu_malloc(MemoryKind::Upload, data.len() as u64, "upload")
        .unwrap();
    a.as_mut_slice().unwrap().copy_from_slice(data);
    a
}
