bitflags::bitflags! {
    /// Pipeline stages a barrier orders.
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    pub struct Stages: u32 {
        /// Copies and matrix conversions.
        const TRANSFER = 1 << 0;
        /// Compute dispatches.
        const COMPUTE = 1 << 1;
        /// Task shaders.
        const TASK = 1 << 2;
        /// Mesh shaders.
        const MESH = 1 << 3;
        /// Pixel shaders.
        const PIXEL = 1 << 4;
        /// Ray tracing pipelines; ignored without
        /// [`Caps::ray_dispatch`](crate::Caps::ray_dispatch).
        const RAY = 1 << 5;
        /// Color attachment writes and blending.
        const COLOR_OUT = 1 << 6;
        /// Depth tests and writes.
        const DEPTH = 1 << 7;
        /// Acceleration-structure builds and copies.
        const AS_BUILD = 1 << 8;
        /// Host reads and writes of mapped memory.
        const HOST = 1 << 9;
        /// Every stage.
        const ALL = 1 << 10;
        /// Memory decompression; ignored without
        /// [`Caps::memory_decompression`](crate::Caps::memory_decompression).
        const DECOMPRESS = 1 << 11;
        /// Preprocessing of device-generated commands
        /// ([`crate::CommandList::preprocess_generated`]); ignored without
        /// [`Caps::generated_commands`](crate::Caps::generated_commands).
        const PREPROCESS = 1 << 12;
        /// Vertex shaders.
        const VERTEX = 1 << 13;
    }
}

bitflags::bitflags! {
    /// Reads a [`CommandList::barrier`](crate::CommandList::barrier) also makes visible beyond
    /// shader reads in its `after` stages.
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    pub struct Hazards: u32 {
        /// Indirect dispatch and draw arguments and indirect copy regions.
        const DRAW_ARGUMENTS = 1 << 0;
        /// Heap descriptors written on the GPU.
        const DESCRIPTORS = 1 << 1;
        /// Acceleration structures read by traces or later builds.
        const ACCEL_STRUCT = 1 << 2;
    }
}

/// A value on one queue's timeline, or on a host timeline the CPU signals. A submit returns
/// the point its work signals when done.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TimelinePoint {
    pub(crate) timeline: u32,
    pub(crate) value: u64,
}

/// The latest of `points` on each timeline, which completes after the others there.
pub(crate) fn latest(points: &[TimelinePoint]) -> Vec<TimelinePoint> {
    let mut points = points.to_vec();
    points.sort_unstable_by_key(|p| (p.timeline, std::cmp::Reverse(p.value)));
    points.dedup_by_key(|p| p.timeline);
    points
}

impl TimelinePoint {
    /// The timeline value.
    pub fn value(self) -> u64 {
        self.value
    }
}
