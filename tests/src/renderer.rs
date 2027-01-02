//! What the tests that make a renderer or a [`Scenes`] share.

use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use orr_pack::{Archive, Class};
use orr_scene::{
    Budgets, EditId, FrameDesc, FrameTime, LoadState, Loading, ModelId, MountId, PackSource,
    PoolSize, RendererDesc, Scenes,
};

use crate::gpu::load_patience;

/// The default renderer with less room for loads in flight and for mesh pages: it takes the read
/// arena and reserves the pages' addresses when it is made, and the tests of one program hold many
/// renderers at once. Together, default ones run out of the driver's sparse addresses.
pub fn renderer_desc() -> RendererDesc {
    RendererDesc {
        budgets: Budgets {
            in_flight_bytes: 32 << 20,
            mesh_page_pool: PoolSize::Bytes(2 << 30),
            ..Budgets::default()
        },
        ..RendererDesc::default()
    }
}

/// Frame `frame` of a clock at 60 frames a second.
pub fn time(frame: u32) -> FrameTime {
    FrameTime {
        absolute: f64::from(frame) / 60.0,
        delta: 1.0 / 60.0,
    }
}

/// Threads lent to the loading side until dropped.
pub struct Workers {
    loading: Arc<Loading>,
    threads: Vec<JoinHandle<()>>,
}

impl Workers {
    pub fn start(scenes: &Scenes, n: usize) -> Self {
        Self::with_loading(scenes.loading(), n)
    }

    pub fn with_loading(loading: Arc<Loading>, n: usize) -> Self {
        let threads = Vec::from_fn(n, |_| {
            let l = Arc::clone(&loading);
            std::thread::spawn(move || l.run_worker())
        });
        Self { loading, threads }
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.loading.stop_workers();
        for t in self.threads.drain(..) {
            t.join().unwrap();
        }
    }
}

/// Runs a frame of no scene.
pub fn empty_frame(scenes: &mut Scenes) {
    let desc = FrameDesc {
        time: FrameTime::default(),
        scenes: &[],
        low_latency: None,
    };
    scenes.begin_frame(&desc).unwrap().end(&[]).unwrap();
}

/// Runs frames with `frame` until mount `m` lands or fails.
#[track_caller]
pub fn settle(scenes: &mut Scenes, m: MountId, mut frame: impl FnMut(&mut Scenes)) -> LoadState {
    let start = Instant::now();
    loop {
        frame(scenes);
        let state = scenes.mount_state(m);
        if !matches!(state, LoadState::Pending) {
            return state;
        }
        assert!(
            start.elapsed() < load_patience(),
            "{m:?} stays pending:\n{}",
            scenes.loading_report()
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Runs empty frames until mount `m` is ready.
#[track_caller]
pub fn ready(scenes: &mut Scenes, m: MountId) {
    ready_with(scenes, m, empty_frame);
}

#[track_caller]
fn ready_with(scenes: &mut Scenes, m: MountId, frame: impl FnMut(&mut Scenes)) {
    if let LoadState::Failed(e) = settle(scenes, m, frame) {
        panic!("{m:?} failed: {e}");
    }
}

/// The mount of `bytes` in `scenes`, ready.
#[track_caller]
pub fn mounted(scenes: &mut Scenes, bytes: &Arc<[u8]>) -> MountId {
    mounted_with(scenes, bytes, empty_frame)
}

/// The mount of `bytes` in `scenes`, ready after frames with `frame`.
#[track_caller]
pub fn mounted_with(
    scenes: &mut Scenes,
    bytes: &Arc<[u8]>,
    frame: impl FnMut(&mut Scenes),
) -> MountId {
    let m = scenes.mount(PackSource::Memory(Arc::clone(bytes)));
    ready_with(scenes, m, frame);
    m
}

/// Runs empty frames until every edit of `edits` is ready.
#[track_caller]
pub fn settle_edits(scenes: &mut Scenes, edits: &[EditId]) {
    let start = Instant::now();
    for &e in edits {
        loop {
            empty_frame(scenes);
            match scenes.edit_state(e) {
                LoadState::Pending => {}
                LoadState::Ready => break,
                LoadState::Failed(x) => panic!("{e:?} failed: {x}"),
            }
            assert!(start.elapsed() < load_patience(), "{e:?} pending");
        }
    }
}

/// Runs frames with `frame` until every page of the meshes of ready mount `m`, of `pack`, is
/// resident, which stay while the budget holds them.
pub fn load_meshes(
    scenes: &mut Scenes,
    m: MountId,
    pack: &Archive,
    mut frame: impl FnMut(&mut Scenes),
) {
    let models: Vec<ModelId> = (pack.entries().iter())
        .filter(|e| e.class == Class::Model as u16)
        .map(|e| scenes.model(m, e.id).expect("a model of the pack"))
        .collect();
    let start = Instant::now();
    for frames in 1.. {
        for &model in &models {
            scenes.prefetch(model, 0);
        }
        frame(scenes);
        let r = scenes.residency();
        if frames > 1 && !r.busy() {
            return;
        }
        assert!(
            start.elapsed() < load_patience(),
            "mesh pages pending: {r:?}"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}
