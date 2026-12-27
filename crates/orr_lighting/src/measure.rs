//! Writes the mean of a view's radiance over many frames, its variance and one frame to a file. An
//! experiment that environment variables turn on.

use std::io::Write as _;
use std::sync::{Mutex, MutexGuard};

use orr_gpu::{
    Allocation, CommandList, ComputePipeline, Device, GpuPtr, Hazards, MemoryKind, Stages,
};
use orr_scene::ViewConstants;

use crate::shaders::measure;
use crate::{Error, KernelSet, LightingView, pipeline};

struct Measure {
    path: String,
    after: u32,
    frames: u32,
    seen: u32,
    extent: [u32; 2],
    pipeline: ComputePipeline,
    sums: Allocation<[f32; 4]>,
    last: Allocation<[f32; 4]>,
    readback: Allocation<[f32; 4]>,
    roots: Vec<Allocation<measure::Root>>,
}

static MEASURE: Mutex<Option<Measure>> = Mutex::new(None);

fn state() -> MutexGuard<'static, Option<Measure>> {
    MEASURE.lock().unwrap()
}

fn number(name: &str, default: u32) -> u32 {
    std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
}

/// Adds the frame `ORR_MEASURE` names a file for, after `ORR_MEASURE_AFTER` frames and over
/// `ORR_MEASURE_FRAMES`.
pub fn record_measure(
    list: &mut CommandList<'_>,
    device: &Device,
    kernels: &KernelSet,
    view: GpuPtr<ViewConstants>,
    lit: &LightingView,
) -> Result<(), Error> {
    let Ok(path) = std::env::var("ORR_MEASURE") else {
        return Ok(());
    };
    let radiance = lit.radiance_storage();
    let [w, h, _] = lit.radiance().desc().extent;
    let extent = [w, h];
    let mut held = state();
    let pixels = u64::from(extent[0]) * u64::from(extent[1]);
    if held.is_none() {
        let local = |name| device.gpu_malloc(MemoryKind::DeviceLocal, pixels, name);
        *held = Some(Measure {
            path,
            after: number("ORR_MEASURE_AFTER", 128),
            frames: number("ORR_MEASURE_FRAMES", 128),
            seen: 0,
            extent,
            pipeline: pipeline(device, kernels, &measure::MODULE, "add")?,
            sums: local("measured sums")?,
            last: local("measured frame")?,
            readback: device.gpu_malloc(MemoryKind::Readback, 2 * pixels, "measured readback")?,
            roots: Vec::new(),
        });
    }
    let m = held.as_mut().expect("made above");
    assert_eq!(m.extent, extent, "one view of one size is measured");
    let frame = m.seen;
    m.seen += 1;
    if frame < m.after {
        return Ok(());
    }
    let count = frame - m.after;
    if count < m.frames {
        let mut root = device.gpu_malloc(MemoryKind::Upload, 1, "measure root")?;
        root.as_mut_slice().expect("upload memory")[0] = measure::Root {
            view,
            radiance,
            width: extent[0],
            height: extent[1],
            _pad1: 0,
            count,
            _pad0: 0,
            sums: m.sums.gpu().cast(),
            last: m.last.gpu().cast(),
        };
        list.begin_pass("measure", false);
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        list.dispatch(
            &m.pipeline,
            root.gpu(),
            [extent[0].div_ceil(8), extent[1].div_ceil(8), 1],
        );
        m.roots.push(root);
        list.barrier(
            Stages::COMPUTE,
            Stages::ALL | Stages::TRANSFER,
            Hazards::empty(),
        );
        if count + 1 == m.frames {
            let to = m.readback.gpu();
            list.copy(to.cast(), m.sums.gpu().cast(), 16 * pixels);
            list.copy(to.offset(pixels).cast(), m.last.gpu().cast(), 16 * pixels);
            list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
        }
        list.end_pass();
    } else if count == m.frames + 8 {
        let mut file =
            std::io::BufWriter::new(std::fs::File::create(&m.path).expect("measured file"));
        for v in [extent[0], extent[1], m.frames] {
            file.write_all(&v.to_le_bytes()).expect("measured file");
        }
        let words = m.readback.as_slice().expect("readback memory");
        file.write_all(bytemuck::cast_slice(words))
            .expect("measured file");
        file.flush().expect("measured file");
        log::info!("measured {} frames into {}", m.frames, m.path);
    }
    Ok(())
}
