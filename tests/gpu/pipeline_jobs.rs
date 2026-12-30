//! Pipelines handed out before they are made ([`PipelineJobs`]).

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use orr_gpu::{
    ClearColor, ColorAttachment, ColorLoad, Error, Format, Hazards, PipelineJob, PipelineJobs,
    QueueKind, Rendering, SpecData, Stages, StoreOp, TextureDesc, TextureMemory, TextureUsage,
};
use tests::gpu::shaders::fold;
use tests::gpu::{assert_clean, at_first_use, device, pipeline, readback, render, run, upload};

/// A pipeline its job made and one that its first use makes write what the same kernel writes with
/// its mask read from the root.
#[test]
fn a_job_or_the_first_use_makes_a_pipeline() {
    const COUNT: u32 = 256;
    const MASK: u32 = 0x155;
    let queued: Arc<Mutex<Vec<PipelineJob>>> = Arc::default();
    let jobs = PipelineJobs::new(device(), {
        let queued = Arc::clone(&queued);
        move |job| queued.lock().unwrap().push(job)
    });
    let make = || {
        let bytes = fold::Spec { mask: MASK }.bytes();
        let spec = SpecData {
            entries: fold::Spec::ENTRIES,
            bytes: &bytes,
        };
        jobs.compute(&fold::MODULE, "main", spec, "fold").unwrap()
    };
    let (by_job, by_use) = (make(), make());
    assert!(!by_job.is_made() && !by_use.is_made());
    let mut queued = std::mem::take(&mut *queued.lock().unwrap()).into_iter();
    queued.next().unwrap()();
    assert!(by_job.is_made() && !by_use.is_made());

    let out = readback::<u32>(u64::from(COUNT), "fold out");
    let write = |p: &orr_gpu::ComputePipeline, mask: u32| {
        let root = fold::Root {
            out: out.gpu(),
            mask,
            count: COUNT,
        };
        let root = upload(&[root], "fold root");
        let mut list = render().command_list().unwrap();
        list.dispatch(p, root.gpu(), [COUNT.div_ceil(64), 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
        run(list);
        out.as_slice().unwrap().to_vec()
    };
    let wanted = write(&pipeline(&fold::MODULE, "reference"), MASK);
    assert_eq!(write(&by_job, !MASK), wanted);
    assert_eq!(write(&by_use, !MASK), wanted);
    assert!(by_use.is_made());
    // Its job comes late and finds it made.
    queued.next().unwrap()();
    assert_clean();
}

/// The submit of each list that ran a pipeline that cannot be made says why, that pipeline is
/// tried again only where memory ran out, and the queue goes on.
#[test]
fn a_pipeline_that_cannot_be_made_fails_the_submit() {
    let d = device();
    let tries = Arc::new(AtomicU32::new(0));
    let tried = Arc::clone(&tries);
    let broken = at_first_use(d)
        .mesh(&[], move |_| {
            Err(match tried.fetch_add(1, Ordering::Relaxed) {
                0 => Error::OutOfMemory {
                    call: "test",
                    device: true,
                    refused: None,
                },
                _ => Error::Shader("broken".into()),
            })
        })
        .unwrap();
    let desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8, TextureUsage::COLOR);
    let target = d
        .create_texture(&desc, TextureMemory::Dedicated, "target")
        .unwrap();
    let root = upload(&[0u32], "root");
    let list = |draw: bool| {
        let mut list = render().command_list().unwrap();
        list.discard(&target);
        list.begin_rendering(&Rendering {
            extent: [8, 8],
            colors: &[ColorAttachment {
                texture: &target,
                load: ColorLoad::Clear(ClearColor::Float([0.0; 4])),
                store: StoreOp::Store,
            }],
            depth: None,
        });
        if draw {
            list.draw_mesh_tasks(&broken, root.gpu(), [1, 1, 1]);
        }
        list.end_rendering();
        list
    };
    let queue = d.queue(QueueKind::Render).unwrap();
    let failed = queue.submit(vec![list(true)], &[]);
    assert!(
        matches!(&failed, Err(Error::OutOfMemory { .. })),
        "{failed:?}"
    );
    for _ in 0..2 {
        let failed = queue.submit(vec![list(true)], &[]);
        assert!(
            matches!(&failed, Err(Error::Shader(why)) if why == "broken"),
            "{failed:?}"
        );
    }
    assert_eq!(tries.load(Ordering::Relaxed), 2);
    run(list(false));
    assert_clean();
}
