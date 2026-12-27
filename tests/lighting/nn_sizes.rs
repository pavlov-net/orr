//! Times networks of many sizes and reads of tables of many sizes, a frame's worth of each.
//! `ORR_NN_OUT` names the CSV it writes, in ms for each million, and `ORR_NN_ONLY` a part of the
//! names to run.

use std::fmt::Write as _;

use half::f16;
use orr_gpu::{
    Allocation, CommandList, Format, GpuPtr, Hazards, MemoryKind, SamplerIndex, Stages, Texture,
    TextureDesc, TextureIndex, TextureKind, TextureMemory, TextureRegion, TextureUsage, ViewDesc,
};
use orr_lighting::nn::{Network, NetworkBuffer};
use tests::gpu::{noise, on_cpu};
use tests::lighting::shaders::{nn_sizes, table_reads};
use tests::lighting::{device, linear_clamp, pipeline, render, run, upload};

const W: u32 = 1920;
const H: u32 = 1080;
const INPUTS: usize = 32;

/// The median time in ms of `f`'s work over several exactly timed passes.
fn time(mut f: impl FnMut(&mut CommandList<'_>)) -> f64 {
    let (rounds, passes) = if on_cpu() { (2, 1) } else { (6, 8) };
    let mut ms = Vec::new();
    for round in 0..rounds {
        let mut list = render().command_list().unwrap();
        list.set_exact_timing(true);
        for _ in 0..passes {
            list.begin_pass("nn", false);
            f(&mut list);
            list.end_pass();
            list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        }
        let point = run(list);
        if round > 0 {
            ms.extend(device().pass_results(point).unwrap().iter().map(|p| p.gpu_ms));
        }
    }
    ms.sort_by(f64::total_cmp);
    ms[ms.len() / 2]
}

/// Noise as an RGBA16F texture of `extent`, and as the buffer it came from.
fn table(extent: [u32; 3]) -> (Texture, TextureIndex, Allocation<[f16; 4]>) {
    let d = device();
    let mut rnd = noise(3);
    let texels: Vec<[f16; 4]> = (0..extent.iter().product())
        .map(|_| std::array::from_fn(|_| f16::from_f32(rnd())))
        .collect();
    let desc = TextureDesc {
        kind: if extent[2] > 1 {
            TextureKind::D3
        } else {
            TextureKind::D2
        },
        format: Format::Rgba16Float,
        extent,
        mips: 1,
        layers: 1,
        usage: TextureUsage::SAMPLED,
    };
    let texture = d
        .create_texture(&desc, TextureMemory::Dedicated, "table")
        .unwrap();
    let host = upload(&texels, "table");
    let local = d
        .gpu_malloc::<[f16; 4]>(MemoryKind::DeviceLocal, texels.len() as u64, "table")
        .unwrap();
    let mut list = render().command_list().unwrap();
    list.discard(&texture);
    list.copy_to_texture(&texture, &TextureRegion::whole_mip(&desc, 0), host.gpu().cast());
    list.copy(
        local.gpu().cast(),
        host.gpu().cast(),
        size_of_val(texels.as_slice()) as u64,
    );
    list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
    run(list);
    let slot = d.alloc_image_slot().unwrap();
    let index = d.write_sampled(slot, &texture, &ViewDesc::default());
    (texture, index, local)
}

#[test]
fn networks_and_tables_cost() {
    let d = device();
    log::info!("{}", d.caps().device_name);
    let fast = cfg!(target_vendor = "apple") || !d.caps().cooperative_vector.is_empty();
    let only = std::env::var("ORR_NN_ONLY").unwrap_or_default();
    let mut csv = String::from("what,reads,multiply-adds,ms a million,less the empty pass\n");
    let mut row = |what: &str, reads: &str, macs: usize, ms: f64, empty: f64| {
        let m = f64::from(W * H) / 1e6;
        let line = format!("{what},{reads},{macs},{:.4},{:.4}", ms / m, (ms - empty) / m);
        log::info!("{line}");
        writeln!(csv, "{line}").unwrap();
    };
    let out = d
        .gpu_malloc::<f32>(MemoryKind::DeviceLocal, u64::from(W * H), "out")
        .unwrap();
    let groups = [W / 8, H / 4, 1];

    let none = nn_sizes::Root {
        out: out.gpu(),
        net: GpuPtr::NULL,
        width: W,
        height: H,
        _pad0: 0,
        _pad1: 0,
    };
    let cost = |entry: &str, r: &nn_sizes::Root| {
        let p = pipeline(&nn_sizes::MODULE, entry);
        time(|l| l.dispatch_inline(&p, r, groups))
    };
    let mut empty = 0.0;
    if fast {
        empty = cost("net_none", &none);
        row("net_none", "", 0, empty, 0.0);
    }
    let mut nets = Vec::new();
    for h in [32, 48, 64, 96, 128, 192, 256] {
        nets.extend([2, 3, 4].map(|l| (h, l, 16)));
    }
    nets.extend([(64, 3, 48), (128, 3, 48)]);
    // The larger ones have no plain math.
    nets.retain(|_| fast);
    for (h, l, o) in nets {
        let name = format!("net_{h}x{l}_{o}");
        if !name.contains(&only) {
            continue;
        }
        let mut sizes = vec![INPUTS];
        sizes.extend(vec![h; l]);
        sizes.push(o);
        let mut list = render().command_list().unwrap();
        let net = NetworkBuffer::new(d, &mut list, &Network::new(&sizes, 3)).unwrap();
        run(list);
        let r = nn_sizes::Root {
            net: net.gpu(),
            ..none
        };
        let macs = sizes.windows(2).map(|w| w[0] * w[1]).sum();
        row(&name, "", macs, cost(&name, &r), empty);
    }

    let tables = [
        ("table_2d", [32, 32, 1]),
        ("table_2d", [256, 256, 1]),
        ("table_2d", [1024, 1024, 1]),
        ("table_3d", [16, 16, 16]),
        ("table_3d", [32, 32, 32]),
        ("table_3d", [64, 64, 64]),
        ("table_3d", [128, 128, 128]),
        ("table_4d", [32, 32, 32]),
        ("table_4d", [64, 64, 64]),
        ("table_buffer", [32, 32, 32]),
        ("table_buffer", [64, 64, 64]),
        ("table_buffer", [128, 128, 128]),
    ];
    for (coherent, reads) in [(1, "neighboring"), (0, "scattered")] {
        let root = table_reads::Root {
            out: out.gpu(),
            table: GpuPtr::NULL,
            texture: TextureIndex(0),
            sampler: SamplerIndex(0),
            side: 0,
            width: W,
            height: H,
            coherent,
            _pad0: 0,
            _pad1: 0,
        };
        let cost = |entry: &str, r: &table_reads::Root| {
            let p = pipeline(&table_reads::MODULE, entry);
            time(|l| l.dispatch_inline(&p, r, groups))
        };
        let empty = cost("table_none", &root);
        row("table_none", reads, 0, empty, 0.0);
        for (entry, extent) in tables {
            let name = format!("{entry} {}", extent[0]);
            if !name.contains(&only) {
                continue;
            }
            let (_texture, texture, buffer) = table(extent);
            let r = table_reads::Root {
                table: buffer.gpu().cast(),
                texture,
                sampler: linear_clamp(),
                side: extent[2],
                ..root
            };
            row(&name, reads, 0, cost(entry, &r), empty);
            d.free_image_slot_after_submitted(texture.0);
        }
    }
    if let Ok(path) = std::env::var("ORR_NN_OUT") {
        std::fs::write(path, csv).unwrap();
    }
}
