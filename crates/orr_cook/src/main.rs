//! The `orr_cook` command: builds packs from a manifest, and inspects, verifies and times the
//! decoding of archives.

use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;

use orr_cook::{CookOptions, Manifest, Outcome, Quality};
use orr_pack::clip::ClipHeader;
use orr_pack::instance::InstancePageInfo;
use orr_pack::mesh::{Cluster, MeshHeader, MeshInfo, Node, PageHeader, cluster_resident_len};
use orr_pack::neural::NeuralInfo;
use orr_pack::raster::{RasterLayer, RasterSetInfo};
use orr_pack::skeleton::{NO_PARENT, SkeletonInfo};
use orr_pack::texture::TextureInfo;
use orr_pack::volume::VolumeInfo;
use orr_pack::{Archive, Class, Codec, Entry};

const USAGE: &str = "usage:
  orr_cook build <manifest.toml> [--jobs N] [--force] [--cache DIR] [--cache-cap BYTES]
                 [--working-set BYTES] [--quality Q] [--zstd-level L] [--report r.json]
                 [--simd LEVEL]
      Q: ultrafast, veryfast, fast (the default), basic, slow or veryslow
      LEVEL: the vector instructions of the cook's loops, in place of the best the CPU has:
             sse2, sse4.2, avx2, avx512, neon or (built with simd-fallback) fallback
  orr_cook inspect <archive> [--class C] [--name N]
  orr_cook verify <archive>
  orr_cook bench-decode <archive>";

#[global_allocator]
static GLOBAL: orr_cook::Metered<mimalloc::MiMalloc> = orr_cook::Metered(mimalloc::MiMalloc);

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("build") => build(&args[1..]),
        Some("inspect") => inspect(&args[1..]),
        Some("verify") => verify(&args[1..]),
        Some("bench-decode") => bench_decode(&args[1..]),
        _ => Err(USAGE.into()),
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            let _ = writeln!(io::stderr(), "{e}");
            ExitCode::from(2)
        }
    }
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn build(args: &[String]) -> Result<bool> {
    let mut opts = CookOptions::default();
    let mut manifest = None;
    let mut it = args.iter();
    let number =
        |v: Option<&String>| -> Result<u64> { Ok(v.ok_or(USAGE)?.parse().map_err(|_| USAGE)?) };
    while let Some(a) = it.next() {
        match a.as_str() {
            "--jobs" => opts.jobs = number(it.next())? as usize,
            "--force" => opts.force = true,
            "--cache" => opts.cache = Some(it.next().ok_or(USAGE)?.into()),
            "--cache-cap" => opts.cache_cap = Some(number(it.next())?),
            "--working-set" => opts.working_set = number(it.next())?,
            "--quality" => {
                opts.quality = match it.next().map(String::as_str) {
                    Some("ultrafast") => Quality::UltraFast,
                    Some("veryfast") => Quality::VeryFast,
                    Some("fast") => Quality::Fast,
                    Some("basic") => Quality::Basic,
                    Some("slow") => Quality::Slow,
                    Some("veryslow") => Quality::VerySlow,
                    _ => return Err(USAGE.into()),
                };
            }
            "--zstd-level" => {
                opts.zstd_level = Some(it.next().ok_or(USAGE)?.parse().map_err(|_| USAGE)?);
            }
            "--report" => opts.report = Some(it.next().ok_or(USAGE)?.into()),
            "--simd" => orr_cook::force_simd_level(it.next().ok_or(USAGE)?)?,
            _ if manifest.is_none() => manifest = Some(Path::new(a)),
            _ => return Err(USAGE.into()),
        }
    }
    let manifest = Manifest::load(manifest.ok_or(USAGE)?)?;
    let cooked = orr_cook::cook(&manifest, &opts)?;
    let mut out = io::stdout().lock();
    let (mut cooked_n, mut linked) = (0, 0);
    for e in cooked.report.assets.iter().flat_map(|a| &a.entries) {
        match e.outcome {
            Outcome::Cooked => cooked_n += 1,
            Outcome::Cache | Outcome::Archive => linked += 1,
        }
    }
    for a in &cooked.report.archives {
        writeln!(
            out,
            "{}: {} entries, {} B{}",
            a.output
                .as_deref()
                .unwrap_or_else(|| Path::new("(memory)"))
                .display(),
            a.entries,
            a.bytes,
            if a.written { "" } else { ", unchanged" }
        )?;
    }
    for a in &cooked.report.assets {
        for w in &a.warnings {
            writeln!(out, "warning: {}: {w}", a.name)?;
        }
        for e in &a.entries {
            for w in &e.warnings {
                writeln!(out, "warning: {}: {w}", e.name)?;
            }
        }
    }
    for a in cooked.report.assets.iter().flat_map(|a| &a.assemblies) {
        writeln!(
            out,
            "{}: {} units, {} copies, {} of {} triangles kept, {} triangles and {} B repeated",
            a.model,
            a.units.len(),
            a.units.iter().map(|u| u.copies).sum::<u32>(),
            a.kept_triangles,
            a.triangles,
            a.repeated_triangles,
            a.repeated_bytes
        )?;
    }
    let tangents: Vec<_> = cooked
        .report
        .assets
        .iter()
        .flat_map(|a| &a.entries)
        .filter_map(|e| e.mesh.as_ref()?.tangents.as_ref())
        .collect();
    if !tangents.is_empty() {
        writeln!(
            out,
            "tangents derived on {} of {} meshes, {} B saved",
            tangents.iter().filter(|t| t.derived).count(),
            tangents.len(),
            tangents.iter().map(|t| t.bytes_saved).sum::<u64>()
        )?;
    }
    writeln!(
        out,
        "{cooked_n} entries cooked, {linked} linked in {:.2} s",
        cooked.report.seconds
    )?;
    Ok(true)
}

fn class_name(class: u16) -> String {
    match Class::from_u16(class) {
        Some(c) => c.name().into(),
        None if class >= Class::USER_FIRST => format!("user:{:#06x}", class),
        None => format!("unknown:{class}"),
    }
}

fn parse_class(s: &str) -> Result<u16> {
    if let Some(c) = Class::from_name(s) {
        return Ok(c as u16);
    }
    let n = s
        .strip_prefix("0x")
        .map_or_else(|| s.parse(), |h| u16::from_str_radix(h, 16));
    n.map_err(|_| format!("unknown class {s}").into())
}

fn inspect(args: &[String]) -> Result<bool> {
    let (mut path, mut class, mut name) = (None, None, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--class" => class = Some(parse_class(it.next().ok_or(USAGE)?)?),
            "--name" => name = Some(it.next().ok_or(USAGE)?.as_str()),
            _ if path.is_none() => path = Some(Path::new(a)),
            _ => return Err(USAGE.into()),
        }
    }
    let a = Archive::open(path.ok_or(USAGE)?)?;
    let h = a.header();
    let payload = h.payload();
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "{} entries, {} blobs, {} chunks; index {} B (mount {} B), payload {} B",
        h.entry_count,
        h.blob_count,
        h.chunk_count,
        h.index_len,
        h.mount_len,
        payload.end - payload.start
    )?;
    writeln!(
        out,
        "{:<32} {:<20} {:>6} {:>5} {:>12} {:>12}  name",
        "id", "class", "schema", "blobs", "raw", "stored"
    )?;
    let selected = |e: &&Entry| {
        class.is_none_or(|c| e.class == c) && name.is_none_or(|n| a.name(e).contains(n))
    };
    for e in a.entries().iter().filter(selected) {
        let blobs = a.blobs(e);
        let raw: u64 = blobs.iter().map(|b| u64::from(b.raw_len)).sum();
        let stored: u64 = blobs.iter().map(|b| u64::from(b.stored_len)).sum();
        writeln!(
            out,
            "{} {:<20} {:>6} {:>5} {:>12} {:>12}  {}",
            e.id,
            class_name(e.class),
            e.schema,
            blobs.len(),
            raw,
            stored,
            a.name(e)
        )?;
        if name.is_some() || class.is_some() {
            if e.class == Class::Texture as u16 {
                texture_line(&a, e, &mut out)?;
            } else if e.class == Class::InstancePage as u16 {
                instance_line(&a, e, &mut out)?;
            } else if e.class == Class::RasterSet as u16 {
                raster_lines(&a, e, &mut out)?;
            } else if e.class == Class::Skeleton as u16 {
                skeleton_line(&a, e, &mut out)?;
            } else if e.class == Class::Clip as u16 {
                clip_line(&a, e, &mut out)?;
            } else if e.class == Class::Mesh as u16 {
                mesh_lines(&a, e, &mut out)?;
            } else if e.class == Class::NeuralTextureSet as u16 {
                neural_lines(&a, e, &mut out)?;
            } else if e.class == Class::Volume as u16 {
                volume_lines(&a, e, &mut out)?;
            }
        }
        if name.is_some() {
            for (i, b) in blobs.iter().enumerate() {
                writeln!(
                    out,
                    "    blob {i}: {:?}/{:?}{} offset {} stored {} raw {} chunks {}",
                    b.codec(),
                    b.filter(),
                    if b.is_mount() { " mount" } else { "" },
                    b.offset,
                    b.stored_len,
                    b.raw_len,
                    b.chunk_count
                )?;
            }
        }
    }
    Ok(true)
}

fn mount_blob(a: &Archive, e: &Entry) -> Result<Vec<u8>> {
    let b = &a.blobs(e)[0];
    let mut head = vec![0; b.raw_len as usize];
    a.read(b, &mut head)?;
    Ok(head)
}

/// Format, size, mips and the bytes of the mip tail, which stays resident from mount.
fn texture_line(a: &Archive, e: &Entry, out: &mut impl Write) -> Result<()> {
    let head = mount_blob(a, e)?;
    let info = TextureInfo::parse(&head)?;
    let h = info.header;
    let tail = if h.tail_first_mip < h.mip_count {
        a.blobs(e).last().map_or_default(|b| b.raw_len)
    } else {
        0
    };
    writeln!(
        out,
        "    vk format {} {}x{} x{} layers, {} mips, tail from mip {} ({tail} B), {} lights",
        h.vk_format,
        h.width,
        h.height,
        h.layers,
        h.mip_count,
        h.tail_first_mip,
        info.lights.len()
    )?;
    Ok(())
}

/// Size, channels, LibNTC version and weight types of a neural texture set, then the
/// textures it stands in for.
fn neural_lines(a: &Archive, e: &Entry, out: &mut impl Write) -> Result<()> {
    let info = NeuralInfo::parse(&mount_blob(a, e)?)?;
    let h = info.header;
    let kinds: Vec<u32> = info.weights.iter().map(|(w, _)| w.kind).collect();
    writeln!(
        out,
        "    {}x{}, {} mips, {} channels, {} features, {:.2} bpp, libntc {}.{}.{} schema {}, weight types {kinds:?}",
        h.width,
        h.height,
        h.mip_count,
        h.channel_count,
        h.latent_features,
        h.bits_per_pixel,
        h.library[0],
        h.library[1],
        h.library[2],
        h.file_schema
    )?;
    for t in &info.textures {
        writeln!(
            out,
            "    {} channels {}..{} stored {} {:.1} dB",
            t.texture,
            t.first_channel,
            t.first_channel + t.channel_count,
            t.stored,
            t.psnr
        )?;
    }
    Ok(())
}

/// Cell, records, exact table rows, prototypes, partitions, and the position and log2 scale
/// grids of an instance page.
fn instance_line(a: &Archive, e: &Entry, out: &mut impl Write) -> Result<()> {
    let head = mount_blob(a, e)?;
    let info = InstancePageInfo::parse(&head)?;
    let h = info.header;
    writeln!(
        out,
        "    cell {:?}, {} records, {} exact rows, {} prototypes, {} partitions, step {:?} m, log2 scale from {} by {}, user stride {}",
        h.cell,
        h.record_count,
        h.exact_rows(a.blobs(e)[1].raw_len as usize)?,
        info.prototypes.len(),
        info.partitions.len(),
        h.step,
        h.log2_scale_min,
        h.log2_scale_step,
        h.user_stride
    )?;
    Ok(())
}

/// Placement of a raster set, then per layer its format, tiles, LODs, reduction, value
/// range and stored bytes.
fn raster_lines(a: &Archive, e: &Entry, out: &mut impl Write) -> Result<()> {
    let blobs = a.blobs(e);
    let head = mount_blob(a, e)?;
    let info = RasterSetInfo::parse(&head)?;
    let h = info.header;
    writeln!(
        out,
        "    world min {:?} m, size {} m, {} layers, {} tiles",
        h.world_min,
        h.world_size,
        info.layers.len(),
        info.tiles.len()
    )?;
    for (i, (l, name)) in info.layers.iter().zip(&info.names).enumerate() {
        let tiles: Vec<_> = info
            .tiles
            .iter()
            .filter(|t| usize::from(t.layer) == i)
            .collect();
        let stored: u64 = tiles
            .iter()
            .map(|t| u64::from(blobs[t.blob as usize].stored_len))
            .sum();
        let reduction = match l.reduction {
            RasterLayer::MEAN => "mean",
            RasterLayer::MIN => "min",
            RasterLayer::MAX => "max",
            _ => "nearest",
        };
        writeln!(
            out,
            "    {name}: vk format {} tile {}+2x{}, {} lods, {} tiles, {reduction}, {}, range {:?}, stored {stored} B",
            l.vk_format,
            l.tile_size,
            l.border,
            l.lod_count,
            tiles.len(),
            if l.lossless == 1 { "lossless" } else { "BCn" },
            l.value_range,
        )?;
    }
    Ok(())
}

/// The lattice of a volume, then per grid its format, quantization, bricks, pages and
/// stored bytes.
fn volume_lines(a: &Archive, e: &Entry, out: &mut impl Write) -> Result<()> {
    let blobs = a.blobs(e);
    let info = VolumeInfo::parse(&mount_blob(a, e)?)?;
    let h = info.header;
    writeln!(
        out,
        "    origin {:?} m, voxel {:?} m, bricks {:?} from voxel {:?}, {} grids, majorants {} B",
        h.origin,
        h.voxel_size,
        h.bricks,
        h.brick_min,
        info.grids.len(),
        blobs.get(1).map_or_default(|b| b.raw_len)
    )?;
    for (g, name) in info.grids.iter().zip(&info.names) {
        let pages = g.pages.first as usize..(g.pages.first + g.pages.count) as usize;
        let stored: u64 = blobs
            .get(pages)
            .map_or_default(|b| b.iter().map(|b| u64::from(b.stored_len)).sum());
        writeln!(
            out,
            "    {name}: vk format {}, scale {} offset {} background {}, range {:?}, {} bricks, {} pages, stored {stored} B",
            g.vk_format,
            g.scale,
            g.offset,
            g.background,
            g.value_range,
            g.bricks.count,
            g.pages.count,
        )?;
    }
    Ok(())
}

/// Joints and the names of the roots.
fn skeleton_line(a: &Archive, e: &Entry, out: &mut impl Write) -> Result<()> {
    let head = mount_blob(a, e)?;
    let info = SkeletonInfo::parse(&head)?;
    let roots: Vec<&str> = (0..info.joint_count())
        .filter(|&j| info.parents[j] == NO_PARENT)
        .map(|j| info.names[j].as_str())
        .collect();
    writeln!(out, "    {} joints, roots {roots:?}", info.joint_count())?;
    Ok(())
}

/// Joints, frames, rate, duration and the skeleton.
fn clip_line(a: &Archive, e: &Entry, out: &mut impl Write) -> Result<()> {
    let head = mount_blob(a, e)?;
    let h: ClipHeader = bytemuck::pod_read_unaligned(
        head.get(..size_of::<ClipHeader>())
            .ok_or("clip header is short")?,
    );
    writeln!(
        out,
        "    {} joints, {} frames at {:.3} Hz ({:.3} s), skeleton {}",
        h.joint_count, h.frame_count, h.sample_rate, h.duration, h.skeleton
    )?;
    Ok(())
}

/// Grid, sections, parts and pages of a mesh, then per level its error, clusters, bytes and
/// micromap bytes.
fn mesh_lines(a: &Archive, e: &Entry, out: &mut impl Write) -> Result<()> {
    let head = mount_blob(a, e)?;
    let info = MeshInfo::parse(&head)?;
    let h = info.header;
    writeln!(
        out,
        "    grid 2^{} m, clas truncate {} bits, {} sections, {} parts, {} pages ({} pinned){}",
        h.position_exponent,
        h.clas_truncate_bits,
        info.sections.len(),
        info.parts.len(),
        info.pages.len(),
        h.pinned_pages,
        if h.merge_level == MeshHeader::NO_MERGE_LEVEL {
            String::new()
        } else {
            format!(", merged from level {}", h.merge_level)
        }
    )?;
    let blobs = a.blobs(e);
    if !info.groups.is_empty() {
        return dag_lines(a, e, &info, out);
    }
    for (i, l) in info.levels.iter().enumerate() {
        let range = l.clusters.first..l.clusters.first + l.clusters.count;
        let (mut first, mut stored, mut resident, mut omm) = (0, 0u64, 0u64, 0u64);
        for p in &info.pages {
            if range.contains(&first) {
                let b = &blobs[p.blob as usize];
                stored += u64::from(b.stored_len);
                resident += u64::from(p.resident_len);
                // A stored page starts with its resident header.
                let mut page = vec![0; b.raw_len as usize];
                a.read(b, &mut page)?;
                let h: PageHeader = bytemuck::pod_read_unaligned(
                    page.get(..size_of::<PageHeader>())
                        .ok_or("page header is short")?,
                );
                omm += u64::from(h.len.saturating_sub(h.omm_offset));
            }
            first += u32::from(p.cluster_count);
        }
        writeln!(
            out,
            "    level {i}: error {} m, {} clusters, stored {stored} B, resident {resident} B, micromaps {omm} B",
            l.error, l.clusters.count
        )?;
    }
    Ok(())
}

/// A DAG mesh: groups, hierarchy and merge error, then per stage and group depth its
/// largest error, clusters, triangles, the pages holding it and its share of their bytes.
fn dag_lines(a: &Archive, e: &Entry, info: &MeshInfo, out: &mut impl Write) -> Result<()> {
    let h = info.header;
    let nodes: usize = if info.node_pages.is_empty() {
        info.nodes.len()
    } else {
        info.node_pages.iter().map(|p| p.node_count as usize).sum()
    };
    writeln!(
        out,
        "    DAG: {} groups, {nodes} hierarchy nodes ({} B{}){}",
        info.groups.len(),
        nodes * size_of::<Node>(),
        if info.node_pages.is_empty() {
            ", resident".to_string()
        } else {
            format!(" in {} node pages", info.node_pages.len())
        },
        if h.merge_error.is_finite() {
            format!(", merged from error {} m", h.merge_error)
        } else {
            String::new()
        }
    )?;
    let blobs = a.blobs(e);
    #[derive(Default)]
    struct Row {
        error: f32,
        clusters: u32,
        triangles: u64,
        pages: u32,
        stored: u64,
        resident: u64,
    }
    let mut rows: std::collections::BTreeMap<(bool, u8), Row> = Default::default();
    let mut records = Vec::with_capacity(info.pages.len());
    for p in &info.pages {
        // A stored page starts with its resident header and cluster records.
        let b = &blobs[p.blob as usize];
        let mut page = vec![0; b.raw_len as usize];
        a.read(b, &mut page)?;
        let header: PageHeader = bytemuck::pod_read_unaligned(
            page.get(..size_of::<PageHeader>())
                .ok_or("page header is short")?,
        );
        let at = |i: usize| size_of::<PageHeader>() + i * size_of::<Cluster>();
        let clusters: Vec<Cluster> = (0..usize::from(p.cluster_count))
            .map(|i| {
                page.get(at(i)..at(i + 1))
                    .map(bytemuck::pod_read_unaligned)
                    .ok_or("cluster record is short")
            })
            .collect::<std::result::Result<_, _>>()?;
        records.push((header.has_highs(), clusters));
    }
    // A page's bytes are shared among the depths it holds by their clusters' resident sizes.
    let stride = h.attr_stride() as usize;
    let size = |highs: bool, c: &Cluster| {
        cluster_resident_len(
            usize::from(c.vertex_count),
            usize::from(c.tri_count),
            stride,
            highs,
        ) as f64
    };
    let totals: Vec<f64> = records
        .iter()
        .map(|(highs, r)| r.iter().map(|c| size(*highs, c)).sum())
        .collect();
    let mut counted = std::collections::HashSet::new();
    for g in &info.groups {
        let (highs, clusters) = &records[g.page as usize];
        let first = usize::from(g.first_cluster);
        let group = &clusters[first..first + usize::from(g.cluster_count)];
        let merged = group.iter().any(|c| c.flags & Cluster::MERGED != 0);
        let r = rows.entry((merged, g.depth)).or_default();
        let p = &info.pages[g.page as usize];
        let share = group.iter().map(|c| size(*highs, c)).sum::<f64>() / totals[g.page as usize];
        for c in group {
            r.error = r.error.max(c.self_error);
            r.clusters += 1;
            r.triangles += u64::from(c.tri_count);
        }
        if counted.insert((merged, g.depth, g.page)) {
            r.pages += 1;
        }
        r.stored += (f64::from(blobs[p.blob as usize].stored_len) * share).round() as u64;
        r.resident += (f64::from(p.resident_len) * share).round() as u64;
    }
    for ((merged, depth), r) in rows {
        writeln!(
            out,
            "    {}depth {depth}: error {} m, {} clusters, {} triangles, {} pages, stored {} B, resident {} B",
            if merged { "merged " } else { "" },
            r.error,
            r.clusters,
            r.triangles,
            r.pages,
            r.stored,
            r.resident
        )?;
    }
    Ok(())
}

/// Decode throughput per class on one thread: stored bytes to resident output, mesh pages
/// through `decode_page`. Blobs already in memory are read first, so only decode is timed.
fn bench_decode(args: &[String]) -> Result<bool> {
    let [path] = args else {
        return Err(USAGE.into());
    };
    let a = Archive::open(Path::new(path))?;
    let mut by_class: std::collections::BTreeMap<u16, (u64, f64)> = Default::default();
    let mut scratch = Vec::new();
    let mut page = Vec::new();
    for e in a.entries() {
        let blobs = a.blobs(e);
        if blobs.iter().any(|b| b.codec() == Codec::GDeflate) {
            continue;
        }
        let mesh = (e.class == Class::Mesh as u16)
            .then(|| MeshInfo::parse(&mount_blob(&a, e).ok()?).ok())
            .flatten();
        for (i, b) in blobs.iter().enumerate() {
            let mut stored = vec![0; b.stored_len as usize];
            a.read_stored(b, &mut stored)?;
            scratch.resize(b.raw_len as usize, 0);
            let resident = mesh
                .as_ref()
                .and_then(|m| m.pages.iter().find(|p| p.blob as usize == i))
                .map(|p| p.resident_len as usize);
            let start = std::time::Instant::now();
            a.decode(b, None, &stored, &mut scratch)?;
            let bytes = match resident {
                Some(len) => {
                    page.resize(len, 0);
                    orr_pack::mesh::decode_page(&scratch, &mut page)?;
                    len
                }
                None => scratch.len(),
            };
            let t = start.elapsed().as_secs_f64();
            let c = by_class.entry(e.class).or_default();
            c.0 += bytes as u64;
            c.1 += t;
        }
    }
    let mut out = io::stdout().lock();
    for (class, (bytes, seconds)) in by_class {
        writeln!(
            out,
            "{:<20} {:>14} B  {:>8.3} GB/s",
            class_name(class),
            bytes,
            bytes as f64 / seconds.max(1e-9) / 1e9
        )?;
    }
    Ok(true)
}

fn verify(args: &[String]) -> Result<bool> {
    let [path] = args else {
        return Err(USAGE.into());
    };
    let a = Archive::open(Path::new(path))?;
    let mut out = io::stdout().lock();
    let (mut bad, mut unchecked) = (0, 0);
    let gdeflate = gdeflate();
    for e in a.entries() {
        let result = if a.blobs(e).iter().any(|b| b.codec() == Codec::GDeflate) {
            match &gdeflate {
                Some(g) => a.verify_with(e, g.as_ref()),
                None => {
                    unchecked += 1;
                    continue;
                }
            }
        } else {
            a.verify(e)
        };
        if let Err(err) = result {
            writeln!(out, "FAIL {} ({}): {err}", a.name(e), e.id)?;
            bad += 1;
        }
    }
    writeln!(
        out,
        "{} entries: {} ok, {bad} failed, {unchecked} not checked (GDeflate without the gdeflate feature)",
        a.entries().len(),
        a.entries().len() - bad - unchecked
    )?;
    Ok(bad == 0)
}

/// The CPU GDeflate decoder, with the `gdeflate` feature.
fn gdeflate() -> Option<Box<dyn orr_pack::GDeflate>> {
    #[cfg(feature = "gdeflate")]
    return orr_cook::gdeflate::Libdeflate::new(1)
        .ok()
        .map(|g| Box::new(g) as _);
    #[cfg(not(feature = "gdeflate"))]
    None
}
