//! Fields of Gaussian splats: every point primitive with `KHR_gaussian_splatting` that a shown node
//! holds is a field in the mesh's own space, named by its mesh and primitive, and every such node
//! and every `EXT_mesh_gpu_instancing` instance places it. Clause names are the extension's README's.
//!
//! The attributes are read as Attributes lists them: positions as glTF has them, unit quaternions,
//! linear scales, opacities from 0 to 1, and spherical harmonics from degree 0 to the last that is
//! whole, with every one below it. `gltfpack -cc` stores harmonics from degree 1 on as normalized
//! bytes, which the README doesn't list; they are read too. `colorSpace` says whether colors are sRGB
//! or linear Rec.709. A material is ignored, as Dependencies on glTF asks.
//!
//! An unknown `kernel` cooks as the ellipse with a warning, as Adding additional Kernel Types asks,
//! and so do an unknown `projection` and `sortingMethod`, which say how a rasterizer draws. An
//! unknown `colorSpace` skips the primitive with a warning.
//!
//! What moves a node with splats does not move them: they stand where the node rests, with a warning,
//! as do those whose node has a skin or whose primitive has morph targets. A transform that flattens
//! a field, which the README leaves undefined, skips that copy with a warning. A file that breaks a
//! rule of the extension fails the import.

use std::collections::BTreeMap;
use std::sync::Arc;

use gltf::accessor::{DataType, Dimensions};
use gltf::mesh::Mode;

use super::data::{Data, Document};
use super::{Imported, node_transforms};
use crate::Result;
use crate::import::placement;
use crate::par::prelude::*;
use crate::skin::{self, Graph};
use crate::splats::{SceneSplats, SplatsData};
use crate::state::Memo;
use orr_pack::splats::MAX_DEGREE;

const EXTENSION: &str = "KHR_gaussian_splatting";

/// Whether primitive `prim` of mesh `mesh` holds splats.
pub(super) fn is_field(src: &Document, mesh: usize, prim: usize) -> bool {
    extension(src, mesh, prim).is_object()
}

/// Whether mesh `mesh` holds splats.
pub(super) fn has_fields(src: &Document, mesh: &gltf::Mesh<'_>) -> bool {
    mesh.primitives()
        .any(|p| is_field(src, mesh.index(), p.index()))
}

fn extension(src: &Document, mesh: usize, prim: usize) -> &serde_json::Value {
    &src.json["meshes"][mesh]["primitives"][prim]["extensions"][EXTENSION]
}

/// The accessors of a field.
struct Field<'a> {
    positions: gltf::Accessor<'a>,
    rotations: gltf::Accessor<'a>,
    scales: gltf::Accessor<'a>,
    opacities: gltf::Accessor<'a>,
    /// By degree from 0 and then by order from the lowest.
    coefficients: Vec<gltf::Accessor<'a>>,
    degree: u32,
    indices: Option<gltf::Accessor<'a>>,
}

impl<'a> Field<'a> {
    fn new(src: &'a Document, mesh: usize, prim: &gltf::Primitive<'a>) -> Result<Self, String> {
        use DataType::{F32, I8, I16, U8, U16};
        if prim.mode() != Mode::Points {
            return Err(format!("mode {:?}, not Points", prim.mode()));
        }
        let get = |semantic: &str| src.attribute(mesh, prim.index(), semantic);
        let positions = get("POSITION").ok_or("no POSITION")?;
        let count = positions.count();
        // An attribute of one of the component types `types`, with whether they are normalized.
        let typed = |name: &str, dimensions: Dimensions, types: &[(DataType, bool)]| {
            let a = get(&format!("{EXTENSION}:{name}")).ok_or_else(|| format!("no {name}"))?;
            let ty = (a.data_type(), a.normalized());
            if a.dimensions() != dimensions || !types.contains(&ty) {
                let normalized = if ty.1 { "normalized " } else { "" };
                return Err(format!(
                    "{name} is a {:?} of {normalized}{:?}",
                    a.dimensions(),
                    ty.0
                ));
            }
            match a.count() == count {
                true => Ok(a),
                false => Err(format!("{} of {name} for {count} positions", a.count())),
            }
        };
        let coefficient = |l: u32, n: u32| format!("SH_DEGREE_{l}_COEF_{n}");
        let mut coefficients = Vec::new();
        let mut degree = 0;
        for l in 0..=MAX_DEGREE {
            let names = (0..=2 * l).map(|n| coefficient(l, n));
            let held = |name: &String| get(&format!("{EXTENSION}:{name}")).is_some();
            if l > 0 && !names.clone().any(|n| held(&n)) {
                continue;
            }
            if l > degree + 1 {
                return Err(format!("harmonics of degree {l} without degree {}", l - 1));
            }
            // Bytes are what gltfpack writes.
            let types = &[(F32, false), (I8, true)][..if l > 0 { 2 } else { 1 }];
            for name in names {
                coefficients.push(typed(&name, Dimensions::Vec3, types)?);
            }
            degree = l;
        }
        let bytes = [(F32, false), (U8, true), (U16, true)];
        let whole = [(U8, false), (U16, false)];
        Ok(Self {
            rotations: typed(
                "ROTATION",
                Dimensions::Vec4,
                &[(F32, false), (I8, true), (I16, true)],
            )?,
            scales: typed("SCALE", Dimensions::Vec3, &[&bytes[..], &whole].concat())?,
            opacities: typed("OPACITY", Dimensions::Scalar, &bytes)?,
            positions,
            coefficients,
            degree,
            indices: prim.indices(),
        })
    }

    fn accessors(&self) -> impl Iterator<Item = &gltf::Accessor<'a>> {
        [
            &self.positions,
            &self.rotations,
            &self.scales,
            &self.opacities,
        ]
        .into_iter()
        .chain(&self.coefficients)
        .chain(&self.indices)
    }

    fn read(&self, data: &Data<'_>, linear: bool) -> Result<SplatsData, String> {
        let indices = self.indices.as_ref().map(|a| data.indices(a)).transpose()?;
        let indices = indices.as_deref();
        if indices.is_some_and(|i| i.iter().any(|&i| i as usize >= self.positions.count())) {
            return Err("an index past the positions".into());
        }
        let count = indices.map_or_else(|| self.positions.count(), <[u32]>::len);
        let stride = self.coefficients.len();
        let mut coefficients = vec![[0.0; 3]; count * stride];
        for (k, a) in self.coefficients.iter().enumerate() {
            let values = picked(data.rows::<3>(a)?, indices);
            let splats = coefficients.par_chunks_mut(stride).light();
            splats.zip(&values).for_each(|(to, &v)| to[k] = v);
        }
        Ok(SplatsData {
            positions: picked(data.rows(&self.positions)?, indices),
            rotations: picked(data.rows(&self.rotations)?, indices),
            scales: picked(data.rows(&self.scales)?, indices),
            opacities: picked(data.floats(&self.opacities, 1)?, indices),
            coefficients,
            degree: self.degree,
            linear,
        })
    }
}

/// The elements of `v` that `indices` name.
fn picked<T: Copy>(v: Vec<T>, indices: Option<&[u32]>) -> Vec<T> {
    match indices {
        Some(indices) => indices.iter().map(|&i| v[i as usize]).collect(),
        None => v,
    }
}

/// Cooks the splats of `nodes`, each of which holds a field. `animated` says which nodes clips move,
/// and `instances` holds what `EXT_mesh_gpu_instancing` reads.
pub(super) fn import(
    b: &mut Imported<'_>,
    graph: &Graph,
    animated: &[bool],
    instances: &Data<'_>,
    nodes: &[usize],
) -> Result<()> {
    let src = Arc::clone(b.src);
    let doc = &src.doc;
    let mut moving = animated.to_vec();
    let joints = doc.skins().flat_map(|s| s.joints().collect::<Vec<_>>());
    joints.for_each(|j| moving[j.index()] = true);
    // By mesh, the nodes that hold it.
    let mut holders: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &n in nodes {
        let node = doc.nodes().nth(n).expect("node index");
        let mesh = node.mesh().expect("a node with splats");
        if node.skin().is_some() || skin::chain(&graph.parent, n, None).any(|n| moving[n]) {
            b.warnings
                .push(format!("node {n}: its splats stand at rest, unmoved"));
        }
        holders.entry(mesh.index()).or_default().push(n);
    }
    for (mesh, nodes) in holders {
        let mut placed = Vec::new();
        for n in nodes {
            let transforms = node_transforms(instances, graph, n).map_err(|m| b.fail(m))?;
            let whole = transforms.iter().filter_map(|m| placement(m).transpose());
            let whole = whole.collect::<Result<Vec<_>, _>>();
            let whole = whole.map_err(|m| b.fail(format!("node {n}: {m}")))?;
            if whole.len() < transforms.len() {
                b.warnings.push(format!(
                    "node {n}: a transform flattens its splats, skipped"
                ));
            }
            placed.extend(whole);
        }
        let m = doc.meshes().nth(mesh).expect("mesh index");
        for prim in m.primitives() {
            if !is_field(&src, mesh, prim.index()) || placed.is_empty() {
                continue;
            }
            let what = format!("mesh {mesh} primitive {}", prim.index());
            if let Some(field) = field(b, mesh, &prim, &what)? {
                b.placed_splats
                    .extend(placed.iter().map(|&at| (b.splats.len(), at)));
                b.splats.push(field);
            }
        }
    }
    Ok(())
}

/// The field of primitive `prim` of mesh `mesh`, if its colors are of a known space.
fn field(
    b: &mut Imported<'_>,
    mesh: usize,
    prim: &gltf::Primitive<'_>,
    what: &str,
) -> Result<Option<SceneSplats>> {
    let src = Arc::clone(b.src);
    let index = prim.index();
    let ext = extension(&src, mesh, index);
    let stated = |key: &str| ext[key].as_str();
    let required =
        |key: &str| stated(key).ok_or_else(|| b.fail(format!("{what}: {EXTENSION} without {key}")));
    let kernel = required("kernel")?;
    let space = required("colorSpace")?;
    let linear = match space {
        "srgb_rec709_display" => false,
        "lin_rec709_display" => true,
        _ => {
            b.warnings
                .push(format!("{what}: splats in color space {space:?}, skipped"));
            return Ok(None);
        }
    };
    for (key, value, known) in [
        ("kernel", Some(kernel), "ellipse"),
        ("projection", stated("projection"), "perspective"),
        ("sortingMethod", stated("sortingMethod"), "cameraDistance"),
    ] {
        if let Some(value) = value.filter(|&v| v != known) {
            b.warnings
                .push(format!("{what}: {key} {value:?} is read as {known:?}"));
        }
    }
    if !src.morph_targets(mesh, index).is_empty() {
        b.warnings
            .push(format!("{what}: morph targets of splats are not applied"));
    }
    let field = Field::new(&src, mesh, prim).map_err(|m| b.fail(format!("{what}: {m}")))?;
    let mut views = Vec::new();
    for a in field.accessors() {
        Document::accessor_views(a, &mut views);
    }
    let checked = b.record(&mut views)?;
    let mut h = blake3::Hasher::new();
    b.hash_data(
        &mut h,
        &src.json["meshes"][mesh]["primitives"][index],
        field.accessors().map(gltf::Accessor::index),
        &views,
    );
    let count = field.indices.as_ref().unwrap_or(&field.positions).count();
    let (asset, what) = (b.asset.to_string(), what.to_string());
    let read = Arc::clone(&src);
    let load = move |memo: &Memo| -> Result<SplatsData> {
        for (path, hash) in &checked {
            memo.check(path, *hash)?;
        }
        let data = Data::load(&read, views.iter().copied(), &asset)?;
        let mesh_of = read.doc.meshes().nth(mesh).expect("mesh index");
        let prim = mesh_of.primitives().nth(index).expect("primitive index");
        Field::new(&read, mesh, &prim)
            .and_then(|f| f.read(&data, linear))
            .map_err(|m| crate::Error::Import {
                asset: asset.clone(),
                message: format!("{what}: {m}"),
            })
    };
    Ok(Some(SceneSplats {
        field: format!("{mesh}_{index}"),
        count: count as u64,
        source: orr_pack::Hash32(*h.finalize().as_bytes()),
        load: Box::new(load),
    }))
}
