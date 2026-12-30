//! Link points: consumer Slang types linked into orr's kernels at build time.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::Error;
use super::interfaces::Sources;
use super::lint::tokens;
use super::model;
use super::roots::{Mounts, Root, Source, Target};
use super::slang::Session;
use super::sys;
use crate::{LinkPoint, surface_declares};

/// One method of the linked types' interface that the generated switch forwards.
struct Method {
    /// The declaration without `static`.
    decl: &'static str,
    name: &'static str,
    /// The arguments it forwards.
    args: &'static str,
    /// The interface gives it a body, so the switch type marks it `override`.
    optional: bool,
    /// What a linked type declares by having it ([`crate::surface_declares`]), 0 for nothing:
    /// the switch forwards it to the types that declare it alone.
    declares: u32,
    /// The switch forwards it; a method nothing calls only declares.
    forward: bool,
}

/// A point whose linked types are chosen per call by an id.
struct Switch {
    /// The expression that reads the id; every method's first parameter is `i`.
    id: &'static str,
    /// The type for id 0 and every id nothing links.
    default: &'static str,
    /// The interface the linked types implement, with the methods the switch forwards.
    linked: &'static str,
    methods: &'static [Method],
    /// The generic over the switch that the kernels' interface takes, where the kernels use
    /// another interface than the linked types.
    wrap: Option<&'static str>,
    /// Pairs of optional methods: a type that declares the first declares the second too.
    with: &'static [(&'static str, &'static str)],
    /// A second switch over some of the types, which `wrap` takes after the first.
    narrowed: Option<Narrowed>,
}

/// A switch over the types whose declares `keeps` takes, named as the first with `suffix`. It
/// forwards the methods whose declares are among `methods`, and leaves every other, all optional,
/// to the interface's body.
struct Narrowed {
    suffix: &'static str,
    keeps: fn(u32) -> bool,
    methods: u32,
}

/// Whether a surface type's materials may show a coat or fuzz over their emission: it declares
/// one, or it may leave a hit to the standard surface, whose record may have one. The host's
/// `MaterialGpu.lobes` says the same of each material.
fn layers_emission(declares: u32) -> bool {
    use surface_declares as d;
    declares & (d::COAT | d::FUZZ) != 0 || declares & d::ALWAYS_SHADES == 0
}

/// The surface interface's methods, every one optional: `Surfaces` over the switch calls the
/// standard surface once at a site for every linked type that leaves a hit to it.
const SURFACE: Switch = Switch {
    id: "surface_id(i)",
    default: "NoSurface",
    linked: "ISurface",
    methods: &[
        Method {
            decl: "bool surface(SurfaceInput i, out PlainSurface s, out float depth_offset)",
            name: "surface",
            args: "i, s, depth_offset",
            optional: true,
            declares: surface_declares::SURFACE,
            forward: true,
        },
        Method {
            decl: "void pick(inout SurfaceInput i, inout float4 own, bool report)",
            name: "pick",
            args: "i, own, report",
            optional: true,
            declares: surface_declares::PICK,
            forward: true,
        },
        Method {
            decl: "void adjust(SurfaceInput i, inout PlainSurface s, inout float depth_offset)",
            name: "adjust",
            args: "i, s, depth_offset",
            optional: true,
            declares: surface_declares::ADJUST,
            forward: true,
        },
        Method {
            decl: "bool coverage(SurfaceInput i, out float coverage)",
            name: "coverage",
            args: "i, coverage",
            optional: true,
            declares: surface_declares::COVERAGE,
            forward: true,
        },
        Method {
            decl: "void feedback(SurfaceInput i)",
            name: "feedback",
            args: "i",
            optional: true,
            declares: surface_declares::FEEDBACK,
            forward: true,
        },
        Method {
            decl: "void coverage_feedback(SurfaceInput i)",
            name: "coverage_feedback",
            args: "i",
            optional: true,
            declares: surface_declares::COVERAGE,
            forward: true,
        },
        Method {
            decl: "uint coverage_reads(SurfaceInput i)",
            name: "coverage_reads",
            args: "i",
            optional: true,
            declares: surface_declares::COVERAGE,
            forward: true,
        },
        Method {
            decl: "float normal_step(SurfaceInput i)",
            name: "normal_step",
            args: "i",
            optional: true,
            declares: surface_declares::NORMAL_STEP,
            forward: true,
        },
        lobe(
            "void transmission(SurfaceInput i, PlainSurface s, inout TransmissionLobe lobe)",
            "transmission",
            surface_declares::TRANSMISSION,
        ),
        lobe(
            "void subsurface(SurfaceInput i, PlainSurface s, inout SubsurfaceLobe lobe)",
            "subsurface",
            surface_declares::SUBSURFACE,
        ),
        lobe(
            "void coat(SurfaceInput i, PlainSurface s, inout CoatLobe lobe)",
            "coat",
            surface_declares::COAT,
        ),
        lobe(
            "void fuzz(SurfaceInput i, PlainSurface s, inout FuzzLobe lobe)",
            "fuzz",
            surface_declares::FUZZ,
        ),
        lobe(
            "void thin_film(SurfaceInput i, PlainSurface s, inout ThinFilmLobe lobe)",
            "thin_film",
            surface_declares::THIN_FILM,
        ),
        lobe(
            "void emission(SurfaceInput i, PlainSurface s, inout EmissionLobe lobe)",
            "emission",
            surface_declares::EMISSION,
        ),
        lobe(
            "void anisotropy(SurfaceInput i, PlainSurface s, inout AnisotropyLobe lobe)",
            "anisotropy",
            surface_declares::ANISOTROPY,
        ),
        Method {
            decl: "void other_side()",
            name: "other_side",
            args: "",
            optional: true,
            declares: surface_declares::OTHER_SIDE,
            forward: false,
        },
        Method {
            decl: "void always_shades()",
            name: "always_shades",
            args: "",
            optional: true,
            declares: surface_declares::ALWAYS_SHADES,
            forward: false,
        },
    ],
    with: &[("coverage", "coverage_reads"), ("always_shades", "surface")],
    wrap: Some("Surfaces"),
    // An emitter's surface is shaded with no feedback: it reaches no coverage or feedback.
    narrowed: Some(Narrowed {
        suffix: "Emitters",
        keeps: layers_emission,
        methods: surface_declares::SHADING & !surface_declares::FEEDBACK,
    }),
};

/// A lobe method of the surface interface, which a type declares the lobe by.
const fn lobe(decl: &'static str, name: &'static str, declares: u32) -> Method {
    Method {
        decl,
        name,
        args: "i, s, lobe",
        optional: true,
        declares,
        forward: true,
    }
}

const DISPLACEMENT: Switch = Switch {
    id: "i.displacement",
    default: "TextureDisplacement",
    linked: "IDisplacement",
    methods: &[
        Method {
            decl: "float3 displace(DisplacementInput i)",
            name: "displace",
            args: "i",
            optional: false,
            declares: 0,
            forward: true,
        },
        Method {
            decl: "float longest_segment(SegmentInput i)",
            name: "longest_segment",
            args: "i",
            optional: true,
            declares: 0,
            forward: true,
        },
        Method {
            decl: "DisplacedPoint displaced_point(DisplacementInput i)",
            name: "displaced_point",
            args: "i",
            optional: true,
            declares: 0,
            forward: true,
        },
        Method {
            decl: "bool displaced_sphere(SegmentInput i, inout float3 center, inout float radius)",
            name: "displaced_sphere",
            args: "i, center, radius",
            optional: true,
            declares: 0,
            forward: true,
        },
    ],
    with: &[],
    wrap: None,
    narrowed: None,
};

const DRAWN: Switch = Switch {
    id: "i.drawn",
    default: "NoDrawn",
    linked: "IDrawn",
    methods: &[Method {
        decl: "DrawnTriangle triangle(DrawnInput i)",
        name: "triangle",
        args: "i",
        optional: false,
        declares: 0,
        forward: true,
    }],
    with: &[],
    wrap: None,
    narrowed: None,
};

/// What the build knows of a link point.
struct Point {
    point: LinkPoint,
    /// The interface of the kernels' `extern struct`.
    interface: &'static str,
    /// The module that declares the interface.
    module: &'static str,
    types: Types,
}

/// How many types a link point takes.
enum Types {
    /// Up to 255, chosen by this switch.
    Many(&'static Switch),
    /// One, in place of this type.
    One(&'static str),
}

static POINTS: [Point; 7] = [
    Point {
        point: LinkPoint::Surface,
        interface: "ISurfaces",
        module: "orr_scene.surface",
        types: Types::Many(&SURFACE),
    },
    Point {
        point: LinkPoint::Displacement,
        interface: "IDisplacement",
        module: "orr_scene.displacement",
        types: Types::Many(&DISPLACEMENT),
    },
    Point {
        point: LinkPoint::Drawn,
        interface: "IDrawn",
        module: "orr_scene.drawn",
        types: Types::Many(&DRAWN),
    },
    Point {
        point: LinkPoint::Environment,
        interface: "IEnvironment",
        module: "orr_lighting.environment",
        types: Types::One(crate::DEFAULT_ENVIRONMENT),
    },
    Point {
        point: LinkPoint::Medium,
        interface: "IMedium",
        module: "orr_lighting.media",
        types: Types::One(crate::DEFAULT_MEDIUM),
    },
    Point {
        point: LinkPoint::Site,
        interface: "ISite",
        module: "orr_terrain.grass.inputs",
        types: Types::One(crate::DEFAULT_SITE),
    },
    Point {
        point: LinkPoint::Land,
        interface: "ILand",
        module: "orr_terrain.ground.land_inputs",
        types: Types::One(crate::DEFAULT_LAND),
    },
];

impl LinkPoint {
    fn about(self) -> &'static Point {
        POINTS
            .iter()
            .find(|p| p.point == self)
            .expect("every link point is in the list")
    }

    fn switch(self) -> Option<&'static Switch> {
        match self.about().types {
            Types::Many(switch) => Some(switch),
            Types::One(_) => None,
        }
    }
}

/// One `Build::link` call.
#[derive(Clone, Debug)]
pub(super) struct Link {
    pub(crate) point: LinkPoint,
    pub(crate) name: String,
    /// The name the linked type's module is imported by.
    pub(super) module: String,
    pub(super) ty: String,
    /// What the module's import loads, a target's form of it when it has one; set by [`resolve`].
    pub(super) source: Option<Source>,
    /// What the type declares by the methods its source has; set by [`resolve`].
    pub(super) declares: u32,
    /// `ty` is a generic over the point's interface that wraps the kernels' type, not one of the
    /// types the switch is over.
    pub(super) wraps: bool,
}

impl Link {
    pub(crate) fn new(point: LinkPoint, name: &str, module: &str, ty: &str) -> Self {
        Self {
            point,
            name: name.to_owned(),
            module: module.to_owned(),
            ty: ty.to_owned(),
            source: None,
            declares: 0,
            wraps: false,
        }
    }

    /// The wrapper `ty` of every surface.
    pub(super) fn wrapper(module: &str, ty: &str) -> Self {
        Self {
            wraps: true,
            ..Self::new(LinkPoint::Surface, "wrapper", module, ty)
        }
    }
}

/// A point a source declares, with the name of its `extern struct`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(super) struct Declared {
    pub(crate) point: LinkPoint,
    pub(crate) name: String,
}

/// One kernel file in `link_points.json`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(super) struct KernelPoints {
    /// The kernel's path under its root, without extension.
    pub(crate) name: String,
    pub(super) root: Root,
    /// The points its source declares, and those the modules it reads do.
    pub(super) points: BTreeSet<Declared>,
}

/// `link_points.json`: every kernel file that uses a link point.
#[derive(Default, Serialize, Deserialize)]
pub(super) struct LinkPoints {
    pub(super) kernels: Vec<KernelPoints>,
}

impl LinkPoints {
    pub(super) fn read(path: &Path) -> Result<Self, Error> {
        serde_json::from_str(&super::compile::read(path)?).map_err(|e| Error::Link {
            message: format!("{} is not a link-points file: {e}", path.display()),
        })
    }

    /// Orders the kernels, and keeps one that was listed twice once.
    pub(super) fn sort(&mut self) {
        self.kernels.sort();
        self.kernels.dedup();
    }
}

/// The link points `src` declares, apart from the files it reads.
pub(super) fn declared(src: &str) -> BTreeSet<Declared> {
    let mut out = BTreeSet::new();
    // Few sources do, and a build asks of every one.
    if !src.contains("extern") {
        return out;
    }
    let t = tokens(src);
    for w in t.windows(4) {
        if w[0].0 != "extern" || w[1].0 != "struct" {
            continue;
        }
        if let Some(p) = POINTS.iter().find(|p| p.interface == w[3].0) {
            out.insert(Declared {
                point: p.point,
                name: w[2].0.to_owned(),
            });
        }
    }
    out
}

/// The `link` calls with the files their modules' imports load in `target`'s sessions under
/// `mounts`, after checking names, ids and counts, that `other`'s sessions find the module too,
/// and that the file declares the type, with the same methods as the file they load.
pub(super) fn resolve(
    links: &[Link],
    mounts: &Mounts,
    target: Target,
    other: Option<Target>,
) -> Result<Vec<Link>, Error> {
    check(links)?;
    links
        .iter()
        .map(|l| {
            let fail = |message: String| Error::Link {
                message: format!("{} {:?}: {message}", l.point.label(), l.name),
            };
            let find = |target| {
                mounts.module(&l.module, target).ok_or_else(|| {
                    fail(format!(
                        "no shader root of this build has module {:?}; add its crate with \
                         .dep() or its directory with .include() or .include_as()",
                        l.module
                    ))
                })
            };
            let source = find(target)?;
            let form = other.map(find).transpose()?.filter(|f| *f != source);
            // A switch goes by the methods the type's source declares, the same switch for each
            // target, and the override check looks for the type in this file: a module that only
            // re-exports it would hide both.
            let Some(switch) = l.point.switch().filter(|_| !l.wraps) else {
                return Ok(Link {
                    source: Some(source),
                    ..l.clone()
                });
            };
            let scan = |source: &Source| -> Result<u32, Error> {
                let file = mounts.file(source);
                declared_methods(switch, &super::compile::read(&file)?, &l.ty).ok_or_else(|| {
                    fail(format!(
                        "{} does not declare struct {}; link the module that does",
                        file.display(),
                        l.ty
                    ))
                })
            };
            let declares = scan(&source)?;
            if let Some(form) = form
                && scan(&form)? != declares
            {
                return Err(fail(format!(
                    "{} and {} declare different methods of {}",
                    mounts.file(&source).display(),
                    mounts.file(&form).display(),
                    l.ty
                )));
            }
            Ok(Link {
                source: Some(source),
                declares,
                ..l.clone()
            })
        })
        .collect()
}

fn check(links: &[Link]) -> Result<(), Error> {
    let fail = |message: String| Err(Error::Link { message });
    let ident = |s: &str| {
        s.starts_with(|c: char| c.is_ascii_alphabetic())
            && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    };
    let mut names = BTreeSet::new();
    for l in links {
        if !ident(&l.name) || l.name.chars().any(|c| c.is_ascii_uppercase()) {
            return fail(format!(
                "link name {:?} is not a lower-case identifier",
                l.name
            ));
        }
        let part = |s: &str| {
            s.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
                && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        };
        if !l.module.split('.').all(part) {
            return fail(format!("{:?} is not a Slang module name", l.module));
        }
        if !ident(&l.ty) {
            return fail(format!("{:?} is not a Slang type name", l.ty));
        }
        if !l.wraps && !names.insert((l.point, l.name.as_str())) {
            return fail(format!("{} {:?} is linked twice", l.point.label(), l.name));
        }
    }
    if links.iter().filter(|l| l.wraps).count() > 1 {
        return fail("the surfaces are wrapped twice".into());
    }
    for p in &POINTS {
        let n = links
            .iter()
            .filter(|l| l.point == p.point && !l.wraps)
            .count();
        let max = match p.types {
            Types::Many(_) => 255,
            Types::One(_) => 1,
        };
        if n > max {
            return fail(format!(
                "{n} {} types are linked; at most {max} fit",
                p.point.label()
            ));
        }
    }
    Ok(())
}

/// What struct `ty` of `src` declares by the declaring methods of `switch` it has: a method is
/// `static <type> <name>(` between `struct <ty>` and the next `struct`. `None` when `src` has no
/// `struct <ty>`.
fn declared_methods(switch: &Switch, src: &str, ty: &str) -> Option<u32> {
    let t = tokens(src);
    let start = t
        .windows(2)
        .position(|w| w[0].0 == "struct" && w[1].0 == ty)?;
    let body = &t[start + 2..];
    let end = body
        .iter()
        .position(|w| w.0 == "struct")
        .unwrap_or(body.len());
    let mut out = 0;
    for w in body[..end].windows(3) {
        if w[0].0 != "static" || !w[2].2 {
            continue;
        }
        if let Some(m) = switch.methods.iter().find(|m| m.name == w[2].0) {
            out |= m.declares;
        }
    }
    Some(out)
}

/// `points` in order, each once.
pub(super) fn distinct(points: impl Iterator<Item = LinkPoint>) -> Vec<LinkPoint> {
    let points: BTreeSet<LinkPoint> = points.collect();
    points.into_iter().collect()
}

/// The type linked as each surface and what it declares, by id from 1.
pub(super) fn surfaces(links: &[Link]) -> Vec<(&str, u32)> {
    links
        .iter()
        .filter(|l| l.point == LinkPoint::Surface && !l.wraps)
        .map(|l| (l.ty.as_str(), l.declares))
        .collect()
}

/// The id constants of each switch point, in link order from 1.
pub(super) fn ids(links: &[Link]) -> BTreeMap<LinkPoint, Vec<(&str, u8)>> {
    let mut out: BTreeMap<LinkPoint, Vec<(&str, u8)>> = POINTS
        .iter()
        .filter(|p| matches!(p.types, Types::Many(_)))
        .map(|p| (p.point, Vec::new()))
        .collect();
    for l in links.iter().filter(|l| !l.wraps) {
        if let Some(list) = out.get_mut(&l.point) {
            let id = u8::try_from(list.len() + 1).expect("checked: at most 255");
            list.push((&l.name, id));
        }
    }
    out
}

/// Each point that takes one type, by its label, and the type it has.
pub(super) fn single_types(links: &[Link]) -> impl Iterator<Item = (&'static str, &str)> {
    POINTS.iter().filter_map(|p| match p.types {
        Types::Many(_) => None,
        Types::One(default) => {
            let linked = links.iter().find(|l| l.point == p.point);
            Some((p.point.label(), linked.map_or(default, |l| l.ty.as_str())))
        }
    })
}

/// A generated link module: one per point and declared name.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct LinkModule {
    /// The Slang module name.
    pub(super) module: String,
    pub(crate) path: Source,
    pub(super) source: String,
    pub(super) point: LinkPoint,
    /// The linked types, each with its module as [`Link::source`] has it and what it declares.
    pub(super) types: Vec<(String, Source, u32)>,
}

/// Gives kernels the link modules of the points they use.
pub(super) struct Linker<'a> {
    links: &'a [Link],
    sources: &'a Sources,
    targets: &'a [Target],
    dir: &'a Path,
    /// Each point's module, where something links to it, and the points that the module uses.
    written: BTreeMap<Declared, Option<(LinkModule, BTreeSet<Declared>)>>,
}

impl<'a> Linker<'a> {
    /// Links `links` into what the sessions of `targets` read of `sources`, by modules it writes
    /// under `dir`, which the sources' mounts hold.
    pub(super) fn new(
        links: &'a [Link],
        sources: &'a Sources,
        targets: &'a [Target],
        dir: &'a Path,
    ) -> Self {
        Self {
            links,
            sources,
            targets,
            dir,
            written: BTreeMap::new(),
        }
    }

    /// The modules for a kernel that uses `points`, and every point it uses with them: `points`, and
    /// those that the types linked there use in turn.
    pub(super) fn modules(
        &mut self,
        points: &BTreeSet<Declared>,
    ) -> Result<(Vec<LinkModule>, BTreeSet<Declared>), Error> {
        let mut used = points.clone();
        let mut todo: Vec<Declared> = used.iter().cloned().collect();
        while let Some(decl) = todo.pop() {
            if !self.written.contains_key(&decl) {
                let module = self.write(&decl)?;
                self.written.insert(decl.clone(), module);
            }
            if let Some((_, uses)) = &self.written[&decl] {
                todo.extend(uses.iter().filter(|&p| used.insert(p.clone())).cloned());
            }
        }
        let modules = used.iter().filter_map(|p| self.written[p].as_ref());
        Ok((modules.map(|(m, _)| m.clone()).collect(), used))
    }

    /// Writes the module for `decl`, and returns it with the points it uses; `None` when nothing
    /// links to its point.
    fn write(&self, decl: &Declared) -> Result<Option<(LinkModule, BTreeSet<Declared>)>, Error> {
        let point = decl.point;
        let linked: Vec<&Link> = self.links.iter().filter(|l| l.point == point).collect();
        if linked.is_empty() {
            return Ok(None);
        }
        let module = format!("orr_link_{}_{}", point.label(), decl.name);
        let path = self.dir.join(format!("{module}.slang"));
        let source = source(decl, &linked);
        super::compile::write(&path, source.as_bytes())?;
        let mounts = &self.sources.mounts;
        let path = mounts
            .source(&path)
            .expect("the output directory is mounted");
        let uses = self.sources.points(self.targets, [&path]);
        let types = linked
            .iter()
            .filter(|l| !l.wraps)
            .map(|l| {
                let source = l.source.clone().expect("a resolved link");
                (l.ty.clone(), source, l.declares)
            })
            .collect();
        let module = LinkModule {
            module,
            path,
            source,
            point,
            types,
        };
        Ok(Some((module, uses)))
    }

    /// A link to a point that no kernel given its modules uses.
    pub(super) fn unused(&self) -> Option<&'a Link> {
        self.links
            .iter()
            .find(|l| !self.written.keys().any(|d| d.point == l.point))
    }
}

/// The Slang of one link module.
fn source(decl: &Declared, linked: &[&Link]) -> String {
    let point = decl.point.about();
    let mut out = format!(
        "// Generated by orr_shaders::build: the {} link point. Do not edit.\nimport {};\n",
        decl.point.label(),
        point.module
    );
    let imports: BTreeSet<&str> = linked.iter().map(|l| l.module.as_str()).collect();
    for i in imports {
        let _ = writeln!(out, "import {i};");
    }
    let Types::Many(switch) = point.types else {
        let _ = writeln!(
            out,
            "\nexport struct {} : {} = {};",
            decl.name, point.interface, linked[0].ty
        );
        return out;
    };
    let wrapper = linked.iter().find(|l| l.wraps);
    let linked: Vec<&Link> = linked.iter().filter(|l| !l.wraps).copied().collect();
    let linked = linked.as_slice();
    // The switch is the kernels' type, or with `wrap` the type the kernels' type wraps.
    let (ty, export) = match switch.wrap {
        Some(_) => (format!("{}Links", decl.name), ""),
        None => (decl.name.clone(), "export "),
    };
    write_switch(&mut out, switch, linked, &ty, export, |_| true, u32::MAX);
    let mut wrapped = ty.clone();
    if let Some(n) = &switch.narrowed {
        let narrowed = format!("{ty}{}", n.suffix);
        write_switch(&mut out, switch, linked, &narrowed, "", n.keeps, n.methods);
        wrapped = format!("{ty}, {narrowed}");
    }
    if let Some(wrap) = switch.wrap {
        let mut wrapped = format!("{wrap}<{wrapped}>");
        if let Some(l) = wrapper {
            wrapped = format!("{}<{wrapped}>", l.ty);
        }
        let _ = writeln!(
            out,
            "\nexport struct {} : {} = {wrapped};",
            decl.name, point.interface
        );
    }
    out
}

/// Writes struct `ty` of `switch` over the types of `linked` whose declares `keeps` takes, each
/// by its id, with the methods whose declares are among `methods`; every other id takes the
/// default type.
fn write_switch(
    out: &mut String,
    switch: &Switch,
    linked: &[&Link],
    ty: &str,
    export: &str,
    keeps: fn(u32) -> bool,
    methods: u32,
) {
    let _ = writeln!(out, "\n{export}struct {ty} : {}\n{{", switch.linked);
    let forwarded = |m: &&Method| m.forward && m.declares & !methods == 0;
    for m in switch.methods.iter().filter(forwarded) {
        let modifier = if m.optional { "override " } else { "" };
        // A void method's cases call, then return: `return` takes no void expression.
        let (call, end) = if m.decl.starts_with("void ") {
            ("", " return;")
        } else {
            ("return ", "")
        };
        let default = format!("{call}{}.{}({});{end}", switch.default, m.name, m.args);
        let cases: Vec<String> = linked
            .iter()
            .enumerate()
            .filter(|(_, l)| m.declares & !l.declares == 0 && keeps(l.declares))
            .map(|(i, l)| format!("{}: {call}{}.{}({});{end}", i + 1, l.ty, m.name, m.args))
            .collect();
        let _ = writeln!(out, "    {modifier}static {}\n    {{", m.decl);
        // A method no type has a case for calls the default type alone.
        if cases.is_empty() {
            let _ = writeln!(out, "        {default}");
        } else {
            let _ = writeln!(out, "        switch ({})\n        {{", switch.id);
            for case in cases {
                let _ = writeln!(out, "        case {case}");
            }
            let _ = writeln!(out, "        default: {default}\n        }}");
        }
        out.push_str("    }\n");
    }
    out.push_str("}\n");
}

/// Checks that where a linked type of `m` declares methods under the name of an optional method
/// of its interface, one of them overrides it. One with another signature is a method of its
/// own: Slang takes it without a word, and the switch calls the interface's default in its
/// place. `session` has loaded `m` and the modules it imports.
pub(super) fn check_overrides(session: &Session, m: &LinkModule) -> Result<(), String> {
    use sys::SlangDeclKind as K;
    let Some(switch) = m.point.switch() else {
        return Ok(());
    };
    if !switch.methods.iter().any(|x| x.optional) {
        return Ok(());
    }
    let api = &session.lib.api;
    let mut wrong = Vec::new();
    // A linked type is the struct of its name in its own module, in whichever form of it the
    // session's target loads.
    let mut stack: Vec<(*mut sys::SlangReflectionDecl, Source)> = session
        .loaded_modules()
        .iter()
        .filter_map(|module| {
            let file = module.source()?.own();
            m.types
                .iter()
                .any(|(_, of, _)| of.own() == file)
                .then(|| (module.reflection(), file))
        })
        .filter(|(d, _)| !d.is_null())
        .collect();
    // SAFETY: decls come from modules owned by the live session.
    unsafe {
        while let Some((decl, file)) = stack.pop() {
            for i in 0..api.spReflectionDecl_getChildrenCount(decl) {
                let child = api.spReflectionDecl_getChild(decl, i);
                if child.is_null() {
                    continue;
                }
                let kind = api.spReflectionDecl_getKind(child);
                if kind == K::SLANG_DECL_KIND_NAMESPACE {
                    stack.push((child, file.clone()));
                }
                if kind != K::SLANG_DECL_KIND_STRUCT {
                    continue;
                }
                let ty = model::text(api.spReflectionDecl_getName(child));
                let linked = m
                    .types
                    .iter()
                    .find(|(t, of, _)| *t == ty && of.own() == file);
                let Some(&(_, _, scanned)) = linked else {
                    continue;
                };
                // The signatures the type declares under each optional method's name.
                let mut declared: Vec<(&Method, String)> = Vec::new();
                for j in 0..api.spReflectionDecl_getChildrenCount(child) {
                    let f = api.spReflectionDecl_getChild(child, j);
                    if f.is_null() || api.spReflectionDecl_getKind(f) != K::SLANG_DECL_KIND_FUNC {
                        continue;
                    }
                    let f = api.spReflectionDecl_castToFunction(f);
                    let name = model::text(api.spReflectionFunction_GetName(f));
                    if let Some(method) =
                        switch.methods.iter().find(|x| x.optional && x.name == name)
                    {
                        declared.push((method, signature(api, f)));
                    }
                }
                // The switch and the host go by what the scan of the source found.
                let found = declared.iter().fold(0, |bits, (x, _)| bits | x.declares);
                for x in switch.methods {
                    if (found ^ scanned) & x.declares != 0 {
                        wrong.push(format!(
                            "{ty} and the build's scan of its source differ on `{}`, which a \
                             type declares as `static <type> {}(` in its struct, and whose \
                             declaration takes a build",
                            x.name, x.name
                        ));
                    }
                }
                for (has, needs) in switch.with {
                    let named = |n: &str| declared.iter().any(|(x, _)| x.name == n);
                    if named(has) && !named(needs) {
                        wrong.push(format!(
                            "{ty} declares `{has}` without `{needs}`, which it stands on"
                        ));
                    }
                }
                for method in switch.methods.iter().filter(|x| x.optional) {
                    let wanted = declared_signature(method.decl);
                    let found = declared.iter().filter(|(x, _)| x.name == method.name);
                    if found.clone().any(|(_, s)| *s == wanted) {
                        continue;
                    }
                    for (_, s) in found {
                        wrong.push(format!(
                            "{ty}.{} is `{s}`, where {} declares `{wanted}`",
                            method.name, switch.linked
                        ));
                    }
                }
            }
        }
    }
    if wrong.is_empty() {
        return Ok(());
    }
    wrong.sort();
    wrong.dedup();
    Err(format!(
        "linked {} types declare methods the switch cannot forward as declared: one named as \
         the interface's that does not override it calls the interface's default, and one of a \
         pair needs the other: {}",
        m.point.label(),
        wrong.join("; ")
    ))
}

/// `f`'s signature as `ret name(modifier type, ...)`, without parameter names.
///
/// # Safety
/// `f` is a live function reflection of a session `api` belongs to.
unsafe fn signature(api: &sys::SlangLib, f: *mut sys::SlangReflectionFunction) -> String {
    use sys::SlangModifierID as M;
    // SAFETY: the caller's.
    unsafe {
        // A vector's own name says neither its scalar nor its length.
        let named = |ty| {
            let name = |ty| model::text(api.spReflectionType_GetName(ty));
            if api.spReflectionType_GetKind(ty) != sys::SlangTypeKind::SLANG_TYPE_KIND_VECTOR {
                return name(ty);
            }
            let scalar = name(api.spReflectionType_GetElementType(ty));
            format!("{scalar}{}", api.spReflectionType_GetElementCount(ty))
        };
        let ret = named(api.spReflectionFunction_GetResultType(f));
        let name = model::text(api.spReflectionFunction_GetName(f));
        let params: Vec<String> = (0..api.spReflectionFunction_GetParameterCount(f))
            .map(|k| {
                let p = api.spReflectionFunction_GetParameter(f, k);
                let modifier = if !api
                    .spReflectionVariable_FindModifier(p, M::SLANG_MODIFIER_INOUT)
                    .is_null()
                {
                    "inout "
                } else if !api
                    .spReflectionVariable_FindModifier(p, M::SLANG_MODIFIER_OUT)
                    .is_null()
                {
                    "out "
                } else {
                    ""
                };
                format!("{modifier}{}", named(api.spReflectionVariable_GetType(p)))
            })
            .collect();
        format!("{ret} {name}({})", params.join(", "))
    }
}

/// A method table declaration's signature as [`signature`] gives it.
fn declared_signature(decl: &str) -> String {
    let (head, params) = decl.split_once('(').expect("a declaration has parameters");
    let params: Vec<&str> = params
        .trim_end_matches(')')
        .split(',')
        .filter(|p| !p.trim().is_empty())
        .map(|p| {
            p.trim()
                .rsplit_once(' ')
                .expect("a declared parameter has a name")
                .0
        })
        .collect();
    format!("{head}({})", params.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declared_points_skip_comments() {
        let src = "// extern struct Old : ISurfaces = StandardSurface;\n\
                   import orr_scene.surface;\nextern struct Surface : ISurfaces = StandardSurface;\n\
                   extern struct Medium : IMedium = NoMedium;\n";
        assert_eq!(
            declared(src),
            BTreeSet::from([
                Declared {
                    point: LinkPoint::Surface,
                    name: "Surface".into()
                },
                Declared {
                    point: LinkPoint::Medium,
                    name: "Medium".into()
                },
            ])
        );
    }

    /// A wrapper goes around the switch and takes none of its ids, also where nothing else links.
    #[test]
    fn a_wrapper_goes_around_the_linked_surfaces() {
        let decl = Declared {
            point: LinkPoint::Surface,
            name: "Surface".into(),
        };
        let wrapper = Link::wrapper("clay", "Clay");
        let plain = Link::new(LinkPoint::Surface, "plain", "types", "Plain");
        let export = "export struct Surface : ISurfaces = \
                      Clay<Surfaces<SurfaceLinks, SurfaceLinksEmitters>>;";
        let links = [wrapper.clone(), plain];
        let src = source(&decl, &links.iter().collect::<Vec<_>>());
        assert!(src.contains("import clay;") && src.contains(export));
        assert!(!src.contains("Clay.") && !src.contains("case 2"));
        assert_eq!(ids(&links)[&LinkPoint::Surface], [("plain", 1)]);
        assert!(source(&decl, &[&wrapper]).contains(export));
    }

    /// The emitters' switch keeps a type whose materials may show a coat or fuzz, by its own
    /// lobe or by the standard surface it may leave a hit to, at its own id, and leaves out one
    /// that shades every hit without either.
    #[test]
    fn the_emitters_switch_keeps_the_types_that_may_coat_their_emission() {
        use surface_declares as d;
        let link = |name: &str, ty: &str, declares: u32| Link {
            declares,
            ..Link::new(LinkPoint::Surface, name, "types", ty)
        };
        let links = [
            link(
                "plain",
                "Plain",
                d::SURFACE | d::ALWAYS_SHADES | d::EMISSION,
            ),
            link("coated", "Coated", d::SURFACE | d::ALWAYS_SHADES | d::COAT),
            link("adjusts", "Adjusts", d::ADJUST),
        ];
        let decl = Declared {
            point: LinkPoint::Surface,
            name: "Surface".into(),
        };
        let src = source(&decl, &links.iter().collect::<Vec<_>>());
        let (all, emitters) = src
            .split_once("struct SurfaceLinksEmitters")
            .expect("the emitters' switch");
        assert!(all.contains("case 1: return Plain.surface(i, s, depth_offset);"));
        assert!(!emitters.contains("Plain."));
        assert!(emitters.contains("case 2: return Coated.surface(i, s, depth_offset);"));
        assert!(emitters.contains("case 2: Coated.coat(i, s, lobe); return;"));
        assert!(emitters.contains("case 3: Adjusts.adjust(i, s, depth_offset); return;"));
        assert!(!emitters.contains("coverage") && !emitters.contains("feedback"));
        assert!(emitters.contains(
            "override static void subsurface(SurfaceInput i, PlainSurface s, inout SubsurfaceLobe lobe)\n    {\n        NoSurface.subsurface(i, s, lobe); return;\n    }"
        ));
        assert!(emitters.contains(
            "export struct Surface : ISurfaces = Surfaces<SurfaceLinks, SurfaceLinksEmitters>;"
        ));
    }
}
