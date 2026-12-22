//! Reads Lottie documents, the format of the Lottie specification (<https://lottie.github.io/>)
//! as files in circulation hold it.

use std::sync::Arc;

use kurbo::{Cap, Join, Vec2};
use rustc_hash::FxHashMap;
use serde_json::{Map, Value as Json};

use crate::blend::BlendMode;
use crate::property::{Ease, Key, Path, Property, Value, Vertex};

/// Why a document was refused.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// It is not JSON.
    #[error("the Lottie document is not JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// It breaks the format.
    #[error("{at}: {what}")]
    Invalid {
        /// Where in the document, as the path of keys to it.
        at: String,
        /// What is wrong there.
        what: String,
    },
    /// It uses a feature the player doesn't draw. Nothing is left out silently: an animation
    /// that reads is drawn whole.
    #[error("{at}: {what} not supported")]
    Unsupported {
        /// Where in the document, as the path of keys to it.
        at: String,
        /// The feature, with its verb.
        what: String,
    },
}

type Result<T> = std::result::Result<T, Error>;

/// The document's own structure, as the evaluator reads it.
#[derive(Debug)]
pub(crate) struct Document {
    pub(crate) frame_rate: f64,
    pub(crate) first: f64,
    /// The frame the animation ends before.
    pub(crate) end: f64,
    pub(crate) size: Vec2,
    pub(crate) comp: Comp,
}

#[derive(Debug)]
pub(crate) struct Comp {
    /// Top to bottom.
    pub(crate) layers: Vec<Layer>,
}

#[derive(Debug)]
pub(crate) struct Layer {
    pub(crate) name: String,
    pub(crate) first: f64,
    pub(crate) end: f64,
    pub(crate) start: f64,
    pub(crate) stretch: f64,
    /// Whether it draws by itself, and not only for the layers that refer to it.
    pub(crate) drawn: bool,
    pub(crate) parent: Option<usize>,
    pub(crate) transform: Transform,
    pub(crate) matte: Option<Matte>,
    pub(crate) masks: Vec<Mask>,
    pub(crate) blend: BlendMode,
    pub(crate) content: Content,
}

#[derive(Debug)]
pub(crate) enum Content {
    Nothing,
    Solid {
        size: Vec2,
        color: [f64; 3],
    },
    Shapes(Vec<Item>),
    Comp {
        comp: Arc<Comp>,
        size: Vec2,
        remap: Option<Property<f64>>,
    },
}

/// How a layer takes its coverage from another.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Matte {
    pub(crate) source: usize,
    pub(crate) luma: bool,
    pub(crate) inverted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MaskMode {
    Add,
    Subtract,
    Intersect,
}

#[derive(Debug)]
pub(crate) struct Mask {
    pub(crate) mode: MaskMode,
    pub(crate) inverted: bool,
    pub(crate) path: Property<Path>,
    pub(crate) opacity: Property<f64>,
}

#[derive(Debug)]
pub(crate) enum Position {
    Joined(Property<Vec2>),
    Split([Property<f64>; 2]),
}

#[derive(Debug)]
pub(crate) struct Transform {
    pub(crate) anchor: Property<Vec2>,
    pub(crate) position: Position,
    pub(crate) scale: Property<Vec2>,
    pub(crate) rotation: Property<f64>,
    pub(crate) skew: Property<f64>,
    pub(crate) skew_axis: Property<f64>,
    pub(crate) opacity: Property<f64>,
    /// It turns along the path its position takes.
    pub(crate) oriented: bool,
}

/// One entry of a shape list.
#[derive(Debug)]
pub(crate) enum Item {
    Group {
        items: Vec<Item>,
        transform: Option<Transform>,
    },
    Shape {
        shape: Shape,
        reversed: bool,
    },
    Style(Style),
    Trim {
        start: Property<f64>,
        end: Property<f64>,
        offset: Property<f64>,
        sequential: bool,
    },
    Round(Property<f64>),
    Pucker(Property<f64>),
}

#[derive(Debug)]
pub(crate) enum Shape {
    Path(Property<Path>),
    Ellipse {
        center: Property<Vec2>,
        size: Property<Vec2>,
    },
    Rectangle {
        center: Property<Vec2>,
        size: Property<Vec2>,
        radius: Property<f64>,
    },
    Star {
        center: Property<Vec2>,
        points: Property<f64>,
        rotation: Property<f64>,
        outer: [Property<f64>; 2],
        /// The radius and roundness of a star's inner points; a polygon has none.
        inner: Option<[Property<f64>; 2]>,
    },
}

#[derive(Debug)]
pub(crate) struct Style {
    pub(crate) opacity: Property<f64>,
    pub(crate) blend: BlendMode,
    pub(crate) color: Color,
    pub(crate) coverage: Coverage,
}

#[derive(Debug)]
pub(crate) enum Coverage {
    Fill { even_odd: bool },
    Stroke(Stroke),
}

#[derive(Debug)]
pub(crate) struct Stroke {
    pub(crate) width: Property<f64>,
    pub(crate) cap: Cap,
    pub(crate) join: Join,
    pub(crate) miter: Property<f64>,
    /// Dashes and gaps in turn, and the offset into them.
    pub(crate) dashes: Vec<Property<f64>>,
    pub(crate) dash_offset: Property<f64>,
}

#[derive(Debug)]
pub(crate) enum Color {
    Flat(Property<Vec<f64>>),
    Gradient(Gradient),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GradientKind {
    Linear,
    Radial,
    Conic,
}

#[derive(Debug)]
pub(crate) struct Gradient {
    pub(crate) kind: GradientKind,
    pub(crate) from: Property<Vec2>,
    pub(crate) to: Property<Vec2>,
    pub(crate) highlight: Property<f64>,
    pub(crate) angle: Property<f64>,
    /// Colors among the stops; the rest are opacities.
    pub(crate) colors: usize,
    pub(crate) stops: Property<Vec<f64>>,
}

/// A value of the document and where it is.
#[derive(Clone)]
struct Node<'a> {
    json: &'a Json,
    at: String,
    slots: Option<&'a Map<String, Json>>,
}

impl<'a> Node<'a> {
    fn invalid<T>(&self, what: impl Into<String>) -> Result<T> {
        Err(Error::Invalid {
            at: self.at.clone(),
            what: what.into(),
        })
    }

    fn unsupported<T>(&self, what: impl Into<String>) -> Result<T> {
        Err(Error::Unsupported {
            at: self.at.clone(),
            what: what.into(),
        })
    }

    fn child(&self, json: &'a Json, key: impl std::fmt::Display) -> Self {
        Self {
            json,
            at: format!("{}/{key}", self.at),
            slots: self.slots,
        }
    }

    fn find(&self, key: &str) -> Option<Self> {
        let json = self.json.get(key).filter(|v| !v.is_null())?;
        Some(self.child(json, key))
    }

    fn get(&self, key: &str) -> Result<Self> {
        match self.find(key) {
            Some(v) => Ok(v),
            None => self.invalid(format!("`{key}` is missing")),
        }
    }

    fn list(&self) -> Result<Vec<Self>> {
        match self.json.as_array() {
            Some(items) => Ok(items
                .iter()
                .enumerate()
                .map(|(i, v)| self.child(v, i))
                .collect()),
            None => self.invalid("not an array"),
        }
    }

    /// The list at `key`, empty where there is none.
    fn items(&self, key: &str) -> Result<Vec<Self>> {
        self.find(key).map_or_else(|| Ok(Vec::new()), |v| v.list())
    }

    fn number(&self) -> Result<f64> {
        match self.json.as_f64() {
            Some(v) => Ok(v),
            None => self.invalid("not a number"),
        }
    }

    fn number_or(&self, key: &str, default: f64) -> Result<f64> {
        self.find(key).map_or(Ok(default), |v| v.number())
    }

    fn text(&self) -> Result<&'a str> {
        match self.json.as_str() {
            Some(v) => Ok(v),
            None => self.invalid("not a string"),
        }
    }

    /// Whether the flag at `key` is set, as a boolean or as 0 or 1.
    fn flag(&self, key: &str) -> Result<bool> {
        match self.find(key) {
            None => Ok(false),
            Some(v) => match v.json.as_bool() {
                Some(b) => Ok(b),
                None => Ok(v.number()? != 0.0),
            },
        }
    }

    fn numbers(&self) -> Result<Vec<f64>> {
        self.list()?.iter().map(Self::number).collect()
    }

    fn vec2(&self) -> Result<Vec2> {
        match self.numbers()?[..] {
            [x, y, ..] => Ok(Vec2::new(x, y)),
            _ => self.invalid("a vector needs two numbers"),
        }
    }

    /// One number, by itself or as a keyframe's array of one.
    fn scalar(&self) -> Result<f64> {
        match self.json.as_array().map(Vec::as_slice) {
            Some([v, ..]) => self.child(v, 0).number(),
            Some([]) => self.invalid("not a number"),
            None => self.number(),
        }
    }

    fn path(&self) -> Result<Path> {
        // A keyframe holds its path in an array of one.
        if let Some([v]) = self.json.as_array().map(Vec::as_slice) {
            return self.child(v, 0).path();
        }
        let points = |key: &str| -> Result<Vec<Vec2>> {
            self.get(key)?.list()?.iter().map(Self::vec2).collect()
        };
        let (at, enter, leave) = (points("v")?, points("i")?, points("o")?);
        if enter.len() != at.len() || leave.len() != at.len() {
            return self.invalid("a path needs a tangent on both sides of every vertex");
        }
        Ok(Path {
            vertices: at
                .into_iter()
                .zip(enter)
                .zip(leave)
                .map(|((at, enter), leave)| Vertex { at, enter, leave })
                .collect(),
            closed: self.flag("c")?,
        })
    }

    fn ease(&self) -> Result<Vec<Ease>> {
        let axis = |handle: &str, axis: &str| -> Result<Vec<f64>> {
            let v = self.get(handle)?.get(axis)?;
            if v.json.is_array() {
                v.numbers()
            } else {
                Ok(vec![v.number()?])
            }
        };
        let [ox, oy, ix, iy] = [
            axis("o", "x")?,
            axis("o", "y")?,
            axis("i", "x")?,
            axis("i", "y")?,
        ];
        let n = ox.len().max(oy.len()).max(ix.len()).max(iy.len());
        let of = |v: &[f64], i: usize| v.get(i).or_else(|| v.last()).copied();
        (0..n)
            .map(|i| {
                match (of(&ox, i), of(&oy, i), of(&ix, i), of(&iy, i)) {
                    // Times are held to the span of the keyframe; values may overshoot.
                    (Some(ox), Some(oy), Some(ix), Some(iy)) => Ok(Ease {
                        out: [ox.clamp(0.0, 1.0), oy],
                        enter: [ix.clamp(0.0, 1.0), iy],
                    }),
                    _ => self.invalid("an easing handle is empty"),
                }
            })
            .collect()
    }

    /// This property, or the slot it takes its value from.
    fn slotted(&self) -> Result<Self> {
        let Some(id) = self.find("sid") else {
            return Ok(self.clone());
        };
        let id = id.text()?;
        match self.slots.and_then(|s| s.get(id)) {
            Some(json) => Self {
                json,
                at: format!("/slots/{id}"),
                slots: None,
            }
            .get("p"),
            None => Ok(self.clone()),
        }
    }

    fn property<T: Value>(&self, read: impl Fn(&Self) -> Result<T>) -> Result<Property<T>> {
        let node = self.slotted()?;
        if let Some(x) = node.find("x").filter(|x| x.json.is_string()) {
            return x.unsupported("expressions are");
        }
        let k = node.get("k")?;
        // Files from before `a` was written tell keyframes by their frame.
        let keyed = match k.json.as_array().map(Vec::as_slice) {
            Some([first, ..]) => first.get("t").is_some(),
            _ => false,
        };
        if !keyed {
            return if node.flag("a")? {
                k.invalid("an animated property needs keyframes")
            } else {
                Ok(Property::Fixed(read(&k)?))
            };
        }
        let nodes = k.list()?;
        let mut keys: Vec<Key<T>> = Vec::with_capacity(nodes.len());
        for (i, key) in nodes.iter().enumerate() {
            let frame = key.get("t")?.number()?;
            if keys.last().is_some_and(|k| k.frame > frame) {
                return key.invalid("keyframes are out of order");
            }
            // Old files end a property with a frame alone, whose value the keyframe before gives.
            let value = match (key.find("s"), keys.last().and_then(|k| k.end.clone())) {
                (Some(s), _) => read(&s)?,
                (None, Some(end)) => end,
                (None, None) => return key.invalid("`s` is missing"),
            };
            let held = key.flag("h")? || i + 1 == nodes.len();
            let tangents = match (key.find("to"), key.find("ti")) {
                (Some(leave), Some(enter)) if !held => Some([leave.vec2()?, enter.vec2()?]),
                _ => None,
            };
            keys.push(Key {
                frame,
                value,
                end: key.find("e").map(|e| read(&e)).transpose()?,
                ease: if held { Vec::new() } else { key.ease()? },
                tangents,
            });
        }
        Ok(Property::Keys(keys))
    }

    fn scalar_property(&self, key: &str) -> Result<Property<f64>> {
        self.get(key)?.property(Self::scalar)
    }

    fn scalar_or(&self, key: &str, default: f64) -> Result<Property<f64>> {
        match self.find(key) {
            Some(v) => v.property(Self::scalar),
            None => Ok(Property::Fixed(default)),
        }
    }

    fn vector_or(&self, key: &str, default: Vec2) -> Result<Property<Vec2>> {
        match self.find(key) {
            Some(v) => v.position_property(),
            None => Ok(Property::Fixed(default)),
        }
    }

    fn vector(&self, key: &str) -> Result<Property<Vec2>> {
        self.get(key)?.position_property()
    }

    fn position_property(&self) -> Result<Property<Vec2>> {
        let mut p = self.property(Self::vec2)?;
        // Tangents along the straight line between two positions leave it straight, and a
        // straight line overshoots where a curve can't.
        if let Property::Keys(keys) = &mut p {
            for i in 0..keys.len() {
                let next = keys.get(i + 1).map(|k| k.value);
                let key = &mut keys[i];
                if let (Some([leave, enter]), Some(end)) = (key.tangents, key.end.or(next)) {
                    let line = end - key.value;
                    let slack = STRAIGHT * line.hypot();
                    if [leave, enter].iter().all(|t| line.cross(*t).abs() <= slack) {
                        key.tangents = None;
                    }
                }
            }
        }
        Ok(p)
    }

    fn path_property(&self, key: &str) -> Result<Property<Path>> {
        let node = self.get(key)?;
        let p = node.property(Self::path)?;
        if let Property::Keys(keys) = &p {
            let n = keys[0].value.vertices.len();
            let same = |p: &Path| p.vertices.len() == n;
            if !keys
                .iter()
                .all(|k| same(&k.value) && k.end.as_ref().is_none_or(same))
            {
                return node.invalid("a path's keyframes differ in their number of vertices");
            }
        }
        Ok(p)
    }

    /// Numbers of which each keyframe holds as many, at least `least`.
    fn list_property(&self, least: usize) -> Result<Property<Vec<f64>>> {
        let p = self.property(Self::numbers)?;
        let lengths: Vec<usize> = match &p {
            Property::Fixed(v) => vec![v.len()],
            Property::Keys(keys) => keys
                .iter()
                .flat_map(|k| [Some(k.value.len()), k.end.as_ref().map(Vec::len)])
                .flatten()
                .collect(),
        };
        if lengths[0] < least || lengths.iter().any(|&n| n != lengths[0]) {
            return self.invalid(format!("expected at least {least} numbers in each value"));
        }
        Ok(p)
    }

    fn transform(&self, oriented: bool) -> Result<Transform> {
        let position = match self.find("p") {
            Some(p) if p.flag("s")? => {
                Position::Split([p.scalar_property("x")?, p.scalar_property("y")?])
            }
            _ => Position::Joined(self.vector_or("p", Vec2::ZERO)?),
        };
        Ok(Transform {
            anchor: self.vector_or("a", Vec2::ZERO)?,
            position,
            scale: self.vector_or("s", Vec2::new(100.0, 100.0))?,
            rotation: self.scalar_or("r", 0.0)?,
            skew: self.scalar_or("sk", 0.0)?,
            skew_axis: self.scalar_or("sa", 0.0)?,
            opacity: self.scalar_or("o", 100.0)?,
            oriented,
        })
    }

    fn blend(&self) -> Result<BlendMode> {
        let id = self.number_or("bm", 0.0)?;
        match BlendMode::from_id(id) {
            Some(mode) => Ok(mode),
            None => self.unsupported(format!("blend mode {id} is")),
        }
    }

    fn color(&self) -> Result<Color> {
        if self.find("g").is_none() {
            return Ok(Color::Flat(self.get("c")?.list_property(3)?));
        }
        let g = self.get("g")?.slotted()?;
        let colors = g.get("p")?.number()? as usize;
        Ok(Color::Gradient(Gradient {
            kind: match self.number_or("t", 1.0)? as u32 {
                1 => GradientKind::Linear,
                2 => GradientKind::Radial,
                3 => GradientKind::Conic,
                other => return self.unsupported(format!("gradient type {other} is")),
            },
            from: self.vector("s")?,
            to: self.vector("e")?,
            highlight: self.scalar_or("h", 0.0)?,
            angle: self.scalar_or("a", 0.0)?,
            colors,
            stops: g.get("k")?.list_property(4 * colors.max(1))?,
        }))
    }

    fn stroke(&self) -> Result<Stroke> {
        let (mut dashes, mut dash_offset) = (Vec::new(), Property::Fixed(0.0));
        for d in self.items("d")? {
            let v = d.scalar_property("v")?;
            match d.find("n").map_or(Ok("d"), |n| n.text())? {
                "o" => dash_offset = v,
                _ => dashes.push(v),
            }
        }
        Ok(Stroke {
            width: self.scalar_property("w")?,
            cap: match self.number_or("lc", 2.0)? as u32 {
                1 => Cap::Butt,
                2 => Cap::Round,
                3 => Cap::Square,
                other => return self.invalid(format!("line cap {other}")),
            },
            join: match self.number_or("lj", 2.0)? as u32 {
                1 => Join::Miter,
                2 => Join::Round,
                3 => Join::Bevel,
                other => return self.invalid(format!("line join {other}")),
            },
            miter: match self.find("ml2") {
                Some(ml) => ml.property(Self::scalar)?,
                None => Property::Fixed(self.number_or("ml", MITER_LIMIT)?),
            },
            dashes,
            dash_offset,
        })
    }

    /// One entry of a shape list; none for a hidden one and for a group's transform.
    fn item(&self) -> Result<Option<Item>> {
        if self.flag("hd")? {
            return Ok(None);
        }
        let shape = |shape| -> Result<Option<Item>> {
            Ok(Some(Item::Shape {
                shape,
                reversed: self.number_or("d", 1.0)? == 3.0,
            }))
        };
        let style = |coverage| -> Result<Option<Item>> {
            Ok(Some(Item::Style(Style {
                opacity: self.scalar_or("o", 100.0)?,
                blend: self.blend()?,
                color: self.color()?,
                coverage,
            })))
        };
        match self.get("ty")?.text()? {
            "gr" => {
                let items = self.items("it")?;
                let mut transform = None;
                for tr in &items {
                    if tr.get("ty")?.text()? == "tr" {
                        transform = Some(tr.transform(false)?);
                    }
                }
                Ok(Some(Item::Group {
                    items: shapes(&items)?,
                    transform,
                }))
            }
            "tr" => Ok(None),
            "sh" => shape(Shape::Path(self.path_property("ks")?)),
            "el" => shape(Shape::Ellipse {
                center: self.vector("p")?,
                size: self.vector("s")?,
            }),
            "rc" => shape(Shape::Rectangle {
                center: self.vector("p")?,
                size: self.vector("s")?,
                radius: self.scalar_or("r", 0.0)?,
            }),
            "sr" => shape(Shape::Star {
                center: self.vector("p")?,
                points: self.scalar_property("pt")?,
                rotation: self.scalar_or("r", 0.0)?,
                outer: [self.scalar_property("or")?, self.scalar_or("os", 0.0)?],
                inner: match self.number_or("sy", 1.0)? as u32 {
                    1 => Some([self.scalar_property("ir")?, self.scalar_or("is", 0.0)?]),
                    _ => None,
                },
            }),
            "fl" | "gf" => style(Coverage::Fill {
                even_odd: self.number_or("r", 1.0)? == 2.0,
            }),
            "st" | "gs" => style(Coverage::Stroke(self.stroke()?)),
            "tm" => Ok(Some(Item::Trim {
                start: self.scalar_property("s")?,
                end: self.scalar_property("e")?,
                offset: self.scalar_or("o", 0.0)?,
                sequential: self.number_or("m", 1.0)? == 2.0,
            })),
            "rd" => Ok(Some(Item::Round(self.scalar_property("r")?))),
            "pb" => Ok(Some(Item::Pucker(self.scalar_property("a")?))),
            other => self.unsupported(format!("shapes of type `{other}` are")),
        }
    }

    fn mask(&self) -> Result<Option<Mask>> {
        let mode = match self.find("mode").map_or(Ok("i"), |m| m.text())? {
            "n" => return Ok(None),
            "a" => MaskMode::Add,
            "s" => MaskMode::Subtract,
            "i" => MaskMode::Intersect,
            other => return self.unsupported(format!("mask mode `{other}` is")),
        };
        for (key, what) in [("x", "a mask's expansion is"), ("f", "a mask's feather is")] {
            let Some(v) = self.find(key) else { continue };
            let zero = match v.get("k")?.json {
                Json::Array(k) => k.iter().all(|n| n.as_f64() == Some(0.0)),
                k => k.as_f64() == Some(0.0),
            };
            if !zero {
                return v.unsupported(what);
            }
        }
        let path = if self.find("pt").is_some() { "pt" } else { "s" };
        Ok(Some(Mask {
            mode,
            inverted: self.flag("inv")?,
            path: self.path_property(path)?,
            opacity: self.scalar_or("o", 100.0)?,
        }))
    }
}

/// How far from the line between two positions a tangent's end counts as on it, in composition
/// units: files hold positions to three decimals.
const STRAIGHT: f64 = 1e-3;
/// What a stroke without a miter limit takes, SVG's.
const MITER_LIMIT: f64 = 4.0;

fn shapes(items: &[Node<'_>]) -> Result<Vec<Item>> {
    items.iter().filter_map(|i| i.item().transpose()).collect()
}

/// The precompositions read so far, by id: none for one being read, which a layer inside it
/// can't show.
struct Assets<'a> {
    nodes: FxHashMap<&'a str, Node<'a>>,
    read: FxHashMap<&'a str, Option<Arc<Comp>>>,
}

impl<'a> Assets<'a> {
    fn comp(&mut self, layer: &Node<'a>) -> Result<Arc<Comp>> {
        let reference = layer.get("refId")?;
        let id = reference.text()?;
        match self.read.get(id) {
            Some(Some(comp)) => return Ok(Arc::clone(comp)),
            Some(None) => return reference.invalid("the composition shows itself"),
            None => {}
        }
        let Some(node) = self.nodes.get(id).cloned() else {
            return reference.invalid(format!("no asset `{id}`"));
        };
        self.read.insert(id, None);
        let comp = Arc::new(Comp {
            layers: self.layers(&node.get("layers")?)?,
        });
        self.read.insert(id, Some(Arc::clone(&comp)));
        Ok(comp)
    }

    fn layers(&mut self, list: &Node<'a>) -> Result<Vec<Layer>> {
        let nodes = list.list()?;
        let mut by_index = FxHashMap::default();
        for (i, n) in nodes.iter().enumerate() {
            if let Some(ind) = n.find("ind") {
                by_index.insert(ind.number()? as i64, i);
            }
        }
        let find = |node: &Node<'a>| -> Result<usize> {
            let ind = node.number()? as i64;
            match by_index.get(&ind) {
                Some(&i) => Ok(i),
                None => node.invalid(format!("no layer {ind}")),
            }
        };
        let mut mattes = Vec::with_capacity(nodes.len());
        for (i, n) in nodes.iter().enumerate() {
            let mode = n.number_or("tt", 0.0)? as u32;
            if mode == 0 {
                mattes.push(None);
                continue;
            }
            let source = match (n.find("tp"), i.checked_sub(1)) {
                (Some(tp), _) => find(&tp)?,
                (None, Some(above)) => above,
                (None, None) => return n.invalid("a matte needs a layer above"),
            };
            mattes.push(Some(Matte {
                source,
                luma: match mode {
                    1 | 2 => false,
                    3 | 4 => true,
                    other => return n.invalid(format!("matte mode {other}")),
                },
                inverted: mode.is_multiple_of(2),
            }));
        }
        let mut layers = Vec::with_capacity(nodes.len());
        for (i, n) in nodes.iter().enumerate() {
            let hidden = n.flag("hd")?;
            let parent = n.find("parent").map(|p| find(&p)).transpose()?;
            let used = !hidden || mattes.iter().flatten().any(|m| m.source == i);
            if n.flag("ddd")? {
                return n.unsupported("3D layers are");
            }
            let mut masks = Vec::new();
            if used {
                for m in n.items("masksProperties")? {
                    masks.extend(m.mask()?);
                }
                let on = |e: &Node<'_>| e.find("en").is_none_or(|v| v.json.as_f64() != Some(0.0));
                if let Some(e) = n.items("ef")?.iter().find(|e| on(e)) {
                    return e.unsupported("layer effects are");
                }
                if let Some(s) = n.items("sy")?.first() {
                    return s.unsupported("layer styles are");
                }
            }
            let transform = match n.find("ks") {
                Some(ks) => ks.transform(n.flag("ao")?)?,
                None => return n.invalid("`ks` is missing"),
            };
            let content = if used {
                self.content(n)?
            } else {
                Content::Nothing
            };
            let stretch = n.number_or("sr", 1.0)?;
            if stretch == 0.0 {
                return n.invalid("a layer's time stretch is 0");
            }
            layers.push(Layer {
                name: match n.find("nm") {
                    Some(name) => name.text()?.to_owned(),
                    None => String::new(),
                },
                first: n.get("ip")?.number()?,
                end: n.get("op")?.number()?,
                start: n.number_or("st", 0.0)?,
                stretch,
                drawn: !hidden && !n.flag("td")?,
                parent,
                transform,
                matte: mattes[i],
                masks,
                blend: n.blend()?,
                content,
            });
        }
        for (start, node) in nodes.iter().enumerate() {
            let follow = |next: fn(&Layer) -> Option<usize>| {
                let mut at = start;
                for _ in 0..layers.len() {
                    match next(&layers[at]) {
                        Some(i) => at = i,
                        None => return false,
                    }
                }
                true
            };
            if follow(|l| l.parent) || follow(|l| l.matte.map(|m| m.source)) {
                return node.invalid("layers refer to each other in a circle");
            }
        }
        Ok(layers)
    }

    fn content(&mut self, n: &Node<'a>) -> Result<Content> {
        Ok(match n.get("ty")?.number()? as u32 {
            0 => Content::Comp {
                comp: self.comp(n)?,
                size: Vec2::new(n.get("w")?.number()?, n.get("h")?.number()?),
                remap: n
                    .find("tm")
                    .map(|tm| tm.property(Node::scalar))
                    .transpose()?,
            },
            1 => {
                let sc = n.get("sc")?;
                let hex = sc.text()?;
                let digits = hex.strip_prefix('#').filter(|d| d.len() == 6);
                let Some(rgb) = digits.and_then(|d| u32::from_str_radix(d, 16).ok()) else {
                    return sc.invalid(format!("`{hex}` is no color"));
                };
                Content::Solid {
                    size: Vec2::new(n.get("sw")?.number()?, n.get("sh")?.number()?),
                    color: [16, 8, 0].map(|s| f64::from(rgb >> s & 0xff) / 255.0),
                }
            }
            2 => return n.unsupported("image layers are"),
            // Null, and sound.
            3 | 6 => Content::Nothing,
            4 => Content::Shapes(shapes(&n.items("shapes")?)?),
            5 => return n.unsupported("text layers are"),
            other => return n.unsupported(format!("layers of type {other} are")),
        })
    }
}

impl Document {
    pub(crate) fn parse(json: &str) -> Result<Self> {
        let json: Json = serde_json::from_str(json)?;
        let root = Node {
            json: &json,
            at: String::new(),
            slots: json.get("slots").and_then(Json::as_object),
        };
        if let Some(v) = root.find("v") {
            let numbers: Vec<u32> = v.text()?.split('.').map_while(|n| n.parse().ok()).collect();
            if numbers.as_slice() < &[4, 1, 9][..] {
                return v.unsupported("files from before version 4.1.9, with 8-bit colors, are");
            }
        }
        let mut nodes = FxHashMap::default();
        for a in root.items("assets")? {
            if a.find("layers").is_some() {
                nodes.insert(a.get("id")?.text()?, a);
            }
        }
        let mut assets = Assets {
            nodes,
            read: FxHashMap::default(),
        };
        let number = |key| root.get(key)?.number();
        let document = Self {
            frame_rate: number("fr")?,
            first: number("ip")?,
            end: number("op")?,
            size: Vec2::new(number("w")?, number("h")?),
            comp: Comp {
                layers: assets.layers(&root.get("layers")?)?,
            },
        };
        if !(document.frame_rate > 0.0 && document.end > document.first) {
            return root.invalid("the animation has no duration");
        }
        if !(document.size.x > 0.0 && document.size.y > 0.0) {
            return root.invalid("the animation has no area");
        }
        Ok(document)
    }
}
