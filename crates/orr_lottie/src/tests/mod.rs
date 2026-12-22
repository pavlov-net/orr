use std::collections::HashMap;

use kurbo::{Point, Vec2};
use orr::math::DVec3;

use crate::canvas::{Canvas, Cell, Grid};
use crate::solid::{Matter, Mesh, Solid};
use crate::{Animation, Error};

const TOLERANCE: f64 = 0.05;

fn features() -> Animation {
    Animation::parse(include_str!("features.json")).unwrap()
}

/// A document of one second at 10 frames a second, 100 x 100, with `layers`.
fn document(layers: &str) -> Result<Animation, Error> {
    Animation::parse(&format!(
        r#"{{"v": "5.5.0", "fr": 10, "ip": 0, "op": 10, "w": 100, "h": 100, "layers": [{layers}]}}"#
    ))
}

/// A shape layer over the whole document, with `shapes` and `more` keys.
fn shapes(shapes: &str, more: &str) -> String {
    format!(r#"{{"ty": 4, "ip": 0, "op": 10, "ks": {{}}, "shapes": [{shapes}]{more}}}"#)
}

fn frame(a: &Animation, now: f64, then: f64) -> (Canvas, Grid) {
    let grid = Grid::new(a.document.size);
    (a.document.frame(now, then, &grid, TOLERANCE), grid)
}

/// The opaque and the translucent mesh.
fn meshes(solid: &Solid, canvas: &Canvas, grid: &Grid) -> [Mesh; 2] {
    let body = |c: &Cell| usize::from(!c.paint.is_opaque());
    let matters = [Matter::Opaque, Matter::Translucent];
    let made = solid.build(canvas, grid, &matters, &body);
    made.try_into().unwrap()
}

/// The colors lottie-web 5.13 draws the document in over black, read from its SVG in Chrome a
/// pixel or more away from any edge. The document holds every kind of shape, style, modifier,
/// gradient, mask, matte and layer the player draws but conic gradients and luma mattes.
#[test]
fn a_frame_has_the_colors_lottie_web_gives_it() {
    let expected: &[(u32, [u32; 2], [i32; 3])] = &[
        (12, [100, 100], [255, 51, 25]),  // ellipse
        (12, [100, 58], [255, 255, 255]), // its stroke, on top
        (12, [290, 130], [15, 92, 31]),   // rounded, turned, 60 %
        (12, [203, 60], [0, 0, 0]),       // past the round corner
        (12, [400, 100], [229, 204, 25]), // star
        (12, [400, 62], [229, 204, 25]),  // between its points
        (12, [541, 100], [0, 0, 0]),      // polygon, unfilled
        (12, [494, 100], [51, 178, 255]), // its outline
        (12, [60, 220], [160, 94, 0]),    // linear gradient
        (12, [140, 280], [0, 89, 165]),
        (12, [280, 270], [250, 250, 251]), // radial gradient at its focus
        (12, [220, 220], [22, 9, 48]),
        (12, [405, 250], [255, 0, 0]),    // before a hard stop
        (12, [415, 250], [0, 39, 255]),   // after it
        (12, [495, 215], [255, 14, 241]), // gradient stroke
        (12, [605, 290], [255, 250, 5]),
        (12, [100, 350], [0, 0, 0]),       // trimmed off
        (12, [40, 400], [255, 127, 0]),    // kept by the trim
        (12, [235, 350], [102, 255, 102]), // a dash
        (12, [320, 385], [102, 255, 102]),
        (12, [361, 353], [0, 0, 0]), // a rounded corner
        (12, [410, 400], [204, 76, 229]),
        (12, [550, 400], [76, 229, 229]), // bloated
        (12, [508, 358], [0, 0, 0]),      // pulled in
        (12, [512, 440], [0, 0, 0]),
        (12, [50, 520], [255, 255, 0]),  // in the mask
        (12, [95, 540], [0, 0, 0]),      // taken from it
        (12, [30, 520], [0, 0, 0]),      // outside it
        (12, [260, 550], [0, 125, 179]), // matted
        (12, [320, 550], [0, 0, 0]),     // past the matte
        (12, [400, 550], [0, 0, 0]),     // under an inverted matte
        (12, [350, 515], [255, 102, 102]),
        (12, [510, 510], [51, 127, 229]), // under a blend, alone
        (12, [560, 560], [46, 89, 68]),   // multiplied
        (12, [590, 590], [229, 178, 76]),
        (12, [670, 100], [255, 153, 25]), // composition in stretched time
        (12, [720, 130], [76, 76, 153]),
        (12, [630, 70], [0, 0, 0]),       // past its bounds
        (12, [680, 250], [51, 170, 119]), // solid, skewed
        (12, [645, 225], [0, 0, 0]),
        (12, [678, 340], [255, 255, 255]), // along its path
        (12, [662, 300], [255, 255, 255]), // even-odd
        (12, [676, 302], [0, 0, 0]),       // its hole
        (12, [690, 560], [128, 0, 0]),     // two shapes at half opacity
        (12, [750, 600], [0, 128, 0]),
        (40, [100, 350], [0, 0, 0]),
        (40, [160, 400], [255, 127, 0]),
        (40, [678, 340], [0, 0, 0]),       // gone on
        (40, [722, 440], [255, 255, 255]), // turned along the path
        (40, [712, 310], [255, 255, 255]), // moved by its parent
        (40, [727, 310], [0, 0, 0]),
        (40, [745, 150], [255, 153, 25]),
    ];
    let a = features();
    for &(at, [x, y], color) in expected {
        let (canvas, grid) = frame(&a, at.into(), at.into());
        let p = Point::new(f64::from(x) + 0.5, f64::from(y) + 0.5);
        let on = (p - (a.document.size / 2.0).to_point()) * grid.scale;
        let mut inside = canvas
            .cells
            .iter()
            .filter(|c| c.region.contains(on.x, -on.y));
        let [r, g, b, alpha] = inside.next().map_or([0.0; 4], |c| c.paint.at(p));
        assert!(inside.next().is_none(), "two cells hold {x}, {y}");
        let drawn = [r, g, b].map(|v| (v * alpha * 255.0).round() as i32);
        let off = (0..3).map(|i| (drawn[i] - color[i]).abs()).max();
        assert!(
            off <= Some(2),
            "frame {at} at {x}, {y}: {drawn:?}, not {color:?}"
        );
    }
}

/// The volume a closed mesh holds, after checking that it is closed: each of its triangles'
/// edges runs the other way along another.
fn volume(m: &Mesh) -> f64 {
    let triangles = || m.indices.as_chunks::<3>().0.iter();
    let point = |i: u32| m.positions[i as usize].to_array().map(f64::to_bits);
    let mut edges: HashMap<_, i32> = HashMap::new();
    for t in triangles() {
        for i in 0..3 {
            let (a, b) = (point(t[i]), point(t[(i + 1) % 3]));
            *edges.entry((a, b)).or_default() += 1;
            *edges.entry((b, a)).or_default() -= 1;
        }
    }
    assert!(edges.values().all(|&n| n == 0), "the mesh is open");
    let six: f64 = triangles()
        .map(|t| {
            let [a, b, c] = t.map(|i| m.positions[i as usize]);
            a.cross(b).dot(c)
        })
        .sum();
    six / 6.0
}

/// Every solid is closed, also where cells, gradients and bevels meet, and holds as much as its
/// outlines times its depth.
#[test]
fn solids_are_closed_and_as_large_as_their_outlines() {
    let a = features();
    for at in [0.0, 12.0, 37.5] {
        let (canvas, grid) = frame(&a, at, at);
        let area: f64 = canvas
            .cells
            .iter()
            .flat_map(|c| c.region.shapes.iter().flatten())
            .map(|contour| {
                let n = contour.len();
                let cross = |i: usize| {
                    let [p, q] = [contour[i], contour[(i + 1) % n]]
                        .map(|p| Vec2::new(p.x.into(), p.y.into()) / grid.scale);
                    p.cross(q)
                };
                0.5 * (0..n).map(cross).sum::<f64>()
            })
            .sum();
        let solid = |bevel| {
            let solid = Solid {
                depth: 12.0,
                bevel,
                tolerance: TOLERANCE,
            };
            let parted: f64 = meshes(&solid, &canvas, &grid).iter().map(volume).sum();
            // Two glasses, each with walls of its own where they touch.
            let glass = [Matter::Glass; 2];
            let glazed = solid.build(&canvas, &grid, &glass, &|c| c.layer % 2);
            let sum: f64 = glazed.iter().map(volume).sum();
            assert!((sum / parted - 1.0).abs() < 1e-9, "{sum} of {parted}");
            parted
        };
        let (sharp, round) = (solid(0.0), solid(3.0));
        let whole = 12.0 * area;
        assert!((sharp / whole - 1.0).abs() < 1e-3, "{sharp} of {whole}");
        assert!(round < sharp && round > 0.8 * sharp, "{round} of {sharp}");
    }
}

/// A square that slides, turns and changes shape: where the mesh says its corners were is where
/// the frame before has them.
#[test]
fn a_mesh_remembers_where_its_corners_were() {
    let square = |a: f64| {
        let i = "[[0,0],[0,0],[0,0],[0,0]]";
        format!(r#"{{"v": [[0,0],[{a},0],[20,20],[0,20]], "i": {i}, "o": {i}, "c": true}}"#)
    };
    let linear = r#""o": {"x": 0, "y": 0}, "i": {"x": 1, "y": 1}"#;
    let keys = |a: &str, b: &str| {
        format!(r#"{{"a": 1, "k": [{{"t": 0, "s": [{a}], {linear}}}, {{"t": 10, "s": [{b}]}}]}}"#)
    };
    let layer = format!(
        r#"{{"ty": 4, "ip": 0, "op": 10, "ks": {{"p": {}, "r": {}}}, "shapes": [
            {{"ty": "sh", "ks": {}}}, {{"ty": "fl", "c": {{"k": [1, 1, 1]}}}}]}}"#,
        keys("30, 30", "50, 40"),
        keys("0", "90"),
        keys(&square(20.0), &square(40.0)),
    );
    let a = document(&layer).unwrap();
    let solid = Solid {
        depth: 4.0,
        bevel: 0.0,
        tolerance: TOLERANCE,
    };
    let mesh = |now, then| {
        let (canvas, grid) = frame(&a, now, then);
        let [opaque, _] = meshes(&solid, &canvas, &grid);
        opaque
    };
    let (now, then) = (mesh(6.0, 5.0), mesh(5.0, 5.0));
    let nearest = |p: DVec3| {
        let far = |q: &DVec3| q.distance(p);
        then.positions.iter().map(far).fold(f64::INFINITY, f64::min)
    };
    let moved = now.positions.iter().zip(&now.previous);
    assert!(moved.clone().all(|(p, q)| p.distance(*q) > 0.5));
    for &p in &now.previous {
        assert!(nearest(p) < 1e-3, "nothing was at {p}");
    }
    assert_eq!(then.positions, then.previous);
}

/// What the player can't draw is an error that names it, never a layer left out.
#[test]
fn what_cannot_be_drawn_is_refused() {
    let fill = r#"{"ty": "fl", "c": {"k": [1, 1, 1]}}"#;
    for (layer, at) in [
        (
            r#"{"ty": 5, "ip": 0, "op": 10, "ks": {}}"#.into(),
            "/layers/0",
        ),
        (
            r#"{"ty": 2, "ip": 0, "op": 10, "ks": {}}"#.into(),
            "/layers/0",
        ),
        (shapes(fill, r#", "ddd": 1"#), "/layers/0"),
        (shapes(fill, r#", "ef": [{"ty": 29}]"#), "/layers/0/ef/0"),
        (shapes(r#"{"ty": "mm", "mm": 1}"#, ""), "/layers/0/shapes/0"),
        (
            shapes(r#"{"ty": "fl", "c": {"k": [1, 1, 1], "x": "time"}}"#, ""),
            "/layers/0/shapes/0/c/x",
        ),
    ] {
        match document(&layer) {
            Err(Error::Unsupported { at: found, .. }) => assert_eq!(found, at),
            other => panic!("{layer}: {other:?}"),
        }
    }
    assert!(document(&shapes(fill, r#", "ef": [{"ty": 29, "en": 0}]"#)).is_ok());
}
