//! Reads tiny SpeedTree files written here.

use orr::math::{DVec3, Vec2, Vec3};
use orr::pack::skeleton::NO_PARENT;
use orr_cook::{MeshCopies, MeshInput};
use orr_examples::speedtree::SpeedTree;

/// The points `corners`, a vertex at each on the trunk's bone, and the triangles `faces` of them.
fn shape(corners: &[[f32; 3]], faces: &str) -> String {
    let row = |c: usize| {
        let values: Vec<String> = corners.iter().map(|p| p[c].to_string()).collect();
        values.join(" ")
    };
    let [x, y, z] = [0, 1, 2].map(row);
    let count = corners.len();
    let each = |v: &str| vec![v; count].join(" ");
    let (zeros, bones) = (each("0"), each("3.000000"));
    format!(
        r#"<Points Count="{count}"><X>{x}</X><Y>{y}</Y><Z>{z}</Z></Points>
  <Vertices Count="{count}"><TexcoordU>{zeros}</TexcoordU><TexcoordV>{zeros}</TexcoordV>
    <BoneID>{bones}</BoneID></Vertices>
  <Triangles Material="0"><PointIndices>{faces}</PointIndices>
    <VertexIndices>{faces}</VertexIndices></Triangles>"#
    )
}

/// The [`shape`] of a closed box `size` as wide as the trunk of [`plant`], its middle at `x`.
fn tube(side: f32, x: f32, size: f32, inward: bool) -> String {
    let corners: Vec<[f32; 3]> = (0..8)
        .map(|i| {
            let of = |bit: i32| (i >> bit & 1) as f32;
            [
                x + size * (of(0) - 0.5),
                side * size * (of(1) - 0.5),
                2.0 * size * of(2),
            ]
        })
        .collect();
    // Counter-clockwise seen from outside where x, y and z are right-handed.
    let faces = "0 2 3 0 3 1 4 5 7 4 7 6 0 1 5 0 5 4 2 6 7 2 7 3 0 4 6 0 6 2 1 3 7 1 7 5";
    let faces = if inward {
        faces.split(' ').rev().collect::<Vec<_>>().join(" ")
    } else {
        faces.into()
    };
    shape(&corners, &faces)
}

/// A plant with z up: a trunk, a closed box from z = 0 to 2, on one bone, and two leaves on
/// another that place one triangle. `side` is -1 for a mirrored file, whose y runs the other way
/// under the same triangles.
fn plant(side: f32) -> String {
    let trunk = tube(side, 0.0, 1.0, false);
    let at = 3.0 * side;
    format!(
        r#"<SpeedTreeRaw><Materials>
  <Material ID="0" TwoSided="0"><Map Name="Color" File="bark.png"/></Material>
  <Material ID="1" TwoSided="1"><Map Name="Color" File="leaf.png"/><Map Name="Opacity"/></Material>
</Materials><Meshes><Mesh ID="7" Material="1"><LOD Level="0">
  <Vertices Count="3"><X>0 1 0</X><Y>0 0 0</Y><Z>0 0 1</Z>
    <TexcoordU>0 1 0</TexcoordU><TexcoordV>0 0 1</TexcoordV></Vertices>
  <TriangleIndices>0 1 2</TriangleIndices></LOD></Mesh></Meshes>
<Bones>
  <Bone ID="3" ParentID="-1" StartX="0" StartY="0" StartZ="0"/>
  <Bone ID="5" ParentID="3" StartX="0" StartY="{at}" StartZ="2"/>
</Bones><Objects><Object ID="0">
  {trunk}
  <LeafReferences Count="2"><X>0 0</X><Y>{at} {at}</Y><Z>2 2</Z>
    <RotAxisX>0 1</RotAxisX><RotAxisY>0 0</RotAxisY><RotAxisZ>{side} 0</RotAxisZ>
    <RotAngle>90 0</RotAngle><Scale>2 1</Scale>
    <BoneID>5.0 5.0</BoneID><MeshID>7.0 7.0</MeshID></LeafReferences>
</Object></Objects></SpeedTreeRaw>"#
    )
}

fn mesh(side: f32) -> MeshInput {
    let tree = SpeedTree::parse(&plant(side)).expect("the plant");
    assert_eq!(tree.materials[1].maps.len(), 1, "a map without a file");
    let (mesh, materials) = tree.mesh().expect("its mesh");
    assert_eq!(materials, [0, 1]);
    mesh
}

/// The trunk stands along +y, facing outward, with its leaves where the file places them: x stays,
/// and what the file has at y = 3 stands at z = -3, a mirrored file turned back.
#[test]
fn a_plant_stands_up_whichever_way_its_file_is_handed() {
    for side in [1.0, -1.0] {
        let m = mesh(side);
        assert_eq!(m.sections[0].count, 36);
        let mut volume = 0.0;
        for t in m.indices[..36].as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| m.positions[i as usize]);
            volume += a.dot(b.cross(c)) / 6.0;
            let out = 0.5 * (a + b) - Vec3::Y;
            assert!(m.normals[t[0] as usize].dot((b - a).cross(c - a)) > 0.0);
            assert!(out.dot((b - a).cross(c - a)) > 0.0, "{side}: inside out");
        }
        assert!((volume - 2.0).abs() < 1e-5, "{side}: {volume}");
        assert!(m.positions[..8].iter().all(|p| (0.0..=2.0).contains(&p.y)));

        // The first leaf turns a quarter about the vertical and doubles.
        let leaf: Vec<Vec3> = m.indices[36..39]
            .iter()
            .map(|&i| m.positions[i as usize])
            .collect();
        let want = [
            Vec3::new(0.0, 2.0, -3.0),
            Vec3::new(0.0, 2.0, -5.0),
            Vec3::new(0.0, 4.0, -3.0),
        ];
        for (p, want) in leaf.iter().zip(want) {
            assert!(p.distance(want) < 1e-5, "{side}: {leaf:?}");
        }
        let uvs = m.uvs.expect("uvs");
        assert_eq!(uvs[m.indices[38] as usize], Vec2::ZERO, "v runs down");
    }
}

/// Twigs that wind inward in a file face outward, however many they are and whichever way the file is
/// handed.
#[test]
fn twigs_wound_inward_are_turned() {
    for side in [1.0, -1.0] {
        let object = |i| format!("<Object>{}</Object>", tube(side, i as f32, 0.1, true));
        let twigs: String = (2..5).map(object).collect();
        let text = plant(side).replace("</Objects>", &format!("{twigs}</Objects>"));
        let (m, _) = SpeedTree::parse(&text)
            .and_then(|t| t.mesh())
            .expect("a plant");
        assert_eq!(m.sections[0].count, 4 * 36);
        for t in m.indices[..4 * 36].as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| m.positions[i as usize]);
            let x = a.x.round();
            let trunk = x < 2.0;
            let middle = if trunk {
                Vec3::Y
            } else {
                Vec3::new(x, 0.1, 0.0)
            };
            let face = (b - a).cross(c - a);
            assert!(
                (0.5 * (a + b) - middle).dot(face) > 0.0,
                "{side}: {x} inside out"
            );
            assert!(m.normals[t[0] as usize].dot(face) > 0.0, "{side}: {x}");
        }
    }
}

/// A branch that widens toward its open foot and whose triangles start at its tip faces outward, as
/// the closed trunk beside it does.
#[test]
fn a_flared_branch_open_at_its_foot_faces_outward() {
    // Rings of four about x = 6, from the tip down.
    let rings = [(0.05, 3.0), (0.1, 2.0), (0.4, 1.0), (1.5, 0.0)];
    let corners: Vec<[f32; 3]> = (rings.iter())
        .flat_map(|&(r, z)| {
            [(r, 0.0), (0.0, r), (-r, 0.0), (0.0, -r)].map(|(x, y)| [6.0 + x, y, z])
        })
        .collect();
    let mut faces = vec![0, 1, 2, 0, 2, 3];
    for ring in 0..3 {
        for k in 0..4 {
            let (a, b) = (4 * ring + k, 4 * ring + (k + 1) % 4);
            faces.extend([a, a + 4, b + 4, a, b + 4, b]);
        }
    }
    let faces: Vec<String> = faces.iter().map(ToString::to_string).collect();
    let branch = format!(
        "<Object>{}</Object></Objects>",
        shape(&corners, &faces.join(" "))
    );
    let text = plant(1.0).replace("</Objects>", &branch);
    let (m, _) = SpeedTree::parse(&text)
        .and_then(|t| t.mesh())
        .expect("a plant");
    let mut sides = 0;
    for t in m.indices.as_chunks::<3>().0 {
        let [a, b, c] = t.map(|i| m.positions[i as usize]);
        let out = (a + b + c) / 3.0 - Vec3::new(6.0, 0.0, 0.0);
        if a.x > 4.0 && out.y < 2.9 {
            sides += 1;
            let out = Vec3::new(out.x, 0.0, out.z);
            assert!(
                out.dot((b - a).cross(c - a)) > 0.0,
                "{a} {b} {c} inside out"
            );
        }
    }
    assert_eq!(sides, 24);
}

/// A plant that names a material, bone, mesh or vertex its file lacks is refused, and so are a
/// negative id, half a triangle and lists that don't match.
#[test]
fn a_plant_with_loose_ends_is_refused() {
    for (whole, loose) in [
        (r#"Triangles Material="0""#, r#"Triangles Material="4""#),
        (r#"Mesh ID="7" Material="1""#, r#"Mesh ID="7" Material="4""#),
        ("<BoneID>5.0 5.0", "<BoneID>5.0 9.0"),
        ("<BoneID>5.0 5.0", "<BoneID>5.0 -1.0"),
        ("<MeshID>7.0 7.0", "<MeshID>7.0 8.0"),
        ("<MeshID>7.0 7.0", "<MeshID>7.0"),
        ("<Scale>2 1", "<Scale>2"),
        ("<X>0 1 0</X>", "<X>0 1</X>"),
        ("<TexcoordU>0 1 0<", "<TexcoordU>0 1<"),
        ("<TriangleIndices>0 1 2<", "<TriangleIndices>0 1 3<"),
        ("<TriangleIndices>0 1 2<", "<TriangleIndices>0 1<"),
        ("<PointIndices>0 2 3", "<PointIndices>0 2 8"),
        ("<VertexIndices>0 2 3", "<VertexIndices>0 2 8"),
        ("<VertexIndices>0 2 3 0 3 1", "<VertexIndices>0 2 3"),
    ] {
        let text = plant(1.0);
        assert!(text.contains(whole), "{whole}");
        let tree = SpeedTree::parse(&text.replace(whole, loose));
        assert!(tree.and_then(|t| t.mesh()).is_err(), "{loose}");
    }
}

/// Every vertex goes by its bone, from a joint at the root on, and the leaves are copies of one
/// mesh that their placements take to where they stand.
#[test]
fn leaves_stay_copies_on_their_bones() {
    let m = mesh(1.0);
    let parts = m.parts.expect("parts");
    let joints = parts.joints.expect("joints");
    assert_eq!(joints.parents, [NO_PARENT, 0, 1]);
    assert_eq!(joints.pivots[2], Vec3::new(0.0, 2.0, -3.0));
    assert!(parts.values[..8].iter().all(|&v| v == 1));
    assert!(parts.values[8..].iter().all(|&v| v == 2));
    let copies = parts.copies.expect("copies");
    assert_eq!(copies.sources, [7, 7]);
    assert!(copies.of[..8].iter().all(|&c| c == MeshCopies::NONE));
    assert_eq!(copies.of[8..], [0, 0, 0, 1, 1, 1]);
    let [first, second] = copies.placements[..] else {
        panic!("two leaves");
    };
    for i in 0..3 {
        let source = second
            .inverse()
            .transform_point3(m.positions[11 + i].as_dvec3());
        let placed: DVec3 = first.transform_point3(source);
        assert!(placed.distance(m.positions[8 + i].as_dvec3()) < 1e-5);
    }
}
