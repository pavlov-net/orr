//! The [`SoundMaterial`] of a scene's materials. No format states how a surface sounds, so the cook
//! takes the first of these that tells:
//!
//! 1. [`MaterialPatch::sound`].
//! 2. The source's own tag, which names a [`SoundMaterial`]: `orr:sound`, a token or string
//!    attribute of a USD `Material` or a key of a glTF material's `extras`, or the attribute
//!    `orr_sound` of a MaterialX `surfacematerial`. A name that is no type fails the import.
//! 3. The words of what the source calls the material: in USD NVIDIA SimReady's [`SIMREADY`]
//!    label, then the material's name and then that of its base color image.
//!    Grass and wood that are cut out by opacity are [`SoundMaterial::Foliage`].
//! 4. Values that only one kind of surface has: those of hair, a metal, a clear dielectric or a
//!    fuzz.
//!
//! Anything else is [`SoundMaterial::Unknown`], which 1 and 2 can also state. The report names each
//! material's type ([`EntryReport::sound`](crate::EntryReport::sound)).

use orr_pack::AssetId;
use orr_pack::material::{Material, slot};
use orr_pack::sound::SoundMaterial;

use crate::patch::MaterialPatch;

/// The attribute or key a USD or glTF source states a material's type in.
pub(crate) const TAG: &str = "orr:sound";

/// The base material of SimReady's non-visual materials, such as `oxidized_steel`.
pub(crate) const SIMREADY: &str = "omni:simready:nonvisual:base";

/// What a source says of the [`SoundMaterial`] of one of its materials.
#[derive(Clone, Debug, Default)]
pub(crate) struct Said {
    /// The type it states.
    pub(crate) stated: Option<SoundMaterial>,
    /// What it calls the material, the most telling first.
    pub(crate) called: Vec<String>,
}

impl Said {
    /// A material called `name` whose tag, if it has one, is `tag`.
    pub(crate) fn new(tag: Option<&str>, name: Option<&str>) -> Result<Self, String> {
        let tagged = |tag: &str| {
            SoundMaterial::from_name(tag).ok_or_else(|| {
                let names = SoundMaterial::ALL.map(SoundMaterial::name).join(", ");
                format!("its sound material is {tag:?}, which is none of {names}")
            })
        };
        Ok(Self {
            stated: tag.map(tagged).transpose()?,
            called: name.map(str::to_string).into_iter().collect(),
        })
    }

    /// Takes the type the last of `patches` with one states.
    pub(crate) fn patched<'a>(mut self, patches: impl Iterator<Item = &'a MaterialPatch>) -> Self {
        self.stated = patches.filter_map(|p| p.sound).last().or(self.stated);
        self
    }

    /// The type of `m`, whose textures are bound and whose base color image is named `image`.
    pub(crate) fn settle(&self, m: &Material, image: Option<&str>) -> SoundMaterial {
        if let Some(stated) = self.stated {
            return stated;
        }
        let called = self.called.iter().map(String::as_str).chain(image);
        match called.into_iter().find_map(of_name) {
            // Blades and leaves on cards, not a lawn or a board.
            Some(SoundMaterial::Grass) if cut_out(m) || m.thin_walled != 0 => {
                SoundMaterial::Foliage
            }
            Some(SoundMaterial::Wood) if cut_out(m) => SoundMaterial::Foliage,
            Some(told) => told,
            None => of_values(m),
        }
    }
}

/// Whether `m` covers only a part of its surface.
fn cut_out(m: &Material) -> bool {
    let opacity = m.textures[slot::OPACITY];
    let covers =
        m.geometry_opacity >= 1.0 && opacity.texture == AssetId::NONE && opacity.vertex == 0;
    m.alpha_mode != Material::OPAQUE && !covers
}

/// The type the values of `m` tell.
fn of_values(m: &Material) -> SoundMaterial {
    let whole = |weight: f32, slot: usize| {
        weight >= 0.5 && m.textures[slot].texture == AssetId::NONE && m.textures[slot].vertex == 0
    };
    if m.hair != 0 {
        SoundMaterial::Fabric
    } else if whole(m.metalness, slot::METALNESS) {
        SoundMaterial::Metal
    } else if whole(m.transmission_weight, slot::TRANSMISSION) {
        SoundMaterial::Glass
    } else if whole(m.fuzz_weight, slot::FUZZ_WEIGHT) {
        SoundMaterial::Fabric
    } else {
        SoundMaterial::Unknown
    }
}

/// Words that name a type, in lower case and the singular.
const WORDS: &[(SoundMaterial, &[&str])] = {
    use SoundMaterial as S;
    &[
        (S::Concrete, &["concrete", "cement", "cinderblock"]),
        (S::Brick, &["brick", "masonry"]),
        (
            S::Stone,
            &[
                "stone",
                "rock",
                "marble",
                "granite",
                "slate",
                "basalt",
                "travertine",
                "cobble",
                "boulder",
                "cliff",
                "terrazzo",
            ],
        ),
        (
            S::Ceramic,
            &["ceramic", "porcelain", "terracotta", "pottery", "clay"],
        ),
        (S::Asphalt, &["asphalt", "tarmac", "bitumen"]),
        (
            S::Plaster,
            &[
                "plaster",
                "stucco",
                "drywall",
                "gypsum",
                "plasterboard",
                "sheetrock",
            ],
        ),
        (S::Glass, &["glass", "mirror", "crystal"]),
        (
            S::Metal,
            &[
                "metal",
                "steel",
                "iron",
                "aluminum",
                "aluminium",
                "copper",
                "brass",
                "bronze",
                "chrome",
                "tin",
                "zinc",
                "titanium",
                "nickel",
            ],
        ),
        (
            S::Wood,
            &[
                "wood", "wooden", "timber", "plank", "parquet", "bark", "oak", "pine", "birch",
                "walnut", "mahogany", "maple", "cedar", "teak", "bamboo", "mdf",
            ],
        ),
        (
            S::Plastic,
            &[
                "plastic",
                "vinyl",
                "pvc",
                "plexiglass",
                "acrylic",
                "fiberglass",
                "carbon",
                "polycarbonate",
                "linoleum",
            ],
        ),
        (S::Rubber, &["rubber", "tire", "tyre", "latex", "silicone"]),
        (
            S::Fabric,
            &[
                "fabric",
                "cloth",
                "textile",
                "cotton",
                "linen",
                "silk",
                "velvet",
                "denim",
                "canvas",
                "curtain",
                "drape",
                "wool",
                "felt",
                "polyester",
                "nylon",
                "upholstery",
                "burlap",
                "fur",
                "hair",
            ],
        ),
        (S::Carpet, &["carpet", "rug"]),
        (S::Leather, &["leather", "suede"]),
        (S::Paper, &["paper", "cardboard"]),
        (S::Foam, &["foam", "insulation", "rockwool", "glasswool"]),
        (S::Skin, &["skin", "flesh"]),
        (S::Soil, &["soil"]),
        (S::Gravel, &["gravel", "pebble", "rubble"]),
        (S::Sand, &["sand"]),
        (S::Grass, &["grass", "lawn", "turf"]),
        (
            S::Foliage,
            &[
                "foliage", "leaf", "leave", "ivy", "fern", "hedge", "shrub", "needle", "bush",
                "frond", "flower", "petal", "vine", "weed", "reed", "wheat", "corn", "clover",
            ],
        ),
        (S::Snow, &["snow"]),
        (S::Ice, &["ice", "icicle"]),
    ]
};

/// Words that also name a color, a shape or what lies on a surface, and so tell its type only where
/// no word of [`WORDS`] does.
const WEAK: &[(SoundMaterial, &[&str])] = &[
    (SoundMaterial::Ceramic, &["tile"]),
    (SoundMaterial::Metal, &["gold", "silver", "rust"]),
    (SoundMaterial::Soil, &["dirt", "mud"]),
    (SoundMaterial::Grass, &["moss"]),
    (SoundMaterial::Water, &["water"]),
    (SoundMaterial::Wood, &["tree", "trunk", "branch", "twig"]),
    (SoundMaterial::Foliage, &["plant", "palm"]),
];

/// Words of [`WORDS`] that end longer ones of their type, such as `sandstone`, or start one that
/// ends in a word of [`PARTS`], such as `brickwall`.
const JOINED: &[&str] = &[
    "stone", "glass", "grass", "brick", "metal", "steel", "wood", "leather", "cloth", "paper",
    "concrete",
];

const PARTS: &[&str] = &[
    "wall", "floor", "work", "panel", "plate", "plank", "board", "tile", "door", "roof", "frame",
];

/// The type a name tells. English puts what a thing is last, so the last word that names a type
/// does: `glass_door_wood` is wood.
fn of_name(name: &str) -> Option<SoundMaterial> {
    let words = words(name);
    let last = |find: fn(Option<&str>, &str) -> Option<SoundMaterial>| {
        (0..words.len()).rev().find_map(|i| {
            let before = i.checked_sub(1).map(|b| words[b].as_str());
            find(before, &words[i]).filter(|_| before != Some("non"))
        })
    };
    last(of_word).or_else(|| last(|_, word| listed(WEAK, word)))
}

/// The runs of letters of `name`, in lower case, parted too where a capital follows a small letter
/// or stands before one.
fn words(name: &str) -> Vec<String> {
    let chars: Vec<char> = name.chars().collect();
    let mut out = vec![String::new()];
    for (i, &c) in chars.iter().enumerate() {
        let small = |j: Option<usize>| {
            j.and_then(|j| chars.get(j))
                .is_some_and(|c| c.is_lowercase())
        };
        let starts = c.is_uppercase() && (small(i.checked_sub(1)) || small(Some(i + 1)));
        if !c.is_alphabetic() || starts {
            out.push(String::new());
        }
        if c.is_alphabetic() {
            let word = out.last_mut().expect("starts with one");
            word.extend(c.to_lowercase());
        }
    }
    out.retain(|w| !w.is_empty());
    out
}

/// `word` without the `s` of a plural.
fn singular(word: &str) -> &str {
    let one = word.strip_suffix('s').filter(|w| !w.ends_with('s'));
    one.unwrap_or(word)
}

/// The type whose words in `list` hold `word`, as it stands or in the singular.
fn listed(list: &[(SoundMaterial, &[&str])], word: &str) -> Option<SoundMaterial> {
    let one = singular(word);
    let found = list
        .iter()
        .find(|(_, words)| words.contains(&word) || words.contains(&one));
    found.map(|&(m, _)| m)
}

/// The type `word` tells after the word `before`.
fn of_word(before: Option<&str>, word: &str) -> Option<SoundMaterial> {
    if before == Some("grass") && ["blade", "clump", "tuft"].contains(&singular(word)) {
        return Some(SoundMaterial::Foliage);
    }
    if word == "wool" {
        match before {
            Some("glass" | "rock" | "stone" | "mineral") => return Some(SoundMaterial::Foam),
            Some("steel") => return Some(SoundMaterial::Metal),
            _ => {}
        }
    }
    let joined = || {
        let one = singular(word);
        let holds = |w: &&&str| {
            let ends = one.strip_suffix(**w).is_some_and(|rest| rest != "non");
            ends || one
                .strip_prefix(**w)
                .is_some_and(|rest| PARTS.contains(&rest))
        };
        JOINED.iter().find(holds).and_then(|w| listed(WORDS, w))
    };
    listed(WORDS, word).or_else(joined)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_tell_their_type() {
        use SoundMaterial as S;
        for (name, want) in [
            ("M_Concrete_01", Some(S::Concrete)),
            ("brickwall", Some(S::Brick)),
            ("Sandstone.002", Some(S::Stone)),
            ("oxidized_Bronze_Patina", Some(S::Metal)),
            ("MI_BrassLamp", Some(S::Metal)),
            ("dead_leaf_grass", Some(S::Grass)),
            ("oak leaves", Some(S::Foliage)),
            ("OakBark", Some(S::Wood)),
            ("glass_frame_wood", Some(S::Wood)),
            ("plexiglass", Some(S::Plastic)),
            ("roof_tiles", Some(S::Ceramic)),
            ("marble_tile", Some(S::Stone)),
            ("textile", Some(S::Fabric)),
            ("seagrass", Some(S::Grass)),
            ("StainedGlass", Some(S::Glass)),
            ("cottonwood", Some(S::Wood)),
            ("Fabric_Silver", Some(S::Fabric)),
            ("concrete_water_damage", Some(S::Concrete)),
            ("Gold", Some(S::Metal)),
            ("T_Wood_Metallic", Some(S::Wood)),
            ("Wood_NonMetal", Some(S::Wood)),
            ("wood_nonmetal", Some(S::Wood)),
            ("Glass_Wool", Some(S::Foam)),
            ("steel wool", Some(S::Metal)),
            ("PVCPipe", Some(S::Plastic)),
            ("Grass_Blades", Some(S::Foliage)),
            ("grass_clump_02", Some(S::Foliage)),
            ("palm_frond", Some(S::Foliage)),
            ("Plant_Monstera", Some(S::Foliage)),
            ("plant_pot_ceramic", Some(S::Ceramic)),
            ("PalmTrunk", Some(S::Wood)),
            ("sword_blade_steel", Some(S::Metal)),
            ("chair_price", None),
            ("translate", None),
            ("Material.001", None),
            ("", None),
        ] {
            assert_eq!(of_name(name), want, "{name}");
        }
    }

    #[test]
    fn plants_on_cards_let_sound_pass() {
        use SoundMaterial as S;
        let solid = Material::default();
        let mut card = solid;
        card.alpha_mode = Material::MASK;
        card.textures[slot::OPACITY].texture = AssetId::from_name("coverage");
        for (name, as_solid, as_card) in [
            ("MI_Grass_Tall", S::Grass, S::Foliage),
            ("Tree_Atlas", S::Wood, S::Foliage),
            ("pine_branch", S::Wood, S::Foliage),
            ("chain_link_steel", S::Metal, S::Metal),
        ] {
            let said = Said::new(None, Some(name)).unwrap();
            assert_eq!(said.settle(&solid, None), as_solid, "{name}");
            assert_eq!(said.settle(&card, None), as_card, "{name} on a card");
        }
        let tagged = Said::new(Some("grass"), None).unwrap();
        assert_eq!(tagged.settle(&card, None), S::Grass);
    }
}
