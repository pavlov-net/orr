//! Cook keys: a hash of everything that shapes an entry's bytes.
//!
//! A key covers the class's cook version, the pack schemas `orr_pack` writes the class's entries
//! and the entries its units write beside them in, the zstd library, OpenSubdiv for subdivision
//! entries, the entry name and the parts the caller adds: settings, input content hashes and the
//! keys of the entries it depends on. Rust library versions are not part of it: an upgrade that
//! changes what a class writes raises that class in `VERSIONS`, like a change to the cook's own
//! code.
//! The key an archive stores also covers the zstd level, and for GDeflate archives the
//! encoder's commit and level.

use orr_pack::{Class, Hash32};

use crate::subd::osd;

/// Cook version per class, part of every key: raising one recooks that class. A schema change
/// recooks the class by itself (`schema`); the version is for changes in what the cook writes.
const VERSIONS: &[(Class, u32)] = &[
    (Class::Mesh, 20),
    (Class::Texture, 4),
    (Class::Material, 3),
    (Class::Model, 3),
    (Class::InstancePage, 1),
    (Class::RasterSet, 1),
    (Class::Skeleton, 1),
    (Class::Clip, 1),
    (Class::NeuralTextureSet, 2),
    (Class::Subd, 2),
    (Class::Volume, 1),
    (Class::TextureTiles, 3),
    (Class::Layout, 1),
    (Class::Cards, 3),
    (Class::Physics, 3),
    (Class::Collision, 3),
    (Class::Groom, 1),
    (Class::Splats, 1),
    (Class::Sound, 1),
];

/// Cook version of user classes, which the cook stores as given.
const USER_VERSION: u32 = 1;

pub(crate) fn class_version(class: u16) -> u32 {
    VERSIONS
        .iter()
        .find(|(c, _)| *c as u16 == class)
        .map_or(USER_VERSION, |(_, v)| *v)
}

/// The schema `orr_pack` writes `class`'s entries in, part of every key, so an entry cooked under
/// another schema is never reused; 0 for a user class, which the cook stores as given.
pub(crate) fn schema(class: u16) -> u16 {
    Class::from_u16(class).and_then(Class::schema).unwrap_or(0)
}

/// The classes of the entries a unit of `class` writes beside its own: a mesh's card sets, and an
/// instance page's aggregate model, its mesh and that mesh's card sets.
fn beside(class: u16) -> &'static [Class] {
    match Class::from_u16(class) {
        Some(Class::Mesh) => &[Class::Cards],
        Some(Class::InstancePage) => &[Class::Model, Class::Mesh, Class::Cards],
        _ => &[],
    }
}

pub(crate) struct Key(blake3::Hasher);

impl Key {
    pub(crate) fn new(class: impl Into<u16>, name: &str) -> Self {
        let class = class.into();
        Self::with_parts(class, schema(class), name)
    }

    fn with_parts(class: u16, schema: u16, name: &str) -> Self {
        let mut k = Self(blake3::Hasher::new());
        k.0.update(&class.to_le_bytes());
        k.0.update(&class_version(class).to_le_bytes());
        k.0.update(&schema.to_le_bytes());
        for &c in beside(class) {
            k.0.update(&(c as u16).to_le_bytes());
            k.0.update(&class_version(c as u16).to_le_bytes());
            k.0.update(&self::schema(c as u16).to_le_bytes());
        }
        k.0.update(&zstd::zstd_safe::version_number().to_le_bytes());
        let subd = if class == Class::Subd as u16 {
            osd::release()
        } else {
            String::new()
        };
        k.str(&subd).str(name)
    }

    /// Adds one part; parts are length-prefixed, so their boundaries are part of the key.
    pub(crate) fn bytes(mut self, b: &[u8]) -> Self {
        self.0.update(&(b.len() as u64).to_le_bytes());
        self.0.update(b);
        self
    }

    pub(crate) fn str(self, s: &str) -> Self {
        self.bytes(s.as_bytes())
    }

    /// Adds a value through its `Debug` form, which names every field.
    pub(crate) fn debug(self, v: &impl std::fmt::Debug) -> Self {
        self.str(&format!("{v:?}"))
    }

    pub(crate) fn hash(self, h: Hash32) -> Self {
        self.bytes(&h.0)
    }

    pub(crate) fn finish(self) -> Hash32 {
        Hash32(*self.0.finalize().as_bytes())
    }
}

/// The key of an entry in an archive of blobs at zstd level `zstd_level`, with GDeflate
/// payload blobs at level `gdeflate` or none.
pub(crate) fn stored_as(key: Hash32, zstd_level: i32, gdeflate: Option<i32>) -> Hash32 {
    let k = Key(blake3::Hasher::new()).bytes(&zstd_level.to_le_bytes());
    let Some(level) = gdeflate else {
        return k.hash(key).finish();
    };
    // "filtered": GDeflate blobs keep the filters the GPU undoes (`Filter::for_gdeflate`).
    k.str("gdeflate filtered")
        .str(libdeflate_gdeflate_sys::GDEFLATE_COMMIT)
        .bytes(&level.to_le_bytes())
        .hash(key)
        .finish()
}

/// How an archive stores its blobs, which the keys it stores cover ([`stored_as`]).
#[derive(Copy, Clone)]
pub(crate) struct Storage {
    pub(crate) zstd_level: i32,
    pub(crate) gdeflate: Option<i32>,
}

impl Storage {
    /// The key of an entry of `class` whose name is a hash of what it holds, a shape mesh or a
    /// card set: the same whichever unit writes it.
    pub(crate) fn named(self, class: Class, name: &str) -> Hash32 {
        stored_as(
            Key::new(class, name).finish(),
            self.zstd_level,
            self.gdeflate,
        )
    }
}

/// Every version and library that enters any key; source records carry it, so a change
/// to any of them drops every record.
pub(crate) fn salt() -> Hash32 {
    let mut k = Key::new(0u16, "salt").str(&osd::release());
    for (c, v) in VERSIONS {
        let class = *c as u16;
        k = k
            .bytes(&class.to_le_bytes())
            .bytes(&v.to_le_bytes())
            .bytes(&schema(class).to_le_bytes());
    }
    k.bytes(&USER_VERSION.to_le_bytes()).finish()
}

/// Changes whenever this build of the cook could write other bytes than another from the same
/// manifest and files. A cook looks for such changes by itself; this is for a program that knows by
/// a stamp of its own whether an archive is current, and saves itself making the manifest.
pub fn version() -> Hash32 {
    let k = Key(blake3::Hasher::new()).hash(salt());
    k.str(libdeflate_gdeflate_sys::GDEFLATE_COMMIT).finish()
}

pub(crate) fn hex(h: Hash32) -> String {
    format!("{h:?}")
}

pub(crate) fn from_hex(s: &str) -> Option<Hash32> {
    if s.len() != 64 {
        return None;
    }
    let mut out = [0; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(s.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(Hash32(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An entry's key follows its class's schema: one cooked before a schema change is another
    /// entry, whatever its bytes.
    #[test]
    fn schemas_enter_keys() {
        let material = Class::Material as u16;
        let key = |schema| Key::with_parts(material, schema, "m").finish();
        assert_eq!(
            Key::new(material, "m").finish(),
            key(orr_pack::material::SCHEMA)
        );
        assert_ne!(key(3), key(4));
    }
}
