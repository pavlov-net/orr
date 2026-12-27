//! A SPIR-V reader for the few instructions the build needs and the string pass over
//! stripped modules. Unknown instructions are skipped by their word count.

use std::collections::{BTreeSet, HashMap, HashSet};

const MAGIC: u32 = 0x0723_0203;
const HEADER_WORDS: usize = 5;

pub(super) mod op {
    pub(crate) const UNDEF: u16 = 1;
    pub(crate) const SOURCE_CONTINUED: u16 = 2;
    pub(crate) const SOURCE: u16 = 3;
    pub(crate) const SOURCE_EXTENSION: u16 = 4;
    pub(crate) const NAME: u16 = 5;
    pub(crate) const MEMBER_NAME: u16 = 6;
    pub(crate) const STRING: u16 = 7;
    pub(crate) const LINE: u16 = 8;
    pub(crate) const EXTENSION: u16 = 10;
    pub(crate) const EXT_INST_IMPORT: u16 = 11;
    pub(crate) const EXT_INST: u16 = 12;
    pub(crate) const MEMORY_MODEL: u16 = 14;
    pub(crate) const ENTRY_POINT: u16 = 15;
    pub(crate) const EXECUTION_MODE: u16 = 16;
    pub(crate) const CAPABILITY: u16 = 17;
    pub(crate) const TYPE_BOOL: u16 = 20;
    pub(crate) const TYPE_INT: u16 = 21;
    pub(crate) const TYPE_FLOAT: u16 = 22;
    pub(crate) const TYPE_VECTOR: u16 = 23;
    pub(crate) const TYPE_MATRIX: u16 = 24;
    pub(crate) const TYPE_IMAGE: u16 = 25;
    pub(crate) const TYPE_SAMPLER: u16 = 26;
    pub(crate) const TYPE_SAMPLED_IMAGE: u16 = 27;
    pub(crate) const TYPE_ARRAY: u16 = 28;
    pub(crate) const TYPE_RUNTIME_ARRAY: u16 = 29;
    pub(crate) const TYPE_STRUCT: u16 = 30;
    pub(crate) const TYPE_POINTER: u16 = 32;
    pub(crate) const CONSTANT_TRUE: u16 = 41;
    pub(crate) const CONSTANT: u16 = 43;
    pub(crate) const SPEC_CONSTANT_TRUE: u16 = 48;
    pub(crate) const SPEC_CONSTANT_FALSE: u16 = 49;
    pub(crate) const SPEC_CONSTANT: u16 = 50;
    pub(crate) const CONSTANT_COMPOSITE: u16 = 44;
    pub(crate) const FUNCTION: u16 = 54;
    pub(crate) const FUNCTION_END: u16 = 56;
    pub(crate) const FUNCTION_CALL: u16 = 57;
    pub(crate) const VARIABLE: u16 = 59;
    pub(crate) const LOAD: u16 = 61;
    pub(crate) const STORE: u16 = 62;
    pub(crate) const ACCESS_CHAIN: u16 = 65;
    pub(crate) const IN_BOUNDS_ACCESS_CHAIN: u16 = 66;
    pub(crate) const PTR_ACCESS_CHAIN: u16 = 67;
    pub(crate) const DECORATE: u16 = 71;
    pub(crate) const MEMBER_DECORATE: u16 = 72;
    pub(crate) const DECORATION_GROUP: u16 = 73;
    pub(crate) const GROUP_DECORATE: u16 = 74;
    pub(crate) const GROUP_MEMBER_DECORATE: u16 = 75;
    pub(crate) const MODULE_PROCESSED: u16 = 330;
    pub(crate) const EXECUTION_MODE_ID: u16 = 331;
    pub(crate) const DECORATE_ID: u16 = 332;
    pub(crate) const DECORATE_STRING: u16 = 5632;
    pub(crate) const MEMBER_DECORATE_STRING: u16 = 5633;
    pub(crate) const ATOMIC_LOAD: u16 = 227;
    pub(crate) const ATOMIC_STORE: u16 = 228;
    pub(crate) const ATOMIC_XOR: u16 = 242;
    pub(crate) const ATOMIC_SMAX: u16 = 238;
    pub(crate) const ATOMIC_UMAX: u16 = 239;
    pub(crate) const ATOMIC_FMIN_EXT: u16 = 5614;
    pub(crate) const ATOMIC_FMAX_EXT: u16 = 5615;
    pub(crate) const ATOMIC_FADD_EXT: u16 = 6035;
    pub(crate) const RAY_QUERY_PROCEED_KHR: u16 = 4477;
    pub(crate) const VECTOR_SHUFFLE: u16 = 79;
    pub(crate) const COMPOSITE_CONSTRUCT: u16 = 80;
    pub(crate) const COMPOSITE_EXTRACT: u16 = 81;
    pub(crate) const COMPOSITE_INSERT: u16 = 82;
    pub(crate) const U_CONVERT: u16 = 113;
    pub(crate) const BITCAST: u16 = 124;
    pub(crate) const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub(crate) const PHI: u16 = 245;
    pub(crate) const SWITCH: u16 = 251;
    pub(crate) const TYPE_TENSOR_ARM: u16 = 4163;
    pub(crate) const TYPE_ACCELERATION_STRUCTURE_KHR: u16 = 5341;
}

pub(super) mod decoration {
    pub(crate) const SPEC_ID: u32 = 1;
    pub(crate) const BLOCK: u32 = 2;
    pub(crate) const ROW_MAJOR: u32 = 4;
    pub(crate) const ARRAY_STRIDE: u32 = 6;
    pub(crate) const MATRIX_STRIDE: u32 = 7;
    pub(crate) const BINDING: u32 = 33;
    pub(crate) const DESCRIPTOR_SET: u32 = 34;
    pub(crate) const OFFSET: u32 = 35;
    pub(crate) const HIT_OBJECT_SHADER_RECORD_BUFFER: u32 = 5389;
}

const STORAGE_UNIFORM: u32 = 2;
const STORAGE_PRIVATE: u32 = 6;
const STORAGE_FUNCTION: u32 = 7;
const STORAGE_PUSH_CONSTANT: u32 = 9;
pub(super) const STORAGE_PHYSICAL: u32 = 5349;
const EXECUTION_MODE_OMM_ID: u32 = 6031;
const CAPABILITY_OMM: u32 = 5381;
const CAPABILITY_OMM_MODE: u32 = 6032;
const OMM_EXTENSION: &str = "SPV_KHR_opacity_micromap";

/// (decoration, literal operands) pairs.
type Decorations = Vec<(u32, Vec<u32>)>;

/// A SPIR-V type.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Type {
    Bool,
    Int { width: u32, signed: bool },
    Float { width: u32 },
    Vector { component: u32, count: u32 },
    Matrix { column: u32, count: u32 },
    Array { element: u32, length: u32 },
    RuntimeArray { element: u32 },
    Struct { members: Vec<u32> },
    Pointer { storage: u32, pointee: u32 },
}

/// One instruction: its opcode and its words after the first.
#[derive(Clone, Copy)]
struct Inst<'a> {
    op: u16,
    args: &'a [u32],
}

fn instructions(words: &[u32]) -> impl Iterator<Item = (usize, Inst<'_>)> {
    let mut at = HEADER_WORDS;
    std::iter::from_fn(move || {
        let first = *words.get(at)?;
        let count = (first >> 16) as usize;
        if count == 0 || at + count > words.len() {
            return None;
        }
        let inst = Inst {
            op: first as u16,
            args: &words[at + 1..at + count],
        };
        let start = at;
        at += count;
        Some((start, inst))
    })
}

/// A nul-terminated literal string, and the words after it.
fn string(words: &[u32]) -> (String, &[u32]) {
    let bytes: &[u8] = bytemuck::cast_slice(words);
    match bytes.iter().position(|&b| b == 0) {
        Some(len) => (
            String::from_utf8_lossy(&bytes[..len]).into_owned(),
            &words[len / 4 + 1..],
        ),
        None => (String::from_utf8_lossy(bytes).into_owned(), &[]),
    }
}

/// A 64-bit atomic instruction.
#[derive(Clone, Debug)]
pub(crate) struct Atomic64 {
    pub(super) op: u16,
    pub(super) result_used: bool,
}

/// The parts of a module the build reads.
#[derive(Default, Debug)]
pub(super) struct Module {
    pub(super) names: HashMap<u32, String>,
    decorations: HashMap<u32, Decorations>,
    member_decorations: HashMap<(u32, u32), Decorations>,
    pub(super) types: HashMap<u32, Type>,
    constants: HashMap<u32, u64>,
    /// Each constant's type.
    constant_types: HashMap<u32, u32>,
    /// Result type and literal words of spec constants; booleans carry one word, 0 or 1.
    spec_constants: HashMap<u32, (u32, Vec<u32>)>,
    variables: Vec<(u32, u32, u32)>,
    /// The module declares a micromap capability: its ray flags or its execution modes.
    pub(super) micromaps: bool,
    pub(crate) atomics64: Vec<Atomic64>,
    /// Pointers stepped by a negative constant.
    pub(crate) negative_steps: u32,
    /// Words that are converted from halves both as they are and shifted down by 16.
    pub(crate) split_halves: usize,
    /// The lines of the instructions that take a value nothing set.
    pub(crate) undefined: BTreeSet<String>,
}

impl Module {
    pub(crate) fn parse(words: &[u32]) -> Result<Self, String> {
        if words.len() < HEADER_WORDS || words[0] != MAGIC {
            return Err("not a SPIR-V module".into());
        }
        let mut m = Self::default();
        let mut uses: HashSet<u32> = HashSet::new();
        let mut atomics: Vec<(u16, u32, u32)> = Vec::new();
        let mut steps: Vec<u32> = Vec::new();
        for (_, inst) in instructions(words) {
            let a = inst.args;
            match inst.op {
                op::NAME => {
                    m.names.insert(a[0], string(&a[1..]).0);
                }
                op::ENTRY_POINT => {
                    uses.extend(string(&a[2..]).1);
                }
                op::CAPABILITY => {
                    m.micromaps |= matches!(a[0], CAPABILITY_OMM | CAPABILITY_OMM_MODE);
                }
                op::TYPE_BOOL => {
                    m.types.insert(a[0], Type::Bool);
                }
                op::TYPE_INT => {
                    m.types.insert(
                        a[0],
                        Type::Int {
                            width: a[1],
                            signed: a[2] != 0,
                        },
                    );
                }
                op::TYPE_FLOAT => {
                    m.types.insert(a[0], Type::Float { width: a[1] });
                }
                op::TYPE_VECTOR => {
                    m.types.insert(
                        a[0],
                        Type::Vector {
                            component: a[1],
                            count: a[2],
                        },
                    );
                }
                op::TYPE_MATRIX => {
                    m.types.insert(
                        a[0],
                        Type::Matrix {
                            column: a[1],
                            count: a[2],
                        },
                    );
                }
                op::TYPE_ARRAY => {
                    let length = m.constants.get(&a[2]).copied().unwrap_or(0) as u32;
                    m.types.insert(
                        a[0],
                        Type::Array {
                            element: a[1],
                            length,
                        },
                    );
                }
                op::TYPE_RUNTIME_ARRAY => {
                    m.types.insert(a[0], Type::RuntimeArray { element: a[1] });
                }
                op::TYPE_STRUCT => {
                    m.types.insert(
                        a[0],
                        Type::Struct {
                            members: a[1..].to_vec(),
                        },
                    );
                }
                op::TYPE_POINTER => {
                    m.types.insert(
                        a[0],
                        Type::Pointer {
                            storage: a[1],
                            pointee: a[2],
                        },
                    );
                }
                op::CONSTANT => {
                    let value = u64::from(a[2]) | a.get(3).map_or_default(|&h| u64::from(h) << 32);
                    m.constants.insert(a[1], value);
                    m.constant_types.insert(a[1], a[0]);
                }
                op::SPEC_CONSTANT_TRUE | op::SPEC_CONSTANT_FALSE => {
                    let v = u32::from(inst.op == op::SPEC_CONSTANT_TRUE);
                    m.spec_constants.insert(a[1], (a[0], vec![v]));
                }
                op::SPEC_CONSTANT => {
                    m.spec_constants.insert(a[1], (a[0], a[2..].to_vec()));
                }
                op::VARIABLE => {
                    m.variables.push((a[1], a[0], a[2]));
                    uses.extend(&a[3..]);
                }
                op::DECORATE => {
                    m.decorations
                        .entry(a[0])
                        .or_default()
                        .push((a[1], a[2..].to_vec()));
                }
                op::MEMBER_DECORATE => {
                    m.member_decorations
                        .entry((a[0], a[1]))
                        .or_default()
                        .push((a[2], a[3..].to_vec()));
                }
                op::COMPOSITE_EXTRACT => {
                    uses.insert(a[2]);
                }
                op::PTR_ACCESS_CHAIN => {
                    steps.push(a[3]);
                    uses.extend(inst.args);
                }
                op::COMPOSITE_INSERT | op::VECTOR_SHUFFLE => uses.extend(&a[2..4]),
                op::SWITCH => {
                    uses.insert(a[0]);
                }
                o if is_atomic(o) => {
                    atomics.push((o, a[0], a[1]));
                    uses.extend(&a[2..]);
                }
                o if takes_literals(o) => {}
                _ => uses.extend(inst.args),
            }
        }
        m.undefined = undefined_uses(words, &m);
        m.split_halves = split_halves(words, &m);
        for element in steps {
            let ty = m.constant_types.get(&element).and_then(|t| m.types.get(t));
            let negative = match (ty, m.constants.get(&element)) {
                (
                    Some(Type::Int {
                        width,
                        signed: true,
                    }),
                    Some(&v),
                ) => v >> (width - 1) & 1 != 0,
                _ => false,
            };
            m.negative_steps += u32::from(negative);
        }
        for (o, ty, result) in atomics {
            if m.scalar_width(ty) == Some(64) {
                m.atomics64.push(Atomic64 {
                    op: o,
                    result_used: uses.contains(&result),
                });
            }
        }
        Ok(m)
    }

    fn scalar_width(&self, ty: u32) -> Option<u32> {
        match self.types.get(&ty)? {
            Type::Int { width, .. } | Type::Float { width } => Some(*width),
            Type::Vector { component, .. } => self.scalar_width(*component),
            _ => None,
        }
    }

    pub(super) fn decoration(&self, id: u32, which: u32) -> Option<&[u32]> {
        self.decorations
            .get(&id)?
            .iter()
            .find(|(d, _)| *d == which)
            .map(|(_, v)| v.as_slice())
    }

    pub(super) fn member_decoration(&self, id: u32, member: u32, which: u32) -> Option<u32> {
        self.member_decorations
            .get(&(id, member))?
            .iter()
            .find(|(d, _)| *d == which)
            .and_then(|(_, v)| v.first().copied())
    }

    pub(super) fn member_has(&self, id: u32, member: u32, which: u32) -> bool {
        self.member_decorations
            .get(&(id, member))
            .is_some_and(|v| v.iter().any(|(d, _)| *d == which))
    }

    /// The struct type of the push-constant block for an inline root, else of the uniform block
    /// at descriptor set 0, binding 0.
    pub(super) fn root_block(&self, inline: bool) -> Option<u32> {
        self.variables.iter().find_map(|&(id, ptr, storage)| {
            let found = if inline {
                storage == STORAGE_PUSH_CONSTANT
            } else {
                storage == STORAGE_UNIFORM
                    && self.decoration(id, decoration::DESCRIPTOR_SET) == Some(&[0])
                    && self.decoration(id, decoration::BINDING) == Some(&[0])
            };
            if !found {
                return None;
            }
            match self.types.get(&ptr)? {
                Type::Pointer { pointee, .. } => Some(*pointee),
                _ => None,
            }
        })
    }

    /// Spec constant id to (scalar type id, literal words).
    pub(super) fn spec_defaults(&self) -> HashMap<u32, (u32, Vec<u32>)> {
        self.spec_constants
            .iter()
            .filter_map(|(id, value)| {
                let spec_id = self.decoration(*id, decoration::SPEC_ID)?.first()?;
                Some((*spec_id, value.clone()))
            })
            .collect()
    }
}

/// The words converted from halves both as they are and shifted down by 16.
fn split_halves(words: &[u32], m: &Module) -> usize {
    let mut truncated: HashMap<u32, u32> = HashMap::new();
    let mut shifted: HashMap<u32, u32> = HashMap::new();
    let mut converted: HashSet<u32> = HashSet::new();
    for (_, inst) in instructions(words) {
        let a = inst.args;
        match inst.op {
            op::U_CONVERT => {
                truncated.insert(a[1], a[2]);
            }
            op::SHIFT_RIGHT_LOGICAL if m.constants.get(&a[3]) == Some(&16) => {
                shifted.insert(a[1], a[2]);
            }
            op::BITCAST if matches!(m.types.get(&a[0]), Some(Type::Float { width: 16 })) => {
                converted.extend(truncated.get(&a[2]));
            }
            _ => {}
        }
    }
    let high = converted.iter().filter_map(|w| shifted.get(w));
    high.filter(|w| converted.contains(w)).count()
}

/// The lines, as `file:line`, of the instructions that take a value nothing has set, or store one
/// where another invocation or stage can read it. A module without debug info has one empty line
/// for all.
///
/// These are no uses of an undefined value: a phi of it and others, as the compiler makes one
/// where a function returns early of each variable the rest of it sets; and a struct with it as a
/// member, before that member is read.
fn undefined_uses(words: &[u32], m: &Module) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    let undefined = Undefined::of(words);
    if undefined.whole.is_empty() {
        return found;
    }
    let mut debug_info: HashSet<u32> = HashSet::new();
    let mut strings: HashMap<u32, String> = HashMap::new();
    // What a pointer points into, by the pointer.
    let mut storages: HashMap<u32, u32> = HashMap::new();
    let mut in_function = false;
    let mut line = String::new();
    for (_, inst) in instructions(words) {
        let a = inst.args;
        if let [ty, id, ..] = a
            && let Some(Type::Pointer { storage, .. }) = m.types.get(ty)
        {
            storages.insert(*id, *storage);
        }
        let ids = match inst.op {
            op::STRING => {
                strings.insert(a[0], string(&a[1..]).0);
                continue;
            }
            op::EXT_INST_IMPORT => {
                if string(&a[1..]).0.starts_with("NonSemantic.") {
                    debug_info.insert(a[0]);
                }
                continue;
            }
            op::FUNCTION => {
                in_function = true;
                continue;
            }
            op::LINE => {
                line = match strings.get(&a[0]) {
                    Some(file) => format!("{file}:{}", a[1]),
                    None => String::new(),
                };
                continue;
            }
            _ if !in_function => continue,
            op::UNDEF | op::PHI | op::COMPOSITE_CONSTRUCT | op::COMPOSITE_INSERT => continue,
            op::EXT_INST if debug_info.contains(&a[2]) => continue,
            op::EXT_INST => &a[4..],
            op::LOAD | op::COMPOSITE_EXTRACT => &a[2..3],
            op::STORE => {
                let own = matches!(
                    storages.get(&a[0]),
                    Some(&(STORAGE_FUNCTION | STORAGE_PRIVATE))
                );
                if !own && undefined.members.contains_key(&a[1]) {
                    found.insert(line.clone());
                }
                if own { &a[..1] } else { &a[..2] }
            }
            // A shuffle of one vector names an undefined one of the same type as its second.
            op::VECTOR_SHUFFLE => {
                let size = match undefined.whole.get(&a[3]).and_then(|ty| m.types.get(ty)) {
                    Some(Type::Vector { count, .. }) => *count,
                    _ => u32::MAX,
                };
                let both = a[4..].iter().any(|&c| c >= size);
                &a[2..if both { 4 } else { 3 }]
            }
            op::SWITCH => &a[..1],
            _ => a,
        };
        if ids.iter().any(|id| undefined.whole.contains_key(id)) {
            found.insert(line.clone());
        }
    }
    found
}

/// The variables of a module's functions, and what goes into them.
#[derive(Default)]
struct Variables {
    /// The variable each pointer is into.
    into: HashMap<u32, u32>,
    /// Those stored to, with the value.
    stores: Vec<(u32, u32)>,
    /// Those something else may set, such as a call that takes their pointer.
    lent: HashSet<u32>,
}

impl Variables {
    fn of(words: &[u32]) -> Self {
        let mut v = Self::default();
        let mut in_function = false;
        for (_, inst) in instructions(words) {
            let a = inst.args;
            match inst.op {
                op::FUNCTION => in_function = true,
                _ if !in_function => {}
                op::VARIABLE if a.len() == 3 => {
                    v.into.insert(a[1], a[1]);
                }
                op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN if v.into.contains_key(&a[2]) => {
                    v.into.insert(a[1], v.into[&a[2]]);
                }
                op::STORE if v.into.contains_key(&a[0]) => v.stores.push((v.into[&a[0]], a[1])),
                op::LOAD | op::LINE => {}
                _ => v.lent.extend(a.iter().filter_map(|id| v.into.get(id))),
            }
        }
        v
    }

    /// The variables that hold something other than `none`, values nothing has set.
    fn set(&self, none: &HashMap<u32, u32>) -> HashSet<u32> {
        let stored = self.stores.iter().filter(|(_, v)| !none.contains_key(v));
        stored
            .map(|(at, _)| *at)
            .chain(self.lent.iter().copied())
            .collect()
    }
}

/// The values of a module that nothing has set.
struct Undefined {
    /// Those with no part that is set, with their types.
    whole: HashMap<u32, u32>,
    /// The members nothing has set of the composites that have others.
    members: HashMap<u32, HashSet<u32>>,
}

impl Undefined {
    fn of(words: &[u32]) -> Self {
        let mut whole: HashMap<u32, u32> = HashMap::new();
        let mut members: HashMap<u32, HashSet<u32>> = HashMap::new();
        let mut makers: Vec<Inst<'_>> = Vec::new();
        let variables = Variables::of(words);
        for (_, inst) in instructions(words) {
            match inst.op {
                op::UNDEF => {
                    whole.insert(inst.args[1], inst.args[0]);
                }
                op::LOAD if variables.into.contains_key(&inst.args[2]) => makers.push(inst),
                op::PHI
                | op::COMPOSITE_CONSTRUCT
                | op::CONSTANT_COMPOSITE
                | op::COMPOSITE_EXTRACT => makers.push(inst),
                _ => {}
            }
        }
        // A phi may take what a later instruction makes, so again until there are no more.
        let mut before = usize::MAX;
        while before != whole.len() + members.len() {
            before = whole.len() + members.len();
            let set = variables.set(&whole);
            for inst in &makers {
                let (ty, id, a) = (inst.args[0], inst.args[1], &inst.args[2..]);
                let none = match inst.op {
                    op::LOAD => !set.contains(&variables.into[&a[0]]),
                    op::PHI => {
                        let mut values = a.iter().step_by(2);
                        values.all(|v| *v == id || whole.contains_key(v))
                    }
                    op::COMPOSITE_EXTRACT => match (members.get(&a[0]), a.get(1)) {
                        (Some(unset), Some(member)) => unset.contains(member),
                        _ => false,
                    },
                    _ => {
                        let unset: HashSet<u32> = (0u32..)
                            .zip(a)
                            .filter(|(_, v)| whole.contains_key(v))
                            .map(|(at, _)| at)
                            .collect();
                        let none = unset.len() == a.len();
                        if !none && !unset.is_empty() {
                            members.insert(id, unset);
                        }
                        none
                    }
                };
                if none {
                    whole.insert(id, ty);
                }
            }
        }
        Self { whole, members }
    }
}

/// Atomics with a result type; `OpAtomicStore` has none and is not checked.
fn is_atomic(o: u16) -> bool {
    (op::ATOMIC_LOAD..=op::ATOMIC_XOR).contains(&o) && o != op::ATOMIC_STORE
        || matches!(
            o,
            op::ATOMIC_FMIN_EXT | op::ATOMIC_FMAX_EXT | op::ATOMIC_FADD_EXT
        )
}

/// Instructions whose operands include literals that could be mistaken for ids.
fn takes_literals(o: u16) -> bool {
    matches!(
        o,
        op::NAME
            | op::MEMBER_NAME
            | op::EXTENSION
            | 11 // OpExtInstImport
            | 3 // OpSource
            | 7 // OpString
            | op::LINE
            | op::MEMORY_MODEL
            | op::EXECUTION_MODE
            | op::CAPABILITY
            | op::TYPE_INT
            | op::TYPE_FLOAT
            | op::TYPE_VECTOR
            | op::TYPE_MATRIX
            | op::CONSTANT
            | op::SPEC_CONSTANT
            | op::DECORATE
            | op::MEMBER_DECORATE
    )
}

/// The name of `orr_shaders.pipeline`'s wrapper of the record data a hit object names.
const HIT_OBJECT_RECORD: &str = "HitObjectShaderRecordData";

/// `words` with every struct type `named` names after `orr_shaders.pipeline`'s hit object
/// record wrapper decorated `Block` and `HitObjectShaderRecordBufferEXT`, as glslang decorates
/// a `hitobjectshaderrecordext` buffer reference: a load through a pointer from
/// `OpHitObjectGetShaderRecordBufferHandleEXT` reads the record only through such a type, and
/// Slang emits neither. `debug` is the debug info of a stripped `words`, which names its ids.
pub(super) fn mark_hit_object_records(words: Vec<u32>, debug: Option<&[u32]>) -> Vec<u32> {
    let wrappers: HashSet<u32> = instructions(debug.unwrap_or(&words))
        .filter(|(_, i)| i.op == op::NAME && string(&i.args[1..]).0.starts_with(HIT_OBJECT_RECORD))
        .map(|(_, i)| i.args[0])
        .collect();
    let structs: Vec<u32> = instructions(&words)
        .filter(|(_, i)| i.op == op::TYPE_STRUCT && wrappers.contains(&i.args[0]))
        .map(|(_, i)| i.args[0])
        .collect();
    if structs.is_empty() {
        return words;
    }
    let decorated: HashSet<(u32, u32)> = instructions(&words)
        .filter(|(_, i)| i.op == op::DECORATE && i.args.len() >= 2)
        .map(|(_, i)| (i.args[0], i.args[1]))
        .collect();
    let mut added = Vec::new();
    for id in structs {
        for d in [
            decoration::BLOCK,
            decoration::HIT_OBJECT_SHADER_RECORD_BUFFER,
        ] {
            if !decorated.contains(&(id, d)) {
                added.extend_from_slice(&[(3 << 16) | u32::from(op::DECORATE), id, d]);
            }
        }
    }
    splice(
        &words,
        &[(section_start(&words, Section::Annotations), &added[..])],
    )
}

const SHADER_DEBUG_INFO: &str = "NonSemantic.Shader.DebugInfo.100";
const DEBUG_VALUE: u32 = 29;

/// `words` with the opacity-micromap execution mode, enabled, on every entry point whose calls
/// reach a ray query's traversal: when only `VK_KHR_opacity_micromap` is enabled, a ray query
/// that meets micromaps without it is undefined (`SPV_KHR_opacity_micromap`).
pub(super) fn add_omm_mode(mut words: Vec<u32>) -> Vec<u32> {
    let mut entries = Vec::new();
    let mut calls: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut traverses: HashSet<u32> = HashSet::new();
    let mut function = None;
    let mut extension = false;
    let (mut bool_type, mut true_const) = (None, None);
    for (_, i) in instructions(&words) {
        match i.op {
            op::EXTENSION => extension |= string(i.args).0 == OMM_EXTENSION,
            op::ENTRY_POINT => entries.push(i.args[1]),
            op::TYPE_BOOL => bool_type = Some(i.args[0]),
            op::CONSTANT_TRUE if Some(i.args[0]) == bool_type => true_const = Some(i.args[1]),
            op::FUNCTION => function = Some(i.args[1]),
            op::FUNCTION_END => function = None,
            op::FUNCTION_CALL => {
                if let Some(f) = function {
                    calls.entry(f).or_default().push(i.args[2]);
                }
            }
            op::RAY_QUERY_PROCEED_KHR => traverses.extend(function),
            _ => {}
        }
    }
    let reaches = |entry: u32| {
        let mut seen = HashSet::from([entry]);
        let mut stack = vec![entry];
        while let Some(f) = stack.pop() {
            if traverses.contains(&f) {
                return true;
            }
            for &callee in calls.get(&f).into_iter().flatten() {
                if seen.insert(callee) {
                    stack.push(callee);
                }
            }
        }
        false
    };
    let marked: Vec<u32> = entries.into_iter().filter(|&e| reaches(e)).collect();
    if marked.is_empty() {
        return words;
    }

    // The traversal's result is a bool.
    let bool_type = bool_type.expect("a module with a ray query has a bool type");
    let mut declarations = Vec::new();
    let true_const = true_const.unwrap_or_else(|| {
        let id = words[3];
        words[3] += 1;
        declarations.extend([(3 << 16) | u32::from(op::CONSTANT_TRUE), bool_type, id]);
        id
    });
    let mut header = vec![(2 << 16) | u32::from(op::CAPABILITY), CAPABILITY_OMM_MODE];
    if !extension {
        let name = literal(OMM_EXTENSION);
        header.push(((1 + name.len() as u32) << 16) | u32::from(op::EXTENSION));
        header.extend(name);
    }
    let modes: Vec<u32> = marked
        .iter()
        .flat_map(|&e| {
            [
                (4 << 16) | u32::from(op::EXECUTION_MODE_ID),
                e,
                EXECUTION_MODE_OMM_ID,
                true_const,
            ]
        })
        .collect();
    // The capability ends the capabilities, and the extension follows it. A constant may
    // follow its use in an execution mode.
    splice(
        &words,
        &[
            (section_start(&words, Section::Extensions), &header[..]),
            (section_start(&words, Section::ExecutionModes), &modes[..]),
            (section_start(&words, Section::Functions), &declarations[..]),
        ],
    )
}

/// `s` as a nul-terminated literal string.
fn literal(s: &str) -> Vec<u32> {
    bytemuck::pod_collect_to_vec(&[s.as_bytes(), &[0]].concat())
}

/// The sections of a module's logical layout, in order.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Section {
    Capabilities,
    Extensions,
    Imports,
    MemoryModel,
    EntryPoints,
    ExecutionModes,
    Debug,
    Annotations,
    Globals,
    Functions,
}

impl Section {
    /// The section of an instruction outside a function body.
    fn of(o: u16) -> Self {
        match o {
            op::CAPABILITY => Self::Capabilities,
            op::EXTENSION => Self::Extensions,
            op::EXT_INST_IMPORT => Self::Imports,
            op::MEMORY_MODEL => Self::MemoryModel,
            op::ENTRY_POINT => Self::EntryPoints,
            op::EXECUTION_MODE | op::EXECUTION_MODE_ID => Self::ExecutionModes,
            op::SOURCE_CONTINUED
            | op::SOURCE
            | op::SOURCE_EXTENSION
            | op::NAME
            | op::MEMBER_NAME
            | op::STRING
            | op::MODULE_PROCESSED => Self::Debug,
            op::DECORATE
            | op::MEMBER_DECORATE
            | op::DECORATION_GROUP
            | op::GROUP_DECORATE
            | op::GROUP_MEMBER_DECORATE
            | op::DECORATE_ID
            | op::DECORATE_STRING
            | op::MEMBER_DECORATE_STRING => Self::Annotations,
            op::FUNCTION => Self::Functions,
            _ => Self::Globals,
        }
    }
}

/// Where `section` starts in `words`, or would if it is empty.
fn section_start(words: &[u32], section: Section) -> usize {
    instructions(words)
        .find(|(_, i)| Section::of(i.op) >= section)
        .map_or(words.len(), |(at, _)| at)
}

/// `words` with each `(at, added)` inserted before word `at`, in increasing `at`.
fn splice(words: &[u32], inserts: &[(usize, &[u32])]) -> Vec<u32> {
    let added: usize = inserts.iter().map(|(_, a)| a.len()).sum();
    let mut out = Vec::with_capacity(words.len() + added);
    let mut kept = 0;
    for &(at, a) in inserts {
        out.extend_from_slice(&words[kept..at]);
        out.extend_from_slice(a);
        kept = at;
    }
    out.extend_from_slice(&words[kept..]);
    out
}

/// `words` without the `OpUndef`s of opaque types that Vulkan forbids
/// (VUID-StandaloneSpirv-OpUndef-12464), nor the `DebugValue`s that use them. Slang hands a
/// function the heap index of a texture argument and loads the texture only for the local's
/// `DebugValue`; spirv-opt's dead-code pass deletes that load and gives the `DebugValue` such an
/// `OpUndef`. Any other use of one is left dangling, for validation to report.
pub(super) fn drop_opaque_undefs(words: Vec<u32>) -> Vec<u32> {
    let opaque: HashSet<u32> = instructions(&words)
        .filter(|(_, i)| {
            matches!(
                i.op,
                op::TYPE_IMAGE
                    | op::TYPE_SAMPLER
                    | op::TYPE_SAMPLED_IMAGE
                    | op::TYPE_ACCELERATION_STRUCTURE_KHR
                    | op::TYPE_TENSOR_ARM
            )
        })
        .map(|(_, i)| i.args[0])
        .collect();
    let undefs: HashSet<u32> = instructions(&words)
        .filter(|(_, i)| i.op == op::UNDEF && opaque.contains(&i.args[0]))
        .map(|(_, i)| i.args[1])
        .collect();
    if undefs.is_empty() {
        return words;
    }
    let debug_info = instructions(&words)
        .find(|(_, i)| i.op == op::EXT_INST_IMPORT && string(&i.args[1..]).0 == SHADER_DEBUG_INFO)
        .map(|(_, i)| i.args[0]);
    // A DebugValue's operands: result type, result, set, instruction, variable, value, ...
    let dropped = |i: &Inst<'_>| match i.op {
        op::UNDEF => undefs.contains(&i.args[1]),
        op::EXT_INST => {
            Some(i.args[2]) == debug_info
                && i.args[3] == DEBUG_VALUE
                && i.args.get(5).is_some_and(|v| undefs.contains(v))
        }
        _ => false,
    };
    let mut out = Vec::with_capacity(words.len());
    let mut kept = 0;
    for (at, i) in instructions(&words) {
        if dropped(&i) {
            out.extend_from_slice(&words[kept..at]);
            kept = at + 1 + i.args.len();
        }
    }
    out.extend_from_slice(&words[kept..]);
    out
}

/// `stripped` with the strings of `full` that its instructions still name. Slang's
/// `-separate-debug-info` moves every `OpString` but the build identifier's to the sidecar,
/// so a stripped `printf` names a format the module no longer defines.
pub(super) fn restore_strings(stripped: Vec<u32>, full: &[u32]) -> Vec<u32> {
    let defined: HashSet<u32> = instructions(&stripped)
        .filter(|(_, i)| i.op == op::STRING)
        .map(|(_, i)| i.args[0])
        .collect();
    let named: HashSet<u32> = instructions(&stripped)
        .filter(|(_, i)| i.op == op::EXT_INST)
        .flat_map(|(_, i)| i.args.get(4..).unwrap_or_default().iter().copied())
        .filter(|id| !defined.contains(id))
        .collect();
    let missing: Vec<u32> = instructions(full)
        .filter(|(_, i)| i.op == op::STRING && named.contains(&i.args[0]))
        .flat_map(|(at, i)| full[at..=at + i.args.len()].iter().copied())
        .collect();
    if missing.is_empty() {
        return stripped;
    }
    // Strings open the debug section.
    splice(
        &stripped,
        &[(section_start(&stripped, Section::Debug), &missing[..])],
    )
}
