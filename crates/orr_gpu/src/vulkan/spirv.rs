//! SPIR-V rewrites applied when a stage is created.

use std::borrow::Cow;

const OP_CAPABILITY: u32 = 17;
const CAPABILITY_ABORT: u32 = 5120;
const CAPABILITY_COOPERATIVE_VECTOR: u32 = 5394;
const CAPABILITY_COOPERATIVE_MATRIX: u32 = 6022;
const OP_ENTRY_POINT: u32 = 15;
const OP_VARIABLE: u32 = 59;
const STORAGE_TASK_PAYLOAD: u32 = 5402;
const STORAGE_PHYSICAL: u32 = 5349;
const HEADER_WORDS: usize = 5;

/// Instruction word ranges of `code`, after the header.
fn instructions(code: &[u32]) -> impl Iterator<Item = (usize, &[u32])> {
    let mut at = HEADER_WORDS;
    std::iter::from_fn(move || {
        let count = (*code.get(at)? >> 16) as usize;
        let inst = code.get(at..at + count.max(1))?;
        let start = at;
        at += count.max(1);
        Some((start, inst))
    })
}

/// Whether the module declares capability `cap`.
fn declares(code: &[u32], cap: u32) -> bool {
    instructions(code)
        .take_while(|(_, inst)| inst[0] & 0xffff == OP_CAPABILITY)
        .any(|(_, inst)| inst.get(1) == Some(&cap))
}

/// Whether the module declares `AbortKHR`, which needs `shaderAbort`.
pub(super) fn aborts(code: &[u32]) -> bool {
    declares(code, CAPABILITY_ABORT)
}

/// Whether the module declares `CooperativeVectorNV`, which needs cooperative vectors.
pub(super) fn cooperative_vectors(code: &[u32]) -> bool {
    declares(code, CAPABILITY_COOPERATIVE_VECTOR)
}

/// Whether the module declares `CooperativeMatrixKHR`, which needs cooperative matrices.
pub(super) fn cooperative_matrices(code: &[u32]) -> bool {
    declares(code, CAPABILITY_COOPERATIVE_MATRIX)
}

/// The interface ids of entry point `name`.
fn interface<'a>(code: &'a [u32], name: &[u8]) -> Option<&'a [u32]> {
    instructions(code).find_map(|(_, inst)| {
        if inst[0] & 0xffff != OP_ENTRY_POINT || inst.len() < 3 {
            return None;
        }
        let text: &[u8] = bytemuck::cast_slice(&inst[3..]);
        let len = text.iter().position(|&b| b == 0)?;
        let words = len / 4 + 1;
        (text[..len] == *name).then(|| &inst[3 + words..])
    })
}

/// Makes `entry`'s task payload variable the first one the module declares.
///
/// One module holds every entry of a kernel file, so a task entry and a mesh entry each
/// declare a `TaskPayloadWorkgroupEXT` variable. On 621.01 a stage reads and writes its
/// payload as if the module's first such variable were its own, so a mesh stage whose
/// variable comes second reads memory the task stage never wrote.
pub(super) fn payload_first<'a>(code: &'a [u32], entry: &[u8]) -> Cow<'a, [u32]> {
    let Some(interface) = interface(code, entry) else {
        return Cow::Borrowed(code);
    };
    let payloads: Vec<(usize, &[u32])> = instructions(code)
        .filter(|(_, i)| i[0] & 0xffff == OP_VARIABLE && i.len() >= 4)
        .filter(|(_, i)| i[3] == STORAGE_TASK_PAYLOAD)
        .collect();
    let Some(&(own_at, own)) = payloads.iter().find(|(_, i)| interface.contains(&i[2])) else {
        return Cow::Borrowed(code);
    };
    let first_at = payloads[0].0;
    if own_at == first_at {
        return Cow::Borrowed(code);
    }
    let mut out = Vec::with_capacity(code.len());
    out.extend_from_slice(&code[..first_at]);
    out.extend_from_slice(own);
    out.extend_from_slice(&code[first_at..own_at]);
    out.extend_from_slice(&code[own_at + own.len()..]);
    Cow::Owned(out)
}

/// `code` with loads through a device address that no thread is there to make taken from `spare`,
/// an address that can be read.
///
/// Mesa's lavapipe runs a short branch no thread takes, with every thread masked out, and a load it
/// proves the same for all threads it makes without looking at the mask, from an address no thread
/// computed. `ray_tracing` is whether the entry is a ray tracing one, which it may run in full that
/// way.
pub(super) fn guard_loads(code: &[u32], ray_tracing: bool, spare: u64) -> Vec<u32> {
    const OP_TYPE_BOOL: u32 = 20;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_CONSTANT_TRUE: u32 = 41;
    const OP_CONSTANT: u32 = 43;
    const OP_FUNCTION: u32 = 54;
    const OP_LOAD: u32 = 61;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_CONVERT_U_TO_PTR: u32 = 120;
    const OP_SELECT: u32 = 169;
    const OP_I_NOT_EQUAL: u32 = 171;
    const OP_LABEL: u32 = 248;
    const OP_GROUP_NON_UNIFORM_BALLOT: u32 = 339;
    const CAPABILITY_INT64: u32 = 11;
    const CAPABILITY_GROUP_NON_UNIFORM: u32 = 61;
    const CAPABILITY_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
    const SCOPE_SUBGROUP: u32 = 3;

    fn put(out: &mut Vec<u32>, op: u32, operands: &[u32]) {
        out.push(((operands.len() as u32 + 1) << 16) | op);
        out.extend_from_slice(operands);
    }

    let mut next = code[3];
    let mut id = || {
        next += 1;
        next - 1
    };
    let mut entries = Vec::new();
    let mut physical = Vec::new();
    // The types the guards need, which a module declares once each.
    let (mut boolean, mut uint, mut ulong, mut uint4) = (None, None, None, None);
    for (_, i) in instructions(code) {
        match (i[0] & 0xffff, &i[1..]) {
            (OP_ENTRY_POINT, &[_, function, ..]) => entries.push(function),
            (OP_TYPE_BOOL, &[t]) => boolean = Some(t),
            (OP_TYPE_INT, &[t, 32, 0]) => uint = Some(t),
            (OP_TYPE_INT, &[t, 64, 0]) => ulong = Some(t),
            (OP_TYPE_VECTOR, &[t, of, 4]) if Some(of) == uint => uint4 = Some(t),
            (OP_TYPE_POINTER, &[t, STORAGE_PHYSICAL, _]) => physical.push(t),
            (OP_FUNCTION, _) => break,
            _ => {}
        }
    }
    let mut globals = Vec::new();
    let mut declare = |found: Option<u32>, op: u32, operands: &[u32]| {
        found.unwrap_or_else(|| {
            let t = id();
            put(&mut globals, op, &[&[t], operands].concat());
            t
        })
    };
    let boolean = declare(boolean, OP_TYPE_BOOL, &[]);
    let uint = declare(uint, OP_TYPE_INT, &[32, 0]);
    let ulong = declare(ulong, OP_TYPE_INT, &[64, 0]);
    let uint4 = declare(uint4, OP_TYPE_VECTOR, &[uint, 4]);
    let [yes, zero, subgroup, address] = [id(), id(), id(), id()];
    put(&mut globals, OP_CONSTANT_TRUE, &[boolean, yes]);
    put(&mut globals, OP_CONSTANT, &[uint, zero, 0]);
    put(&mut globals, OP_CONSTANT, &[uint, subgroup, SCOPE_SUBGROUP]);
    let halves = [spare as u32, (spare >> 32) as u32];
    put(
        &mut globals,
        OP_CONSTANT,
        &[ulong, address, halves[0], halves[1]],
    );

    let mut out = code[..HEADER_WORDS].to_vec();
    for cap in [
        CAPABILITY_INT64,
        CAPABILITY_GROUP_NON_UNIFORM,
        CAPABILITY_GROUP_NON_UNIFORM_BALLOT,
    ] {
        if !declares(code, cap) {
            put(&mut out, OP_CAPABILITY, &[cap]);
        }
    }
    let mut pointers = std::collections::HashMap::new();
    let mut in_functions = false;
    let mut always_runs = false;
    // Whether any thread is in the block, once a load there asked.
    let mut anyone = None;
    for (_, i) in instructions(code) {
        let op = i[0] & 0xffff;
        match op {
            OP_FUNCTION => {
                if !in_functions {
                    out.append(&mut globals);
                }
                in_functions = true;
                always_runs = !ray_tracing && entries.contains(&i[2]);
            }
            OP_LABEL => anyone = None,
            _ => {}
        }
        if in_functions && i.len() > 2 && physical.contains(&i[1]) {
            pointers.insert(i[2], i[1]);
        }
        if op == OP_LOAD
            && !always_runs
            && let Some(&ty) = pointers.get(&i[3])
        {
            let anyone = *anyone.get_or_insert_with(|| {
                let [ballot, bits, any] = [id(), id(), id()];
                put(
                    &mut out,
                    OP_GROUP_NON_UNIFORM_BALLOT,
                    &[uint4, ballot, subgroup, yes],
                );
                put(&mut out, OP_COMPOSITE_EXTRACT, &[uint, bits, ballot, 0]);
                put(&mut out, OP_I_NOT_EQUAL, &[boolean, any, bits, zero]);
                any
            });
            let [other, from] = [id(), id()];
            put(&mut out, OP_CONVERT_U_TO_PTR, &[ty, other, address]);
            put(&mut out, OP_SELECT, &[ty, from, anyone, i[3], other]);
            let mut load = i.to_vec();
            load[3] = from;
            out.extend_from_slice(&load);
        } else {
            out.extend_from_slice(i);
        }
        // A block ends at a branch: what follows the first may not run.
        if (249..=255).contains(&op) {
            always_runs = false;
        }
    }
    out[3] = next;
    out
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    fn inst(op: u32, operands: &[u32]) -> Vec<u32> {
        let mut v = vec![((operands.len() as u32 + 1) << 16) | op];
        v.extend_from_slice(operands);
        v
    }

    fn name(s: &str) -> Vec<u32> {
        let mut b = s.as_bytes().to_vec();
        b.resize((b.len() / 4 + 1) * 4, 0);
        b.as_chunks()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect()
    }

    #[test]
    fn mesh_payload_moves_ahead_of_task_payload() {
        let mut code = vec![0x0723_0203, 0x0001_0600, 0, 100, 0];
        let entry = |model: u32, id: u32, n: &str, iface: &[u32]| {
            let mut ops = vec![model, id];
            ops.extend(name(n));
            ops.extend_from_slice(iface);
            inst(OP_ENTRY_POINT, &ops)
        };
        let task = entry(5364, 1, "task_main", &[10]);
        let mesh = entry(5365, 2, "mesh_main", &[11, 12]);
        let pointer = inst(32, &[9, STORAGE_TASK_PAYLOAD, 8]);
        let task_var = inst(OP_VARIABLE, &[9, 10, STORAGE_TASK_PAYLOAD]);
        let mesh_var = inst(OP_VARIABLE, &[9, 11, STORAGE_TASK_PAYLOAD]);
        let other = inst(OP_VARIABLE, &[7, 12, 2]);
        for i in [&task, &mesh, &pointer, &task_var, &other, &mesh_var] {
            code.extend_from_slice(i);
        }

        assert_matches!(payload_first(&code, b"task_main"), Cow::Borrowed(_));
        assert_matches!(payload_first(&code, b"pixel_main"), Cow::Borrowed(_));
        let moved = payload_first(&code, b"mesh_main");
        let mut want = code[..HEADER_WORDS].to_vec();
        for i in [&task, &mesh, &pointer, &mesh_var, &task_var, &other] {
            want.extend_from_slice(i);
        }
        assert_eq!(*moved, want);
    }

    /// A load in a branch takes its address from a selection, one before the branch is as it was,
    /// and types the module has are not declared again.
    #[test]
    fn loads_in_branches_are_guarded() {
        const LOAD: u32 = 61;
        let load = |result: u32| inst(LOAD, &[1, result, 12, 2, 4]);
        let mut code = vec![0x0723_0203, 0x0001_0600, 0, 30, 0];
        let mut ops = vec![5, 10];
        ops.extend(name("main"));
        for i in [
            &inst(OP_CAPABILITY, &[61]),
            &inst(OP_ENTRY_POINT, &ops),
            &inst(21, &[1, 32, 0]),
            &inst(32, &[2, STORAGE_PHYSICAL, 1]),
            &inst(54, &[3, 10, 0, 4]),
            &inst(248, &[11]),
            &inst(120, &[2, 12, 5]),
            &load(13),
            &inst(249, &[14]),
            &inst(248, &[14]),
            &load(15),
            &load(16),
        ] {
            code.extend_from_slice(i);
        }
        let guarded = guard_loads(&code, false, 0x1_0000_0100);
        let count = |op: u32| {
            let all = instructions(&guarded).filter(|(_, i)| i[0] & 0xffff == op);
            all.count()
        };
        let addresses = |code: &[u32]| -> Vec<u32> {
            let loads = instructions(code).filter(|(_, i)| i[0] & 0xffff == LOAD);
            loads.map(|(_, i)| i[3]).collect()
        };
        assert_eq!(
            count(21),
            2,
            "integer types: the module's own and a 64-bit one"
        );
        assert_eq!(
            count(OP_CAPABILITY),
            3,
            "the module's own, 64-bit integers and ballots"
        );
        assert_eq!(count(339), 1, "one ballot in the block");
        let taken = addresses(&guarded);
        assert_eq!(taken[0], 12);
        assert!(taken[1..].iter().all(|&a| a >= 30 && a < guarded[3]));
        let every = guard_loads(&code, true, 0x1_0000_0100);
        assert!(!addresses(&every).contains(&12));
    }
}
