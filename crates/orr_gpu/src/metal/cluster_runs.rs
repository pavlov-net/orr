/// Triangles of a CLAS of one geometry index and opacity, in a row: one Metal geometry, whose
/// intersection function table offset is the geometry index, so a trace's intersection
/// function buffer index is the hit record orr's geometry index names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Run {
    pub(crate) geometry: u32,
    pub(crate) opaque: bool,
    pub(crate) first: u32,
    pub(crate) count: u32,
}

/// The bit of a triangle's word (`cluster.msl`) that says no ray meets it.
pub(crate) const TRANSPARENT: u32 = 1 << 28;

/// The runs of triangles of `words` (`cluster.msl`), without those no ray meets, and the input
/// triangle at each sorted position, those last. An empty order means identity.
pub(crate) fn cluster_runs(words: &[u32]) -> (Vec<Run>, Vec<u32>) {
    let key = |w: u32| (w & TRANSPARENT != 0, w & 0xff_ffff, w >> 31 == 0);
    let mut order = Vec::new();
    if !words.is_sorted_by_key(|&w| key(w)) {
        order.extend(0..words.len() as u32);
        order.sort_by_key(|&i| key(words[i as usize]));
    }
    let mut runs: Vec<Run> = Vec::new();
    for t in 0..words.len() {
        let i = if order.is_empty() {
            t
        } else {
            order[t] as usize
        };
        let (unmet, geometry, non_opaque) = key(words[i]);
        if unmet {
            break;
        }
        let opaque = !non_opaque;
        match runs.last_mut() {
            Some(r) if r.geometry == geometry && r.opaque == opaque => r.count += 1,
            _ => runs.push(Run {
                geometry,
                opaque,
                first: t as u32,
                count: 1,
            }),
        }
    }
    (runs, order)
}

/// Adding the same 24-bit offset preserves order except for a rotation at wraparound.
pub(crate) fn instance_runs(mut runs: Vec<Run>, offset: u32, tris: u32) -> (Vec<Run>, Vec<u32>) {
    let split = runs.partition_point(|r| r.geometry + offset <= 0xff_ffff);
    let mut order = Vec::new();
    if split != 0 && split != runs.len() {
        let first = runs[split].first;
        let met = runs.iter().map(|r| r.count).sum();
        order.extend((first..met).chain(0..first).chain(met..tris));
        runs.rotate_left(split);
    }
    let mut first = 0;
    for r in &mut runs {
        r.geometry = (r.geometry + offset) & 0xff_ffff;
        r.first = first;
        first += r.count;
    }
    (runs, order)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_order_survives_an_offset_across_geometry_zero() {
        let opaque = 1 << 31;
        let last = 0xff_ffff;
        let (runs, order) = cluster_runs(&[last, TRANSPARENT | 2, 2, opaque | last, 2, opaque | 2]);
        assert_eq!(order, [5, 2, 4, 3, 0, 1]);
        let (runs, rotation) = instance_runs(runs, 1, 6);
        assert_eq!(rotation, [3, 4, 0, 1, 2, 5]);
        let actual: Vec<_> = runs
            .iter()
            .map(|r| (r.geometry, r.opaque, r.first, r.count))
            .collect();
        assert_eq!(
            actual,
            [
                (0, true, 0, 1),
                (0, false, 1, 1),
                (3, true, 2, 1),
                (3, false, 3, 2)
            ]
        );
    }
}
