//! The cooperative matrices a device multiplies.

use lye::vk;

use super::coopvec::component;
use crate::CooperativeMatrixCombination;

/// The combinations of `physical`, on which the extension is enabled, whose matrices a subgroup
/// shares.
pub(super) fn combinations(
    entry: &lye::Entry,
    instance: &lye::Instance,
    physical: vk::PhysicalDevice,
) -> Vec<CooperativeMatrixCombination> {
    let f = lye::khr::cooperative_matrix::Instance::load(entry, instance);
    // SAFETY: the extension is enabled on this physical device.
    let n =
        unsafe { f.get_physical_device_cooperative_matrix_properties_len(physical) }.unwrap_or(0);

    let mut out = vec![vk::CooperativeMatrixPropertiesKHR::default(); n];
    // SAFETY: as above, with room for `n` entries.
    let _ = unsafe { f.get_physical_device_cooperative_matrix_properties(physical, &mut out) };
    out.iter()
        .filter(|p| p.scope == vk::ScopeKHR::SUBGROUP)
        .map(|p| CooperativeMatrixCombination {
            rows: p.m_size,
            columns: p.n_size,
            inner: p.k_size,
            a: component(p.a_type),
            b: component(p.b_type),
            c: component(p.c_type),
            result: component(p.result_type),
            saturating: p.saturating_accumulation != 0,
        })
        .collect()
}
