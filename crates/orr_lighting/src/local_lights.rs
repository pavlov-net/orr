//! The lookup table of a local light sampler written on the host.

use crate::shaders::light_sampling::{LOCAL_LOOKUP, LOOKUP_RUN};
use crate::shaders::types::LocalLights;

/// `NO_LIGHT` of orr_scene's lights: an empty lookup entry.
const NO_LIGHT: u32 = u32::MAX;

// The hash indexes the table with its top bits.
const _: () = assert!(LOCAL_LOOKUP.is_power_of_two() && LOCAL_LOOKUP > 1);

impl LocalLights {
    /// Fills the lookup table and the environment's gain from the sampler's slots, as the
    /// view's sampler kernels do for the samplers they write, for one written on the host;
    /// `environment` is the environment's feedback id.
    pub fn fill_lookup(&mut self, environment: u32) {
        let count = (self.count as usize).min(self.lights.len());
        self.lookup = [[NO_LIGHT, 0]; LOCAL_LOOKUP as usize];
        self.environment_gain = 0.0;
        let mut k = 0;
        while k < count {
            let slot = self.lights[k];
            let run = self.lights[k..count]
                .iter()
                .take_while(|l| l.id == slot.id)
                .count();
            // `local_gain` reads a set sign bit as a run.
            debug_assert!(
                slot.gain.is_sign_positive(),
                "slot {k}'s gain {}",
                slot.gain
            );
            if slot.id == environment {
                self.environment_gain = slot.gain;
            }
            // `local_lookup_index`, then the next free entry.
            let mut h = (slot.id.wrapping_mul(0x9E37_79B1) >> (32 - LOCAL_LOOKUP.trailing_zeros()))
                as usize;
            while self.lookup[h][0] != NO_LIGHT {
                h = (h + 1) % self.lookup.len();
            }
            let word = if run == 1 {
                slot.gain.to_bits()
            } else {
                LOOKUP_RUN | (run as u32) << 16 | k as u32
            };
            self.lookup[h] = [slot.id, word];
            k += run;
        }
    }
}
