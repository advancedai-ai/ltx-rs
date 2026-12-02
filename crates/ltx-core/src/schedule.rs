//! Flow-matching sigma schedules of the LTX-2.5 pipelines (diffusers
//! `pipelines/ltx2/utils.py` + `FlowMatchEulerDiscreteScheduler`).
//!
//! The released recipe is the distilled one: eight fixed sigmas, no shift,
//! guidance off. The scheduler appends a terminal 0, the DiT is fed
//! `timestep = σ · 1000`, and every step is Euler on the velocity:
//! `x ← x + (σ' − σ)·v`, with `x0 = x − σ·v` (the opposite sign of h3-rs).

use crate::{Error, Result};

/// `DISTILLED_SIGMA_VALUES`: the distilled model's 8-step ladder.
pub const DISTILLED: [f32; 8] = [
    1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875,
];

/// `STAGE_2_DISTILLED_SIGMA_VALUES`: the two-stage recipe's refinement tail
/// (after the ×2 latent upsample).
pub const STAGE_2: [f32; 3] = [0.909375, 0.725, 0.421875];

/// `TEMPORAL_ROUND_DISTILLED_SIGMA_VALUES`: the distilled ladder from its
/// fifth sigma on.
pub const TEMPORAL_ROUND: [f32; 4] = [0.975, 0.909375, 0.725, 0.421875];

/// The DiT's timestep scale (`timestep_scale_multiplier`).
pub const TIMESTEP_SCALE: f32 = 1000.0;

/// A sigma ladder with its terminal 0: step `i` goes from `sigmas[i]` to
/// `sigmas[i + 1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Schedule {
    pub sigmas: Vec<f32>,
}

impl Schedule {
    /// The scheduler's ladder for explicit sigmas (`use_dynamic_shifting`
    /// off and `shift` 1 in LTX-2.5's scheduler config, so they are used as
    /// given) plus the terminal 0.
    pub fn from_sigmas(sigmas: &[f32]) -> Result<Self> {
        if sigmas.is_empty() {
            return Err(Error::Config("empty sigma schedule".into()));
        }
        if sigmas.windows(2).any(|w| w[1] >= w[0]) || sigmas.iter().any(|s| !(0.0..=1.0).contains(s)) {
            return Err(Error::Config(format!(
                "sigmas must decrease within [0, 1]: {sigmas:?}"
            )));
        }
        let mut s = sigmas.to_vec();
        s.push(0.0);
        Ok(Self { sigmas: s })
    }

    pub fn distilled() -> Self {
        Self::from_sigmas(&DISTILLED).expect("constant ladder")
    }

    /// The pipelines' default without explicit sigmas:
    /// `np.linspace(1.0, 1 / n, n)`.
    pub fn linear(n: usize) -> Result<Self> {
        if n == 0 {
            return Err(Error::Config("zero steps".into()));
        }
        let s: Vec<f32> = (0..n)
            .map(|i| {
                if n == 1 {
                    1.0
                } else {
                    let (a, b) = (1.0f64, 1.0 / n as f64);
                    (a + (b - a) * i as f64 / (n - 1) as f64) as f32
                }
            })
            .collect();
        Self::from_sigmas(&s)
    }

    pub fn steps(&self) -> usize {
        self.sigmas.len() - 1
    }

    /// `(σ, σ')` of step `i`.
    pub fn step(&self, i: usize) -> (f32, f32) {
        (self.sigmas[i], self.sigmas[i + 1])
    }

    /// The DiT timestep of step `i` (`σ · 1000`).
    pub fn timestep(&self, i: usize) -> f32 {
        self.sigmas[i] * TIMESTEP_SCALE
    }
}

/// `calculate_shift`: the dynamic-shift `mu` for an image sequence length
/// (unused by the distilled recipe; kept for the full-model schedule).
pub fn calculate_shift(
    seq_len: usize,
    base_seq_len: usize,
    max_seq_len: usize,
    base_shift: f64,
    max_shift: f64,
) -> f64 {
    let m = (max_shift - base_shift) / (max_seq_len as f64 - base_seq_len as f64);
    let b = base_shift - m * base_seq_len as f64;
    seq_len as f64 * m + b
}

/// The scheduler's exponential time shift: `e^μ / (e^μ + (1/σ − 1))`.
pub fn time_shift_exponential(mu: f64, sigma: f64) -> f64 {
    let e = mu.exp();
    e / (e + (1.0 / sigma - 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distilled_ladder_ends_at_zero_and_scales_timesteps() {
        let s = Schedule::distilled();
        assert_eq!(s.steps(), 8);
        assert_eq!(s.step(7), (0.421875, 0.0));
        assert_eq!(s.timestep(0), 1000.0);
        assert_eq!(s.timestep(5), 909.375);
        // The two-stage and temporal tails are suffixes of the distilled ladder.
        assert!(DISTILLED.ends_with(&STAGE_2));
        assert_eq!(&DISTILLED[4..], &TEMPORAL_ROUND);
    }

    #[test]
    fn linear_matches_numpy_linspace() {
        // np.linspace(1.0, 1/4, 4) = [1.0, 0.75, 0.5, 0.25]
        assert_eq!(Schedule::linear(4).unwrap().sigmas, vec![1.0, 0.75, 0.5, 0.25, 0.0]);
        assert_eq!(Schedule::linear(1).unwrap().sigmas, vec![1.0, 0.0]);
    }

    #[test]
    fn rejects_non_decreasing_or_out_of_range() {
        assert!(Schedule::from_sigmas(&[1.0, 1.0]).is_err());
        assert!(Schedule::from_sigmas(&[1.5, 0.5]).is_err());
        assert!(Schedule::from_sigmas(&[]).is_err());
    }

    #[test]
    fn shift_matches_the_scheduler_config() {
        // LTX-2.5 scheduler config: base 1024 → 0.95, max 4096 → 2.05.
        assert!((calculate_shift(1024, 1024, 4096, 0.95, 2.05) - 0.95).abs() < 1e-12);
        assert!((calculate_shift(4096, 1024, 4096, 0.95, 2.05) - 2.05).abs() < 1e-12);
        assert!((time_shift_exponential(0.0, 0.5) - 0.5).abs() < 1e-12);
    }
}
