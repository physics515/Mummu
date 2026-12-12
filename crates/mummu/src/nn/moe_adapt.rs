//! **Re-tiering a live expert pool.** After each request the routing hits
//! are folded into a smoothed hotness (also persisted, so the next load
//! starts from it), the tier planner re-plans, and a bounded batch of moves
//! is applied by hot-swapping pool slots. A move set is taken only when its
//! predicted gain clears [`ExpertPool::worth_retier`]'s hysteresis, so noise
//! in the hits never makes experts ping-pong between devices.
//!
//! Library-side so every server (and every pooled model) shares one loop;
//! the caller supplies only how to load one expert at a tier.

use std::sync::Arc;

use super::{ExpertExec, ExpertPool};
use crate::tier::{ExpertCost, Tier, TierDevice, TierPlan};

/// EMA weight of one request's hits in the smoothed hotness.
pub const HOTNESS_ALPHA: f64 = 0.3;

/// Moves applied per pass; the rest wait for the following passes.
pub const MAX_MOVES: usize = 16;

/// The planner state a live pool is re-tiered against.
#[derive(Debug, Clone)]
pub struct Retier {
    pub devices: Vec<TierDevice>,
    pub costs: Vec<ExpertCost>,
    /// Smoothed hotness, one per expert (flat, layer-major).
    pub hotness: Vec<f64>,
    /// The plan the pool currently holds.
    pub plan: TierPlan,
    /// Persistence id for the raw hits (`None`: not persisted).
    pub id: Option<String>,
}

/// One pass's moves: `(flat expert, new tier)`, plus how many the bound
/// left pending.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Moves {
    pub moves: Vec<(usize, Tier)>,
    pub pending: usize,
}

/// Persisted hotness for `id` as planner input (normalized to sum 1), when
/// it has `n` entries.
#[must_use]
pub fn saved_hotness(id: &str, n: usize) -> Option<Vec<f64>> {
    let v: Vec<u64> = crate::persist::read(&format!("hotness-{id}"))
        .and_then(|j| serde_json::from_str(&j).ok())
        .filter(|v: &Vec<u64>| v.len() == n)?;
    let total: u64 = v.iter().sum();
    (total > 0).then(|| v.iter().map(|&h| h as f64 / total as f64).collect())
}

/// Predicted per-token cost of `tier` for an expert of `hotness`: its bytes
/// at that level over the device's speed rank (bytes streamed per step,
/// discounted by how fast the device streams them).
fn cost(devices: &[TierDevice], c: &ExpertCost, hotness: f64, tier: Tier) -> f64 {
    let bytes = c.bytes.get(&tier.precision).copied().unwrap_or(0) as f64;
    let speed = devices.get(tier.device).map_or(1, |d| d.speed.max(1));
    hotness * bytes / f64::from(speed)
}

impl Retier {
    /// Fold `hits` in, re-plan, and return the moves worth making (`None`:
    /// nothing moves, or the gain does not clear the hysteresis). The moves
    /// are recorded on `self.plan`; apply them with [`apply_moves`].
    ///
    /// # Errors
    /// The planner fails (no devices, an expert fits nowhere).
    pub fn plan_moves(&mut self, hits: &[u64]) -> Result<Option<Moves>, String> {
        if let Some(id) = &self.id {
            let _ = ExpertPool::persist_hits(id, hits);
        }
        crate::tier::smooth_hotness(&mut self.hotness, hits, HOTNESS_ALPHA);
        let next = crate::tier::plan_tiers(&self.devices, &self.costs, &self.hotness)?;
        let mut moves = self.plan.diff(&next);
        if moves.is_empty() {
            return Ok(None);
        }
        // Hysteresis over the experts that would move: their summed cost
        // now against after the move.
        let h = |i: usize| self.hotness.get(i).copied().unwrap_or(0.0);
        let (now, after) = moves.iter().fold((0.0, 0.0), |(a, b), &(i, t)| {
            let c = &self.costs[i];
            (
                a + cost(&self.devices, c, h(i), self.plan.tiers[i]),
                b + cost(&self.devices, c, h(i), t),
            )
        });
        if !ExpertPool::worth_retier(now, after) {
            return Ok(None);
        }
        let pending = moves.len().saturating_sub(MAX_MOVES);
        moves.truncate(MAX_MOVES);
        for &(i, t) in &moves {
            self.plan.tiers[i] = t;
        }
        Ok(Some(Moves { moves, pending }))
    }
}

/// Apply `moves` to `pool` (flat ids over `experts_per_layer`): `load`
/// builds each expert at its new tier, the slot is swapped atomically and
/// the old executor dropped. Returns how many moved.
///
/// # Errors
/// `load` fails (the moves before it stay applied).
pub fn apply_moves(
    pool: &ExpertPool,
    experts_per_layer: usize,
    moves: &[(usize, Tier)],
    load: &mut dyn FnMut(usize, usize, Tier) -> Result<Arc<dyn ExpertExec>, String>,
) -> Result<usize, String> {
    let epl = experts_per_layer.max(1);
    for (n, &(flat, tier)) in moves.iter().enumerate() {
        let (layer, index) = (flat / epl, flat % epl);
        let next = load(layer, index, tier).map_err(|e| format!("after {n} moves: {e}"))?;
        drop(pool.swap(layer, index, next));
    }
    Ok(moves.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tier::{DeviceClass, Precision};
    use std::collections::BTreeMap;

    fn dev(speed: u32, budget: u64) -> TierDevice {
        TierDevice {
            name: format!("d{speed}"),
            class: DeviceClass::Cpu,
            ladder: vec![Precision::Q8],
            preload_units: 0,
            budget_bytes: budget,
            speed,
        }
    }

    fn setup() -> Retier {
        let devices = vec![dev(10, 100), dev(1, 1_000)];
        let costs: Vec<ExpertCost> = (0..4)
            .map(|_| ExpertCost { bytes: BTreeMap::from([(Precision::Q8, 100)]) })
            .collect();
        let hotness = vec![1.0, 0.0, 0.0, 0.0];
        let plan = crate::tier::plan_tiers(&devices, &costs, &hotness).unwrap();
        Retier { devices, costs, hotness, plan, id: None }
    }

    #[test]
    fn a_big_shift_moves_and_a_small_one_does_not() {
        let mut r = setup();
        assert_eq!(r.plan.tiers[0].device, 0, "the hot expert starts fast");
        // Noise: nothing worth moving.
        assert!(r.plan_moves(&[10, 1, 1, 1]).unwrap().is_none());
        // Expert 3 becomes the hot one, strongly, over a few requests.
        let mut moved = None;
        for _ in 0..8 {
            if let Some(m) = r.plan_moves(&[0, 0, 0, 100]).unwrap() {
                moved = Some(m);
                break;
            }
        }
        let m = moved.expect("a decisive shift re-tiers");
        assert!(m.moves.iter().any(|&(i, t)| i == 3 && t.device == 0), "{m:?}");
        assert_eq!(r.plan.tiers[3].device, 0);
    }

    #[test]
    fn apply_moves_swaps_slots() {
        struct Fake(Tier);
        impl ExpertExec for Fake {
            fn tier(&self) -> Tier {
                self.0
            }
            fn resident_bytes(&self) -> u64 {
                0
            }
            fn run(&self, _x: &[f32], _r: usize, _h: usize) -> Vec<f32> {
                Vec::new()
            }
        }
        let t0 = Tier { device: 1, precision: Precision::Q8 };
        let t1 = Tier { device: 0, precision: Precision::Q8 };
        let pool = ExpertPool::new(vec![
            (0..2).map(|_| Arc::new(Fake(t0)) as Arc<dyn ExpertExec>).collect(),
            (0..2).map(|_| Arc::new(Fake(t0)) as Arc<dyn ExpertExec>).collect(),
        ]);
        let n = apply_moves(&pool, 2, &[(3, t1)], &mut |_, _, t| Ok(Arc::new(Fake(t)))).unwrap();
        assert_eq!(n, 1);
        assert_eq!(pool.get(1, 1).tier(), t1);
        assert_eq!(pool.get(0, 0).tier(), t0);
    }
}
