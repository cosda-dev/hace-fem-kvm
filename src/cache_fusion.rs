// Cache Fusion - Combine Base KV + LoRA Delta KV

use alloc::vec::Vec;

/// Base KV Cache - Reusable across adapter changes
pub struct BaseKvCache {
    pub k_cache: Vec<f32>,
    pub v_cache: Vec<f32>,
    pub seq_len: usize,
}

/// Delta KV Cache - Dynamic part from LoRA
pub struct DeltaKvCache {
    pub k_delta: Vec<f32>,
    pub v_delta: Vec<f32>,
    pub adapter_id: String,
}

/// Cache Fusion - Runtime combination
pub struct CacheFusion {
    pub base: BaseKvCache,
    pub deltas: Vec<DeltaKvCache>,
}

impl CacheFusion {
    pub fn new(base_k: Vec<f32>, base_v: Vec<f32>) -> Self {
        Self {
            base: BaseKvCache {
                k_cache: base_k,
                v_cache: base_v,
                seq_len: 0,
            },
            deltas: Vec::new(),
        }
    }
    
    /// Add LoRA delta without invalidating base
    pub fn add_delta(&mut self, k_delta: Vec<f32>, v_delta: Vec<f32>, adapter_id: String) {
        self.deltas.push(DeltaKvCache {
            k_delta,
            v_delta,
            adapter_id,
        });
    }
    
    /// Compute effective KV = Base + Σ(Delta)
    pub fn effective_k(&self) -> Vec<f32> {
        let mut result = self.base.k_cache.clone();
        for delta in &self.deltas {
            let len = result.len().min(delta.k_delta.len());
            for i in 0..len {
                result[i] += delta.k_delta[i];
            }
        }
        result
    }
}