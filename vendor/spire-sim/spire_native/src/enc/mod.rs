pub mod behavior;
pub mod blake2b;
pub mod critic;
pub mod entities;
pub mod fields;
pub mod frames;
pub mod maps;
pub mod mechanisms;
pub mod operations;
pub mod programs;
pub mod representation;
pub mod rules;
pub mod turn_preview;
pub mod vocab;

use crate::enc::maps::{CachedMapCompress, CachedStaticMap};
use crate::enc::programs::{effect_tree, Effect};
use crate::enc::vocab::EncAssets;
use ahash::AHashMap;
use std::sync::Arc;

pub struct EncCache {
    pub empty_effect: Arc<Effect>,
    pub rules: AHashMap<String, Option<Arc<Effect>>>,
    pub routes: AHashMap<String, Arc<Effect>>,
    pub map_compress: AHashMap<u64, CachedMapCompress>,
    pub static_maps: AHashMap<u64, CachedStaticMap>,
    pub forecasts: AHashMap<String, Vec<Arc<Effect>>>,
}

impl EncCache {
    pub fn new(assets: &EncAssets) -> Self {
        Self {
            empty_effect: effect_tree(assets, None),
            rules: AHashMap::new(),
            routes: AHashMap::new(),
            map_compress: AHashMap::new(),
            static_maps: AHashMap::new(),
            forecasts: AHashMap::new(),
        }
    }

    pub fn clear(&mut self) {
        self.rules.clear();
        self.routes.clear();
        self.map_compress.clear();
        self.static_maps.clear();
        self.forecasts.clear();
    }
}
