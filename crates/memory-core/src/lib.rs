// Purpose: Public module exports for `memory-core` — open GeometerDB kernel via `geometerdb-core`
//          plus proprietary Geometer Memory `guard`, `poison`, `privacy`, and `setup_draft`.
// Architectural layer: crates/memory-core (pure deterministic kernel; zero I/O, network, clocks, or unseeded RNG).

pub use geometerdb_core::{
    acl, action, authority, bitemporal, epistemic, incremental_snapshot, jcs, ppr, receipt,
    snapshot, task, taxonomy, verify_types,
};

pub mod bracket;
pub mod guard;
pub mod poison;
pub mod privacy;
pub mod setup_draft;
