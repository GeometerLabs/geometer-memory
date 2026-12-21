// Purpose: Binary CSR serialization/deserialization (`RLNG` v1 section format) for `RlngGraph`.
// Architectural layer: crates/memory-index (pure-Rust binary codec for Segment Section 3).
// Provenance: Ported from `semantic/index/crates/geometer-index/src/rlng/codec.rs` on 2026-12-07.
// Modifications: Adopted `thiserror::Error` on `DecodeError` and added neighbor-index bounds
//                validation while keeping exact binary layout (`RLNG` magic `0x524C4E47`, v1).

//! Binary `RLNG` v1 CSR codec for Section 3 (`KIND_HNSW`) of `GMSG` segments.
//!
//! Layout (all little-endian):
//! - Header (20 bytes): `magic: u32 (0x524C_4E47)`, `version: u32 (1)`, `n: u32`, `m: u32`,
//!   `num_layers: u32`.
//! - `n` per-node level bytes (`u8`).
//! - `num_layers * n` adjacency lists (`u16` neighbor count followed by `count` `u32` local indices).

use thiserror::Error;

use super::graph::RlngGraph;

/// Little-endian magic bytes (`"RLNG"`).
pub const RLNG_MAGIC: u32 = 0x524C_4E47;

/// Supported RLNG binary codec format version.
pub const RLNG_CODEC_VERSION: u32 = 1;

/// Errors returned when decoding an `RLNG` v1 section byte slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum DecodeError {
    #[error("RLNG section too short")]
    TooShort,
    #[error("RLNG section bad magic")]
    BadMagic,
    #[error("RLNG codec version {0} unsupported")]
    UnsupportedVersion(u32),
    #[error("RLNG section truncated mid-record")]
    Truncated,
    #[error("RLNG neighbor index {0} out of bounds for n={1}")]
    NeighborOutOfBounds(u32, usize),
}

fn push_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}

fn push_u16(b: &mut Vec<u8>, v: u16) {
    b.extend_from_slice(&v.to_le_bytes());
}

/// Serialize an [`RlngGraph`] into the binary `RLNG` v1 Section-3 image.
pub fn encode(g: &RlngGraph) -> Vec<u8> {
    let n = g.n();
    let mut out = Vec::new();
    push_u32(&mut out, RLNG_MAGIC);
    push_u32(&mut out, RLNG_CODEC_VERSION);
    push_u32(&mut out, n as u32);
    push_u32(&mut out, g.m() as u32);
    push_u32(&mut out, g.num_layers() as u32);
    for i in 0..n {
        out.push(g.node_level(i));
    }
    for layer in 0..g.num_layers() {
        for node in 0..n as u32 {
            let neighbors = g.neighbors(layer, node);
            push_u16(&mut out, neighbors.len() as u16);
            for &nb in neighbors {
                push_u32(&mut out, nb);
            }
        }
    }
    out
}

/// Parse an [`RlngGraph`] from its binary `RLNG` v1 Section-3 byte image.
pub fn decode(bytes: &[u8]) -> Result<RlngGraph, DecodeError> {
    const HEADER_LEN: usize = 4 * 5;
    if bytes.len() < HEADER_LEN {
        return Err(DecodeError::TooShort);
    }
    let rd_u32 = |o: usize| -> Result<u32, DecodeError> {
        bytes
            .get(o..o + 4)
            .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
            .ok_or(DecodeError::Truncated)
    };

    if rd_u32(0)? != RLNG_MAGIC {
        return Err(DecodeError::BadMagic);
    }
    let version = rd_u32(4)?;
    if version != RLNG_CODEC_VERSION {
        return Err(DecodeError::UnsupportedVersion(version));
    }
    let n = rd_u32(8)? as usize;
    let m = rd_u32(12)? as usize;
    let num_layers = rd_u32(16)? as usize;
    if num_layers == 0 {
        return Err(DecodeError::Truncated);
    }

    let mut off = HEADER_LEN;
    let node_levels: Vec<u8> = bytes
        .get(off..off + n)
        .ok_or(DecodeError::Truncated)?
        .to_vec();
    off += n;

    let mut adjacency: Vec<Vec<Vec<u32>>> = Vec::with_capacity(num_layers.max(1));
    for _ in 0..num_layers {
        let mut layer_adj: Vec<Vec<u32>> = Vec::with_capacity(n);
        for _ in 0..n {
            let count = bytes
                .get(off..off + 2)
                .map(|s| u16::from_le_bytes(s.try_into().unwrap()))
                .ok_or(DecodeError::Truncated)? as usize;
            off += 2;
            let mut nbs = Vec::with_capacity(count);
            for _ in 0..count {
                let v = bytes
                    .get(off..off + 4)
                    .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
                    .ok_or(DecodeError::Truncated)?;
                off += 4;
                if (v as usize) >= n {
                    return Err(DecodeError::NeighborOutOfBounds(v, n));
                }
                nbs.push(v);
            }
            layer_adj.push(nbs);
        }
        adjacency.push(layer_adj);
    }

    Ok(RlngGraph::from_parts(
        n,
        m,
        num_layers,
        node_levels,
        adjacency,
    ))
}

#[cfg(test)]
mod tests {
    use super::super::graph::{build_rlng_segment, BuildParams};
    use super::super::layers::LayerAssignment;
    use super::*;

    #[test]
    fn round_trips_a_built_graph() {
        let codes: Vec<u64> = vec![0b000, 0b001, 0b011, 0b111, 0b110, 0b100];
        let depth: Vec<f32> = vec![-0.1, -0.2, -1.0, -1.5, -1.2, -0.9];
        let params = BuildParams {
            m: 4,
            ef_construction: 16,
            assignment: LayerAssignment::RadialBand,
            branching_bins: 3,
        };
        let g = build_rlng_segment(&codes, &depth, &params);

        let bytes = encode(&g);
        let g2 = decode(&bytes).expect("decode must succeed");

        assert_eq!(g2, g);
    }

    #[test]
    fn decode_rejects_bad_magic_short_version_and_truncated_input() {
        assert_eq!(decode(&[]).unwrap_err(), DecodeError::TooShort);
        assert_eq!(decode(&[0u8; 20]).unwrap_err(), DecodeError::BadMagic);

        let mut bad_ver = Vec::new();
        push_u32(&mut bad_ver, RLNG_MAGIC);
        push_u32(&mut bad_ver, 99);
        push_u32(&mut bad_ver, 0);
        push_u32(&mut bad_ver, 16);
        push_u32(&mut bad_ver, 1);
        assert_eq!(
            decode(&bad_ver).unwrap_err(),
            DecodeError::UnsupportedVersion(99)
        );

        let g = build_rlng_segment(&[1, 2, 3], &[-0.1, -0.5, -1.0], &BuildParams::default());
        let bytes = encode(&g);
        assert_eq!(
            decode(&bytes[..bytes.len() - 1]).unwrap_err(),
            DecodeError::Truncated
        );
    }

    #[test]
    fn round_trips_the_empty_graph() {
        let g = build_rlng_segment(&[], &[], &BuildParams::default());
        let bytes = encode(&g);
        let g2 = decode(&bytes).unwrap();
        assert_eq!(g2.n(), 0);
        assert_eq!(g2.num_layers(), 1);
    }
}
