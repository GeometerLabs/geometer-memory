// Purpose: Pure deterministic enforcement of ADR 0007's three non-mixing privacy modes
//          (`standard-vpc`, `trust-vault`, `trust-sealed`), strict `gtv1.` envelope &
//          `gts1.`/`gtt1.` blind-index validation, and Trust Sealed hardware attestation binding.
// Architectural layer: crates/memory-core (pure deterministic kernel; zero I/O, clocks, or RNG).

use std::fmt;
use std::str::FromStr;

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::guard::GuardCode;

/// Exact ADR 0007 receipt note required on every `trust-vault` receipt.
pub const TRUST_VAULT_RECEIPT_NOTE: &str = "client-encrypted (gtv1); server verified structure, authority, window and receipt chain only; plaintext not inspected on server";

/// Wire prefix for `@geometer/trust/vault` v1 encrypted records (`geometer-privacy/sdk/src/vault/record.ts`).
pub const GTV1_PREFIX: &str = "gtv1.";
/// Wire header version byte (`0x01`).
pub const GTV1_VERSION: u8 = 0x01;
/// Wire header record type for UTF-8 text (`0x01`).
pub const GTV1_TYPE_TEXT: u8 = 0x01;
/// Wire header record type for JSON (`0x02`).
pub const GTV1_TYPE_JSON: u8 = 0x02;
/// Fixed `gtv1` binary header size: version (1) + type (1) + kid (16) + r (32) + check (4) = 54 bytes.
pub const GTV1_HEADER_LEN: usize = 54;
/// AES-256-GCM authentication tag size in bytes.
pub const GTV1_GCM_TAG_LEN: usize = 16;
/// Minimum decoded byte length of a valid `gtv1` record (header + empty plaintext + 16-byte GCM tag).
pub const GTV1_MIN_DECODED_LEN: usize = GTV1_HEADER_LEN + GTV1_GCM_TAG_LEN;
/// Minimum total string length of a valid `gtv1.` record (`5 + ceil(70 * 4 / 3) = 99`).
pub const GTV1_MIN_STR_LEN: usize = 99;
/// Maximum total string length of a valid `gtv1.` record (`5 + ceil((54 + 524_288 + 16) * 4 / 3) = 699_149`).
pub const GTV1_MAX_STR_LEN: usize = 699_149;

/// Exact-match blind-index prefix (`geometer-privacy/sdk/src/vault/search.ts`).
pub const BLIND_INDEX_EXACT_PREFIX: &str = "gts1.";
/// Word-token blind-index prefix (`geometer-privacy/sdk/src/vault/search.ts`).
pub const BLIND_INDEX_TOKEN_PREFIX: &str = "gtt1.";
/// Decoded byte length of a `gts1.` / `gtt1.` truncated HMAC-SHA-256 blind-index token.
pub const BLIND_INDEX_DECODED_LEN: usize = 16;
/// Exact total string length of a valid `gts1.` / `gtt1.` token (`5` prefix + `22` unpadded base64url chars).
pub const BLIND_INDEX_STR_LEN: usize = 27;

/// Domain separation prefix for deterministic `SealedAttestationEvidence::binding_digest`.
pub const SEALED_BINDING_DOMAIN_PREFIX: &[u8] = b"geometer-memory-sealed-binding/1\0";

/// Three mutually exclusive, non-mixing privacy modes declared per tenant/namespace (ADR 0007).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PrivacyMode {
    /// Enterprise VPC KMS wrapping per-subject `K_subject` with full server-side search & Guards.
    #[default]
    StandardVpc,
    /// Client-side zero-knowledge encryption (`gtv1.` + `gts1.`/`gtt1.` blind indices); server never sees plaintext.
    TrustVault,
    /// Hardware-attested Confidential VM (AMD SEV-SNP / Intel TDX) with EHBP end-to-end encrypted transport.
    TrustSealed,
}

impl PrivacyMode {
    /// Canonical kebab-case identifier used in config, database metadata, and signed receipts.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::StandardVpc => "standard-vpc",
            Self::TrustVault => "trust-vault",
            Self::TrustSealed => "trust-sealed",
        }
    }

    /// Parse a canonical kebab-case privacy mode identifier.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Result<Self, PrivacyError> {
        match s {
            "standard-vpc" => Ok(Self::StandardVpc),
            "trust-vault" => Ok(Self::TrustVault),
            "trust-sealed" => Ok(Self::TrustSealed),
            other => Err(PrivacyError::UnknownPrivacyMode(other.to_string())),
        }
    }
}

impl FromStr for PrivacyMode {
    type Err = PrivacyError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_str(s)
    }
}

impl fmt::Display for PrivacyMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Deterministic validation errors for ADR 0007 privacy envelopes, blind indices, and TEE evidence.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PrivacyError {
    #[error("unknown privacy mode '{0}' (expected standard-vpc, trust-vault, or trust-sealed)")]
    UnknownPrivacyMode(String),
    #[error("value is not a gtv1 encrypted vault envelope")]
    NotEncryptedEnvelope,
    #[error("unsupported vault envelope version '{0}' (expected gtv1.)")]
    UnsupportedEnvelopeVersion(String),
    #[error("invalid gtv1 envelope length {len} (expected {min}..={max})")]
    InvalidEnvelopeLength {
        len: usize,
        min: usize,
        max: usize,
    },
    #[error("invalid strict unpadded base64url encoding: {0}")]
    InvalidBase64Url(String),
    #[error("truncated gtv1 envelope: decoded {decoded_len} bytes, minimum is {min_len} (54-byte header + 16-byte GCM tag)")]
    TruncatedEnvelope { decoded_len: usize, min_len: usize },
    #[error("invalid gtv1 header version byte 0x{0:02x} (expected 0x01)")]
    InvalidHeaderVersion(u8),
    #[error("invalid gtv1 record type byte 0x{0:02x} (expected 0x01 text or 0x02 json)")]
    InvalidRecordType(u8),
    #[error("invalid blind-index token: {0}")]
    InvalidBlindIndex(String),
    #[error("invalid sealed attestation evidence: {0}")]
    InvalidAttestationEvidence(String),
}

/// Parsed binary header of a validated `gtv1.` record (`geometer-privacy/sdk/src/vault/record.ts`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gtv1Header {
    /// Wire format version byte (`0x01`).
    pub version: u8,
    /// Record payload type (`0x01` = UTF-8 text, `0x02` = JSON).
    pub record_type: u8,
    /// 16-byte Vault master key identifier.
    pub kid: [u8; 16],
    /// 32-byte per-record random value used in HKDF key/nonce derivation.
    pub r: [u8; 32],
    /// 4-byte context check tag derived from HKDF.
    pub check: [u8; 4],
    /// Length in bytes of the AEAD ciphertext + 16-byte GCM tag (`decoded.len() - 54`, always >= 16).
    pub ciphertext_len: usize,
}

/// Strictly validate a `gtv1.` client-encrypted Vault envelope matching `geometer-privacy/sdk/src/vault/record.ts`.
///
/// Rejects plaintext strings/JSON, wrong format versions (`gtv2.`), padded base64, whitespace,
/// non-canonical trailing bits, invalid header/type bytes, truncated GCM tags, and oversized records.
pub fn validate_gtv1_envelope(s: &str) -> Result<Gtv1Header, PrivacyError> {
    if !s.starts_with(GTV1_PREFIX) {
        if let Some(rest) = s.strip_prefix("gtv") {
            if let Some((ver, _)) = rest.split_once('.') {
                if !ver.is_empty() && ver.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(PrivacyError::UnsupportedEnvelopeVersion(format!(
                        "gtv{ver}."
                    )));
                }
            }
        }
        return Err(PrivacyError::NotEncryptedEnvelope);
    }

    if !(GTV1_MIN_STR_LEN..=GTV1_MAX_STR_LEN).contains(&s.len()) {
        return Err(PrivacyError::InvalidEnvelopeLength {
            len: s.len(),
            min: GTV1_MIN_STR_LEN,
            max: GTV1_MAX_STR_LEN,
        });
    }

    let body = &s[GTV1_PREFIX.len()..];
    // `URL_SAFE_NO_PAD` enforces RFC 4648 §5 unpadded alphabet, rejects whitespace, rejects `=`,
    // rejects length % 4 == 1, and rejects non-zero trailing bits.
    let decoded = URL_SAFE_NO_PAD
        .decode(body)
        .map_err(|e| PrivacyError::InvalidBase64Url(e.to_string()))?;

    if decoded.len() < GTV1_MIN_DECODED_LEN {
        return Err(PrivacyError::TruncatedEnvelope {
            decoded_len: decoded.len(),
            min_len: GTV1_MIN_DECODED_LEN,
        });
    }

    let version = decoded[0];
    if version != GTV1_VERSION {
        return Err(PrivacyError::InvalidHeaderVersion(version));
    }

    let record_type = decoded[1];
    if record_type != GTV1_TYPE_TEXT && record_type != GTV1_TYPE_JSON {
        return Err(PrivacyError::InvalidRecordType(record_type));
    }

    let mut kid = [0u8; 16];
    kid.copy_from_slice(&decoded[2..18]);

    let mut r = [0u8; 32];
    r.copy_from_slice(&decoded[18..50]);

    let mut check = [0u8; 4];
    check.copy_from_slice(&decoded[50..54]);

    let ciphertext_len = decoded.len() - GTV1_HEADER_LEN;

    Ok(Gtv1Header {
        version,
        record_type,
        kid,
        r,
        check,
        ciphertext_len,
    })
}

/// Strictly validate a keyed HMAC blind-index token (`gts1.` exact or `gtt1.` word token).
///
/// Must have exact prefix `gts1.` or `gtt1.`, total length 27 (5 prefix + 22 unpadded base64url chars),
/// and decode strictly under RFC 4648 §5 (unpadded, canonical trailing bits) to exact 16 bytes.
pub fn validate_blind_index(s: &str) -> Result<(), PrivacyError> {
    let body = if let Some(rest) = s.strip_prefix(BLIND_INDEX_EXACT_PREFIX) {
        rest
    } else if let Some(rest) = s.strip_prefix(BLIND_INDEX_TOKEN_PREFIX) {
        rest
    } else {
        return Err(PrivacyError::InvalidBlindIndex(
            "must start with 'gts1.' or 'gtt1.'".to_string(),
        ));
    };

    if s.len() != BLIND_INDEX_STR_LEN {
        return Err(PrivacyError::InvalidBlindIndex(format!(
            "expected exact length {BLIND_INDEX_STR_LEN}, got {}",
            s.len()
        )));
    }

    let decoded = URL_SAFE_NO_PAD
        .decode(body)
        .map_err(|e| PrivacyError::InvalidBlindIndex(format!("invalid base64url: {e}")))?;

    if decoded.len() != BLIND_INDEX_DECODED_LEN {
        return Err(PrivacyError::InvalidBlindIndex(format!(
            "expected {BLIND_INDEX_DECODED_LEN} decoded bytes, got {}",
            decoded.len()
        )));
    }

    Ok(())
}

/// Hardware enclave attestation evidence for `trust-sealed` mode (ADR 0007, `trust/gateway/src/keys.rs`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SealedAttestationEvidence {
    /// Confidential VM hardware kind: `"sev-snp"` or `"tdx"`.
    pub tee_kind: String,
    /// 48-byte launch measurement (`sev_snp_measurement` or `tdx_mrtd`) as 96 lowercase hex chars.
    pub measurement_hex: String,
    /// 64-byte hardware `REPORT_DATA` (`SHA256(boot_key_spki)[0..32] || hpke_pubkey[32..64]`) as 128 lowercase hex chars.
    pub report_data_hex: String,
    /// 32-byte ephemeral X25519 HPKE public key as 64 lowercase hex chars.
    pub hpke_pubkey_hex: String,
    /// SHA-256 digest of the verified raw attestation evidence document as 64 lowercase hex chars.
    pub evidence_sha256: String,
}

impl SealedAttestationEvidence {
    /// Validate structural integrity and cryptographic `REPORT_DATA` -> HPKE public key binding.
    pub fn validate(&self) -> Result<(), PrivacyError> {
        if self.tee_kind != "sev-snp" && self.tee_kind != "tdx" {
            return Err(PrivacyError::InvalidAttestationEvidence(format!(
                "unsupported tee_kind '{}' (expected 'sev-snp' or 'tdx')",
                self.tee_kind
            )));
        }
        if !is_lowercase_hex(&self.measurement_hex, 96) {
            return Err(PrivacyError::InvalidAttestationEvidence(
                "measurement_hex must be 96 lowercase hex characters (48 bytes)".to_string(),
            ));
        }
        if !is_lowercase_hex(&self.report_data_hex, 128) {
            return Err(PrivacyError::InvalidAttestationEvidence(
                "report_data_hex must be 128 lowercase hex characters (64 bytes)".to_string(),
            ));
        }
        if !is_lowercase_hex(&self.hpke_pubkey_hex, 64) {
            return Err(PrivacyError::InvalidAttestationEvidence(
                "hpke_pubkey_hex must be 64 lowercase hex characters (32 bytes)".to_string(),
            ));
        }
        if !self.report_data_hex.ends_with(&self.hpke_pubkey_hex) {
            return Err(PrivacyError::InvalidAttestationEvidence(
                "report_data_hex[64..128] does not match hpke_pubkey_hex (broken enclave key binding)"
                    .to_string(),
            ));
        }
        if !is_lowercase_hex(&self.evidence_sha256, 64) {
            return Err(PrivacyError::InvalidAttestationEvidence(
                "evidence_sha256 must be 64 lowercase hex characters (32 bytes)".to_string(),
            ));
        }
        Ok(())
    }

    /// Deterministic SHA-256 hex digest binding TEE kind, measurement, HPKE session pubkey, and evidence digest:
    /// `SHA256(b"geometer-memory-sealed-binding/1\0" || tee_kind || 0 || measurement_hex || 0 || hpke_pubkey_hex || 0 || evidence_sha256)`.
    pub fn binding_digest(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(SEALED_BINDING_DOMAIN_PREFIX);
        hasher.update(self.tee_kind.as_bytes());
        hasher.update([0u8]);
        hasher.update(self.measurement_hex.as_bytes());
        hasher.update([0u8]);
        hasher.update(self.hpke_pubkey_hex.as_bytes());
        hasher.update([0u8]);
        hasher.update(self.evidence_sha256.as_bytes());
        hex::encode(hasher.finalize().as_slice())
    }
}

/// Enforce ADR 0007 namespace privacy mode immutability (zero silent downgrade or in-place mixing).
pub fn check_mode_transition(
    current: PrivacyMode,
    requested: PrivacyMode,
) -> Result<(), GuardCode> {
    if current != requested {
        return Err(GuardCode::PrivacyModeImmutable);
    }
    Ok(())
}

/// Enforce ADR 0007 privacy-mode write invariants before persistence.
///
/// - `StandardVpc`: permits plaintext structured JSON values.
/// - `TrustVault`: requires `value` to be either a strict `gtv1.` JSON string OR a single-field
///   object `{ "ciphertext": "gtv1...." }` (zero extra plaintext fields), and requires every
///   provided blind-index token to pass `validate_blind_index`. Refuses with `VaultCiphertextRequired`.
/// - `TrustSealed`: fails closed with `SealedAttestationFailed` unless `sealed_verified == true`.
pub fn check_write_privacy(
    mode: PrivacyMode,
    value: &Value,
    blind_tokens: &[String],
    sealed_verified: bool,
) -> Result<(), GuardCode> {
    match mode {
        PrivacyMode::StandardVpc => Ok(()),
        PrivacyMode::TrustVault => {
            let envelope_str = match value {
                Value::String(s) => s.as_str(),
                Value::Object(map) if map.len() == 1 => match map.get("ciphertext") {
                    Some(Value::String(s)) => s.as_str(),
                    _ => return Err(GuardCode::VaultCiphertextRequired),
                },
                _ => return Err(GuardCode::VaultCiphertextRequired),
            };

            if validate_gtv1_envelope(envelope_str).is_err() {
                return Err(GuardCode::VaultCiphertextRequired);
            }

            for token in blind_tokens {
                if validate_blind_index(token).is_err() {
                    return Err(GuardCode::VaultCiphertextRequired);
                }
            }

            Ok(())
        }
        PrivacyMode::TrustSealed => {
            if sealed_verified {
                Ok(())
            } else {
                Err(GuardCode::SealedAttestationFailed)
            }
        }
    }
}

pub(crate) fn is_lowercase_hex(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const VAULT_VECTORS_JSON: &str = include_str!("../../../vectors/vault-gtv1/vectors.json");

    #[derive(Deserialize)]
    struct VaultVectorsFile {
        spec: String,
        valid_gtv1_envelopes: Vec<ValidGtv1Vector>,
        invalid_gtv1_envelopes: Vec<InvalidGtv1Vector>,
        valid_blind_indices: Vec<BlindIndexVector>,
        invalid_blind_indices: Vec<BlindIndexVector>,
        valid_sealed_attestations: Vec<ValidSealedVector>,
    }

    #[derive(Deserialize)]
    struct ValidGtv1Vector {
        name: String,
        envelope: String,
        expected_version: u8,
        expected_record_type: u8,
        expected_kid_hex: String,
        expected_r_hex: String,
        expected_check_hex: String,
        expected_ciphertext_len: usize,
    }

    #[derive(Deserialize)]
    struct InvalidGtv1Vector {
        name: String,
        envelope: String,
        reason: String,
    }

    #[derive(Deserialize)]
    struct BlindIndexVector {
        name: String,
        token: String,
    }

    #[derive(Deserialize)]
    struct ValidSealedVector {
        name: String,
        tee_kind: String,
        measurement_hex: String,
        report_data_hex: String,
        hpke_pubkey_hex: String,
        evidence_sha256: String,
        expected_binding_digest: String,
    }

    #[test]
    fn privacy_mode_serde_display_default_and_from_str() {
        assert_eq!(PrivacyMode::default(), PrivacyMode::StandardVpc);

        let cases = [
            (PrivacyMode::StandardVpc, "standard-vpc"),
            (PrivacyMode::TrustVault, "trust-vault"),
            (PrivacyMode::TrustSealed, "trust-sealed"),
        ];

        for (mode, expected) in cases {
            assert_eq!(mode.as_str(), expected);
            assert_eq!(mode.to_string(), expected);
            assert_eq!(PrivacyMode::from_str(expected).unwrap(), mode);
            assert_eq!(expected.parse::<PrivacyMode>().unwrap(), mode);

            let serialized = serde_json::to_string(&mode).unwrap();
            assert_eq!(serialized, format!("\"{expected}\""));
            let deserialized: PrivacyMode = serde_json::from_str(&serialized).unwrap();
            assert_eq!(deserialized, mode);
        }

        assert!(PrivacyMode::from_str("standard_vpc").is_err());
        assert!(PrivacyMode::from_str("vault").is_err());
        assert!(serde_json::from_str::<PrivacyMode>("\"unknown\"").is_err());
    }

    #[test]
    fn shared_vault_gtv1_vectors_verify_deterministically() {
        let vf: VaultVectorsFile =
            serde_json::from_str(VAULT_VECTORS_JSON).expect("parse vault-gtv1 vectors.json");
        assert_eq!(vf.spec, "vault-gtv1/v1");
        assert!(!vf.valid_gtv1_envelopes.is_empty());
        assert!(!vf.invalid_gtv1_envelopes.is_empty());
        assert!(!vf.valid_blind_indices.is_empty());
        assert!(!vf.invalid_blind_indices.is_empty());
        assert!(!vf.valid_sealed_attestations.is_empty());

        for v in &vf.valid_gtv1_envelopes {
            let hdr = validate_gtv1_envelope(&v.envelope)
                .unwrap_or_else(|e| panic!("valid gtv1 '{}' failed: {e}", v.name));
            assert_eq!(hdr.version, v.expected_version, "vector {}", v.name);
            assert_eq!(hdr.record_type, v.expected_record_type, "vector {}", v.name);
            assert_eq!(hex::encode(hdr.kid), v.expected_kid_hex, "vector {}", v.name);
            assert_eq!(hex::encode(hdr.r), v.expected_r_hex, "vector {}", v.name);
            assert_eq!(
                hex::encode(hdr.check),
                v.expected_check_hex,
                "vector {}",
                v.name
            );
            assert_eq!(
                hdr.ciphertext_len, v.expected_ciphertext_len,
                "vector {}",
                v.name
            );
        }

        for v in &vf.invalid_gtv1_envelopes {
            assert!(
                validate_gtv1_envelope(&v.envelope).is_err(),
                "expected invalid gtv1 '{}' ({}) to fail",
                v.name,
                v.reason
            );
        }

        for v in &vf.valid_blind_indices {
            validate_blind_index(&v.token)
                .unwrap_or_else(|e| panic!("valid blind index '{}' failed: {e}", v.name));
        }

        for v in &vf.invalid_blind_indices {
            assert!(
                validate_blind_index(&v.token).is_err(),
                "expected invalid blind index '{}' to fail",
                v.name
            );
        }

        for v in &vf.valid_sealed_attestations {
            let ev = SealedAttestationEvidence {
                tee_kind: v.tee_kind.clone(),
                measurement_hex: v.measurement_hex.clone(),
                report_data_hex: v.report_data_hex.clone(),
                hpke_pubkey_hex: v.hpke_pubkey_hex.clone(),
                evidence_sha256: v.evidence_sha256.clone(),
            };
            ev.validate()
                .unwrap_or_else(|e| panic!("valid sealed evidence '{}' failed: {e}", v.name));
            assert_eq!(
                ev.binding_digest(),
                v.expected_binding_digest,
                "vector {}",
                v.name
            );
        }
    }

    #[test]
    fn gtv1_envelope_rejects_oversized_and_standard_base64() {
        // Oversized (> 699_149)
        let oversized = format!("gtv1.{}", "A".repeat(GTV1_MAX_STR_LEN));
        assert!(matches!(
            validate_gtv1_envelope(&oversized),
            Err(PrivacyError::InvalidEnvelopeLength { .. })
        ));

        // Standard base64 chars '+' or '/' rejected
        let mut raw = vec![0x01u8, 0x01u8];
        raw.extend_from_slice(&[0xffu8; 68]);
        let std_b64 = format!(
            "gtv1.{}",
            base64::engine::general_purpose::STANDARD_NO_PAD.encode(&raw)
        );
        assert!(std_b64.contains('/') || std_b64.contains('+'));
        assert!(matches!(
            validate_gtv1_envelope(&std_b64),
            Err(PrivacyError::InvalidBase64Url(_))
        ));
    }

    #[test]
    fn sealed_attestation_rejects_broken_bindings_and_bad_hex() {
        let valid = SealedAttestationEvidence {
            tee_kind: "sev-snp".to_string(),
            measurement_hex: "ab".repeat(48),
            report_data_hex: format!("{}{}", "11".repeat(32), "22".repeat(32)),
            hpke_pubkey_hex: "22".repeat(32),
            evidence_sha256: "33".repeat(32),
        };
        assert!(valid.validate().is_ok());

        let mut bad_tee = valid.clone();
        bad_tee.tee_kind = "sgx".to_string();
        assert!(bad_tee.validate().is_err());

        let mut bad_binding = valid.clone();
        bad_binding.hpke_pubkey_hex = "44".repeat(32);
        assert!(bad_binding.validate().is_err());

        let mut uppercase_meas = valid.clone();
        uppercase_meas.measurement_hex = "AB".repeat(48);
        assert!(uppercase_meas.validate().is_err());

        let mut short_ev = valid;
        short_ev.evidence_sha256 = "33".repeat(31);
        assert!(short_ev.validate().is_err());
    }

    #[test]
    fn mode_transition_is_strictly_immutable() {
        for a in [
            PrivacyMode::StandardVpc,
            PrivacyMode::TrustVault,
            PrivacyMode::TrustSealed,
        ] {
            for b in [
                PrivacyMode::StandardVpc,
                PrivacyMode::TrustVault,
                PrivacyMode::TrustSealed,
            ] {
                if a == b {
                    assert_eq!(check_mode_transition(a, b), Ok(()));
                } else {
                    assert_eq!(
                        check_mode_transition(a, b),
                        Err(GuardCode::PrivacyModeImmutable)
                    );
                }
            }
        }
    }

    #[test]
    fn check_write_privacy_enforces_all_three_modes() {
        let vf: VaultVectorsFile = serde_json::from_str(VAULT_VECTORS_JSON).unwrap();
        let valid_env = &vf.valid_gtv1_envelopes[0].envelope;
        let valid_bi = vf.valid_blind_indices[0].token.clone();

        // StandardVpc allows plaintext
        assert_eq!(
            check_write_privacy(PrivacyMode::StandardVpc, &json!("plaintext"), &[], false),
            Ok(())
        );

        // TrustVault allows bare gtv1 string with valid blind tokens
        assert_eq!(
            check_write_privacy(
                PrivacyMode::TrustVault,
                &json!(valid_env),
                &[valid_bi.clone()],
                false
            ),
            Ok(())
        );

        // TrustVault allows single-field { "ciphertext": "gtv1...." }
        assert_eq!(
            check_write_privacy(
                PrivacyMode::TrustVault,
                &json!({ "ciphertext": valid_env }),
                &[valid_bi.clone()],
                false
            ),
            Ok(())
        );

        // TrustVault refuses extra plaintext fields alongside ciphertext
        assert_eq!(
            check_write_privacy(
                PrivacyMode::TrustVault,
                &json!({ "ciphertext": valid_env, "summary": "leaked plaintext" }),
                &[valid_bi.clone()],
                false
            ),
            Err(GuardCode::VaultCiphertextRequired)
        );

        // TrustVault refuses plaintext string
        assert_eq!(
            check_write_privacy(PrivacyMode::TrustVault, &json!("hello"), &[], false),
            Err(GuardCode::VaultCiphertextRequired)
        );

        // TrustVault refuses malformed blind token
        assert_eq!(
            check_write_privacy(
                PrivacyMode::TrustVault,
                &json!(valid_env),
                &["plaintext_token".to_string()],
                false
            ),
            Err(GuardCode::VaultCiphertextRequired)
        );

        // TrustSealed fails closed unless sealed_verified == true
        assert_eq!(
            check_write_privacy(PrivacyMode::TrustSealed, &json!("in-enclave"), &[], false),
            Err(GuardCode::SealedAttestationFailed)
        );
        assert_eq!(
            check_write_privacy(PrivacyMode::TrustSealed, &json!("in-enclave"), &[], true),
            Ok(())
        );
    }
}
