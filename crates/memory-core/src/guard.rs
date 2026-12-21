// Purpose: Enterprise Write Guard and Read Guard wrappers delegating to `geometerdb-core::guard`
//          with `EnterprisePoisonScreener` and Geometer Memory's extended `GuardCode` variants.
// Architectural layer: crates/memory-core (pure deterministic kernel).

use geometerdb_core::guard::{
    self as core_guard, GuardCode as CoreGuardCode, ReadDisposition as CoreReadDisposition,
    WriteDecision as CoreWriteDecision,
};
use serde::{Deserialize, Serialize};

use crate::authority::ProtectedNamespaces;
use crate::epistemic::MemoryBlockSpec;
use crate::poison::EnterprisePoisonScreener;

pub use geometerdb_core::guard::{ReadCandidate, ReadCandidateRef, ReadGuardRequest, WriteRequest};

/// Machine-readable deterministic Guard decision codes (ADR 0003, ADR 0006, ADR 0007).
///
/// Extends [`geometerdb_core::guard::GuardCode`] with Geometer Memory's three enterprise
/// privacy-mode refusal codes while preserving exact snake_case wire JSON compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardCode {
    Allowed,
    AuthorityInsufficient,
    NamespaceWriteForbidden,
    TaxonomyMutationQuarantined,
    ContradictionQuarantined,
    InjectionPatternRefused,
    SecretRefused,
    ProvenanceIncomplete,
    BlockReadOnly,
    BranchAccessDenied,
    SubjectScopeDenied,
    SensitivityDenied,
    ExpiredOrSuperseded,
    ErasedSubject,
    VaultCiphertextRequired,
    PrivacyModeImmutable,
    SealedAttestationFailed,
}

impl From<CoreGuardCode> for GuardCode {
    fn from(code: CoreGuardCode) -> Self {
        match code {
            CoreGuardCode::Allowed => Self::Allowed,
            CoreGuardCode::AuthorityInsufficient => Self::AuthorityInsufficient,
            CoreGuardCode::NamespaceWriteForbidden => Self::NamespaceWriteForbidden,
            CoreGuardCode::TaxonomyMutationQuarantined => Self::TaxonomyMutationQuarantined,
            CoreGuardCode::ContradictionQuarantined => Self::ContradictionQuarantined,
            CoreGuardCode::InjectionPatternRefused => Self::InjectionPatternRefused,
            CoreGuardCode::SecretRefused => Self::SecretRefused,
            CoreGuardCode::ProvenanceIncomplete => Self::ProvenanceIncomplete,
            CoreGuardCode::BlockReadOnly => Self::BlockReadOnly,
            CoreGuardCode::BranchAccessDenied => Self::BranchAccessDenied,
            CoreGuardCode::SubjectScopeDenied => Self::SubjectScopeDenied,
            CoreGuardCode::SensitivityDenied => Self::SensitivityDenied,
            CoreGuardCode::ExpiredOrSuperseded => Self::ExpiredOrSuperseded,
            CoreGuardCode::ErasedSubject => Self::ErasedSubject,
        }
    }
}

/// Deterministic three-way outcome of the Write Guard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum WriteDecision {
    Allow,
    Quarantine { code: GuardCode, reason: String },
    Refuse { code: GuardCode, reason: String },
}

impl From<CoreWriteDecision> for WriteDecision {
    fn from(d: CoreWriteDecision) -> Self {
        match d {
            CoreWriteDecision::Allow => Self::Allow,
            CoreWriteDecision::Quarantine { code, reason } => Self::Quarantine {
                code: code.into(),
                reason,
            },
            CoreWriteDecision::Refuse { code, reason } => Self::Refuse {
                code: code.into(),
                reason,
            },
        }
    }
}

/// Evaluate a candidate write against all deterministic Write Guard invariants (ADR 0003 & ADR 0006)
/// using Geometer Memory's [`EnterprisePoisonScreener`].
pub fn evaluate_write(
    req: &WriteRequest,
    protected_ns: &ProtectedNamespaces,
    block_specs: &[MemoryBlockSpec],
) -> WriteDecision {
    core_guard::evaluate_write_with_screener(
        req,
        protected_ns,
        block_specs,
        &EnterprisePoisonScreener,
    )
    .into()
}

/// Three-way Read Guard filtering outcome.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "disposition", rename_all = "snake_case")]
pub enum ReadDisposition {
    /// Fact satisfies all ACL, temporal, erasure, plane, and minimum-authority gates.
    AllowVerified,
    /// Fact passed ACL, temporal, and erasure gates, and is segregated into `unverified_proposals`.
    AllowUnverifiedProposal,
    /// Fact is excluded completely and must never enter PPR or response payloads.
    Exclude { code: GuardCode, reason: String },
}

impl From<CoreReadDisposition> for ReadDisposition {
    fn from(d: CoreReadDisposition) -> Self {
        match d {
            CoreReadDisposition::AllowVerified => Self::AllowVerified,
            CoreReadDisposition::AllowUnverifiedProposal => Self::AllowUnverifiedProposal,
            CoreReadDisposition::Exclude { code, reason } => Self::Exclude {
                code: code.into(),
                reason,
            },
        }
    }
}

/// Pure deterministic Read Guard filter delegating to [`geometerdb_core::guard::filter_read_candidate`].
pub fn filter_read_candidate(req: &ReadGuardRequest, cand: &ReadCandidate) -> ReadDisposition {
    core_guard::filter_read_candidate(req, cand).into()
}

/// Zero-allocation borrowed Read Guard filter delegating to [`geometerdb_core::guard::filter_read_candidate_ref`].
pub fn filter_read_candidate_ref(
    req: &ReadGuardRequest,
    cand: &ReadCandidateRef<'_>,
) -> ReadDisposition {
    core_guard::filter_read_candidate_ref(req, cand).into()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use serde_json::json;

    use super::*;
    use crate::acl::{BranchGrant, GrantEffect, PrincipalContext, PrincipalGrant, Role, Sensitivity};
    use crate::authority::AuthorityTier;
    use crate::bitemporal::{BitemporalWindow, TemporalQuery, INFINITY_TS};
    use crate::epistemic::{default_enterprise_block_specs, EpistemicPlane};
    use crate::taxonomy::PrefixCode;

    fn agent_context() -> PrincipalContext {
        PrincipalContext::single(PrincipalGrant {
            principal_id: "agent_1".into(),
            tenant_id: "t1".into(),
            roles: vec![Role::AgentRuntime, Role::Extractor],
            branch_grants: vec![BranchGrant {
                rule_id: "r_root".into(),
                prefix: PrefixCode::root(),
                branch_label: "Org".into(),
                effect: GrantEffect::Allow,
                max_sensitivity: Sensitivity::Confidential,
                operations: vec![],
            }],
            allowed_planes: vec![
                EpistemicPlane::World,
                EpistemicPlane::Experience,
                EpistemicPlane::Observation,
                EpistemicPlane::Opinion,
            ],
            allowed_blocks: vec!["active_policy".into(), "working_notes".into()],
            max_sensitivity: Sensitivity::Confidential,
            subject_scope: None,
        })
    }

    #[test]
    fn enterprise_guard_delegates_and_enforces_enterprise_poison_rules() {
        let ns = ProtectedNamespaces::default_enterprise();
        let blocks = default_enterprise_block_specs();
        let ctx = agent_context();

        let base = WriteRequest {
            principal: ctx,
            plane: EpistemicPlane::Opinion,
            authority: AuthorityTier::UserClaim,
            entity_id: "ent_1".into(),
            predicate: "note".into(),
            value: json!("Customer requested invoice PDF copy."),
            branch_prefix: Some(PrefixCode::root()),
            sensitivity: Sensitivity::Internal,
            subject_id: None,
            episode_sha256: None,
            span: None,
            extractor_id: None,
            is_taxonomy_edge: false,
            target_block: Some("working_notes".into()),
            existing_active_world_value: None,
        };
        assert_eq!(evaluate_write(&base, &ns, &blocks), WriteDecision::Allow);

        // Enterprise PCI PAN screening works via evaluate_write_with_screener
        let pan_req = WriteRequest {
            value: json!("card 4111-1111-1111-1111"),
            ..base.clone()
        };
        assert!(matches!(
            evaluate_write(&pan_req, &ns, &blocks),
            WriteDecision::Refuse {
                code: GuardCode::SecretRefused,
                ..
            }
        ));

        // Baseline NUL-byte control-char screening is preserved
        let nul_req = WriteRequest {
            value: json!("bad\0value"),
            ..base
        };
        assert!(matches!(
            evaluate_write(&nul_req, &ns, &blocks),
            WriteDecision::Refuse {
                code: GuardCode::InjectionPatternRefused,
                ..
            }
        ));

        // Enterprise GuardCode wire JSON compatibility
        assert_eq!(
            serde_json::to_string(&GuardCode::VaultCiphertextRequired).unwrap(),
            "\"vault_ciphertext_required\""
        );
        assert_eq!(
            serde_json::to_string(&GuardCode::PrivacyModeImmutable).unwrap(),
            "\"privacy_mode_immutable\""
        );
        assert_eq!(
            serde_json::to_string(&GuardCode::SealedAttestationFailed).unwrap(),
            "\"sealed_attestation_failed\""
        );
    }

    #[test]
    fn read_guard_wrapper_and_ref_match() {
        let mut erased = BTreeSet::new();
        erased.insert("user_881".to_string());
        let req = ReadGuardRequest {
            principal: agent_context(),
            query_time: TemporalQuery {
                as_of: 500,
                recorded_as_of: None,
            },
            allowed_planes: vec![EpistemicPlane::World],
            min_authority: AuthorityTier::HumanApproved,
            include_unverified_proposals: true,
            erased_subjects: erased,
        };
        let cand = ReadCandidate {
            fact_id: "f1".into(),
            tenant_id: "t1".into(),
            plane: EpistemicPlane::World,
            authority: AuthorityTier::Supplied,
            branch_prefix: Some(PrefixCode::root()),
            sensitivity: Sensitivity::Internal,
            subject_id: Some("user_100".into()),
            window: BitemporalWindow::active(100, INFINITY_TS, 100),
        };
        assert_eq!(
            filter_read_candidate(&req, &cand),
            ReadDisposition::AllowVerified
        );
        assert_eq!(
            filter_read_candidate_ref(&req, &cand.as_ref()),
            ReadDisposition::AllowVerified
        );
    }
}
