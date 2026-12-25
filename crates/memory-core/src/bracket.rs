// Purpose: Phenomenological bracketing and outlier-preserving episode partitioning across
//          `EpistemicPlane::Observation`, `EpistemicPlane::Opinion`, and `Quarantine`.
// Architectural layer: crates/memory-core (pure deterministic kernel; zero I/O, clocks, or RNG).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::authority::AuthorityTier;
use crate::epistemic::EpistemicPlane;

/// Directional stance of a lived episode on a specific workflow or interface topic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpisodePolarity {
    Friction,
    Smooth,
    Mixed,
    Neutral,
}

/// Concrete lived-experience friction markers detected deterministically in verbatim text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrictionSignal {
    /// Pauses, self-corrections, or uncertainty markers ("...", "uh", "not sure if").
    Hesitation,
    /// Off-system coping mechanisms ("sticky note", "side spreadsheet", "wrote it down").
    Workaround,
    /// Habituation or muted alerts ("taped over", "keeps buzzing", "clicked through").
    AlarmFatigue,
    /// Breakdown between mental model and system action ("thought it would", "did not expect").
    ExpectationMismatch,
    /// Operator forced to bypass automation ("manual override", "turned it off", "did it by hand").
    ManualOverride,
}

/// Input segment representing one interview, clinical shadow observation, or incident turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub segment_id: String,
    pub speaker_id: String,
    pub topic_key: String,
    pub verbatim_text: String,
    /// Required digest (`sha256:...`) anchoring this segment to an audio/transcript source.
    pub provenance_digest: String,
    pub polarity: EpisodePolarity,
    /// Optional researcher or LLM theme interpretation supplied alongside the quote.
    pub proposed_interpretation: Option<String>,
    /// Target plane requested by the caller for `proposed_interpretation` (if any).
    pub requested_interpretation_plane: Option<EpistemicPlane>,
    /// Authority tier of the caller submitting the segment.
    pub authority: AuthorityTier,
}

/// Anchored verbatim meaning unit admitted to `EpistemicPlane::Observation`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BracketedObservation {
    pub segment_id: String,
    pub speaker_id: String,
    pub topic_key: String,
    pub verbatim_text: String,
    pub provenance_digest: String,
    pub polarity: EpisodePolarity,
    pub friction_signals: Vec<FrictionSignal>,
    pub plane: EpistemicPlane,
    pub authority: AuthorityTier,
}

/// Interpretive theme or causal hypothesis isolated in `EpistemicPlane::Opinion`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BracketedOpinion {
    pub source_segment_id: String,
    pub topic_key: String,
    pub hypothesis_text: String,
    pub anchored_to_digest: String,
    pub plane: EpistemicPlane,
    pub authority: AuthorityTier,
}

/// Non-averaged minority friction episode explicitly preserved against majority consensus collapse.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreservedOutlier {
    pub topic_key: String,
    pub segment_id: String,
    pub speaker_id: String,
    pub verbatim_text: String,
    pub provenance_digest: String,
    pub friction_signals: Vec<FrictionSignal>,
    pub minority_friction_count: usize,
    pub majority_non_friction_count: usize,
}

/// Reason an unanchored, over-promoted, or consensus-flattening item was held or refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BracketingHoldCode {
    MissingProvenanceRefused,
    EmptyVerbatimRefused,
    PrematureGeneralizationQuarantined,
    ContradictoryTopicQuarantined,
}

/// Quarantined or refused item produced during phenomenological bracketing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BracketingHold {
    pub segment_id: String,
    pub topic_key: String,
    pub code: BracketingHoldCode,
    pub reason: String,
}

/// Strictly raw counts summarizing a bracketing batch ("count, never grade").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BracketingCounts {
    pub total_segments: usize,
    pub observation_units: usize,
    pub bracketed_opinions: usize,
    pub preserved_outliers: usize,
    pub quarantined_items: usize,
    pub refused_items: usize,
}

/// Complete deterministic result of running phenomenological bracketing over a transcript batch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BracketingReport {
    pub observations: Vec<BracketedObservation>,
    pub opinions: Vec<BracketedOpinion>,
    pub outliers: Vec<PreservedOutlier>,
    pub holds: Vec<BracketingHold>,
    pub counts: BracketingCounts,
}

/// Detect lived-friction markers deterministically from verbatim speaker text.
pub fn detect_friction_signals(verbatim: &str) -> Vec<FrictionSignal> {
    let lower = verbatim.to_ascii_lowercase();
    let mut signals = Vec::new();

    const HESITATION_PATTERNS: &[&str] = &[
        "...",
        " uh ",
        " um ",
        "not sure if",
        "hesitated",
        "paused before",
        "afraid to press",
    ];
    const WORKAROUND_PATTERNS: &[&str] = &[
        "sticky note",
        "spreadsheet",
        "on paper",
        "wrote it down",
        "workaround",
        "copy and paste",
        "kept a second",
    ];
    const FATIGUE_PATTERNS: &[&str] = &[
        "taped over",
        "keeps buzzing",
        "too many alerts",
        "clicked through",
        "stopped reading",
        "rubber-stamp",
        "muted the",
    ];
    const MISMATCH_PATTERNS: &[&str] = &[
        "thought it would",
        "did not expect",
        "didn't expect",
        "assumed it checked",
        "surprised when",
        "looked right but",
    ];
    const OVERRIDE_PATTERNS: &[&str] = &[
        "manual override",
        "turned it off",
        "unplugged",
        "did it by hand",
        "bypassed",
        "took over manually",
    ];

    if HESITATION_PATTERNS.iter().any(|p| lower.contains(p)) {
        signals.push(FrictionSignal::Hesitation);
    }
    if WORKAROUND_PATTERNS.iter().any(|p| lower.contains(p)) {
        signals.push(FrictionSignal::Workaround);
    }
    if FATIGUE_PATTERNS.iter().any(|p| lower.contains(p)) {
        signals.push(FrictionSignal::AlarmFatigue);
    }
    if MISMATCH_PATTERNS.iter().any(|p| lower.contains(p)) {
        signals.push(FrictionSignal::ExpectationMismatch);
    }
    if OVERRIDE_PATTERNS.iter().any(|p| lower.contains(p)) {
        signals.push(FrictionSignal::ManualOverride);
    }

    signals
}

fn has_valid_provenance_digest(digest: &str) -> bool {
    let trimmed = digest.trim();
    trimmed.starts_with("sha256:") && trimmed.len() > "sha256:".len() + 7
}

fn looks_like_blanket_generalization(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    const BLANKET_PREFIXES: &[&str] = &[
        "all users ",
        "everyone ",
        "nobody ",
        "clinicians always ",
        "operators never ",
        "consensus is ",
    ];
    BLANKET_PREFIXES.iter().any(|p| lower.contains(p))
}

/// Partition raw interview or workflow observation segments into `Observation` vs. `Opinion`,
/// quarantining unapproved promotions and preserving minority friction outliers without averaging.
pub fn bracket_episodes(segments: &[TranscriptSegment]) -> BracketingReport {
    let mut observations = Vec::new();
    let mut opinions = Vec::new();
    let mut holds = Vec::new();
    let mut counts = BracketingCounts {
        total_segments: segments.len(),
        ..BracketingCounts::default()
    };

    for seg in segments {
        if seg.verbatim_text.trim().is_empty() {
            counts.refused_items += 1;
            holds.push(BracketingHold {
                segment_id: seg.segment_id.clone(),
                topic_key: seg.topic_key.clone(),
                code: BracketingHoldCode::EmptyVerbatimRefused,
                reason: "Verbatim lived-episode text is empty; unknown input never promotes to observation."
                    .to_string(),
            });
            continue;
        }

        if !has_valid_provenance_digest(&seg.provenance_digest) {
            counts.refused_items += 1;
            holds.push(BracketingHold {
                segment_id: seg.segment_id.clone(),
                topic_key: seg.topic_key.clone(),
                code: BracketingHoldCode::MissingProvenanceRefused,
                reason: "Missing canonical sha256 provenance digest; unanchored quotes cannot enter observation."
                    .to_string(),
            });
            continue;
        }

        let signals = detect_friction_signals(&seg.verbatim_text);
        let effective_polarity = if seg.polarity == EpisodePolarity::Neutral && !signals.is_empty()
        {
            EpisodePolarity::Friction
        } else {
            seg.polarity
        };

        let obs_authority = if seg.authority >= AuthorityTier::HumanApproved {
            seg.authority
        } else {
            AuthorityTier::DeterministicRule
        };

        observations.push(BracketedObservation {
            segment_id: seg.segment_id.clone(),
            speaker_id: seg.speaker_id.clone(),
            topic_key: seg.topic_key.clone(),
            verbatim_text: seg.verbatim_text.trim().to_string(),
            provenance_digest: seg.provenance_digest.trim().to_string(),
            polarity: effective_polarity,
            friction_signals: signals,
            plane: EpistemicPlane::Observation,
            authority: obs_authority,
        });
        counts.observation_units += 1;

        if let Some(raw_interp) = &seg.proposed_interpretation {
            let interp = raw_interp.trim();
            if !interp.is_empty() {
                let target_plane = seg
                    .requested_interpretation_plane
                    .unwrap_or(EpistemicPlane::Opinion);
                let unauthorized_promotion = matches!(
                    target_plane,
                    EpistemicPlane::World | EpistemicPlane::Observation | EpistemicPlane::Experience
                ) && seg.authority < AuthorityTier::HumanApproved;

                if unauthorized_promotion || (looks_like_blanket_generalization(interp) && seg.authority < AuthorityTier::HumanApproved) {
                    counts.quarantined_items += 1;
                    holds.push(BracketingHold {
                        segment_id: seg.segment_id.clone(),
                        topic_key: seg.topic_key.clone(),
                        code: BracketingHoldCode::PrematureGeneralizationQuarantined,
                        reason: "Interpretive generalization cannot enter world/observation or claim blanket consensus without human_approved authority; isolated in opinion and flagged for quarantine review."
                            .to_string(),
                    });
                }

                opinions.push(BracketedOpinion {
                    source_segment_id: seg.segment_id.clone(),
                    topic_key: seg.topic_key.clone(),
                    hypothesis_text: interp.to_string(),
                    anchored_to_digest: seg.provenance_digest.trim().to_string(),
                    plane: EpistemicPlane::Opinion,
                    authority: if seg.authority >= AuthorityTier::HumanApproved {
                        AuthorityTier::HumanApproved
                    } else {
                        AuthorityTier::ExtractedProposed
                    },
                });
                counts.bracketed_opinions += 1;
            }
        }
    }

    // Group observations deterministically by topic_key (BTreeMap keeps canonical sort order)
    // to preserve minority friction outliers instead of averaging them away.
    let mut by_topic: BTreeMap<String, Vec<&BracketedObservation>> = BTreeMap::new();
    for obs in &observations {
        by_topic.entry(obs.topic_key.clone()).or_default().push(obs);
    }

    let mut outliers = Vec::new();
    for (topic, group) in by_topic {
        let mut friction_group = Vec::new();
        let mut non_friction_count = 0usize;
        for obs in &group {
            if obs.polarity == EpisodePolarity::Friction || !obs.friction_signals.is_empty() {
                friction_group.push(*obs);
            } else {
                non_friction_count += 1;
            }
        }

        if !friction_group.is_empty() && non_friction_count > 0 {
            if friction_group.len() <= non_friction_count {
                for item in &friction_group {
                    outliers.push(PreservedOutlier {
                        topic_key: topic.clone(),
                        segment_id: item.segment_id.clone(),
                        speaker_id: item.speaker_id.clone(),
                        verbatim_text: item.verbatim_text.clone(),
                        provenance_digest: item.provenance_digest.clone(),
                        friction_signals: item.friction_signals.clone(),
                        minority_friction_count: friction_group.len(),
                        majority_non_friction_count: non_friction_count,
                    });
                }
            }
            holds.push(BracketingHold {
                segment_id: friction_group[0].segment_id.clone(),
                topic_key: topic,
                code: BracketingHoldCode::ContradictoryTopicQuarantined,
                reason: format!(
                    "Topic has {} non-friction observation(s) alongside {} friction observation(s); single-summary collapse is blocked until human review.",
                    non_friction_count,
                    friction_group.len()
                ),
            });
            counts.quarantined_items += 1;
        }
    }

    counts.preserved_outliers = outliers.len();

    BracketingReport {
        observations,
        opinions,
        outliers,
        holds,
        counts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_segment(
        id: &str,
        speaker: &str,
        topic: &str,
        verbatim: &str,
        polarity: EpisodePolarity,
    ) -> TranscriptSegment {
        TranscriptSegment {
            segment_id: id.to_string(),
            speaker_id: speaker.to_string(),
            topic_key: topic.to_string(),
            verbatim_text: verbatim.to_string(),
            provenance_digest: format!("sha256:0123456789abcdef_{id}"),
            polarity,
            proposed_interpretation: None,
            requested_interpretation_plane: None,
            authority: AuthorityTier::ExtractedProposed,
        }
    }

    #[test]
    fn refuses_unanchored_or_empty_segments() {
        let mut missing_digest = sample_segment(
            "seg-1",
            "nurse-01",
            "infusion.alarm",
            "We taped over the speaker during shift handover.",
            EpisodePolarity::Friction,
        );
        missing_digest.provenance_digest = String::new();

        let empty_text = sample_segment(
            "seg-2",
            "nurse-02",
            "infusion.alarm",
            "   ",
            EpisodePolarity::Neutral,
        );

        let report = bracket_episodes(&[missing_digest, empty_text]);
        assert_eq!(report.counts.total_segments, 2);
        assert_eq!(report.counts.observation_units, 0);
        assert_eq!(report.counts.refused_items, 2);
        assert_eq!(report.holds.len(), 2);
    }

    #[test]
    fn brackets_interpretations_into_opinion_and_quarantines_unapproved_promotion() {
        let mut seg = sample_segment(
            "seg-10",
            "op-4",
            "checkout.refund_hold",
            "I kept a sticky note beside my screen... not sure if the prior refund went through.",
            EpisodePolarity::Neutral,
        );
        seg.proposed_interpretation =
            Some("All users want automatic retries without a hold screen.".to_string());
        seg.requested_interpretation_plane = Some(EpistemicPlane::World);
        seg.authority = AuthorityTier::ExtractedProposed;

        let report = bracket_episodes(&[seg]);
        assert_eq!(report.counts.observation_units, 1);
        assert_eq!(report.counts.bracketed_opinions, 1);
        assert_eq!(report.counts.quarantined_items, 1);
        assert_eq!(report.observations[0].plane, EpistemicPlane::Observation);
        assert!(report.observations[0]
            .friction_signals
            .contains(&FrictionSignal::Hesitation));
        assert!(report.observations[0]
            .friction_signals
            .contains(&FrictionSignal::Workaround));
        assert_eq!(report.opinions[0].plane, EpistemicPlane::Opinion);
        assert_eq!(
            report.holds[0].code,
            BracketingHoldCode::PrematureGeneralizationQuarantined
        );
    }

    #[test]
    fn preserves_minority_friction_outliers_instead_of_averaging() {
        let segments = vec![
            sample_segment(
                "s1",
                "clinician-1",
                "pump.dosage_confirm",
                "The confirmation screen loaded quickly on day shift.",
                EpisodePolarity::Smooth,
            ),
            sample_segment(
                "s2",
                "clinician-2",
                "pump.dosage_confirm",
                "Routine prompt was clear.",
                EpisodePolarity::Smooth,
            ),
            sample_segment(
                "s3",
                "clinician-3",
                "pump.dosage_confirm",
                "No issues during morning rounds.",
                EpisodePolarity::Smooth,
            ),
            sample_segment(
                "s4",
                "clinician-4",
                "pump.dosage_confirm",
                "At 3 AM it keeps buzzing so people taped over the chime and clicked through.",
                EpisodePolarity::Friction,
            ),
        ];

        let report = bracket_episodes(&segments);
        assert_eq!(report.counts.observation_units, 4);
        assert_eq!(report.counts.preserved_outliers, 1);
        assert_eq!(report.outliers[0].segment_id, "s4");
        assert_eq!(report.outliers[0].minority_friction_count, 1);
        assert_eq!(report.outliers[0].majority_non_friction_count, 3);
        assert!(report.outliers[0]
            .friction_signals
            .contains(&FrictionSignal::AlarmFatigue));
        assert!(report
            .holds
            .iter()
            .any(|h| h.code == BracketingHoldCode::ContradictoryTopicQuarantined));
    }
}
