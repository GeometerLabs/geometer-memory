// Purpose: Pure deterministic "Draft My Setup" plain-English business parser, built-in starter
//          templates, blast-radius ACL simulator, and CSV/path taxonomy compiler input parser.
// Architectural layer: crates/memory-core (pure deterministic kernel; zero I/O, network, clocks, or unseeded RNG).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::acl::{
    evaluate_acl, AclTarget, BranchGrant, GrantEffect, Operation, PrincipalContext, PrincipalGrant,
    Role, Sensitivity,
};
use crate::epistemic::EpistemicPlane;
use crate::taxonomy::{TaxonomyNodeInput, TaxonomySkeleton};

/// Plain-English onboarding request parsed deterministically without any LLM call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SetupDraftRequest {
    #[serde(default, alias = "prompt")]
    pub description: String,
    #[serde(default)]
    pub company_name: Option<String>,
    #[serde(default)]
    pub template_id: Option<String>,
}

/// Drafted ETC taxonomy branch prior to human confirmation and compilation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DraftBranch {
    pub node_uuid: String,
    pub label: String,
    pub parent_uuid: Option<String>,
    #[serde(default)]
    pub rules: BTreeMap<String, Value>,
}

impl DraftBranch {
    /// Convert this drafted branch into a [`TaxonomyNodeInput`] ready for `TaxonomySkeleton::compile`.
    pub fn to_taxonomy_input(&self) -> TaxonomyNodeInput {
        TaxonomyNodeInput {
            node_uuid: self.node_uuid.clone(),
            label: self.label.clone(),
            parent_uuid: self.parent_uuid.clone(),
            secondary_parents: Vec::new(),
            rules: self.rules.clone(),
        }
    }
}

/// Drafted ACL rule for a team/agent principal on a specific drafted branch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DraftAclRule {
    pub principal_label: String,
    pub branch_uuid: String,
    pub branch_label: String,
    pub effect: GrantEffect,
    pub max_sensitivity: Sensitivity,
    pub reason: String,
}

/// Exact simulated blast radius for one detected agent/team computed via `TaxonomySkeleton::compile`
/// and `evaluate_acl` BEFORE any database state is mutated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentBlastRadiusPreview {
    pub principal_label: String,
    pub principal_id: String,
    pub can_see: Vec<String>,
    pub blocked_from: Vec<String>,
}

/// Read-only preview returned by `draft_setup_from_plain_english`.
/// `requires_human_confirmation` is ALWAYS `true` (never auto-commits).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SetupDraftPreview {
    pub company_root: String,
    pub branches: Vec<DraftBranch>,
    pub acl_rules: Vec<DraftAclRule>,
    pub agent_previews: Vec<AgentBlastRadiusPreview>,
    pub plain_summary: Vec<String>,
    pub warnings: Vec<String>,
    pub requires_human_confirmation: bool,
}

/// Built-in starter template for one-click non-technical onboarding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StarterTemplate {
    pub id: String,
    pub name: String,
    pub description: String,
    pub company_root: String,
    pub branches: Vec<DraftBranch>,
    pub acl_rules: Vec<DraftAclRule>,
    pub example_prompt: String,
}

/// Well-known enterprise department / branch vocabulary used for deterministic recognition.
const KNOWN_BRANCHES: &[(&str, &str)] = &[
    ("customer support", "Support"),
    ("support", "Support"),
    ("helpdesk", "Support"),
    ("warehouse", "Warehouse"),
    ("fulfillment", "Warehouse"),
    ("logistics", "Warehouse"),
    ("finance", "Finance"),
    ("accounting", "Finance"),
    ("payroll", "Payroll"),
    ("pricing", "Pricing"),
    ("sales", "Sales"),
    ("hr", "HR"),
    ("human resources", "HR"),
    ("people", "HR"),
    ("legal", "Legal"),
    ("compliance", "Legal"),
    ("engineering", "Engineering"),
    ("orders", "Orders"),
    ("returns", "Returns"),
    ("refunds", "Returns"),
    ("executive", "Executive"),
    ("leadership", "Executive"),
    ("billing", "Billing"),
    ("catalog", "Catalog"),
    ("inventory", "Inventory"),
    ("operations", "Operations"),
    ("marketing", "Marketing"),
    ("product", "Product"),
    ("security", "Security"),
    ("benefits", "Benefits"),
    ("onboarding", "Onboarding"),
    ("accounts", "Accounts"),
    ("electronics", "Electronics"),
    ("apparel", "Apparel"),
    ("audio", "Audio"),
];

const SENSITIVE_BRANCHES: &[&str] = &["payroll", "executive", "hr", "legal", "finance"];

const STOP_WORDS: &[&str] = &[
    "we",
    "have",
    "our",
    "the",
    "a",
    "an",
    "and",
    "or",
    "with",
    "for",
    "from",
    "to",
    "in",
    "on",
    "of",
    "at",
    "by",
    "is",
    "are",
    "be",
    "can",
    "cannot",
    "should",
    "shouldn't",
    "shouldnt",
    "must",
    "not",
    "no",
    "all",
    "any",
    "only",
    "up",
    "max",
    "min",
    "maximum",
    "minimum",
    "limit",
    "floor",
    "above",
    "below",
    "over",
    "under",
    "team",
    "teams",
    "department",
    "departments",
    "branch",
    "branches",
    "division",
    "divisions",
    "group",
    "groups",
    "agent",
    "agents",
    "access",
    "read",
    "see",
    "view",
    "data",
    "info",
    "information",
    "files",
    "records",
    "policies",
    "policy",
    "rules",
    "rule",
    "auto-refund",
    "refund",
    "discount",
    "approval",
    "block",
    "deny",
    "hide",
    "allow",
    "restrict",
    "company",
    "org",
    "organization",
];

/// Canonical deterministic slug for a branch label or principal label.
pub fn slugify_id(prefix: &str, label: &str) -> String {
    let mut slug = String::new();
    let mut prev_sep = false;
    for ch in label.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !slug.is_empty() && !prev_sep {
            slug.push('_');
            prev_sep = true;
        }
    }
    while slug.ends_with('_') {
        slug.pop();
    }
    if slug.is_empty() {
        slug.push_str("node");
    }
    format!("{prefix}_{slug}")
}

/// Canonical principal identifier for a team/department label (e.g. `"Support"` -> `"agent_support"`).
pub fn principal_id_for_label(label: &str) -> String {
    let trimmed = label.trim();
    if trimmed.to_ascii_lowercase().starts_with("agent_") {
        trimmed.to_ascii_lowercase()
    } else {
        slugify_id("agent", trimmed)
    }
}

/// Return the 5 ready-made starter templates (`support-ops`, `sales-pricing`, `hr-policies`,
/// `ecommerce-catalog`, `billing_credits`), each with a verified compilable taxonomy tree,
/// inherited ETC rules, and explicit `Deny` protections on sensitive branches such as `Payroll`
/// and `Executive`.
pub fn builtin_starter_templates() -> Vec<StarterTemplate> {
    vec![
        StarterTemplate {
            id: "support-ops".to_string(),
            name: "Customer Support & Operations".to_string(),
            description: "Separates Support, Orders, Returns, and Warehouse from Finance and Payroll with an inherited auto-refund limit.".to_string(),
            company_root: "Company".to_string(),
            branches: vec![
                branch("branch_root", "Company", None, BTreeMap::new()),
                branch("branch_support", "Support", Some("branch_root"), rules_map(&[("escalation_sla_hours", json!(4))])),
                branch("branch_orders", "Orders", Some("branch_support"), BTreeMap::new()),
                branch(
                    "branch_returns",
                    "Returns",
                    Some("branch_orders"),
                    rules_map(&[
                        ("max_auto_refund", json!(500)),
                        ("approval_threshold", json!(2000)),
                    ]),
                ),
                branch("branch_warehouse", "Warehouse", Some("branch_root"), BTreeMap::new()),
                branch("branch_finance", "Finance", Some("branch_root"), BTreeMap::new()),
                branch("branch_payroll", "Payroll", Some("branch_finance"), BTreeMap::new()),
            ],
            acl_rules: vec![
                acl_rule("Support", "branch_support", "Support", GrantEffect::Allow, Sensitivity::Internal, "Support agent can read Support, Orders, and Returns"),
                acl_rule("Support", "branch_warehouse", "Warehouse", GrantEffect::Allow, Sensitivity::Internal, "Support agent can check Warehouse fulfillment status"),
                acl_rule("Support", "branch_finance", "Finance", GrantEffect::Deny, Sensitivity::RestrictedPii, "Explicit Deny: Support cannot see Finance"),
                acl_rule("Support", "branch_payroll", "Payroll", GrantEffect::Deny, Sensitivity::RestrictedPii, "Explicit Deny: Support cannot see Payroll"),
                acl_rule("Warehouse", "branch_warehouse", "Warehouse", GrantEffect::Allow, Sensitivity::Internal, "Warehouse agent accesses Warehouse branch"),
                acl_rule("Warehouse", "branch_finance", "Finance", GrantEffect::Deny, Sensitivity::RestrictedPii, "Explicit Deny: Warehouse cannot see Finance"),
                acl_rule("Warehouse", "branch_payroll", "Payroll", GrantEffect::Deny, Sensitivity::RestrictedPii, "Explicit Deny: Warehouse cannot see Payroll"),
                acl_rule("Finance", "branch_finance", "Finance", GrantEffect::Allow, Sensitivity::Confidential, "Finance agent accesses Finance and Payroll"),
            ],
            example_prompt: "We have Support, Warehouse, and Finance. Support shouldn't see Finance or Payroll, and max auto-refund is 500.".to_string(),
        },
        StarterTemplate {
            id: "sales-pricing".to_string(),
            name: "Sales, Pricing & Quoting".to_string(),
            description: "Grants Sales read access to Pricing and Accounts with strict max-discount caps and explicit Deny on Executive and Payroll.".to_string(),
            company_root: "Company".to_string(),
            branches: vec![
                branch("branch_root", "Company", None, BTreeMap::new()),
                branch("branch_sales", "Sales", Some("branch_root"), BTreeMap::new()),
                branch(
                    "branch_pricing",
                    "Pricing",
                    Some("branch_sales"),
                    rules_map(&[
                        ("max_discount_pct", json!(15)),
                        ("discount_floor_pct", json!(5)),
                        ("approval_threshold", json!(5000)),
                    ]),
                ),
                branch("branch_accounts", "Accounts", Some("branch_sales"), BTreeMap::new()),
                branch("branch_legal", "Legal", Some("branch_root"), BTreeMap::new()),
                branch("branch_executive", "Executive", Some("branch_root"), BTreeMap::new()),
                branch("branch_payroll", "Payroll", Some("branch_executive"), BTreeMap::new()),
            ],
            acl_rules: vec![
                acl_rule("Sales", "branch_sales", "Sales", GrantEffect::Allow, Sensitivity::Internal, "Sales agent can read Sales, Pricing, and Accounts"),
                acl_rule("Sales", "branch_executive", "Executive", GrantEffect::Deny, Sensitivity::RestrictedPii, "Explicit Deny: Sales cannot see Executive board material"),
                acl_rule("Sales", "branch_payroll", "Payroll", GrantEffect::Deny, Sensitivity::RestrictedPii, "Explicit Deny: Sales cannot see Payroll"),
                acl_rule("Legal", "branch_legal", "Legal", GrantEffect::Allow, Sensitivity::Confidential, "Legal reviews contracts and compliance"),
                acl_rule("Legal", "branch_pricing", "Pricing", GrantEffect::Allow, Sensitivity::Internal, "Legal can inspect approved Pricing rules"),
            ],
            example_prompt: "We have Sales, Pricing, Legal, and Executive. Sales can read Pricing up to 15% max discount and approval above 5000. Sales shouldn't see Executive or Payroll.".to_string(),
        },
        StarterTemplate {
            id: "hr-policies".to_string(),
            name: "HR, People & Employee Policies".to_string(),
            description: "Publishes Benefits and Onboarding handbooks while fencing Payroll and Executive compensation with explicit Deny.".to_string(),
            company_root: "Company".to_string(),
            branches: vec![
                branch("branch_root", "Company", None, BTreeMap::new()),
                branch("branch_hr", "HR", Some("branch_root"), rules_map(&[("max_pto_carryover_days", json!(15))])),
                branch("branch_benefits", "Benefits", Some("branch_hr"), BTreeMap::new()),
                branch("branch_onboarding", "Onboarding", Some("branch_hr"), BTreeMap::new()),
                branch("branch_payroll", "Payroll", Some("branch_hr"), BTreeMap::new()),
                branch("branch_executive", "Executive", Some("branch_root"), BTreeMap::new()),
            ],
            acl_rules: vec![
                acl_rule("Support", "branch_benefits", "Benefits", GrantEffect::Allow, Sensitivity::Internal, "Employee helpdesk can answer Benefits questions"),
                acl_rule("Support", "branch_onboarding", "Onboarding", GrantEffect::Allow, Sensitivity::Internal, "Employee helpdesk can answer Onboarding questions"),
                acl_rule("Support", "branch_payroll", "Payroll", GrantEffect::Deny, Sensitivity::RestrictedPii, "Explicit Deny: helpdesk cannot see Payroll"),
                acl_rule("Support", "branch_executive", "Executive", GrantEffect::Deny, Sensitivity::RestrictedPii, "Explicit Deny: helpdesk cannot see Executive"),
                acl_rule("HR", "branch_hr", "HR", GrantEffect::Allow, Sensitivity::Confidential, "HR team manages HR, Benefits, Onboarding, and Payroll"),
                acl_rule("HR", "branch_executive", "Executive", GrantEffect::Deny, Sensitivity::RestrictedPii, "Explicit Deny: HR agent cannot see Executive M&A branch"),
            ],
            example_prompt: "We have HR, Benefits, Onboarding, Payroll, and Executive. Support can read Benefits and Onboarding. Support shouldn't see Payroll or Executive.".to_string(),
        },
        StarterTemplate {
            id: "ecommerce-catalog".to_string(),
            name: "E-Commerce Catalog & Retail".to_string(),
            description: "Hierarchical retail product catalog with inherited warranty/return rules and strict separation from Finance and Payroll.".to_string(),
            company_root: "Retail Store".to_string(),
            branches: vec![
                branch("branch_root", "Retail Store", None, rules_map(&[("return_window_days", json!(30))])),
                branch("branch_catalog", "Catalog", Some("branch_root"), BTreeMap::new()),
                branch("branch_electronics", "Electronics", Some("branch_catalog"), rules_map(&[("warranty_days", json!(365))])),
                branch("branch_audio", "Audio", Some("branch_electronics"), rules_map(&[("max_auto_refund", json!(200))])),
                branch("branch_apparel", "Apparel", Some("branch_catalog"), rules_map(&[("return_window_days", json!(60))])),
                branch("branch_pricing", "Pricing", Some("branch_root"), rules_map(&[("max_discount_pct", json!(20))])),
                branch("branch_finance", "Finance", Some("branch_root"), BTreeMap::new()),
                branch("branch_payroll", "Payroll", Some("branch_finance"), BTreeMap::new()),
            ],
            acl_rules: vec![
                acl_rule("Support", "branch_catalog", "Catalog", GrantEffect::Allow, Sensitivity::CustomerVisible, "Support can read Catalog, Electronics, Audio, and Apparel"),
                acl_rule("Support", "branch_pricing", "Pricing", GrantEffect::Allow, Sensitivity::Internal, "Support can read active Pricing rules"),
                acl_rule("Support", "branch_finance", "Finance", GrantEffect::Deny, Sensitivity::RestrictedPii, "Explicit Deny: Support cannot see Finance"),
                acl_rule("Support", "branch_payroll", "Payroll", GrantEffect::Deny, Sensitivity::RestrictedPii, "Explicit Deny: Support cannot see Payroll"),
                acl_rule("Sales", "branch_catalog", "Catalog", GrantEffect::Allow, Sensitivity::CustomerVisible, "Sales reads product Catalog"),
                acl_rule("Sales", "branch_pricing", "Pricing", GrantEffect::Allow, Sensitivity::Internal, "Sales reads Pricing up to 20% max discount"),
                acl_rule("Sales", "branch_payroll", "Payroll", GrantEffect::Deny, Sensitivity::RestrictedPii, "Explicit Deny: Sales cannot see Payroll"),
            ],
            example_prompt: "We have Catalog, Electronics, Audio, Pricing, and Finance. Support shouldn't see Finance or Payroll, and max auto-refund is 200. Sales can read Pricing up to 20% max discount.".to_string(),
        },
        StarterTemplate {
            id: "billing_credits".to_string(),
            name: "Billing & Support Credits".to_string(),
            description: "Separates Support and Billing Credit policies from Finance and Payroll with inherited credit caps and commit-time precondition guards.".to_string(),
            company_root: "Company".to_string(),
            branches: vec![
                branch("branch_root", "Company", None, BTreeMap::new()),
                branch("branch_support", "Support", Some("branch_root"), rules_map(&[("escalation_sla_hours", json!(4))])),
                branch(
                    "branch_billing",
                    "Billing",
                    Some("branch_support"),
                    rules_map(&[("currency", json!("INR"))]),
                ),
                branch(
                    "branch_credits",
                    "Credits",
                    Some("branch_billing"),
                    rules_map(&[
                        ("max_auto_credit_inr", json!(5000)),
                        ("approval_threshold", json!(10000)),
                        ("require_action_preconditions", json!(true)),
                    ]),
                ),
                branch("branch_accounts", "Accounts", Some("branch_support"), BTreeMap::new()),
                branch("branch_finance", "Finance", Some("branch_root"), BTreeMap::new()),
                branch("branch_payroll", "Payroll", Some("branch_finance"), BTreeMap::new()),
            ],
            acl_rules: vec![
                acl_rule("Support", "branch_support", "Support", GrantEffect::Allow, Sensitivity::Internal, "Support agent can read Support, Billing, Credits, and Accounts"),
                acl_rule("Support", "branch_finance", "Finance", GrantEffect::Deny, Sensitivity::RestrictedPii, "Explicit Deny: Support cannot see Finance"),
                acl_rule("Support", "branch_payroll", "Payroll", GrantEffect::Deny, Sensitivity::RestrictedPii, "Explicit Deny: Support cannot see Payroll"),
                acl_rule("Billing", "branch_billing", "Billing", GrantEffect::Allow, Sensitivity::Internal, "Billing agent reads Billing and Credits policies"),
                acl_rule("Billing", "branch_payroll", "Payroll", GrantEffect::Deny, Sensitivity::RestrictedPii, "Explicit Deny: Billing agent cannot see Payroll"),
                acl_rule("Finance", "branch_finance", "Finance", GrantEffect::Allow, Sensitivity::Confidential, "Finance manages credit policy updates, Finance, and Payroll"),
                acl_rule("Finance", "branch_credits", "Credits", GrantEffect::Allow, Sensitivity::Internal, "Finance governs Credits cap policies"),
            ],
            example_prompt: "We have Support, Billing, Credits, Accounts, and Finance. Support can issue credits up to 5000 with approval above 10000, and Support shouldn't see Finance or Payroll.".to_string(),
        },
    ]
}

fn branch(
    node_uuid: &str,
    label: &str,
    parent_uuid: Option<&str>,
    rules: BTreeMap<String, Value>,
) -> DraftBranch {
    DraftBranch {
        node_uuid: node_uuid.to_string(),
        label: label.to_string(),
        parent_uuid: parent_uuid.map(str::to_string),
        rules,
    }
}

fn rules_map(pairs: &[(&str, Value)]) -> BTreeMap<String, Value> {
    let mut map = BTreeMap::new();
    for (k, v) in pairs {
        map.insert((*k).to_string(), v.clone());
    }
    map
}

fn acl_rule(
    principal_label: &str,
    branch_uuid: &str,
    branch_label: &str,
    effect: GrantEffect,
    max_sensitivity: Sensitivity,
    reason: &str,
) -> DraftAclRule {
    DraftAclRule {
        principal_label: principal_label.to_string(),
        branch_uuid: branch_uuid.to_string(),
        branch_label: branch_label.to_string(),
        effect,
        max_sensitivity,
        reason: reason.to_string(),
    }
}

/// Pure deterministic plain-English business description -> ETC taxonomy + ACL + blast-radius preview.
///
/// Works 100% air-gapped with zero LLM calls in sub-millisecond time.
/// Never auto-commits: `requires_human_confirmation` is ALWAYS `true`.
pub fn draft_setup_from_plain_english(req: &SetupDraftRequest) -> SetupDraftPreview {
    let mut warnings: Vec<String> = Vec::new();
    let mut plain_summary: Vec<String> = Vec::new();

    // Optional starter template base.
    let template_opt = req.template_id.as_deref().and_then(|tid| {
        builtin_starter_templates()
            .into_iter()
            .find(|t| t.id.eq_ignore_ascii_case(tid.trim()))
    });

    if let Some(ref tid) = req.template_id {
        if !tid.trim().is_empty() && template_opt.is_none() {
            warnings.push(format!(
                "Template '{}' was not found; drafting directly from your description instead.",
                tid.trim()
            ));
        }
    }

    let company_root = req
        .company_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| template_opt.as_ref().map(|t| t.company_root.clone()))
        .unwrap_or_else(|| "Company".to_string());

    // Map node_uuid -> DraftBranch (preserving deterministic order).
    let mut branches_by_id: BTreeMap<String, DraftBranch> = BTreeMap::new();
    let mut label_to_uuid: BTreeMap<String, String> = BTreeMap::new();

    // Always seed root node.
    branches_by_id.insert(
        "branch_root".to_string(),
        DraftBranch {
            node_uuid: "branch_root".to_string(),
            label: company_root.clone(),
            parent_uuid: None,
            rules: BTreeMap::new(),
        },
    );
    label_to_uuid.insert(company_root.to_ascii_lowercase(), "branch_root".to_string());

    let mut acl_rules: Vec<DraftAclRule> = Vec::new();
    if let Some(tpl) = template_opt {
        for mut b in tpl.branches {
            if b.node_uuid == "branch_root" {
                b.label = company_root.clone();
            }
            label_to_uuid.insert(b.label.to_ascii_lowercase(), b.node_uuid.clone());
            branches_by_id.insert(b.node_uuid.clone(), b);
        }
        acl_rules.extend(tpl.acl_rules);
    }

    let text = req.description.trim();
    if text.is_empty() && branches_by_id.len() <= 1 {
        warnings.push(
            "No business description provided; added a minimal default Support & Operations skeleton for review.".to_string(),
        );
        ensure_branch(&mut branches_by_id, &mut label_to_uuid, "Support", None);
        ensure_branch(&mut branches_by_id, &mut label_to_uuid, "Operations", None);
    }

    let mut declared_teams: Vec<String> = Vec::new();
    let mut active_principals: BTreeSet<String> = BTreeSet::new();
    let mut principals_with_explicit_allow: BTreeSet<String> = BTreeSet::new();
    let mut principals_with_explicit_deny: BTreeSet<String> = BTreeSet::new();
    let mut extracted_rules: Vec<(Option<String>, String, Value, String)> = Vec::new();

    if !text.is_empty() {
        // 1. Extract declared department / team lists ("We have X, Y, and Z", "Departments: ...").
        for name in extract_declared_branches(text) {
            ensure_branch(&mut branches_by_id, &mut label_to_uuid, &name, None);
            if !declared_teams.iter().any(|t| t.eq_ignore_ascii_case(&name)) {
                declared_teams.push(name);
            }
        }

        // 2. Split into sentences / clauses to parse ACLs and numeric thresholds accurately.
        let clauses = split_clauses(text);
        let mut last_subject_branch: Option<String> = None;

        for clause in &clauses {
            // Detect known branches mentioned in this clause.
            let mentioned = detect_known_branches_in_clause(clause);
            for b in &mentioned {
                ensure_branch(&mut branches_by_id, &mut label_to_uuid, b, None);
            }

            // 2a. Negative access rules (Deny).
            let denies = extract_deny_clauses(clause);
            for (actor, targets, raw_reason) in denies {
                let actor_label = canonicalize_branch_label(&actor);
                ensure_branch(&mut branches_by_id, &mut label_to_uuid, &actor_label, None);
                active_principals.insert(actor_label.clone());
                principals_with_explicit_deny.insert(actor_label.clone());
                last_subject_branch = Some(actor_label.clone());

                for target in targets {
                    let target_label = canonicalize_branch_label(&target);
                    let target_uuid = ensure_branch(
                        &mut branches_by_id,
                        &mut label_to_uuid,
                        &target_label,
                        None,
                    );
                    push_unique_acl_rule(
                        &mut acl_rules,
                        DraftAclRule {
                            principal_label: actor_label.clone(),
                            branch_uuid: target_uuid,
                            branch_label: target_label.clone(),
                            effect: GrantEffect::Deny,
                            max_sensitivity: Sensitivity::RestrictedPii,
                            reason: raw_reason.clone(),
                        },
                    );
                }
            }

            // 2b. Positive access rules (Allow).
            let allows = extract_allow_clauses(clause);
            for (actor, targets, raw_reason) in allows {
                let actor_label = canonicalize_branch_label(&actor);
                ensure_branch(&mut branches_by_id, &mut label_to_uuid, &actor_label, None);
                active_principals.insert(actor_label.clone());
                principals_with_explicit_allow.insert(actor_label.clone());
                last_subject_branch = Some(actor_label.clone());

                for target in targets {
                    let target_label = canonicalize_branch_label(&target);
                    let target_uuid = ensure_branch(
                        &mut branches_by_id,
                        &mut label_to_uuid,
                        &target_label,
                        None,
                    );
                    last_subject_branch = Some(target_label.clone());
                    let sens = default_sensitivity_for_branch(&target_label);
                    push_unique_acl_rule(
                        &mut acl_rules,
                        DraftAclRule {
                            principal_label: actor_label.clone(),
                            branch_uuid: target_uuid,
                            branch_label: target_label.clone(),
                            effect: GrantEffect::Allow,
                            max_sensitivity: sens,
                            reason: raw_reason.clone(),
                        },
                    );
                }
            }

            // 2c. Numeric policy thresholds ("max auto-refund is 2000", "up to 15% max discount", ...).
            let clause_context_branch = mentioned
                .last()
                .cloned()
                .or_else(|| last_subject_branch.clone());
            for (rule_key, rule_val, preferred_branch, summary_text) in
                extract_numeric_policy_rules(clause)
            {
                let target_branch = preferred_branch
                    .filter(|b| label_to_uuid.contains_key(&b.to_ascii_lowercase()))
                    .or_else(|| clause_context_branch.clone());
                extracted_rules.push((target_branch, rule_key, rule_val, summary_text));
            }
        }
    }

    // 3. Refine intuitive parent-child hierarchy (e.g. Payroll -> Finance or HR; Returns -> Orders or Support).
    refine_parent_hierarchy(&mut branches_by_id, &label_to_uuid);

    // 4. Attach extracted numeric policy rules to their target branches (or root if global).
    for (target_branch_opt, rule_key, rule_val, summary_text) in extracted_rules {
        let target_uuid = target_branch_opt
            .as_deref()
            .and_then(|lbl| label_to_uuid.get(&lbl.to_ascii_lowercase()).cloned())
            .unwrap_or_else(|| "branch_root".to_string());
        if let Some(b) = branches_by_id.get_mut(&target_uuid) {
            b.rules.insert(rule_key.clone(), rule_val.clone());
            plain_summary.push(format!(
                "Policy rule '{}' = {} attached to '{}' (inherited by sub-branches).",
                rule_key, rule_val, b.label
            ));
        } else {
            plain_summary.push(summary_text);
        }
    }

    // 5. Ensure every detected team/principal has sensible least-privilege Allow rules so
    //    `evaluate_acl` produces accurate blast-radius previews.
    for team in &declared_teams {
        active_principals.insert(team.clone());
    }
    for rule in &acl_rules {
        active_principals.insert(rule.principal_label.clone());
    }

    for principal in &active_principals {
        let has_allow = principals_with_explicit_allow.contains(principal)
            || acl_rules
                .iter()
                .any(|r| r.principal_label == *principal && r.effect == GrantEffect::Allow);
        let has_deny = principals_with_explicit_deny.contains(principal)
            || acl_rules
                .iter()
                .any(|r| r.principal_label == *principal && r.effect == GrantEffect::Deny);

        if has_deny && !has_allow {
            // Caller described what this team must NOT see (e.g. "Support shouldn't see Finance or Payroll"):
            // grant Allow on company root so operational branches are visible, while explicit Denies fence blocked subtrees.
            push_unique_acl_rule(
                &mut acl_rules,
                DraftAclRule {
                    principal_label: principal.clone(),
                    branch_uuid: "branch_root".to_string(),
                    branch_label: company_root.clone(),
                    effect: GrantEffect::Allow,
                    max_sensitivity: Sensitivity::Internal,
                    reason: format!(
                        "{principal} can read general {company_root} branches except explicitly denied subtrees"
                    ),
                },
            );
        }

        // Always allow a principal to read its own home branch (unless explicitly denied on it).
        if let Some(own_uuid) = label_to_uuid.get(&principal.to_ascii_lowercase()).cloned() {
            let denied_own = acl_rules.iter().any(|r| {
                r.principal_label == *principal
                    && r.branch_uuid == own_uuid
                    && r.effect == GrantEffect::Deny
            });
            if !denied_own {
                let own_label = branches_by_id
                    .get(&own_uuid)
                    .map(|b| b.label.clone())
                    .unwrap_or_else(|| principal.clone());
                let sens = default_sensitivity_for_branch(&own_label);
                push_unique_acl_rule(
                    &mut acl_rules,
                    DraftAclRule {
                        principal_label: principal.clone(),
                        branch_uuid: own_uuid,
                        branch_label: own_label.clone(),
                        effect: GrantEffect::Allow,
                        max_sensitivity: sens,
                        reason: format!("{principal} agent reads its own '{own_label}' branch"),
                    },
                );
            }
        }
    }

    // Emit safety warning if sensitive branches exist without any explicit Deny rule.
    for b in branches_by_id.values() {
        let lower = b.label.to_ascii_lowercase();
        if (lower == "payroll" || lower == "executive")
            && !acl_rules
                .iter()
                .any(|r| r.branch_uuid == b.node_uuid && r.effect == GrantEffect::Deny)
        {
            warnings.push(format!(
                "Sensitive branch '{}' has no explicit Deny rules yet — consider restricting non-admin agents before confirming.",
                b.label
            ));
        }
    }

    if !acl_rules.iter().any(|r| r.effect == GrantEffect::Deny) {
        warnings.push(
            "No explicit Deny rules were detected; least-privilege default-deny still applies to ungranted branches.".to_string(),
        );
    }

    // 6. Order branches deterministically: root first, then sorted by node_uuid.
    let mut branches: Vec<DraftBranch> = Vec::with_capacity(branches_by_id.len());
    if let Some(root) = branches_by_id.get("branch_root") {
        branches.push(root.clone());
    }
    for (id, b) in &branches_by_id {
        if id != "branch_root" {
            branches.push(b.clone());
        }
    }

    // 7. Compile TaxonomySkeleton and run real `evaluate_acl` for every detected agent/team!
    let agent_previews = compute_agent_blast_radius(&branches, &acl_rules, &mut warnings);

    // 8. Build plain-English summary lines for non-technical human confirmation.
    let branch_names: Vec<String> = branches
        .iter()
        .filter(|b| b.parent_uuid.is_some())
        .map(|b| b.label.clone())
        .collect();
    if !branch_names.is_empty() {
        plain_summary.insert(
            0,
            format!(
                "Created '{}' root with {} branch(es): {}.",
                company_root,
                branch_names.len(),
                branch_names.join(", ")
            ),
        );
    }
    for preview in &agent_previews {
        if !preview.blocked_from.is_empty() {
            plain_summary.push(format!(
                "{} agent can see [{}] and is strictly blocked from [{}].",
                preview.principal_label,
                preview.can_see.join(", "),
                preview.blocked_from.join(", ")
            ));
        } else {
            plain_summary.push(format!(
                "{} agent can see [{}].",
                preview.principal_label,
                preview.can_see.join(", ")
            ));
        }
    }

    SetupDraftPreview {
        company_root,
        branches,
        acl_rules,
        agent_previews,
        plain_summary,
        warnings,
        requires_human_confirmation: true,
    }
}

fn compute_agent_blast_radius(
    branches: &[DraftBranch],
    acl_rules: &[DraftAclRule],
    warnings: &mut Vec<String>,
) -> Vec<AgentBlastRadiusPreview> {
    let inputs: Vec<TaxonomyNodeInput> = branches.iter().map(DraftBranch::to_taxonomy_input).collect();
    let skeleton = match TaxonomySkeleton::compile(inputs) {
        Ok(s) => s,
        Err(e) => {
            warnings.push(format!("Draft taxonomy compilation warning: {e}"));
            return Vec::new();
        }
    };

    let mut principals: BTreeSet<String> = BTreeSet::new();
    for rule in acl_rules {
        principals.insert(rule.principal_label.clone());
    }

    let mut previews = Vec::new();
    for principal_label in principals {
        let principal_id = principal_id_for_label(&principal_label);
        let mut branch_grants: Vec<BranchGrant> = Vec::new();
        let mut max_sens = Sensitivity::Internal;

        for (idx, rule) in acl_rules
            .iter()
            .filter(|r| r.principal_label == principal_label)
            .enumerate()
        {
            if let Some(node) = skeleton.get(&rule.branch_uuid) {
                if rule.effect == GrantEffect::Allow && rule.max_sensitivity > max_sens {
                    max_sens = rule.max_sensitivity;
                }
                branch_grants.push(BranchGrant {
                    rule_id: format!("draft_{}_{}", principal_id, idx),
                    prefix: node.prefix.clone(),
                    branch_label: node.label.clone(),
                    effect: rule.effect,
                    max_sensitivity: rule.max_sensitivity,
                    operations: Vec::new(),
                });
            }
        }

        let ctx = PrincipalContext::single(PrincipalGrant {
            principal_id: principal_id.clone(),
            tenant_id: "draft_preview".to_string(),
            roles: vec![Role::AgentRuntime],
            branch_grants,
            allowed_planes: vec![EpistemicPlane::World, EpistemicPlane::Experience],
            allowed_blocks: vec!["active_policy".to_string(), "working_notes".to_string()],
            max_sensitivity: max_sens,
            subject_scope: None,
        });

        let mut can_see = Vec::new();
        let mut blocked_from = Vec::new();

        for b in branches {
            let Some(node) = skeleton.get(&b.node_uuid) else {
                continue;
            };
            let target = AclTarget {
                tenant_id: "draft_preview".to_string(),
                branch_prefix: Some(node.prefix.clone()),
                sensitivity: Sensitivity::Internal,
                plane: EpistemicPlane::World,
                subject_id: None,
                operation: Operation::ReadFact,
            };
            let dec = evaluate_acl(&ctx, &target);
            if dec.allowed {
                can_see.push(b.label.clone());
            } else {
                blocked_from.push(b.label.clone());
            }
        }

        previews.push(AgentBlastRadiusPreview {
            principal_label,
            principal_id,
            can_see,
            blocked_from,
        });
    }

    previews
}

fn ensure_branch(
    branches_by_id: &mut BTreeMap<String, DraftBranch>,
    label_to_uuid: &mut BTreeMap<String, String>,
    label: &str,
    preferred_parent: Option<&str>,
) -> String {
    let canonical = canonicalize_branch_label(label);
    let key = canonical.to_ascii_lowercase();
    if let Some(existing) = label_to_uuid.get(&key) {
        return existing.clone();
    }
    let node_uuid = slugify_id("branch", &canonical);
    let parent_uuid = preferred_parent
        .map(str::to_string)
        .unwrap_or_else(|| "branch_root".to_string());
    label_to_uuid.insert(key, node_uuid.clone());
    branches_by_id.insert(
        node_uuid.clone(),
        DraftBranch {
            node_uuid: node_uuid.clone(),
            label: canonical,
            parent_uuid: Some(parent_uuid),
            rules: BTreeMap::new(),
        },
    );
    node_uuid
}

fn refine_parent_hierarchy(
    branches_by_id: &mut BTreeMap<String, DraftBranch>,
    label_to_uuid: &BTreeMap<String, String>,
) {
    // Only reparent nodes currently attached directly to `branch_root` so template hierarchies are respected.
    let reparent_rules: &[(&str, &[&str])] = &[
        ("payroll", &["finance", "hr"]),
        ("returns", &["orders", "support"]),
        ("benefits", &["hr"]),
        ("onboarding", &["hr"]),
        ("audio", &["electronics", "catalog"]),
        ("electronics", &["catalog"]),
        ("apparel", &["catalog"]),
    ];

    for (child_name, candidate_parents) in reparent_rules {
        let Some(child_uuid) = label_to_uuid.get(*child_name).cloned() else {
            continue;
        };
        let is_under_root = branches_by_id
            .get(&child_uuid)
            .and_then(|b| b.parent_uuid.as_deref())
            == Some("branch_root");
        if !is_under_root {
            continue;
        }
        for parent_name in *candidate_parents {
            if let Some(parent_uuid) = label_to_uuid.get(*parent_name) {
                if parent_uuid != &child_uuid {
                    if let Some(child_branch) = branches_by_id.get_mut(&child_uuid) {
                        child_branch.parent_uuid = Some(parent_uuid.clone());
                    }
                    break;
                }
            }
        }
    }
}

fn default_sensitivity_for_branch(label: &str) -> Sensitivity {
    let lower = label.to_ascii_lowercase();
    if lower == "payroll" || lower == "executive" {
        Sensitivity::RestrictedPii
    } else if SENSITIVE_BRANCHES.contains(&lower.as_str()) {
        Sensitivity::Confidential
    } else {
        Sensitivity::Internal
    }
}

fn push_unique_acl_rule(rules: &mut Vec<DraftAclRule>, candidate: DraftAclRule) {
    let exists = rules.iter().any(|r| {
        r.principal_label.eq_ignore_ascii_case(&candidate.principal_label)
            && r.branch_uuid == candidate.branch_uuid
            && r.effect == candidate.effect
    });
    if !exists {
        rules.push(candidate);
    }
}

fn canonicalize_branch_label(raw: &str) -> String {
    let cleaned = raw
        .trim()
        .trim_matches(|c: char| !c.is_alphanumeric() && c != ' ' && c != '-' && c != '&')
        .trim();
    let lower = cleaned.to_ascii_lowercase();
    for &(alias, canonical) in KNOWN_BRANCHES {
        if lower == alias {
            return canonical.to_string();
        }
    }
    if lower == "hr" {
        return "HR".to_string();
    }
    if lower == "it" {
        return "IT".to_string();
    }
    // Title-case multi-word custom department names cleanly.
    cleaned
        .split_whitespace()
        .map(|word| {
            let mut chars = word.chars();
            match chars.next() {
                None => String::new(),
                Some(first) => {
                    if word.len() <= 3 && word.chars().all(|c| c.is_ascii_uppercase()) {
                        word.to_string()
                    } else {
                        format!("{}{}", first.to_ascii_uppercase(), chars.as_str().to_ascii_lowercase())
                    }
                }
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn is_valid_branch_token(candidate: &str) -> bool {
    let trimmed = candidate.trim();
    if trimmed.len() < 2 || trimmed.len() > 40 {
        return false;
    }
    if trimmed.chars().all(|c| c.is_ascii_digit() || c == '%' || c == '$') {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if STOP_WORDS.contains(&lower.as_str()) {
        return false;
    }
    if lower.starts_with("max ")
        || lower.starts_with("up to ")
        || lower.starts_with("approval ")
        || lower.contains("refund")
        || lower.contains("discount")
    {
        return false;
    }
    true
}

fn extract_declared_branches(text: &str) -> Vec<String> {
    static DECL_RE: OnceLock<Regex> = OnceLock::new();
    let re = DECL_RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:\bwe\s+have\b|\bdepartments?\s*[:\-]|\bteams?\s*[:\-]|\bbranches?\s*[:\-]|\bdivisions?\s*[:\-])\s*([^.\n;]+)",
        )
        .expect("static declaration regex must compile")
    });

    let mut found = Vec::new();
    for caps in re.captures_iter(text) {
        let Some(list_str) = caps.get(1).map(|m| m.as_str()) else {
            continue;
        };
        for item in split_name_list(list_str) {
            if is_valid_branch_token(&item) {
                let canon = canonicalize_branch_label(&item);
                if !found.iter().any(|x: &String| x.eq_ignore_ascii_case(&canon)) {
                    found.push(canon);
                }
            }
        }
    }
    found
}

fn detect_known_branches_in_clause(clause: &str) -> Vec<String> {
    let lower = clause.to_ascii_lowercase();
    let mut found = Vec::new();
    for &(alias, canonical) in KNOWN_BRANCHES {
        if contains_word_phrase(&lower, alias)
            && !found.iter().any(|x: &String| x.eq_ignore_ascii_case(canonical))
        {
            found.push(canonical.to_string());
        }
    }
    found
}

fn contains_word_phrase(haystack: &str, phrase: &str) -> bool {
    let mut start = 0usize;
    while let Some(pos) = haystack[start..].find(phrase) {
        let abs = start + pos;
        let end = abs + phrase.len();
        let left_ok = abs == 0
            || !haystack[..abs]
                .chars()
                .next_back()
                .map(|c| c.is_ascii_alphanumeric())
                .unwrap_or(false);
        let right_ok = end == haystack.len()
            || !haystack[end..]
                .chars()
                .next()
                .map(|c| c.is_ascii_alphanumeric())
                .unwrap_or(false);
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn split_clauses(text: &str) -> Vec<String> {
    let mut clauses = Vec::new();
    for sentence in text.split(['.', ';', '\n']) {
        let trimmed = sentence.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Further split ", and " when the right side starts a numeric rule or new access verb.
        let lower = trimmed.to_ascii_lowercase();
        if let Some(idx) = lower.find(", and ") {
            let right = &trimmed[idx + 6..];
            let right_l = right.to_ascii_lowercase();
            if right_l.contains("max ")
                || right_l.contains("limit")
                || right_l.contains("floor")
                || right_l.contains("approval")
                || right_l.contains("can ")
                || right_l.contains("shouldn't")
                || right_l.contains("cannot")
            {
                clauses.push(trimmed[..idx].trim().to_string());
                clauses.push(right.trim().to_string());
                continue;
            }
        }
        clauses.push(trimmed.to_string());
    }
    clauses
}

fn split_name_list(raw: &str) -> Vec<String> {
    // Strip trailing rule qualifiers like "up to 15% max discount" or "with max refund 500".
    let trimmed = strip_rule_tail(raw);
    let mut items = Vec::new();
    for part in trimmed.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        // Split on " and " or " or " or " & ".
        let mut sub_parts: Vec<&str> = Vec::new();
        for chunk in split_conjunctions(part) {
            let c = chunk.trim();
            let c = strip_leading_articles(c);
            if !c.is_empty() {
                sub_parts.push(c);
            }
        }
        for sp in sub_parts {
            let cleaned = strip_trailing_nouns(sp);
            if !cleaned.is_empty() {
                items.push(cleaned);
            }
        }
    }
    items
}

fn strip_rule_tail(s: &str) -> &str {
    let lower = s.to_ascii_lowercase();
    let cut_markers = [
        " up to ",
        " with max",
        " with a ",
        " where ",
        " because ",
        " and max ",
        " and approval ",
        " and discount ",
        " and refund ",
        " max ",
    ];
    let mut end = s.len();
    for marker in cut_markers {
        if let Some(pos) = lower.find(marker) {
            if pos < end {
                end = pos;
            }
        }
    }
    s[..end].trim()
}

fn split_conjunctions(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = s;
    loop {
        let lower = rest.to_ascii_lowercase();
        let next_split = [
            lower.find(" and ").map(|i| (i, 5)),
            lower.find(" or ").map(|i| (i, 4)),
            lower.find(" & ").map(|i| (i, 3)),
        ]
        .into_iter()
        .flatten()
        .min_by_key(|(idx, _)| *idx);

        if let Some((idx, len)) = next_split {
            out.push(&rest[..idx]);
            rest = &rest[idx + len..];
        } else {
            out.push(rest);
            break;
        }
    }
    out
}

fn strip_leading_articles(s: &str) -> &str {
    let mut out = s.trim();
    for prefix in ["the ", "our ", "any ", "all ", "to ", "from "] {
        if out.len() > prefix.len() && out[..prefix.len()].eq_ignore_ascii_case(prefix) {
            out = out[prefix.len()..].trim();
        }
    }
    out
}

fn strip_trailing_nouns(s: &str) -> String {
    let mut words: Vec<&str> = s.split_whitespace().collect();
    while let Some(last) = words.last() {
        let l = last
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_ascii_lowercase();
        if matches!(
            l.as_str(),
            "team"
                | "teams"
                | "department"
                | "departments"
                | "branch"
                | "branches"
                | "agent"
                | "agents"
                | "data"
                | "records"
                | "files"
                | "info"
        ) {
            words.pop();
        } else {
            break;
        }
    }
    words.join(" ")
}

fn extract_deny_clauses(clause: &str) -> Vec<(String, Vec<String>, String)> {
    static PAT_NEG_VERB: OnceLock<Regex> = OnceLock::new();
    static PAT_BLOCK_FROM: OnceLock<Regex> = OnceLock::new();
    static PAT_HIDE_FROM: OnceLock<Regex> = OnceLock::new();
    static PAT_NO_ACCESS: OnceLock<Regex> = OnceLock::new();

    let re_neg = PAT_NEG_VERB.get_or_init(|| {
        Regex::new(
            r"(?i)\b([A-Za-z][A-Za-z0-9 &\-]{1,30}?)\s+(?:shouldn't|should\s+not|cannot|can't|cant|must\s+not|mustn't|may\s+not)\s+(?:see|access|read|view|touch)\s+(.+)$",
        )
        .expect("static deny regex 1 must compile")
    });
    let re_block = PAT_BLOCK_FROM.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:block|deny|restrict|bar|prevent)\s+([A-Za-z][A-Za-z0-9 &\-]{1,30}?)\s+from\s+(?:seeing\s+|accessing\s+|reading\s+)?(.+)$",
        )
        .expect("static deny regex 2 must compile")
    });
    let re_hide = PAT_HIDE_FROM.get_or_init(|| {
        Regex::new(r"(?i)\bhide\s+(.+?)\s+from\s+([A-Za-z][A-Za-z0-9 &\-]{1,30})$")
            .expect("static deny regex 3 must compile")
    });
    let re_no_acc = PAT_NO_ACCESS.get_or_init(|| {
        Regex::new(
            r"(?i)\b([A-Za-z][A-Za-z0-9 &\-]{1,30}?)\s+(?:has\s+|have\s+|gets?\s+)?no\s+access\s+to\s+(.+)$",
        )
        .expect("static deny regex 4 must compile")
    });

    let mut out = Vec::new();

    if let Some(caps) = re_neg.captures(clause) {
        let actor = strip_trailing_nouns(strip_leading_articles(caps[1].trim()));
        let targets: Vec<String> = split_name_list(&caps[2])
            .into_iter()
            .filter(|t| is_valid_branch_token(t))
            .collect();
        if is_valid_branch_token(&actor) && !targets.is_empty() {
            out.push((actor, targets, format!("Parsed rule: {}", clause.trim())));
            return out;
        }
    }

    if let Some(caps) = re_block.captures(clause) {
        let actor = strip_trailing_nouns(strip_leading_articles(caps[1].trim()));
        let targets: Vec<String> = split_name_list(&caps[2])
            .into_iter()
            .filter(|t| is_valid_branch_token(t))
            .collect();
        if is_valid_branch_token(&actor) && !targets.is_empty() {
            out.push((actor, targets, format!("Parsed rule: {}", clause.trim())));
            return out;
        }
    }

    if let Some(caps) = re_hide.captures(clause) {
        let targets: Vec<String> = split_name_list(&caps[1])
            .into_iter()
            .filter(|t| is_valid_branch_token(t))
            .collect();
        let actor = strip_trailing_nouns(strip_leading_articles(caps[2].trim()));
        if is_valid_branch_token(&actor) && !targets.is_empty() {
            out.push((actor, targets, format!("Parsed rule: {}", clause.trim())));
            return out;
        }
    }

    if let Some(caps) = re_no_acc.captures(clause) {
        let actor = strip_trailing_nouns(strip_leading_articles(caps[1].trim()));
        let targets: Vec<String> = split_name_list(&caps[2])
            .into_iter()
            .filter(|t| is_valid_branch_token(t))
            .collect();
        if is_valid_branch_token(&actor) && !targets.is_empty() {
            out.push((actor, targets, format!("Parsed rule: {}", clause.trim())));
        }
    }

    out
}

fn extract_allow_clauses(clause: &str) -> Vec<(String, Vec<String>, String)> {
    static PAT_CAN_READ: OnceLock<Regex> = OnceLock::new();
    static PAT_ALLOW_TO: OnceLock<Regex> = OnceLock::new();

    let re_can = PAT_CAN_READ.get_or_init(|| {
        Regex::new(
            r"(?i)\b([A-Za-z][A-Za-z0-9 &\-]{1,30}?)\s+(?:can|may)\s+(?:read|see|access|view)\s+(.+)$",
        )
        .expect("static allow regex 1 must compile")
    });
    let re_allow = PAT_ALLOW_TO.get_or_init(|| {
        Regex::new(
            r"(?i)\ballow\s+([A-Za-z][A-Za-z0-9 &\-]{1,30}?)\s+to\s+(?:read|see|access|view)\s+(.+)$",
        )
        .expect("static allow regex 2 must compile")
    });

    let mut out = Vec::new();
    for re in [re_can, re_allow] {
        if let Some(caps) = re.captures(clause) {
            let actor = strip_trailing_nouns(strip_leading_articles(caps[1].trim()));
            let targets: Vec<String> = split_name_list(&caps[2])
                .into_iter()
                .filter(|t| is_valid_branch_token(t))
                .collect();
            if is_valid_branch_token(&actor) && !targets.is_empty() {
                out.push((actor, targets, format!("Parsed rule: {}", clause.trim())));
                break;
            }
        }
    }
    out
}

/// Extract numeric policy limits from a clause -> `(rule_key, rule_value, preferred_branch, summary)`.
fn extract_numeric_policy_rules(clause: &str) -> Vec<(String, Value, Option<String>, String)> {
    static RE_AUTO_REFUND: OnceLock<Regex> = OnceLock::new();
    static RE_REFUND_LIMIT: OnceLock<Regex> = OnceLock::new();
    static RE_MAX_DISCOUNT: OnceLock<Regex> = OnceLock::new();
    static RE_DISCOUNT_FLOOR: OnceLock<Regex> = OnceLock::new();
    static RE_APPROVAL: OnceLock<Regex> = OnceLock::new();

    let mut rules = Vec::new();

    let re_auto_refund = RE_AUTO_REFUND.get_or_init(|| {
        Regex::new(
            r"(?i)\bmax(?:imum)?\s+auto[\-\s]?refund\s+(?:is\s+|of\s+)?[\$€£₹]?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
        )
        .expect("auto refund regex")
    });
    if let Some(caps) = re_auto_refund.captures(clause) {
        if let Some(val) = parse_numeric_value(&caps[1]) {
            rules.push((
                "max_auto_refund".to_string(),
                val.clone(),
                Some("Support".to_string()),
                format!("max_auto_refund = {val}"),
            ));
        }
    } else {
        let re_refund = RE_REFUND_LIMIT.get_or_init(|| {
            Regex::new(
                r"(?i)\b(?:refund\s+limit|max(?:imum)?\s+refund)\s+(?:is\s+|of\s+)?[\$€£₹]?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
            )
            .expect("refund limit regex")
        });
        if let Some(caps) = re_refund.captures(clause) {
            if let Some(val) = parse_numeric_value(&caps[1]) {
                rules.push((
                    "max_auto_refund".to_string(),
                    val.clone(),
                    Some("Support".to_string()),
                    format!("max_auto_refund = {val}"),
                ));
            }
        }
    }

    let re_max_disc = RE_MAX_DISCOUNT.get_or_init(|| {
        Regex::new(
            r"(?i)(?:up\s+to\s+([0-9]+(?:\.[0-9]+)?)\s*%\s*max(?:imum)?\s+discount|max(?:imum)?\s+discount\s+(?:is\s+|of\s+|up\s+to\s+)?([0-9]+(?:\.[0-9]+)?)\s*%)",
        )
        .expect("max discount regex")
    });
    if let Some(caps) = re_max_disc.captures(clause) {
        let num_str = caps.get(1).or_else(|| caps.get(2)).map(|m| m.as_str());
        if let Some(val) = num_str.and_then(parse_numeric_value) {
            rules.push((
                "max_discount_pct".to_string(),
                val.clone(),
                Some("Pricing".to_string()),
                format!("max_discount_pct = {val}"),
            ));
        }
    }

    let re_disc_floor = RE_DISCOUNT_FLOOR.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:discount\s+floor|min(?:imum)?\s+discount)\s+(?:is\s+|of\s+)?([0-9]+(?:\.[0-9]+)?)\s*%?",
        )
        .expect("discount floor regex")
    });
    if let Some(caps) = re_disc_floor.captures(clause) {
        if let Some(val) = parse_numeric_value(&caps[1]) {
            rules.push((
                "discount_floor_pct".to_string(),
                val.clone(),
                Some("Pricing".to_string()),
                format!("discount_floor_pct = {val}"),
            ));
        }
    }

    let re_approval = RE_APPROVAL.get_or_init(|| {
        Regex::new(
            r"(?i)\bapproval\s+(?:required\s+)?(?:above|over|exceeding)\s+[\$€£₹]?\s*([0-9][0-9,]*(?:\.[0-9]+)?)",
        )
        .expect("approval regex")
    });
    if let Some(caps) = re_approval.captures(clause) {
        if let Some(val) = parse_numeric_value(&caps[1]) {
            rules.push((
                "approval_threshold".to_string(),
                val.clone(),
                None,
                format!("approval_threshold = {val}"),
            ));
        }
    }

    rules
}

fn parse_numeric_value(raw: &str) -> Option<Value> {
    let cleaned: String = raw.chars().filter(|&c| c != ',').collect();
    if let Ok(i) = cleaned.parse::<i64>() {
        return Some(json!(i));
    }
    if let Ok(f) = cleaned.parse::<f64>() {
        if f.is_finite() {
            return Some(json!(f));
        }
    }
    None
}

// ---------------------------------------------------------------------------
// CSV Taxonomy Parser (Column-Based AND Path-Based)
// ---------------------------------------------------------------------------

/// Parse a CSV taxonomy into [`TaxonomyNodeInput`] nodes ready for [`TaxonomySkeleton::compile`].
///
/// Supports BOTH:
/// 1. **Column-based CSV**: headers like `name,parent,rule_key,rule_value` (or `node_uuid,label,parent_uuid,rule_key,rule_value`).
/// 2. **Path-based CSV**: single-column or `path[,rule_key,rule_value]` rows such as
///    `India Retail / Electronics / Audio` or `Org > Sales > Pricing`.
pub fn parse_csv_taxonomy(csv_text: &str) -> Result<Vec<TaxonomyNodeInput>, String> {
    let rows = parse_csv_rows(csv_text)?;
    if rows.is_empty() {
        return Err("CSV taxonomy input is empty".to_string());
    }

    let header_lower: Vec<String> = rows[0]
        .iter()
        .map(|s| s.trim().trim_start_matches('\u{feff}').to_ascii_lowercase())
        .collect();

    let name_col = header_lower
        .iter()
        .position(|h| matches!(h.as_str(), "name" | "label" | "branch" | "branch_name"));
    let parent_col = header_lower
        .iter()
        .position(|h| matches!(h.as_str(), "parent" | "parent_uuid" | "parent_name" | "parent_id"));
    let uuid_col = header_lower
        .iter()
        .position(|h| matches!(h.as_str(), "node_uuid" | "uuid" | "id" | "branch_id"));
    let rule_key_col = header_lower
        .iter()
        .position(|h| matches!(h.as_str(), "rule_key" | "rule" | "policy_key"));
    let rule_val_col = header_lower
        .iter()
        .position(|h| matches!(h.as_str(), "rule_value" | "value" | "policy_value"));
    let path_col = header_lower
        .iter()
        .position(|h| matches!(h.as_str(), "path" | "category_path" | "hierarchy" | "branch_path"));

    let is_path_mode = path_col.is_some()
        || (name_col.is_none()
            && rows
                .iter()
                .any(|r| r.first().map(|c| c.contains('/') || c.contains('>')).unwrap_or(false)));

    let nodes = if is_path_mode {
        parse_path_based_csv(&rows, path_col, rule_key_col, rule_val_col)?
    } else if let Some(nc) = name_col {
        parse_column_based_csv(&rows[1..], nc, parent_col, uuid_col, rule_key_col, rule_val_col)?
    } else {
        return Err(
            "CSV must have either a 'name' column (e.g. name,parent,rule_key,rule_value) or path rows like 'India Retail / Electronics / Audio'".to_string(),
        );
    };

    if nodes.is_empty() {
        return Err("CSV contained no valid taxonomy nodes".to_string());
    }

    // Validate immediately with TaxonomySkeleton::compile so malformed trees fail deterministically.
    TaxonomySkeleton::compile(nodes.clone()).map_err(|e| format!("invalid CSV taxonomy: {e}"))?;
    Ok(nodes)
}

fn parse_column_based_csv(
    data_rows: &[Vec<String>],
    name_col: usize,
    parent_col: Option<usize>,
    uuid_col: Option<usize>,
    rule_key_col: Option<usize>,
    rule_val_col: Option<usize>,
) -> Result<Vec<TaxonomyNodeInput>, String> {
    let mut nodes_by_uuid: BTreeMap<String, TaxonomyNodeInput> = BTreeMap::new();
    let mut label_to_uuid: BTreeMap<String, String> = BTreeMap::new();
    let mut raw_parent_refs: Vec<(String, String)> = Vec::new();

    for row in data_rows {
        let name = row.get(name_col).map(|s| s.trim()).unwrap_or("");
        if name.is_empty() {
            continue;
        }
        let explicit_uuid = uuid_col
            .and_then(|c| row.get(c))
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let node_uuid = explicit_uuid.unwrap_or_else(|| {
            label_to_uuid
                .get(&name.to_ascii_lowercase())
                .cloned()
                .unwrap_or_else(|| slugify_id("node", name))
        });

        let parent_raw = parent_col
            .and_then(|c| row.get(c))
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        label_to_uuid.insert(name.to_ascii_lowercase(), node_uuid.clone());

        let entry = nodes_by_uuid
            .entry(node_uuid.clone())
            .or_insert_with(|| TaxonomyNodeInput {
                node_uuid: node_uuid.clone(),
                label: name.to_string(),
                parent_uuid: None,
                secondary_parents: Vec::new(),
                rules: BTreeMap::new(),
            });

        if let Some(p_ref) = parent_raw {
            raw_parent_refs.push((node_uuid.clone(), p_ref));
        }

        if let (Some(rk_col), Some(rv_col)) = (rule_key_col, rule_val_col) {
            let rk = row.get(rk_col).map(|s| s.trim()).unwrap_or("");
            let rv = row.get(rv_col).map(|s| s.trim()).unwrap_or("");
            if !rk.is_empty() && !rv.is_empty() {
                entry.rules.insert(rk.to_string(), parse_csv_rule_value(rv));
            }
        }
    }

    // Resolve parent references by exact node_uuid OR by label (creating implicit root parent if referenced by name).
    for (child_uuid, parent_ref) in raw_parent_refs {
        let resolved_parent = if nodes_by_uuid.contains_key(&parent_ref) {
            parent_ref.clone()
        } else if let Some(mapped) = label_to_uuid.get(&parent_ref.to_ascii_lowercase()) {
            mapped.clone()
        } else {
            let auto_uuid = slugify_id("node", &parent_ref);
            label_to_uuid.insert(parent_ref.to_ascii_lowercase(), auto_uuid.clone());
            nodes_by_uuid
                .entry(auto_uuid.clone())
                .or_insert_with(|| TaxonomyNodeInput {
                    node_uuid: auto_uuid.clone(),
                    label: parent_ref.clone(),
                    parent_uuid: None,
                    secondary_parents: Vec::new(),
                    rules: BTreeMap::new(),
                });
            auto_uuid
        };
        if let Some(child) = nodes_by_uuid.get_mut(&child_uuid) {
            child.parent_uuid = Some(resolved_parent);
        }
    }

    Ok(nodes_by_uuid.into_values().collect())
}

fn parse_path_based_csv(
    rows: &[Vec<String>],
    path_col: Option<usize>,
    rule_key_col: Option<usize>,
    rule_val_col: Option<usize>,
) -> Result<Vec<TaxonomyNodeInput>, String> {
    let has_header = path_col.is_some();
    let p_col = path_col.unwrap_or(0);
    let start_idx = if has_header { 1 } else { 0 };

    let mut nodes_by_uuid: BTreeMap<String, TaxonomyNodeInput> = BTreeMap::new();

    for row in &rows[start_idx..] {
        let raw_path = row.get(p_col).map(|s| s.trim()).unwrap_or("");
        if raw_path.is_empty() {
            continue;
        }
        let sep = if raw_path.contains('>') { '>' } else { '/' };
        let segments: Vec<&str> = raw_path
            .split(sep)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if segments.is_empty() {
            continue;
        }

        let mut parent_uuid: Option<String> = None;
        let mut path_accum = String::new();
        let mut leaf_uuid = String::new();

        for (depth, seg) in segments.iter().enumerate() {
            if depth > 0 {
                path_accum.push('/');
            }
            path_accum.push_str(seg);
            let node_uuid = slugify_id("path", &path_accum);
            nodes_by_uuid
                .entry(node_uuid.clone())
                .or_insert_with(|| TaxonomyNodeInput {
                    node_uuid: node_uuid.clone(),
                    label: (*seg).to_string(),
                    parent_uuid: parent_uuid.clone(),
                    secondary_parents: Vec::new(),
                    rules: BTreeMap::new(),
                });
            parent_uuid = Some(node_uuid.clone());
            leaf_uuid = node_uuid;
        }

        if let (Some(rk_col), Some(rv_col)) = (rule_key_col, rule_val_col) {
            let rk = row.get(rk_col).map(|s| s.trim()).unwrap_or("");
            let rv = row.get(rv_col).map(|s| s.trim()).unwrap_or("");
            if !rk.is_empty() && !rv.is_empty() {
                if let Some(leaf) = nodes_by_uuid.get_mut(&leaf_uuid) {
                    leaf.rules.insert(rk.to_string(), parse_csv_rule_value(rv));
                }
            }
        }
    }

    Ok(nodes_by_uuid.into_values().collect())
}

fn parse_csv_rule_value(raw: &str) -> Value {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("true") {
        return Value::Bool(true);
    }
    if trimmed.eq_ignore_ascii_case("false") {
        return Value::Bool(false);
    }
    if let Ok(i) = trimmed.parse::<i64>() {
        return json!(i);
    }
    if let Ok(f) = trimmed.parse::<f64>() {
        if f.is_finite() {
            return json!(f);
        }
    }
    Value::String(trimmed.to_string())
}

/// Minimal RFC 4180 CSV parser (100% pure Rust, supports quoted commas and escaped double quotes).
pub fn parse_csv_rows(input: &str) -> Result<Vec<Vec<String>>, String> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(ch);
            }
        } else {
            match ch {
                '"' if field.is_empty() => {
                    in_quotes = true;
                }
                ',' => {
                    row.push(std::mem::take(&mut field));
                }
                '\r' => {
                    if chars.peek() == Some(&'\n') {
                        chars.next();
                    }
                    row.push(std::mem::take(&mut field));
                    if row.iter().any(|c| !c.trim().is_empty()) {
                        rows.push(std::mem::take(&mut row));
                    } else {
                        row.clear();
                    }
                }
                '\n' => {
                    row.push(std::mem::take(&mut field));
                    if row.iter().any(|c| !c.trim().is_empty()) {
                        rows.push(std::mem::take(&mut row));
                    } else {
                        row.clear();
                    }
                }
                _ => field.push(ch),
            }
        }
    }

    if in_quotes {
        return Err("unterminated quoted CSV field".to_string());
    }

    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        if row.iter().any(|c| !c.trim().is_empty()) {
            rows.push(row);
        }
    }

    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drafts_plain_english_with_acls_rules_and_blast_radius() {
        let req = SetupDraftRequest {
            description: "We have Support, Warehouse, and Finance. Support shouldn't see Finance or Payroll, and max auto-refund is 2000. Sales can read Pricing up to 15% max discount.".to_string(),
            company_name: Some("Acme Retail".to_string()),
            template_id: None,
        };
        let preview = draft_setup_from_plain_english(&req);

        assert!(preview.requires_human_confirmation);
        assert_eq!(preview.company_root, "Acme Retail");

        let labels: BTreeSet<&str> = preview.branches.iter().map(|b| b.label.as_str()).collect();
        for expected in ["Acme Retail", "Support", "Warehouse", "Finance", "Payroll", "Sales", "Pricing"] {
            assert!(labels.contains(expected), "missing branch '{expected}' in {labels:?}");
        }

        // Verify numeric policy thresholds attached to ETC branches.
        let support_branch = preview.branches.iter().find(|b| b.label == "Support").unwrap();
        assert_eq!(support_branch.rules.get("max_auto_refund"), Some(&json!(2000)));

        let pricing_branch = preview.branches.iter().find(|b| b.label == "Pricing").unwrap();
        assert_eq!(pricing_branch.rules.get("max_discount_pct"), Some(&json!(15)));

        // Verify Deny rules for Support on Finance and Payroll.
        assert!(preview.acl_rules.iter().any(|r| {
            r.principal_label == "Support"
                && r.branch_label == "Finance"
                && r.effect == GrantEffect::Deny
        }));
        assert!(preview.acl_rules.iter().any(|r| {
            r.principal_label == "Support"
                && r.branch_label == "Payroll"
                && r.effect == GrantEffect::Deny
        }));

        // Verify computed blast radius via TaxonomySkeleton::compile + evaluate_acl.
        let support_preview = preview
            .agent_previews
            .iter()
            .find(|p| p.principal_label == "Support")
            .expect("support blast radius preview");
        assert!(support_preview.can_see.contains(&"Support".to_string()));
        assert!(support_preview.can_see.contains(&"Warehouse".to_string()));
        assert!(support_preview.blocked_from.contains(&"Finance".to_string()));
        assert!(support_preview.blocked_from.contains(&"Payroll".to_string()));

        let sales_preview = preview
            .agent_previews
            .iter()
            .find(|p| p.principal_label == "Sales")
            .expect("sales blast radius preview");
        assert!(sales_preview.can_see.contains(&"Pricing".to_string()));
        assert!(sales_preview.can_see.contains(&"Sales".to_string()));
        assert!(sales_preview.blocked_from.contains(&"Finance".to_string()));
        assert!(sales_preview.blocked_from.contains(&"Payroll".to_string()));
    }

    #[test]
    fn parses_hide_block_and_approval_threshold_patterns() {
        let req = SetupDraftRequest {
            description: "Departments: Engineering, HR, Legal. Hide Payroll from Engineering. Block Marketing from Legal. Discount floor 10% and approval above 5000.".to_string(),
            company_name: None,
            template_id: None,
        };
        let preview = draft_setup_from_plain_english(&req);
        assert!(preview.requires_human_confirmation);
        assert!(preview.acl_rules.iter().any(|r| {
            r.principal_label == "Engineering"
                && r.branch_label == "Payroll"
                && r.effect == GrantEffect::Deny
        }));
        assert!(preview.acl_rules.iter().any(|r| {
            r.principal_label == "Marketing"
                && r.branch_label == "Legal"
                && r.effect == GrantEffect::Deny
        }));

        let has_floor = preview
            .branches
            .iter()
            .any(|b| b.rules.get("discount_floor_pct") == Some(&json!(10)));
        let has_approval = preview
            .branches
            .iter()
            .any(|b| b.rules.get("approval_threshold") == Some(&json!(5000)));
        assert!(has_floor, "expected discount_floor_pct = 10");
        assert!(has_approval, "expected approval_threshold = 5000");
    }

    #[test]
    fn all_builtin_starter_templates_compile_cleanly() {
        let templates = builtin_starter_templates();
        assert_eq!(templates.len(), 5);
        let ids: Vec<&str> = templates.iter().map(|t| t.id.as_str()).collect();
        assert_eq!(
            ids,
            vec![
                "support-ops",
                "sales-pricing",
                "hr-policies",
                "ecommerce-catalog",
                "billing_credits",
            ]
        );

        for tpl in &templates {
            let inputs: Vec<TaxonomyNodeInput> =
                tpl.branches.iter().map(DraftBranch::to_taxonomy_input).collect();
            let skel = TaxonomySkeleton::compile(inputs)
                .unwrap_or_else(|e| panic!("template '{}' failed to compile: {e}", tpl.id));
            assert!(skel.nodes().len() >= 5);
            assert!(
                tpl.acl_rules.iter().any(|r| r.effect == GrantEffect::Deny),
                "template '{}' must contain explicit Deny rules",
                tpl.id
            );
        }
    }

    #[test]
    fn parses_column_based_and_path_based_csv_taxonomies() {
        let col_csv = "\
name,parent,rule_key,rule_value
Acme,,currency,INR
Support,Acme,max_auto_refund,2000
Finance,Acme,require_mfa,true
Payroll,Finance,sensitivity,restricted_pii
";
        let col_nodes = parse_csv_taxonomy(col_csv).expect("column CSV must parse");
        let skel = TaxonomySkeleton::compile(col_nodes).expect("column CSV must compile");
        let payroll = skel
            .nodes()
            .values()
            .find(|n| n.label == "Payroll")
            .expect("payroll node");
        let eff = skel.resolve_effective_rules(&payroll.node_uuid).unwrap();
        assert_eq!(eff.get("currency"), Some(&json!("INR")));
        assert_eq!(eff.get("require_mfa"), Some(&json!(true)));
        assert_eq!(eff.get("sensitivity"), Some(&json!("restricted_pii")));

        let path_csv = "\
path,rule_key,rule_value
India Retail / Electronics / Audio,warranty_days,365
India Retail / Electronics / Audio,max_auto_refund,500
India Retail / Apparel,return_window_days,60
";
        let path_nodes = parse_csv_taxonomy(path_csv).expect("path CSV must parse");
        let p_skel = TaxonomySkeleton::compile(path_nodes).expect("path CSV must compile");
        let audio = p_skel
            .nodes()
            .values()
            .find(|n| n.label == "Audio")
            .expect("audio leaf");
        assert_eq!(audio.depth, 2);
        assert_eq!(audio.rules.get("warranty_days"), Some(&json!(365)));
        assert_eq!(audio.rules.get("max_auto_refund"), Some(&json!(500)));

        // Also support headerless path-only CSV!
        let headerless = "India Retail / Electronics / Audio\nIndia Retail / Home\n";
        let h_nodes = parse_csv_taxonomy(headerless).expect("headerless path CSV must parse");
        assert_eq!(h_nodes.len(), 4);
    }
}
