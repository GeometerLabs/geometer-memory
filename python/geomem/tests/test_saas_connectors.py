# Purpose: Comprehensive tests for no-code SaaS & folder connectors (`FolderTreeConnector`
#          and `SaasRecordConnector`): Google Drive / Notion / SharePoint / Confluence folder-to-ETC
#          mapping, Shopify / Zendesk / HubSpot syncing with `subject_id` tagging, PII warnings
#          without `subject_id`, and deterministic snapshot parity across shuffled inputs.
# Architectural layer: python/geomem/tests (offline stdlib-only connector test suite).

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from geomem.ground.importers import (
    FolderTreeConnector,
    PiiWarning,
    SaasRecordConnector,
)


# ── FolderTreeConnector: Google Drive local export & JSON payloads ───────────


def test_folder_tree_google_drive_local_directory_to_etc_and_world(tmp_path: Path) -> None:
    drive = tmp_path / "AcmeDrive"
    (drive / "Finance" / "Refunds").mkdir(parents=True)
    (drive / "Legal" / "Privacy").mkdir(parents=True)

    (drive / "Finance" / "Refunds" / "_rules.json").write_text(
        json.dumps({"max_refund_days": 30, "approval_required": True}),
        encoding="utf-8",
    )
    refund_text = (
        "# Standard Refund Policy\n"
        "Customers receive a 30-day refund window on unopened items.\n\n"
        "## Exceptions\n"
        "Enterprise contracts follow custom SLA clauses.\n"
    )
    (drive / "Finance" / "Refunds" / "refund_policy.md").write_text(
        refund_text, encoding="utf-8"
    )
    privacy_text = "DPDP section 12 erasure must purge all customer PII within 72 hours.\n"
    (drive / "Legal" / "Privacy" / "dpdp_erasure.txt").write_text(
        privacy_text, encoding="utf-8"
    )

    connector = FolderTreeConnector(provider="google_drive", root_label="Acme Drive")
    batch_a = connector.sync(drive, group_id="acme_corp", output_dir=tmp_path / "art_a")
    batch_b = connector.sync(drive, group_id="acme_corp", output_dir=tmp_path / "art_b")

    assert batch_a.authority == "supplied"
    assert batch_a.authority_tier == 4
    assert batch_a.provider == "google_drive"
    assert batch_a.memory_snapshot_id == batch_b.memory_snapshot_id
    assert batch_a.taxonomy_snapshot_id == batch_b.taxonomy_snapshot_id
    assert batch_a.artifact_dir is not None

    # ETC taxonomy nodes mirror the exact folder hierarchy with ultrametric prefix ancestry.
    skel = batch_a.compiled_skeleton
    assert "google_drive:root" in skel.nodes
    assert "google_drive:Finance" in skel.nodes
    assert "google_drive:Finance/Refunds" in skel.nodes
    assert "google_drive:Legal/Privacy" in skel.nodes

    fin_prefix = skel.nodes["google_drive:Finance"].prefix
    refunds_node = skel.nodes["google_drive:Finance/Refunds"]
    assert fin_prefix.is_ancestor_of(refunds_node.prefix)
    assert refunds_node.rules["max_refund_days"] == 30

    # Documents carry SHA-256 provenance and exact UTF-8 byte spans & heading spans.
    assert len(batch_a.documents) == 2
    by_title = {d.title: d for d in batch_a.documents}

    refund_doc = by_title["refund_policy"]
    assert refund_doc.branch_node_uuid == "google_drive:Finance/Refunds"
    assert refund_doc.branch_prefix_hex == refunds_node.prefix.to_hex()
    assert len(refund_doc.content_sha256) == 64
    raw_utf8 = refund_doc.content_text.encode("utf-8")
    assert refund_doc.byte_span == (0, len(raw_utf8))
    assert len(refund_doc.section_spans) == 2
    assert refund_doc.section_spans[0]["heading"] == "Standard Refund Policy"
    assert refund_doc.section_spans[1]["heading"] == "Exceptions"
    for sp in refund_doc.section_spans:
        assert 0 <= sp["start"] < sp["end"] <= len(raw_utf8)
        assert raw_utf8[sp["start"] : sp["end"]].decode("utf-8").strip()

    assert batch_a.ingest_payload["memory_kind"] == "world"
    assert batch_a.ingest_payload["authority_tier"] == 4
    assert len(batch_a.ingest_payload["taxonomy_nodes"]) == len(skel.nodes)


def test_folder_tree_notion_and_confluence_payload_deterministic_parity() -> None:
    notion_payload_1 = {
        "pages": [
            {
                "id": "pg-handbook",
                "title": "Company Handbook",
                "parent_id": None,
                "markdown": "# Company Handbook\nTop-level operating principles.\n",
            },
            {
                "id": "pg-support",
                "title": "Support Playbooks",
                "parent_id": "pg-handbook",
                "rules": {"sla_hours": 4},
            },
            {
                "id": "pg-escalations",
                "title": "Escalation Matrix",
                "parent_id": "pg-support",
                "markdown": "# Escalation Matrix\nSev-1 escalates to On-Call within 15 minutes.\n",
            },
        ]
    }
    # Reversed page order must yield byte-identical snapshot IDs and prefix codes.
    notion_payload_2 = {"pages": list(reversed(notion_payload_1["pages"]))}

    notion = FolderTreeConnector(provider="notion")
    b1 = notion.sync(notion_payload_1, group_id="acme_notion")
    b2 = notion.sync(notion_payload_2, group_id="acme_notion")

    assert b1.memory_snapshot_id == b2.memory_snapshot_id
    assert b1.taxonomy_snapshot_id == b2.taxonomy_snapshot_id
    assert "notion:pg-handbook" in b1.compiled_skeleton.nodes
    assert "notion:pg-support" in b1.compiled_skeleton.nodes
    assert b1.compiled_skeleton.nodes["notion:pg-handbook"].prefix.is_ancestor_of(
        b1.compiled_skeleton.nodes["notion:pg-support"].prefix
    )
    assert len(b1.documents) == 2

    # SharePoint path-based payload auto-materializes intermediate ETC folders.
    sp_payload = {
        "items": [
            {
                "id": "sp-1",
                "title": "Travel Policy",
                "path": "/Operations/Finance/Travel/travel_policy.md",
                "content": "# Travel Policy\nFlights over 6 hours qualify for Premium Economy.\n",
            }
        ]
    }
    sp_batch = FolderTreeConnector(provider="sharepoint").sync(
        sp_payload, group_id="acme_sp"
    )
    assert "sharepoint:path:Operations/Finance/Travel" in sp_batch.compiled_skeleton.nodes
    assert sp_batch.documents[0].branch_node_uuid == "sharepoint:path:Operations/Finance/Travel"


# ── SaasRecordConnector: Shopify / Zendesk / HubSpot ─────────────────────────


def test_saas_shopify_sync_subject_tagging_links_and_snapshot_parity(tmp_path: Path) -> None:
    payload_1 = {
        "refund_policies": [
            {
                "id": "pol-standard",
                "title": "30-Day Return Policy",
                "return_window_days": 30,
                "restocking_fee_pct": 0,
                "body": "Full refund within 30 days of delivery.",
                "updated_at": "2026-01-10T00:00:00Z",
            }
        ],
        "customers": [
            {
                "id": "c-101",
                "first_name": "Ananya",
                "last_name": "Rao",
                "email": "ananya@example.com",
                "phone": "+91-9800000001",
                "tier": "VIP",
                "total_spent": "1240.00",
                "currency": "USD",
            },
            {
                "id": "c-102",
                "first_name": "Liam",
                "last_name": "Chen",
                "email": "liam@example.com",
                "tier": "Standard",
                "total_spent": "85.00",
                "currency": "USD",
            },
        ],
        "orders": [
            {
                "id": "ord-5001",
                "order_number": "#5001",
                "customer_id": "c-101",
                "total_price": "240.00",
                "currency": "USD",
                "financial_status": "paid",
                "fulfillment_status": "fulfilled",
            },
            {
                "id": "ord-5002",
                "order_number": "#5002",
                "customer_id": "c-102",
                "total_price": "85.00",
                "currency": "USD",
                "financial_status": "refunded",
                "refund_status": "full",
            },
        ],
    }

    payload_shuffled = {
        "refund_policies": list(reversed(payload_1["refund_policies"])),
        "customers": list(reversed(payload_1["customers"])),
        "orders": list(reversed(payload_1["orders"])),
    }

    conn = SaasRecordConnector("shopify")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        b1 = conn.sync(payload_1, group_id="acme_store", output_dir=tmp_path / "shop1")
        b2 = conn.sync(payload_shuffled, group_id="acme_store", output_dir=tmp_path / "shop2")

    assert len(caught) == 0
    assert b1.warnings == []
    assert b1.authority == "supplied"
    assert b1.authority_tier == 4
    assert b1.memory_snapshot_id == b2.memory_snapshot_id
    assert b1.facts == b2.facts
    assert b1.episodes == b2.episodes
    assert b1.links == b2.links
    assert b1.subject_ids == ["customer:shopify:c-101", "customer:shopify:c-102"]

    # Every customer & order fact must carry the customer's `subject_id` for DPDP/GDPR erasure.
    customer_and_order_facts = [
        f
        for f in b1.facts
        if f["predicate"].startswith(("customer_", "order_"))
    ]
    assert len(customer_and_order_facts) > 0
    assert all(f["subject_id"] in b1.subject_ids for f in customer_and_order_facts)

    # Associative links connect orders to customers and governing refund policies.
    rel_types = {l["relation_type"] for l in b1.links}
    assert "ORDER_FOR_CUSTOMER" in rel_types
    assert "ORDER_GOVERNED_BY_POLICY" in rel_types


def test_saas_zendesk_and_hubspot_sync_with_associative_links() -> None:
    zd_payload = {
        "requesters": [
            {
                "id": "u-42",
                "name": "Priya Nair",
                "email": "priya@acme.test",
                "organization_id": "org-7",
                "locale": "en-IN",
            }
        ],
        "tickets": [
            {
                "id": "t-900",
                "requester_id": "u-42",
                "subject": "Delayed shipment for order #5001",
                "status": "open",
                "priority": "high",
                "channel": "email",
                "description": "Customer asked for expedited replacement.",
            }
        ],
    }
    zd_batch = SaasRecordConnector("zendesk").sync(zd_payload, group_id="acme_support")
    assert zd_batch.warnings == []
    assert zd_batch.subject_ids == ["customer:zendesk:u-42"]
    assert zd_batch.n_episodes == 2
    assert any(l["relation_type"] == "TICKET_REQUESTED_BY" for l in zd_batch.links)
    assert all(
        f["subject_id"] == "customer:zendesk:u-42"
        for f in zd_batch.facts
    )

    hs_payload_1 = {
        "tiers": [
            {
                "id": "enterprise",
                "name": "Enterprise",
                "sla_hours": 2,
                "max_discount_pct": 25,
                "support_channel": "dedicated_slack",
            }
        ],
        "companies": [
            {
                "id": "comp-1",
                "properties": {
                    "name": "Globex Industries",
                    "domain": "globex.example",
                    "industry": "Manufacturing",
                    "tier": "Enterprise",
                    "arr": 450000,
                },
            }
        ],
        "contacts": [
            {
                "id": "ct-1",
                "properties": {
                    "first_name": "Maya",
                    "last_name": "Verma",
                    "email": "maya@globex.example",
                    "job_title": "VP Procurement",
                    "company_id": "comp-1",
                },
            },
            {
                "id": "ct-2",
                "properties": {
                    "first_name": "Noah",
                    "last_name": "Patel",
                    "email": "noah@globex.example",
                    "job_title": "Security Lead",
                    "company_id": "comp-1",
                },
            },
        ],
    }
    hs_payload_2 = {
        "tiers": hs_payload_1["tiers"],
        "companies": hs_payload_1["companies"],
        "contacts": list(reversed(hs_payload_1["contacts"])),
    }

    hs_conn = SaasRecordConnector("hubspot")
    hs_b1 = hs_conn.sync(hs_payload_1, group_id="acme_crm")
    hs_b2 = hs_conn.sync(hs_payload_2, group_id="acme_crm")

    assert hs_b1.warnings == []
    assert hs_b1.memory_snapshot_id == hs_b2.memory_snapshot_id
    assert hs_b1.subject_ids == ["customer:hubspot:ct-1", "customer:hubspot:ct-2"]
    hs_rels = {l["relation_type"] for l in hs_b1.links}
    assert hs_rels == {"COMPANY_HAS_TIER", "CONTACT_BELONGS_TO_COMPANY"}


def test_saas_connector_warns_when_pii_appears_without_subject_id() -> None:
    # 1. Untagged Shopify order containing PII (`email` and `shipping_address`) and no `customer_id`/`subject_id`,
    #    plus a customer record whose `subject_id` was explicitly stripped (`None`).
    untagged_payload = {
        "customers": [
            {
                "id": "c-untagged",
                "subject_id": None,
                "email": "untagged@example.com",
                "phone": "+1-555-0100",
            }
        ],
        "orders": [
            {
                "id": "ord-guest",
                "email": "guest.buyer@example.com",
                "shipping_address": "123 Market St, Bengaluru",
                "total_price": "49.00",
            }
        ],
    }

    conn = SaasRecordConnector("shopify", emit_python_warnings=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        batch = conn.sync(untagged_payload, group_id="acme_pii_check")

    assert len(batch.warnings) == 2
    assert len(caught) == 2
    assert all(isinstance(w, PiiWarning) for w in batch.warnings)
    warned_by_type = {w.record_type: w for w in batch.warnings}
    assert "email" in warned_by_type["customer"].pii_fields
    assert "phone" in warned_by_type["customer"].pii_fields
    assert "email" in warned_by_type["order"].pii_fields
    assert "shipping_address" in warned_by_type["order"].pii_fields
    assert "subject_id" in warned_by_type["order"].message

    # 2. When auto_tag_subject_id=False and strict_pii_subject_id=True, missing subject_id raises loudly.
    strict_conn = SaasRecordConnector(
        "hubspot",
        auto_tag_subject_id=False,
        strict_pii_subject_id=True,
        emit_python_warnings=False,
    )
    with pytest.raises(ValueError, match="subject_id"):
        strict_conn.sync(
            {
                "contacts": [
                    {
                        "id": "ct-99",
                        "properties": {"email": "strict@example.com", "first_name": "Strict"},
                    }
                ]
            },
            group_id="acme_strict",
        )
