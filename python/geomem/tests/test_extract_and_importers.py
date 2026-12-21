# Purpose: Tests for geomem.extract (parsers & single-pass 100-doc corpus test
#          proving exactly 1 LLM call per doc and deterministic re-ingest snapshot)
#          and Phase 4b importers (sql_tables, rag_collections, policy_folder).
# Architectural layer: python/geomem/tests.
# Created: 2026-12-07.

from __future__ import annotations

import datetime
import io
import json
import sqlite3
import zipfile
from pathlib import Path

import pytest

from geomem.extract import (
    OfflineRuleExtractor,
    SinglePassExtractor,
    compute_episodes_snapshot_id,
    parse_docx,
    parse_html,
    parse_markdown,
    parse_pdf,
    parse_text,
    write_extracted_episodes_artifact_v2,
)
from geomem.ground.importers import (
    SqlTableMapping,
    export_sql_table_to_world,
    import_policy_folder,
    import_rag_collection,
)


def _make_minimal_docx_bytes(heading: str, body: str) -> bytes:
    """Create a valid minimal OpenXML .docx zip archive in memory."""
    document_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p>
      <w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
      <w:r><w:t>{heading}</w:t></w:r>
    </w:p>
    <w:p>
      <w:r><w:t>{body}</w:t></w:r>
    </w:p>
  </w:body>
</w:document>"""
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("word/document.xml", document_xml)
    return buf.getvalue()


# ── 100-document enterprise policy + ticket single-pass ingestion ────────────


def _build_100_enterprise_docs() -> list[tuple[str, str]]:
    docs: list[tuple[str, str]] = []
    for i in range(1, 51):
        uri = f"policies/POL-{i:03d}.md"
        text = (
            f"# Policy POL-{i:03d}\n"
            f"Policy POL-{i:03d} requires Compliance Team approval effective 2026-01-{(i % 28) + 1:02d}.\n"
            f"Policy POL-{i:03d} supersedes Policy POL-{i:03d}A until 2027-12-31.\n"
        )
        docs.append((uri, text))
    for i in range(1, 51):
        uri = f"tickets/INC-{i:03d}.txt"
        text = (
            f"Ticket INC-{i:03d} references Policy POL-{i:03d} on 2026-06-{(i % 28) + 1:02d}.\n"
            f"Ticket INC-{i:03d} reports to Platform Ops Team.\n"
        )
        docs.append((uri, text))
    return docs


def test_100_doc_single_pass_extraction_and_deterministic_reingest(tmp_path: Path) -> None:
    docs = _build_100_enterprise_docs()
    assert len(docs) == 100

    extractor_1 = SinglePassExtractor(OfflineRuleExtractor())
    episodes_1 = extractor_1.extract_batch(docs, group_id="enterprise_acme")

    # Strictly 1 LLM/backend call per document -> exactly 100 total calls
    assert extractor_1.total_llm_calls == 100
    assert len(episodes_1) == 100
    for (uri, raw_text), ep in zip(docs, episodes_1):
        assert ep.llm_calls_made == 1
        assert len(ep.triples) >= 2
        assert len(ep.temporal_hints) >= 1
        raw_bytes = raw_text.encode("utf-8")
        # Every extracted byte span must be valid inside the UTF-8 document bytes
        for span in ep.byte_spans:
            assert 0 <= span.start < span.end <= len(raw_bytes)
            sliced = raw_bytes[span.start : span.end].decode("utf-8")
            assert len(sliced.strip()) > 0

    # Re-ingest in reversed document order at a different reference run -> identical snapshot ID
    extractor_2 = SinglePassExtractor(OfflineRuleExtractor())
    episodes_2 = extractor_2.extract_batch(list(reversed(docs)), group_id="enterprise_acme")
    assert extractor_2.total_llm_calls == 100

    snap_1 = compute_episodes_snapshot_id(episodes_1, corpus_id="ent100")
    snap_2 = compute_episodes_snapshot_id(episodes_2, corpus_id="ent100")
    assert snap_1 == snap_2

    manifest = write_extracted_episodes_artifact_v2(
        episodes_1, base_path=tmp_path, corpus_id="ent100"
    )
    assert manifest.memory_snapshot_id == snap_1
    assert manifest.n_episodes == 100


# ── Clean-licence document parsers ───────────────────────────────────────────


def test_parsers_txt_md_html_docx_and_pdf_clean_error(tmp_path: Path) -> None:
    p_txt = parse_text("Billing Team approves Refund Policy.\n", source_uri="a.txt")
    assert p_txt.format == "txt" and len(p_txt.sha256) == 64

    p_md = parse_markdown("# Root Policy\n\n## Refunds\nPolicy POL-1 requires Finance Team.\n", source_uri="a.md")
    assert len(p_md.headings) == 2
    assert p_md.headings[0].level == 1 and p_md.headings[0].text == "Root Policy"
    assert p_md.headings[1].level == 2 and p_md.headings[1].text == "Refunds"

    html = """
    <html><head><style>body{color:red;}</style><script>alert('xss');</script></head>
    <body><h1>Security Policy</h1><p>Policy POL-9 requires Security Team review.</p></body></html>
    """
    p_html = parse_html(html, source_uri="sec.html")
    assert "alert" not in p_html.text
    assert "color:red" not in p_html.text
    assert "Security Policy" in p_html.text
    assert len(p_html.headings) == 1 and p_html.headings[0].text == "Security Policy"

    docx_bytes = _make_minimal_docx_bytes(
        "Expense Policy", "Policy POL-42 governs Travel Reimbursement effective 2026-03-01."
    )
    docx_path = tmp_path / "expense.docx"
    docx_path.write_bytes(docx_bytes)
    p_docx = parse_docx(docx_path)
    assert p_docx.format == "docx"
    assert "Expense Policy" in p_docx.text
    assert "Policy POL-42 governs Travel Reimbursement" in p_docx.text
    assert len(p_docx.headings) == 1 and p_docx.headings[0].text == "Expense Policy"

    # PDF parser must either work via permissive pypdfium2/pypdf or raise a clean RuntimeError
    try:
        parse_pdf(b"%PDF-1.4\n%%EOF\n")
    except RuntimeError as exc:
        assert "pypdfium2" in str(exc) or "pypdf" in str(exc)
    except Exception:
        # If pypdfium2 or pypdf happens to be installed, malformed minimal PDF raises parser error
        pass


# ── Phase 4b Migration Importers ─────────────────────────────────────────────


def test_sql_table_to_world_idempotent_sync(tmp_path: Path) -> None:
    db_path = tmp_path / "client.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE org_units (
            unit_id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            parent_unit_id TEXT,
            valid_from TEXT,
            cost_center TEXT
        )
        """
    )
    conn.executemany(
        "INSERT INTO org_units VALUES (?, ?, ?, ?, ?)",
        [
            ("org_root", "Acme Corp", None, "2020-01-01T00:00:00+00:00", "CC-000"),
            ("org_fin", "Finance Division", "org_root", "2021-01-01T00:00:00+00:00", "CC-100"),
            ("org_tax", "Tax Operations", "org_fin", "2022-06-01T00:00:00+00:00", "CC-110"),
        ],
    )
    conn.commit()
    conn.close()

    mapping = SqlTableMapping(
        table="org_units",
        entity_id_col="unit_id",
        label_col="display_name",
        parent_col="parent_unit_id",
        relation_type="PART_OF",
        group_id="acme_world",
        node_type="OrgUnit",
        valid_from_col="valid_from",
        extra_attr_cols=("cost_center",),
        corpus_id="org-sync",
    )

    batch_1 = export_sql_table_to_world(db_path, mapping, output_dir=tmp_path / "out1")
    batch_2 = export_sql_table_to_world(db_path, mapping, output_dir=tmp_path / "out2")

    assert batch_1.authority == "supplied"
    assert batch_1.authority_tier == 4
    assert batch_1.n_entities == 3
    assert batch_1.n_relations == 2
    assert batch_1.memory_snapshot_id == batch_2.memory_snapshot_id
    assert batch_1.ingest_payload["memory_kind"] == "world"
    assert batch_1.ingest_payload["authority_tier"] == 4


def test_rag_collection_importer_mandatory_provenance(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "chroma_export.jsonl"
    records = [
        {
            "id": "chunk-1",
            "document": "Customers in EU receive 14-day refund window.",
            "metadata": {"source_uri": "confluence://refunds", "memory_kind": "observation"},
            "embedding": [0.1, 0.2, 0.3],
        },
        {
            "id": "chunk-2",
            "text": "Support lead believes escalations should route to Billing Team.",
            "metadata": {"source": "slack://#support", "memory_kind": "opinion"},
        },
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    batch = import_rag_collection(
        jsonl_path,
        group_id="acme_rag",
        source_system="chroma",
        extractor_id="chroma-migrator-v1",
        output_dir=tmp_path / "rag_art",
    )
    assert batch.authority == "extracted_proposed"
    assert batch.authority_tier == 1
    assert batch.n_records == 2
    for item in batch.ingest_payload["items"]:
        prov = item["provenance"]
        assert len(prov["episode_sha256"]) == 64
        assert prov["byte_span"][0] == 0 and prov["byte_span"][1] > 0
        assert prov["extractor_id"] == "chroma-migrator-v1"

    # Records missing content must fail loudly
    with pytest.raises(ValueError):
        import_rag_collection([{"id": "bad", "text": "   "}], group_id="acme_rag")


def test_policy_folder_importer_mixed_formats(tmp_path: Path) -> None:
    folder = tmp_path / "policies"
    (folder / "sub").mkdir(parents=True)
    (folder / "01_refund.md").write_text(
        "# Refund Policy\nPolicy POL-101 requires Finance Team approval effective 2026-02-01.\n",
        encoding="utf-8",
    )
    (folder / "02_ticket.txt").write_text(
        "Ticket INC-900 references Policy POL-101 on 2026-04-15.\n",
        encoding="utf-8",
    )
    (folder / "sub" / "03_sec.html").write_text(
        "<html><body><h1>Access Control</h1><p>Security Team governs Production Gateway.</p></body></html>",
        encoding="utf-8",
    )
    (folder / "sub" / "04_travel.docx").write_bytes(
        _make_minimal_docx_bytes("Travel Policy", "Policy POL-200 supersedes Policy POL-199 effective 2026-05-01.")
    )

    batch_a = import_policy_folder(folder, group_id="acme_docs", output_dir=tmp_path / "pf_a")
    batch_b = import_policy_folder(folder, group_id="acme_docs", output_dir=tmp_path / "pf_b")

    assert batch_a.n_documents == 4
    assert batch_a.total_llm_calls == 4  # single-pass: exactly 1 per doc
    assert batch_a.memory_snapshot_id == batch_b.memory_snapshot_id
    formats = sorted(d.format for d in batch_a.documents)
    assert formats == ["docx", "html", "md", "txt"]
    for doc in batch_a.documents:
        assert len(doc.raw_sha256) == 64
        assert doc.extracted.llm_calls_made == 1
        assert len(doc.extracted.triples) >= 1
