"""Tests for dynamic wavekit API introspection and Skill builder."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from fastmcp.skills.provider import SkillCatalogProvider

from wavekit_mcp.docs import SKILL_NAME, build_topic_map, build_wavekit_skill, get_api_docs


def test_dynamic_topic_map_discovers_wavekit_exports():
    topics = build_topic_map()
    assert "Waveform" in topics
    assert "VcdReader" in topics
    assert "FstReader" in topics
    assert "FsdbReader" in topics
    assert "Reader" in topics
    # Pattern submodule & exports discovered dynamically
    assert "pattern" in topics
    assert "Pattern" in topics
    assert "match" in topics


def test_get_api_docs_list_and_lookup():
    overview = get_api_docs()
    assert "Waveform" in overview
    assert "Pattern" in overview
    assert "open" in overview

    wf_doc = get_api_docs("Waveform")
    assert "# Waveform" in wf_doc
    assert "## Properties" in wf_doc
    assert "## Public methods" in wf_doc

    reader_doc = get_api_docs("VcdReader")
    assert "## Constructor" in reader_doc

    open_doc = get_api_docs("open")
    assert "# open" in open_doc

    unknown = get_api_docs("DefinitelyNotATopic")
    assert "Unknown topic" in unknown


def test_build_wavekit_skill_from_docs_dir(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    (docs_dir / "guides").mkdir(parents=True)
    (docs_dir / "index.md").write_text("# Wavekit Overview\n\nIntro text.\n", encoding="utf-8")
    (docs_dir / "guides" / "reader.md").write_text("# Reader Guide\n\nHow to load.\n", encoding="utf-8")
    (docs_dir / "guides" / "logo.png").write_bytes(b"\x89PNG")  # non-md ignored

    skill = build_wavekit_skill(docs_root=docs_dir)
    assert skill.name == SKILL_NAME
    assert "SKILL.md" in skill.files
    assert "references/index.md" in skill.files
    assert "references/guides/reader.md" in skill.files
    assert "references/guides/logo.png" not in skill.files
    skill_md = skill.files["SKILL.md"].decode("utf-8")
    assert "Wavekit Overview" in skill_md
    assert "Reader Guide" in skill_md

    # Compatible with FastMCP SkillCatalogProvider
    provider = SkillCatalogProvider([skill])
    assert provider is not None


def test_build_wavekit_skill_from_installed_wavekit():
    skill = build_wavekit_skill()
    assert skill.name == SKILL_NAME
    assert "SKILL.md" in skill.files
    assert "references/guides/reader.md" in skill.files
    assert "references/guides/pattern-matching.md" in skill.files
    # Non-analysis docs and mkdocstrings placeholders are excluded
    assert "references/contributing.md" not in skill.files
    assert "references/getting-started/installation.md" not in skill.files
    assert "references/reference/api.md" not in skill.files


def test_build_wavekit_skill_without_docs_dir_warns_gracefully(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    missing = tmp_path / "no_docs"
    with caplog.at_level(logging.WARNING, logger="wavekit_mcp.docs"):
        skill = build_wavekit_skill(docs_root=missing)

    assert skill.name == SKILL_NAME
    assert list(skill.files.keys()) == ["SKILL.md"]
    assert "run_code" in skill.files["SKILL.md"].decode("utf-8")
    assert "No bundled Markdown docs found" in caplog.text
