"""Dynamic wavekit API introspection and FastMCP Skill builder."""

from __future__ import annotations

import functools
import importlib
import inspect
import logging
import pkgutil
import pydoc as _pydoc
from importlib.resources import files as resource_files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

from fastmcp import Skill

logger = logging.getLogger(__name__)

SKILL_NAME = "wavekit-usage"
SKILL_DESCRIPTION = (
    "Analyze hardware simulation waveforms (VCD, FST, FSDB) using wavekit in a "
    "persistent Python session via run_code, including signal queries, waveform "
    "statistics, X/Z analysis, and temporal pattern matching."
)


# ── Dynamic API introspection ─────────────────────────────────────────────────


@functools.lru_cache(maxsize=1)
def build_topic_map() -> dict[str, Any]:
    """Dynamically discover public wavekit API topics from the installed package."""
    import wavekit

    topics: dict[str, Any] = {}

    top_names = getattr(wavekit, "__all__", None)
    if top_names is None:
        top_names = [n for n in dir(wavekit) if not n.startswith("_")]

    for name in top_names:
        obj = getattr(wavekit, name, None)
        if obj is not None:
            topics[name] = obj

    # Also pick up top-level public functions defined directly on wavekit
    # (e.g. wavekit.open) even if omitted from __all__.
    for name in dir(wavekit):
        if name.startswith("_") or name in topics:
            continue
        obj = getattr(wavekit, name, None)
        if inspect.isfunction(obj) and getattr(obj, "__module__", "").startswith("wavekit"):
            topics[name] = obj

    # Discover public submodules (e.g., wavekit.pattern, wavekit.readers)
    pkg_path = getattr(wavekit, "__path__", None)
    if pkg_path is not None:
        for mod_info in sorted(pkgutil.iter_modules(pkg_path), key=lambda m: m.name):
            if mod_info.name.startswith("_"):
                continue
            full_mod_name = f"wavekit.{mod_info.name}"
            try:
                submod = importlib.import_module(full_mod_name)
            except Exception as exc:
                logger.debug("Skipping submodule %s during introspection: %s", full_mod_name, exc)
                continue

            if mod_info.name not in topics:
                topics[mod_info.name] = submod

            sub_exports = getattr(submod, "__all__", None)
            if sub_exports:
                for sym in sub_exports:
                    obj = getattr(submod, sym, None)
                    if obj is None or topics.get(sym) is obj:
                        continue
                    key = sym if sym not in topics else f"{mod_info.name}.{sym}"
                    topics[key] = obj

    # Include base Reader class if available and not already listed
    if "Reader" not in topics:
        try:
            readers_base = importlib.import_module("wavekit.readers.base")
            reader_cls = getattr(readers_base, "Reader", None)
            if reader_cls is not None:
                topics["Reader"] = reader_cls
        except Exception:
            pass

    return topics


def get_api_docs(topic: str = "") -> str:
    """Return dynamically introspected wavekit API documentation."""
    topic_map = build_topic_map()

    if not topic:
        lines = ["Available wavekit API topics (pass as topic= argument):", ""]
        for name, obj in topic_map.items():
            summary = _first_doc_line(obj)
            kind = _object_kind(obj)
            suffix = f" — {summary}" if summary else ""
            lines.append(f"- `{name}` ({kind}){suffix}")
        lines += ["", "Example: get_api_docs(topic='Waveform')"]
        return "\n".join(lines)

    if topic not in topic_map:
        return (
            f"Unknown topic '{topic}'.\n"
            f"Available: {', '.join(topic_map.keys())}"
        )

    return _render_api_docs(topic, topic_map[topic])


def _render_api_docs(topic: str, obj: Any) -> str:
    lines = [f"# {topic}", ""]
    doc = inspect.getdoc(obj)
    if doc:
        lines += [doc, ""]

    has_structured = False
    exports = getattr(obj, "__all__", None)
    if exports:
        has_structured = True
        lines += ["## Exports", ""]
        for name in exports:
            exported = getattr(obj, name, None)
            lines.append(_signature_line(name, exported))
        lines.append("")

    if inspect.isclass(obj):
        init_fn = getattr(obj, "__init__", None)
        if init_fn is not None and init_fn is not object.__init__:
            has_structured = True
            lines += ["## Constructor", "", _signature_line(topic, obj), ""]

        props = [
            (name, member)
            for name, member in inspect.getmembers(obj, lambda m: isinstance(m, property))
            if not name.startswith("_")
        ]
        if props:
            has_structured = True
            lines += ["## Properties", ""]
            for name, prop in props:
                summary = _first_doc_line(prop)
                lines.append(f"- `{name}`" + (f" — {summary}" if summary else ""))
            lines.append("")

        members = [
            (name, member)
            for name, member in inspect.getmembers(obj)
            if not name.startswith("_") and callable(member)
        ]
        if members:
            has_structured = True
            lines += ["## Public methods", ""]
            for name, member in members:
                lines.append(_signature_line(name, member))
            lines.append("")

    if not has_structured:
        rendered = _pydoc.render_doc(obj, renderer=_pydoc.plaintext)
        lines += [rendered[:12000]]
        if len(rendered) > 12000:
            lines.append("\n...[truncated]")

    return "\n".join(lines).rstrip()


def _object_kind(obj: Any) -> str:
    if inspect.ismodule(obj):
        return "module"
    if inspect.isclass(obj):
        return "class"
    if callable(obj):
        return "func"
    return "value"


def _signature_line(name: str, obj: Any) -> str:
    try:
        sig = str(inspect.signature(obj)) if callable(obj) else ""
    except (TypeError, ValueError):
        sig = ""
    summary = _first_doc_line(obj)
    return f"- `{name}{sig}`" + (f" — {summary}" if summary else "")


def _first_doc_line(obj: Any) -> str:
    doc = inspect.getdoc(obj) or ""
    return doc.splitlines()[0].strip() if doc else ""


# ── Skill builder from bundled wavekit/docs/ ──────────────────────────────────


def build_wavekit_skill(docs_root: Traversable | Path | None = None) -> Skill:
    """Build the wavekit-usage Skill from wavekit's bundled English Markdown docs.

    Reads ``importlib.resources.files("wavekit") / "docs"`` by default.
    If the installed wavekit package does not include bundled docs yet, logs a
    warning and returns a minimal workflow-only Skill.
    """
    if docs_root is None:
        try:
            docs_root = resource_files("wavekit").joinpath("docs")
        except Exception as exc:
            logger.warning("Could not locate wavekit package resources: %s", exc)
            docs_root = None

    ref_files: dict[str, str] = {}
    if docs_root is not None and docs_root.is_dir():
        for rel_path, content in _collect_markdown_files(docs_root):
            ref_files[f"references/{rel_path}"] = content

    if not ref_files:
        logger.warning(
            "No bundled Markdown docs found in wavekit/docs/. "
            "Publishing minimal workflow-only Skill; upgrade wavekit to include bundled docs."
        )

    instructions = _render_skill_instructions(ref_files)
    return Skill(
        name=SKILL_NAME,
        description=SKILL_DESCRIPTION,
        instructions=instructions,
        files=ref_files or None,
    )


_SKIP_FILENAMES = frozenset({"contributing.md", "installation.md"})


def _collect_markdown_files(root: Traversable | Path, prefix: str = "") -> list[tuple[str, str]]:
    collected: list[tuple[str, str]] = []
    entries = sorted(root.iterdir(), key=lambda p: p.name)
    for entry in entries:
        rel = f"{prefix}/{entry.name}" if prefix else entry.name
        if entry.is_dir():
            collected.extend(_collect_markdown_files(entry, rel))
        elif entry.is_file() and entry.name.endswith(".md"):
            if entry.name.lower() in _SKIP_FILENAMES:
                continue
            text = entry.read_text(encoding="utf-8")
            # Skip mkdocstrings placeholder files (covered dynamically by get_api_docs)
            if any(line.startswith("::: ") for line in text.splitlines()):
                continue
            collected.append((rel, text))
    return collected


def _doc_sort_key(item: tuple[str, str]) -> tuple[int, str]:
    path = item[0]
    if path.startswith("references/guides/"):
        return (0, path)
    if path.startswith("references/getting-started/"):
        return (1, path)
    if path == "references/examples.md":
        return (2, path)
    if path == "references/index.md":
        return (3, path)
    return (4, path)


def _extract_heading(markdown: str) -> str:
    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return ""


def _render_skill_instructions(ref_files: dict[str, str]) -> str:
    lines = [
        "# Wavekit Waveform Analysis",
        "",
        "Use `run_code(code, session_id='default', reset=False)` to analyze VCD, FST, and FSDB",
        "waveforms in a persistent Python session where `wavekit` is pre-imported.",
        "",
        "## Workflow",
        "",
        "1. Call `run_code(...)` directly — the `'default'` session is created automatically and keeps state across calls.",
        "2. Open waveform files once (e.g. `r = wavekit.open(path)` or `VcdReader`/`FstReader`/`FsdbReader`) and reuse the reader across calls; avoid `with ...:` if you want to keep it open.",
        "3. Print compact summaries (counts, ranges, histograms, first failing cycles, short slices) rather than full arrays.",
        "4. Use `get_api_docs(topic)` to inspect exact runtime signatures of the installed `wavekit` version.",
        "5. Use `reset=True` or `close_session(session_id)` when you want to clear state or release memory.",
    ]

    if ref_files:
        lines += [
            "",
            "## Bundled wavekit documentation",
            "",
            "Read these version-matched reference documents from this skill as needed:",
            "",
        ]
        for path, content in sorted(ref_files.items(), key=_doc_sort_key):
            title = _extract_heading(content)
            suffix = f" — {title}" if title else ""
            lines.append(f"- `{path}`{suffix}")

    return "\n".join(lines) + "\n"
