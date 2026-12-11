from __future__ import annotations

import ast
import re
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _extract_dict_keys(source_path: Path, target_name: str) -> set[str]:
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    for node in tree.body:
        value = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == target_name:
            value = node.value
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == target_name:
                    value = node.value
                    break
        if isinstance(value, ast.Dict):
            keys: set[str] = set()
            for key in value.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    keys.add(key.value)
            return keys
    raise AssertionError(f"Could not find dict literal '{target_name}' in {source_path}")


def _iter_markdown_files() -> list[Path]:
    files = [REPO_ROOT / "README.md"]
    files.extend(sorted((REPO_ROOT / "docs").rglob("*.md")))
    files.extend(sorted((REPO_ROOT / "examples").rglob("*.md")))
    return files


def test_all_relative_markdown_links_resolve() -> None:
    broken: list[str] = []
    for md_file in _iter_markdown_files():
        text = md_file.read_text(encoding="utf-8")
        text = _FENCED_CODE_RE.sub("", text)
        text = _INLINE_CODE_RE.sub("", text)
        for raw_target in _MD_LINK_RE.findall(text):
            target = raw_target.strip()
            if not target or target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            target_path_str = target.split("#", 1)[0].split("?", 1)[0]
            if not target_path_str:
                continue
            resolved = (md_file.parent / target_path_str).resolve()
            if not resolved.exists():
                rel_md = md_file.relative_to(REPO_ROOT)
                broken.append(f"{rel_md}: broken link -> {raw_target}")
    assert not broken, "Broken markdown links found:\n" + "\n".join(broken)


def test_top_level_docs_structure_is_clean() -> None:
    top_level_md = sorted(p.name for p in (REPO_ROOT / "docs").glob("*.md"))
    assert top_level_md == [
        "architecture.md",
        "developing.md",
        "getting-started.md",
    ]


def test_all_registered_models_indexed_and_unique_stems() -> None:
    registered_models = _extract_dict_keys(
        REPO_ROOT / "src" / "recbole3" / "model" / "__init__.py",
        "MODEL_TABLE",
    )
    index_text = (REPO_ROOT / "docs" / "models" / "README.md").read_text(encoding="utf-8")
    missing = sorted(name for name in registered_models if f"`{name}`" not in index_text)
    assert not missing, f"Models missing from docs/models/README.md: {missing}"

    models_root = REPO_ROOT / "docs" / "models"
    model_docs = sorted(p for p in models_root.rglob("*.md") if p.name != "README.md")
    stem_counts = Counter(p.stem for p in model_docs)
    duplicate_stems = sorted(stem for stem, count in stem_counts.items() if count > 1)
    assert not duplicate_stems, f"Duplicate model doc stems found under docs/models/: {duplicate_stems}"

    unlinked = [
        str(p.relative_to(models_root))
        for p in model_docs
        if p.relative_to(models_root).as_posix() not in index_text
    ]
    assert not unlinked, f"Model docs not linked in docs/models/README.md: {unlinked}"


def test_all_registered_models_have_dedicated_standard_docs() -> None:
    registered_models = _extract_dict_keys(
        REPO_ROOT / "src" / "recbole3" / "model" / "__init__.py",
        "MODEL_TABLE",
    )
    models_root = REPO_ROOT / "docs" / "models"
    doc_by_stem = {p.stem: p for p in models_root.rglob("*.md") if p.name != "README.md"}

    missing_docs = sorted(registered_models - set(doc_by_stem))
    assert not missing_docs, f"Models missing dedicated docs under docs/models/: {missing_docs}"

    required_sections = (
        "## Overview",
        "## Prerequisites",
        "## Quick Run",
        "## Key Configs",
        "## Notes & Pitfalls",
    )
    format_errors: list[str] = []
    for name in sorted(registered_models):
        doc_path = doc_by_stem[name]
        text = doc_path.read_text(encoding="utf-8")
        if "> **Paper**:" not in text and "> **Papers**:" not in text:
            format_errors.append(f"{doc_path.relative_to(REPO_ROOT)}: missing paper citation header")
        for heading in required_sections:
            if heading not in text:
                format_errors.append(f"{doc_path.relative_to(REPO_ROOT)}: missing section '{heading}'")
    assert not format_errors, "Model doc format issues:\n" + "\n".join(format_errors)


def test_all_registered_datasets_documented_and_configs_match_registries() -> None:
    registered_models = _extract_dict_keys(
        REPO_ROOT / "src" / "recbole3" / "model" / "__init__.py",
        "MODEL_TABLE",
    )
    registered_datasets = _extract_dict_keys(
        REPO_ROOT / "src" / "recbole3" / "dataset" / "__init__.py",
        "DATASET_TABLE",
    )
    getting_started = (REPO_ROOT / "docs" / "getting-started.md").read_text(encoding="utf-8")
    missing = sorted(name for name in registered_datasets if f"`{name}`" not in getting_started)
    assert not missing, f"Datasets missing from docs/getting-started.md: {missing}"

    model_yamls = {p.stem for p in (REPO_ROOT / "configs" / "model").glob("*.yaml")}
    dataset_yamls = {p.stem for p in (REPO_ROOT / "configs" / "dataset").glob("*.yaml")}
    assert model_yamls == registered_models
    assert dataset_yamls == registered_datasets
