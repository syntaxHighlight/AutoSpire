"""Build an offline review queue. No candidate is published by this module."""

import json
import re
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path
from typing import Any

from .mechanism_review import reviewed_effects
from .rust_session import _library_filename, _load_rust_library
from .training_vocabulary import native_catalog

# Match the entity types accepted by training/rows.rs::is_source.
_SOURCES = {"CARD", "POTION", "RELIC", "POWER", "MONSTER", "ORB", "EVENT"}


def card_handlers(crates: Path) -> dict[str, list[str]]:
    """Locate explicit registrations, without guessing names or inferring effects."""
    @cache
    def functions(source: Path) -> set[str]:
        text = re.sub(r"//[^\n]*", "", source.read_text())
        return set(re.findall(r"\bfn\s+(\w+)\b", text))

    ids = (crates / "sts2-core/src/card_ids_generated.rs").read_text()
    names = dict(re.findall(r'Self::(\w+)\s*=>\s*"([A-Z0-9_]+)"', ids))
    handlers: dict[str, set[str]] = defaultdict(set)
    pattern = re.compile(r"\(\s*CardId::(\w+),\s*(\w+)::(\w+)\s+as\s+PlayCardFn")
    for registry in (crates / "sts2-content/src/cards").glob("*/mod.rs"):
        text = re.sub(r"//[^\n]*", "", registry.read_text())
        for variant, module, function in pattern.findall(text):
            source = registry.with_name(module + ".rs")
            if variant not in names or not source.is_file():
                continue
            if function in functions(source):
                handlers["CARD." + names[variant]].add(f"{source.relative_to(crates)}#{function}")
    return {key: sorted(values) for key, values in handlers.items()}


def review_queue(
    definitions: list[str], old: set[str], review: dict[str, Any],
    templates: dict[str, list[dict[str, Any]]], handlers: dict[str, list[str]],
) -> list[dict[str, Any]]:
    rows = []
    for key in sorted(definitions):
        kind = key.partition(".")[0]
        record = review["reviews"].get(key, {})
        status = record.get("status", "unreviewed")
        forms = templates.get(key, [])
        numeric = [
            sorted(name for name, value in form.items() if type(value) in (int, float)) for form in forms
        ]
        rules = handlers.get(key, [])
        if kind not in _SOURCES:
            queue = "identity_only"
        elif status == "reviewed":
            queue = "complete"
        elif key in review["excluded"]:
            queue = "exception"
        elif kind == "CARD" and len(rules) == 1 and any(numeric):
            queue = "card_review" if status == "partial" else "card_extract"
        elif kind == "CARD":
            queue = "card_evidence"
        else:
            queue = "source_review"
        rows.append({
            "id": key, "queue": queue, "status": status, "legacy_review_id": key in old,
            "rule_candidates": rules, "numeric_stats_by_form": numeric,
            "review": record, "caution": review["excluded"].get(key),
        })
    return rows


def build_plan(root: Path) -> dict[str, Any]:
    fork = root / "vendor/spire-sim"
    lib = _load_rust_library(str(fork / "target/campaign/release" / _library_filename()))
    catalog = native_catalog(lib, fork)
    static = root / "data/static"
    review = json.loads((static / "v114-mechanisms.json").read_bytes())
    published = reviewed_effects(root)
    if missing := published.keys() - set(catalog["definitions"]):
        raise ValueError(f"Missing reviewed sources: {sorted(missing)}")
    old = json.loads((static / "reviewed-mechanism-tags-24724944.json").read_bytes())
    build = fork / "target/campaign-build" / review["build"]

    def public(kind: str) -> dict[str, Any]:
        path = build / "versions" / f"{catalog['game']}.{catalog['adapter']}.public-{kind}.json"
        data = json.loads(path.read_bytes())
        if any(data[k] != catalog[k] for k in ("game", "adapter")):
            raise ValueError(f"Foreign templates: {path}")
        return data[kind]

    templates = {k: [f.get("stats") or {} for f in faces] for k, faces in public("cards").items()}
    templates.update({k: [v.get("stats") or {}] for k, v in public("items").items()})
    rows = review_queue(
        catalog["definitions"], set(old["reviewed_model_ids"]), review, templates, card_handlers(build / "crates"),
    )
    return {
        **{k: catalog[k] for k in ("game", "adapter", "rules")}, "build": review["build"],
        "counts": dict(Counter(row["queue"] for row in rows)), "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(build_plan(Path.cwd()), ensure_ascii=False, indent=2))
