"""The package hierarchy describes enforced dependency directions."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALLOWED = {
    "game": {"game"},
    "encoding": {"encoding", "game"},
    "policy": {"policy", "encoding", "game"},
    "monitoring": {"monitoring", "policy", "encoding", "game"},
    "replay": {"replay", "monitoring", "policy", "encoding", "game"},
    "replay_next": {"replay_next", "replay", "monitoring", "game"},
    "training": {"training", "monitoring", "policy", "encoding", "game"},
    "cli": set(),
}
REPLAY_ALLOWED = {
    "validation": {"validation"},
    "evidence": {"evidence", "validation"},
    "ingestion": {"ingestion", "validation"},
    "recovery": {"recovery", "evidence", "validation"},
    "execution": {"execution", "recovery", "evidence", "validation"},
}


def test_package_dependencies_follow_the_declared_direction():
    violations = []
    for path in (ROOT / "src/autospire").rglob("*.py"):
        relative = path.relative_to(ROOT / "src/autospire")
        if len(relative.parts) < 2:
            continue
        owner = relative.parts[0]
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    parent = ["autospire", *relative.parent.parts]
                    parent = parent[:len(parent) - node.level + 1]
                    name = ".".join([*parent, *([node.module] if node.module else [])])
                else:
                    name = node.module or ""
                imports = ([f"{name}.{alias.name}" for alias in node.names]
                           if name == "autospire" else [name])
            else:
                continue
            for name in imports:
                if name.startswith("scripts.") or name == "scripts":
                    violations.append(f"{relative}:{node.lineno} imports scripts")
                if name.startswith("autospire.") and owner != "cli":
                    dependency = name.split(".")[1]
                    if dependency not in ALLOWED[owner]:
                        violations.append(f"{relative}:{node.lineno}: {owner} -> {dependency}")
                    if owner == "replay" and name.startswith("autospire.replay."):
                        source_group = relative.parts[1]
                        target_group = name.split(".")[2]
                        if (source_group in REPLAY_ALLOWED
                                and target_group not in REPLAY_ALLOWED[source_group]):
                            violations.append(
                                f"{relative}:{node.lineno}: {source_group} -> {target_group}")
    assert not violations, "\n".join(violations)
