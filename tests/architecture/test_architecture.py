"""Keep domain packages independent of commands, tooling and higher layers."""

import ast
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src"
ALLOWED = {
    "game": {"game"},
    "encoding": {"encoding", "game"},
    "policy": {"policy", "encoding", "game"},
    "monitoring": {"monitoring", "policy", "encoding", "game"},
    "replay": {"replay", "monitoring", "game"},
    "training": {"training", "monitoring", "policy", "encoding", "game"},
    "cli": {"cli", "training", "replay", "monitoring", "policy", "encoding", "game"},
}
REPLAY_ALLOWED = {
    "source": {"source", "snapshot"},
    "ingestion": {"ingestion", "source"},
    "playback": {"playback", "ir", "package", "runtime", "snapshot"},
    "compilation": {"compilation", "source", "playback", "ir", "package", "runtime", "snapshot", "artifacts"},
    "jobs": {"jobs", "compilation", "source", "playback", "ir", "package", "runtime", "snapshot", "artifacts"},
    "package": {"package", "ir", "playback", "runtime", "artifacts"},
    "artifacts": {"artifacts", "snapshot"},
    "runtime": {"runtime", "playback", "snapshot"},
    "snapshot": {"snapshot"},
    "config": {"config"},
    "ir": {"ir"},
}
# The dataset adapter reads admitted sources, packages and observation projections.
TRAINING_REPLAY_READS = {"replay.source.admission", "replay.source.storage", "replay.package",
                         "replay.artifacts.content_hash", "replay.playback.projection"}
# Certified transitions read the same frozen execution artifacts; no compiler access.
TRANSITION_REPLAY_READS = {
    "training/data/transition_export.py": {"replay.artifacts.read_bytes", "replay.package.read_package",
                                          "replay.source.storage.read_source"},
    "training/data/transitions.py": {"replay.playback.projection.boundary_projection"},
}
# The offline exporter reads pinned publications and invokes frozen playback;
# it must never depend on the compiler or mutate acquisition state.
PREPROCESSING_REPLAY_READS = {"replay.artifacts", "replay.package", "replay.snapshot",
                              "replay.runtime", "replay.source.storage",
                              "replay.playback.package", "replay.playback.verification",
                              "replay.playback.execution"}


def imports(path: Path) -> Iterator[tuple[str, int]]:
    package = path.relative_to(SOURCE).parent.parts
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, node.lineno
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                assert node.level <= len(package), f"{path}: import escapes its package"
                parent = package[:len(package) - node.level + 1]
                module = ".".join((*parent, *([node.module] if node.module else [])))
            else:
                module = node.module or ""
            for alias in node.names:
                yield module if alias.name == "*" else f"{module}.{alias.name}", node.lineno


def test_package_dependencies_follow_the_declared_direction() -> None:
    violations: list[str] = []
    for path in SOURCE.rglob("*.py"):
        relative = path.relative_to(SOURCE)
        owner = relative.parts[0]
        assert owner in ALLOWED, f"Declare the dependency direction for {relative}"
        for name, line in imports(path):
            dependency = name.split(".")[0]
            location = f"{relative}:{line}"
            if dependency in {"scripts", "tests", "experiments", "autospire"}:
                violations.append(f"{location}: imports {dependency}")
            if dependency not in ALLOWED:
                continue
            if dependency in ALLOWED[owner]:
                continue
            if (relative.as_posix() == "training/data/replay.py"
                    and any(name == module or name.startswith(module + ".")
                            for module in TRAINING_REPLAY_READS)):
                continue
            if name in TRANSITION_REPLAY_READS.get(relative.as_posix(), set()):
                continue
            if (relative.parts[:2] == ('training', 'preprocessing')
                    and any(name == module or name.startswith(module + '.')
                            for module in PREPROCESSING_REPLAY_READS)):
                continue
            violations.append(f"{location}: {owner} -> {name}")
    assert not violations, "\n".join(violations)


def test_replay_dependencies_keep_loading_and_playback_separate_from_compilation() -> None:
    violations: list[str] = []
    for path in (SOURCE / "replay").rglob("*.py"):
        relative = path.relative_to(SOURCE / "replay")
        if relative.name == "__init__.py" and len(relative.parts) == 1:
            continue
        owner = relative.parts[0] if len(relative.parts) > 1 else relative.stem
        assert owner in REPLAY_ALLOWED, f"Declare the replay dependency direction for {relative}"
        for name, line in imports(path):
            parts = name.split(".")
            if parts[0] == "replay" and len(parts) > 1 and parts[1] not in REPLAY_ALLOWED[owner]:
                violations.append(f"replay/{relative}:{line}: {owner} -> {name}")
    assert not violations, "\n".join(violations)


def test_production_model_has_no_retired_framework_dependency() -> None:
    retired = {'torch', 'transformers', 'tilelang'}
    violations = [f'{path.relative_to(SOURCE)}:{line}: {name}'
                  for path in SOURCE.rglob('*.py') for name, line in imports(path)
                  if name.split('.')[0] in retired]
    assert not violations, '\n'.join(violations)
