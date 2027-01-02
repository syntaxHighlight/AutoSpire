"""Static consistency tests across Dockerfile, GitHub Actions, shell scripts, and Python launcher."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

from autospire.cli.common import _IMAGE_SOURCE_ITEMS
from autospire.launcher import RUNTIME_ENV_DEFAULTS, clean_runtime_env

REPO_ROOT = Path(__file__).resolve().parents[2]


def _extract_env_defaults_cu126() -> str:
    text = (REPO_ROOT / "scripts/env_defaults.sh").read_text(encoding="utf-8")
    match = re.search(r'TORCH_CU126_VERSION="\$\{TORCH_CU126_VERSION:-([^}]+)\}"', text)
    assert match is not None, "TORCH_CU126_VERSION default not found in scripts/env_defaults.sh"
    return match.group(1)


def test_data_static_synced_at_directory_level_without_hardcoded_mechanism_filename() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    bootstrap = (REPO_ROOT / "scripts/bootstrap.sh").read_text(encoding="utf-8")
    docker_yml = (REPO_ROOT / ".github/workflows/docker.yml").read_text(encoding="utf-8")

    for label, content in (
        ("Dockerfile", dockerfile),
        ("scripts/bootstrap.sh", bootstrap),
        (".github/workflows/docker.yml", docker_yml),
    ):
        assert "v115-mechanisms.json" not in content, f"Hardcoded mechanism file in {label}"

    assert "COPY data/static /workspace/AutoSpire/data/static" in dockerfile
    assert 'cp -a "$extracted/data/static" "$dest/data/static"' in bootstrap
    assert '"data/static/**"' in docker_yml
    assert "data/static" in _IMAGE_SOURCE_ITEMS
    assert all("v115-mechanisms.json" not in item for item in _IMAGE_SOURCE_ITEMS)


def test_torch_cu126_version_is_single_sourced_and_consistent() -> None:
    expected = _extract_env_defaults_cu126()

    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    docker_match = re.search(r"^ARG TORCH_CU126_VERSION=(\S+)$", dockerfile, re.MULTILINE)
    assert docker_match is not None
    assert docker_match.group(1) == expected
    assert "torch==2." not in dockerfile

    bootstrap = (REPO_ROOT / "scripts/bootstrap.sh").read_text(encoding="utf-8")
    assert "source scripts/env_defaults.sh" in bootstrap
    assert re.search(r'TORCH_CU126_VERSION="\$\{TORCH_CU126_VERSION:-\}"', bootstrap) is not None
    assert f"TORCH_CU126_VERSION:-{expected}" not in bootstrap

    docker_yml = (REPO_ROOT / ".github/workflows/docker.yml").read_text(encoding="utf-8")
    assert "source scripts/env_defaults.sh" in docker_yml
    assert "steps.meta.outputs.torch_cu126_version" in docker_yml
    assert expected not in docker_yml


def test_runtime_env_defaults_aligned_across_docker_scripts_and_python() -> None:
    expected_pairs = {
        "PYTHON_GIL": "0",
        "TRITON_DEFAULT_FP_FUSION": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    assert expected_pairs == RUNTIME_ENV_DEFAULTS

    env_defaults = (REPO_ROOT / "scripts/env_defaults.sh").read_text(encoding="utf-8")
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    colab_vm = (REPO_ROOT / "scripts/colab_vm.py").read_text(encoding="utf-8")

    for key, value in expected_pairs.items():
        assert f"{key}={value}" in env_defaults, f"Missing {key}={value} in scripts/env_defaults.sh"
        assert f'{key}="{value}"' in dockerfile, f'Missing {key}="{value}" in Dockerfile'
        assert f'{key}="{value}"' in colab_vm, f'Missing {key}="{value}" in scripts/colab_vm.py'


def test_colab_vm_uses_only_stdlib_and_clean_runtime_env_scrubs_secrets() -> None:
    source = (REPO_ROOT / "scripts/colab_vm.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    assert imports <= sys.stdlib_module_names, f"Non-stdlib imports in scripts/colab_vm.py: {imports - sys.stdlib_module_names}"

    cleaned = clean_runtime_env(
        base_env={
            "PATH": "/usr/bin",
            "AUTOSPIRE_STORAGE": "s3://secret-bucket",
            "AUTOSPIRE_DASHBOARD_STORAGE": "s3://dash",
            "AUTOSPIRE_S3_SECRET_ACCESS_KEY": "secret",
            "AWS_ACCESS_KEY_ID": "aws-secret",
        },
        extra={"PYTHON_GIL": "0"},
    )
    assert cleaned == {"PATH": "/usr/bin", "PYTHON_GIL": "0"}
