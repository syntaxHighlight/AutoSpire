"""Executed by the official Colab CLI on the VM. Uses only the kernel's standard library."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from uuid import UUID


def run_vm(
    ref: str, command: list[str], content: Path = Path("/content"), *, storage: str | None = None,
    dashboard_storage: str | None = None, settings_id: str | None = None,
) -> None:
    # The notebook kernel may be reused. Never inherit a previous job's storage or credentials.
    env = {
        key: value for key, value in os.environ.items()
        if key not in ("AUTOSPIRE_STORAGE", "AUTOSPIRE_DASHBOARD_STORAGE") and not key.startswith(("AUTOSPIRE_S3_", "AWS_"))
    }
    s3_env = {}
    if settings_id:
        directory = content / f"autospire-s3-{UUID(settings_id)}"
        try:
            s3_env = json.loads((directory / "settings.json").read_text(encoding="utf-8"))
        finally:
            shutil.rmtree(directory)
    drive = content / "drive/MyDrive"
    if not (storage and storage.startswith("s3://")) and not drive.is_dir():
        raise RuntimeError("Mount Drive with colab drivemount or specify S3 storage before running AutoSpire")
    storage_arg = storage or str(drive / "AutoSpire")
    repo = content / "autospire"
    repo.mkdir(exist_ok=True)
    url = "https://github.com/syntaxHighlight/AutoSpire.git"
    if not (repo / ".git").is_dir():
        subprocess.run(["git", "init", "-q"], cwd=repo, env=env, check=True)
    subprocess.run(["git", "fetch", "--depth=1", "--", url, ref], cwd=repo, env=env, check=True)
    subprocess.run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=repo, env=env, check=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, env=env, text=True).strip()
    print(f"Running {commit}", flush=True)

    # Relay child output through the notebook kernel, including JSON events.
    def stream(argv: list[str], **settings: str) -> None:
        with subprocess.Popen(argv, cwd=repo, env={**env, **settings}, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as child:
            assert child.stdout is not None
            for line in child.stdout:
                print(line, end="", flush=True)
            if code := child.wait():
                raise SystemExit(code)

    stream(["bash", "scripts/prepare_colab.sh", "cuda"])
    storage_env: dict[str, str] = {"AUTOSPIRE_STORAGE": storage_arg}
    if dashboard_storage is not None:
        storage_env["AUTOSPIRE_DASHBOARD_STORAGE"] = dashboard_storage
    stream([".venv/bin/autospire", *command],
           AUTOSPIRE_DEVICE="cuda", AUTOSPIRE_REVISION=commit, OMP_NUM_THREADS="1",
           MKL_NUM_THREADS="1", PYTHON_GIL="0", TRITON_DEFAULT_FP_FUSION="1",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", **storage_env, **s3_env)


if __name__ == "__main__":
    run_vm(**json.loads(os.environ.pop("AUTOSPIRE_JOB")))
