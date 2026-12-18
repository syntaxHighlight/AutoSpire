"""Executed by the official Colab CLI on the VM. Uses only the kernel's standard library."""

import json
import os
import subprocess
from pathlib import Path


def run_vm(ref: str, command: list[str], content: Path = Path("/content")) -> None:
    remote_storage = (os.environ.get("AUTOSPIRE_STORAGE") or "").strip()
    drive = content / "drive/MyDrive"
    if not remote_storage and not drive.is_dir():
        raise RuntimeError("Mount Drive with colab drivemount or set AUTOSPIRE_STORAGE before running AutoSpire")
    storage_arg = remote_storage or str(drive / "AutoSpire")
    repo = content / "autospire"
    repo.mkdir(exist_ok=True)
    url = "https://github.com/syntaxHighlight/AutoSpire.git"
    if not (repo / ".git").is_dir():
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "fetch", "--depth=1", "--", url, ref], cwd=repo, check=True)
    subprocess.run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=repo, check=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    print(f"Running {commit}", flush=True)

    # Relay child output through the notebook kernel, including JSON events.
    def stream(argv: list[str], **settings: str) -> None:
        with subprocess.Popen(argv, cwd=repo, env={**os.environ, **settings}, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as child:
            assert child.stdout is not None
            for line in child.stdout:
                print(line, end="", flush=True)
            if code := child.wait():
                raise SystemExit(code)

    stream(["bash", "scripts/prepare_colab.sh", "cuda"])
    stream([".venv/bin/autospire", "--storage", storage_arg, *command],
           AUTOSPIRE_DEVICE="cuda", AUTOSPIRE_REVISION=commit, OMP_NUM_THREADS="1",
           MKL_NUM_THREADS="1", PYTHON_GIL="0", TRITON_DEFAULT_FP_FUSION="1")


if __name__ == "__main__":
    run_vm(*json.loads(os.environ.pop("AUTOSPIRE_JOB")))
