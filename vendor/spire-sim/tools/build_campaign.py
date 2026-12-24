"""Build the pinned standalone Rust campaign engine. Game files are never needed."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import tarfile
from tempfile import TemporaryDirectory
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REV = "5ef4abfb6173f089ced47fa24728682773070fe8"
UPSTREAM = "https://github.com/tfriedel/spire-mentor.git"
CRATES = ("sts2-core", "sts2-content", "sts2-srchash")


def run(*args, cwd=None, **kwargs):
    return subprocess.run(args, cwd=cwd, check=True, **kwargs)


def checkout(cache):
    if not (cache / ".git").is_dir():
        cache.mkdir(parents=True, exist_ok=True)
        run("git", "init", "-q", cache)
        run("git", "remote", "add", "origin", UPSTREAM, cwd=cache)
    if subprocess.run(["git", "cat-file", "-e", REV + "^{commit}"], cwd=cache, stderr=subprocess.DEVNULL).returncode:
        run("git", "fetch", "--depth=1", "--filter=blob:none", "origin", REV, cwd=cache)
    run("git", "sparse-checkout", "init", "--cone", cwd=cache)
    run("git", "sparse-checkout", "set", *["sts2-rs/crates/" + c for c in CRATES], cwd=cache)
    run("git", "checkout", "-q", "--detach", REV, cwd=cache)
    return cache


def write(path, data):
    if not path.exists() or path.read_bytes() != data:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def prepare(source, build):
    identity = hashlib.sha256(REV.encode())
    def stage(path, data):
        identity.update(path.as_posix().encode() + b"\0" + hashlib.sha256(data).digest())
        write(build / path, data)

    # Read only blobs named by the commit, including when reusing another checkout.
    prefix = "sts2-rs/crates/"
    include = [prefix + c for c in CRATES]
    paths = run("git", "ls-tree", "-rz", REV, "--", *include, cwd=source, stdout=subprocess.PIPE).stdout
    selected = []
    for entry in paths.split(b"\0"):
        if not entry:
            continue
        meta, raw_path = entry.split(b"\t", 1)
        rel = Path(os.fsdecode(raw_path)).relative_to(prefix)
        if rel.parts[1] == "src" or rel.parts[1:] in (("Cargo.toml",), ("build.rs",)):
            selected.append((meta.split()[-1], rel))
    if not all(any(rel.parts == (c, "Cargo.toml") for _, rel in selected) for c in CRATES):
        raise ValueError("Pinned engine source tree is incomplete")
    selected_rels = {rel.as_posix() for _, rel in selected}
    patches_root = ROOT / "campaign" / "patches"
    if patches_root.is_dir():
        for patch_file in sorted(patches_root.rglob("*.patch")):
            target_rel = patch_file.relative_to(patches_root).as_posix().removesuffix(".patch")
            if target_rel not in selected_rels:
                raise ValueError(f"Orphan patch does not match any upstream crate file: {patch_file}")
    for oid, rel in selected:
        data = (source / prefix / rel).read_bytes()
        git_hash = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest().encode()
        if oid != git_hash:
            raise ValueError(f"Source differs from the pinned commit at {rel}")
        patch_path = patches_root / f"{rel.as_posix()}.patch"
        if patch_path.is_file():
            with TemporaryDirectory() as temporary:
                original = Path(temporary) / rel.name
                original.write_bytes(data)
                data = run("patch", "--batch", "--silent", "--fuzz=0", "--output=-",
                           original, patch_path, cwd=temporary, stdout=subprocess.PIPE).stdout
        if rel.name == "Cargo.toml":
            # The independent runtime needs the production library and build-script dependencies.
            data = data.split(b"[dev-dependencies]", 1)[0]
        stage(Path("crates") / rel, data)
    for name in ("LICENSE", "NOTICE", "PROVENANCE.md", "sts2-rs/LICENSE"):
        text = run("git", "show", f"{REV}:{name}", cwd=source, stdout=subprocess.PIPE).stdout
        write(build / "upstream-notices" / name, text)
    for path in sorted((ROOT / "versions").glob("*.actors.json")):
        stage(path.relative_to(ROOT), path.read_bytes())
    catalog_key_orders = {}
    for path in sorted((ROOT / "versions").glob("*.public-*.json.gz")):
        with gzip.open(path, "rb") as stream:
            raw = stream.read()
        target = path.name.removesuffix(".gz")
        stage(Path("versions") / target, raw)
        if target.endswith(".public-cards.json"):
            data = json.loads(raw)
            catalog_key_orders["card_stats"] = {
                cid: [
                    list(form.get("stats", {}).keys()) if isinstance(form.get("stats"), dict) else []
                    for form in (forms[0], forms[1] if len(forms) > 1 else forms[0])
                ]
                for cid, forms in data.get("cards", {}).items()
            }
        elif target.endswith(".public-items.json"):
            data = json.loads(raw)
            catalog_key_orders["item_stats"] = {
                iid: list(face.get("stats", {}).keys()) if isinstance(face.get("stats"), dict) else []
                for iid, face in data.get("items", {}).items()
            }
        elif target.endswith(".public-events.json"):
            data = json.loads(raw)
            catalog_key_orders["event_baselines"] = {
                k: list(v.keys()) for k, v in data.get("baselines", {}).items() if isinstance(v, dict)
            }
            catalog_key_orders["event_relic_strings"] = {
                k: list(v.keys()) for k, v in data.get("relic_strings", {}).items() if isinstance(v, dict)
            }
    stage(
        Path("versions/catalog-key-orders.json"),
        json.dumps(catalog_key_orders, separators=(",", ":")).encode(),
    )
    stale_campaign = build / "campaign"
    if stale_campaign.exists():
        shutil.rmtree(stale_campaign)
    if (ROOT / "spire_native/Cargo.toml").is_file():
        native_src = ROOT / "spire_native/src"
        staged_native_src = build / "spire_native/src"
        expected_rs = {path.relative_to(native_src) for path in native_src.rglob("*.rs")}
        if staged_native_src.is_dir():
            for existing in list(staged_native_src.rglob("*.rs")):
                if existing.relative_to(staged_native_src) not in expected_rs:
                    existing.unlink()
        for path in sorted(native_src.rglob("*.rs")):
            stage(path.relative_to(ROOT), path.read_bytes())
        if (ROOT / "spire_native/build.rs").is_file():
            stage(Path("spire_native/build.rs"), (ROOT / "spire_native/build.rs").read_bytes())
        stage(Path("spire_native/Cargo.toml"), (ROOT / "spire_native/Cargo.toml").read_bytes())
    stage(Path("Cargo.toml"), (ROOT / "tools/campaign-workspace.toml").read_bytes())
    stage(Path("Cargo.lock"), (ROOT / "spire_native/Cargo.lock").read_bytes())
    return identity.hexdigest()


def native_source_hash() -> str:
    h = hashlib.sha256()
    for folder in ("tools", "campaign", "spire_native", "versions"):
        for path in sorted((ROOT / folder).rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and not path.name.startswith("."):
                h.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def native_key(*, portable: bool = False) -> str:
    soabi = sysconfig.get_config_var("SOABI") or f"py{sys.version_info.major}{sys.version_info.minor}"
    machine = platform.machine()
    if portable:
        return f"spire-native-{soabi}-{machine}-{native_source_hash()}"
    h = hashlib.sha256(repr((soabi, machine, platform.libc_ver())).encode())
    h.update(native_source_hash().encode())
    return "spire-native-" + h.hexdigest()[:16]


def _verify_native(py_bin: Path, release_dir: Path) -> bool:
    ext_path = release_dir / "_spire_native.so"
    if not ext_path.exists():
        return False
    code = (
        "import importlib.util, sys; "
        "spec = importlib.util.spec_from_file_location('_spire_native', sys.argv[1]); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod)"
    )
    result = subprocess.run(
        [str(py_bin), "-c", code, str(ext_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def _download_file(url: str, dest: Path, *, timeout: float = 30.0) -> None:
    with urllib.request.urlopen(url, timeout=timeout) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def _download_prebuilt(py_bin: Path, release_dir: Path, release_base: str) -> bool:
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        return False
    lib, ver = platform.libc_ver()
    parts = tuple(int(x) for x in ver.split(".")[:2]) if ver else (0, 0)
    if lib != "glibc" or parts < (2, 35):
        return False
    key = native_key(portable=True)
    print(f"[native] Checking prebuilt native extension: {key}.tar.gz", flush=True)
    base = release_base.rstrip("/")
    with TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        tarball = tmp_dir / f"{key}.tar.gz"
        sha_file = tmp_dir / f"{key}.tar.gz.sha256"
        try:
            _download_file(f"{base}/{key}.tar.gz", tarball, timeout=30.0)
            _download_file(f"{base}/{key}.tar.gz.sha256", sha_file, timeout=30.0)
        except (urllib.error.URLError, OSError):
            return False
        expected = sha_file.read_text().strip().split()[0]
        actual = hashlib.sha256(tarball.read_bytes()).hexdigest()
        if actual != expected:
            return False
        staging_dir = tmp_dir / "staging"
        staging_dir.mkdir()
        with tarfile.open(tarball, "r:gz") as archive:
            archive.extractall(staging_dir, filter="data")
        if not _verify_native(py_bin, staging_dir):
            return False
        release_dir.mkdir(parents=True, exist_ok=True)
        for item in staging_dir.iterdir():
            dst = release_dir / item.name
            tmp_dst = release_dir / f".{item.name}.{os.getpid()}.tmp"
            if item.is_symlink():
                if tmp_dst.exists() or tmp_dst.is_symlink():
                    tmp_dst.unlink()
                tmp_dst.symlink_to(os.readlink(item))
                os.replace(tmp_dst, dst)
            elif item.is_file():
                shutil.copy2(item, tmp_dst)
                os.replace(tmp_dst, dst)
    return _verify_native(py_bin, release_dir)


def _ensure_cargo(runtime_dir: Path | None) -> dict[str, str]:
    env = dict(os.environ)
    if shutil.which("cargo") is not None:
        return env
    if runtime_dir is not None:
        cargo_home = runtime_dir / "cargo"
        rustup_home = runtime_dir / "rustup"
        env["CARGO_HOME"] = str(cargo_home)
        env["RUSTUP_HOME"] = str(rustup_home)
        env["PATH"] = os.pathsep.join((str(cargo_home / "bin"), env.get("PATH", os.defpath)))
        if shutil.which("cargo", path=env["PATH"]) is None:
            run("sh", "-c", "curl --proto '=https' -fsSL https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain stable", env=env)
    return env


def _build_native(args: argparse.Namespace, *, extra_env: dict[str, str] | None = None) -> None:
    cache = ROOT / "target" / "campaign-upstream"
    source = args.source or cache
    if args.offline:
        os.environ["GIT_NO_LAZY_FETCH"] = "1"
    if not args.offline and not args.source:
        source = checkout(cache)
    build = ROOT / "target" / "campaign-build" / REV
    ruleset = prepare(source, build)
    subcmd = "test" if args.test else "build"
    enable_python = not args.test and not args.no_python
    command = ["cargo", subcmd, "--release", "-p", "spire-native",
               "--manifest-path", build / "Cargo.toml", "--target-dir", args.target_dir]
    if enable_python:
        command.extend(["--features", "spire-native/python"])
    if args.offline:
        command.append("--offline")
    environment = dict(extra_env or os.environ, SPIRE_RULESET_SHA256=ruleset)
    if enable_python:
        repo_venv = ROOT.parents[1] / ".venv" / "bin" / "python"
        py_bin = args.python or (Path(environment["PYO3_PYTHON"]) if environment.get("PYO3_PYTHON") else None)
        if py_bin is None:
            py_bin = repo_venv if repo_venv.is_file() else Path(os.sys.executable)
        environment["PYO3_PYTHON"] = str(py_bin)
    local_tools = ROOT / "target/build-tools"
    compiler_bin = local_tools / "rust/bin"
    if shutil.which("cargo", path=environment.get("PATH")) is None and (compiler_bin / "cargo").is_file():
        environment["PATH"] = os.pathsep.join((str(compiler_bin), environment.get("PATH", os.defpath)))
    if args.offline and (local_tools / "cargo/registry").is_dir():
        environment.setdefault("CARGO_HOME", str(local_tools / "cargo"))
    run(*command, env=environment)
    if enable_python:
        release_dir = args.target_dir / "release"
        lib_name = "libspire_native.dylib" if os.uname().sysname == "Darwin" else "libspire_native.so"
        src_lib = release_dir / lib_name
        dst_ext = release_dir / "_spire_native.so"
        if src_lib.is_file():
            if dst_ext.exists() or dst_ext.is_symlink():
                dst_ext.unlink()
            dst_ext.symlink_to(lib_name)


def ensure_native(args: argparse.Namespace) -> None:
    repo_venv = ROOT.parents[1] / ".venv" / "bin" / "python"
    py_bin = args.python or (repo_venv if repo_venv.is_file() else Path(sys.executable))
    release_dir = args.target_dir / "release"
    stamp = release_dir / ".autospire-native-hash"
    key = native_key(portable=False)
    if stamp.is_file() and stamp.read_text().strip() == key and _verify_native(py_bin, release_dir):
        print(f"[native] Reusing native extension ({key})", flush=True)
        return
    if (
        args.allow_unstamped
        and not stamp.is_file()
        and not (ROOT / "spire_native/Cargo.toml").is_file()
        and not (ROOT / "target/campaign-build").is_dir()
        and _verify_native(py_bin, release_dir)
    ):
        print("[native] Reusing container native extension", flush=True)
        return
    no_prebuilt = args.no_prebuilt or os.environ.get("AUTOSPIRE_NO_PREBUILT") == "1"
    if not no_prebuilt and _download_prebuilt(py_bin, release_dir, args.release_base):
        stamp.write_text(key + "\n")
        print("[native] Installed prebuilt native extension", flush=True)
        return
    print("[native] Prebuilt native extension unavailable; building locally...", flush=True)
    for tool in ("git", "patch", "cc"):
        if shutil.which(tool) is None:
            raise SystemExit(f"Missing build tool: {tool}")
    env = _ensure_cargo(args.runtime_dir)
    _build_native(args, extra_env=env)
    if not _verify_native(py_bin, release_dir):
        raise SystemExit("Built native extension failed verification")
    stamp.write_text(key + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local sparse or full checkout containing the pinned source")
    parser.add_argument("--offline", action="store_true", help="Use the local checkout and Cargo registry cache")
    parser.add_argument("--target-dir", type=Path, default=ROOT / "target/campaign",
                        help="Cargo output directory for a separate build of the candidate")
    parser.add_argument("--test", action="store_true", help="Run cargo test instead of cargo build")
    parser.add_argument("--python", type=Path, help="Python 3.14t interpreter for PyO3 extension-module build")
    parser.add_argument("--no-python", action="store_true", help="Build spire-native without the PyO3 python feature")
    parser.add_argument("--print-native-key", action="store_true", help="Print host-specific native cache key and exit")
    parser.add_argument("--print-portable-key", action="store_true", help="Print portable release asset key and exit")
    parser.add_argument("--ensure-native", action="store_true", help="Reuse, download prebuilt, or build native extension")
    parser.add_argument("--release-base", default=os.environ.get(
        "AUTOSPIRE_NATIVE_RELEASE_URL", "https://github.com/syntaxHighlight/AutoSpire/releases/download/native-prebuilt",
    ))
    parser.add_argument("--no-prebuilt", action="store_true", help="Skip prebuilt release download in --ensure-native")
    parser.add_argument("--runtime-dir", type=Path, help="Runtime directory for local rustup/cargo installation")
    parser.add_argument("--allow-unstamped", action="store_true", help="Reuse unstamped container native extension")
    args = parser.parse_args()
    if args.print_portable_key:
        print(native_key(portable=True))
        sys.exit(0)
    if args.print_native_key:
        print(native_key(portable=False))
        sys.exit(0)
    if args.ensure_native:
        ensure_native(args)
        sys.exit(0)
    _build_native(args)
