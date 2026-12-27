"""Build the pinned standalone Rust campaign engine. Game files are never needed."""
import argparse
import contextlib
import gzip
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
REV = "5ef4abfb6173f089ced47fa24728682773070fe8"
UPSTREAM = "https://github.com/tfriedel/spire-mentor.git"
CRATES = ("sts2-core", "sts2-content", "sts2-srchash")
PATCHED_STANDALONE_TESTS = (
    "crates/sts2-core/src/energy_cost.rs",
)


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
        folder_path = ROOT / folder
        if not folder_path.is_dir():
            continue
        for path in sorted(folder_path.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and not path.name.startswith("."):
                h.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()[:16]


def _current_abi() -> tuple[str, str, tuple[str, str]]:
    soabi = sysconfig.get_config_var("SOABI") or f"py{sys.version_info.major}{sys.version_info.minor}"
    machine = platform.machine()
    libc_ver = platform.libc_ver()
    return soabi, machine, (libc_ver[0], libc_ver[1])


def native_key(*, portable: bool = False, source_hash: str | None = None) -> str:
    soabi, machine, libc_ver = _current_abi()
    src_hash = source_hash if source_hash is not None else native_source_hash()
    if portable:
        return f"spire-native-{soabi}-{machine}-{src_hash}"
    h = hashlib.sha256(repr((soabi, machine, libc_ver)).encode())
    h.update(src_hash.encode())
    return "spire-native-" + h.hexdigest()[:16]


STAMP_NAME = ".autospire-native-hash"
IDENTITY_NAME = ".autospire-native-identity.json"


def _stamp_path(release_dir: Path) -> Path:
    return release_dir / STAMP_NAME


def _identity_path(release_dir: Path) -> Path:
    return release_dir / IDENTITY_NAME


def _is_full_source_tree() -> bool:
    return (ROOT / "spire_native/Cargo.toml").is_file() and (ROOT / "campaign").is_dir()


def _is_valid_ruleset(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _invalidate_native_stamp(release_dir: Path) -> None:
    with contextlib.suppress(FileNotFoundError):
        _stamp_path(release_dir).unlink()
    with contextlib.suppress(FileNotFoundError):
        _identity_path(release_dir).unlink()


def _write_native_stamp(release_dir: Path, key: str) -> None:
    release_dir.mkdir(parents=True, exist_ok=True)
    tmp = release_dir / f".{STAMP_NAME}.{os.getpid()}.tmp"
    tmp.write_text(key + "\n")
    os.replace(tmp, _stamp_path(release_dir))


def _write_native_identity(release_dir: Path, identity: dict[str, object]) -> None:
    release_dir.mkdir(parents=True, exist_ok=True)
    tmp = release_dir / f".{IDENTITY_NAME}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(identity, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, _identity_path(release_dir))


def _read_native_identity(release_dir: Path) -> dict[str, object] | None:
    path = _identity_path(release_dir)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def _identity_matches_current_abi(identity: dict[str, object]) -> bool:
    soabi, machine, libc_ver = _current_abi()
    return (
        isinstance(identity.get("key"), str)
        and bool(identity.get("key"))
        and _is_valid_ruleset(identity.get("ruleset"))
        and identity.get("soabi") == soabi
        and identity.get("machine") == machine
        and identity.get("libc_ver") == [libc_ver[0], libc_ver[1]]
    )


def _build_identity_record(
    *,
    key: str,
    ruleset: str,
    portable_key: str | None = None,
    source_hash: str | None = None,
) -> dict[str, object]:
    soabi, machine, libc_ver = _current_abi()
    record: dict[str, object] = {
        "key": key,
        "ruleset": ruleset,
        "soabi": soabi,
        "machine": machine,
        "libc_ver": [libc_ver[0], libc_ver[1]],
    }
    if portable_key is not None:
        record["portable_key"] = portable_key
    if source_hash is not None:
        record["source_hash"] = source_hash
    return record


def _resolve_python(args: argparse.Namespace, environment: dict[str, str] | None = None) -> Path:
    env = environment if environment is not None else os.environ
    py_bin = args.python or (Path(env["PYO3_PYTHON"]) if env.get("PYO3_PYTHON") else None)
    if py_bin is not None:
        return py_bin
    repo_venv = ROOT.parents[1] / ".venv" / "bin" / "python"
    return repo_venv if repo_venv.is_file() else Path(sys.executable)


def _probe_native_ruleset(py_bin: Path, release_dir: Path) -> str | None:
    ext_path = release_dir / "_spire_native.so"
    if not ext_path.exists():
        return None
    code = (
        "import importlib.util, json, sys; "
        "spec = importlib.util.spec_from_file_location('_spire_native', sys.argv[1]); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "rules = json.loads(mod.training_catalog()).get('rules'); "
        "assert isinstance(rules, str) and len(rules) == 64 and all(c in '0123456789abcdef' for c in rules); "
        "print(rules)"
    )
    result = subprocess.run(
        [str(py_bin), "-c", code, str(ext_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    if result.returncode != 0:
        return None
    rules = result.stdout.strip()
    return rules if _is_valid_ruleset(rules) else None


def _verify_native(py_bin: Path, release_dir: Path, *, expected_ruleset: str | None = None) -> bool:
    actual = _probe_native_ruleset(py_bin, release_dir)
    if actual is None:
        return False
    return not expected_ruleset or actual == expected_ruleset


def _publish_native(
    py_bin: Path,
    release_dir: Path,
    *,
    key: str,
    expected_ruleset: str | None = None,
    portable_key: str | None = None,
    source_hash: str | None = None,
    link_from: str | None = None,
    staging_dir: Path | None = None,
) -> bool:
    """Shared publication step for all library-writing paths: invalidate, install, verify, then stamp."""
    _invalidate_native_stamp(release_dir)
    release_dir.mkdir(parents=True, exist_ok=True)
    staged_identity: dict[str, object] | None = None
    if staging_dir is not None:
        staged_identity = _read_native_identity(staging_dir)
        for item in staging_dir.iterdir():
            if item.name in (STAMP_NAME, IDENTITY_NAME):
                continue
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
    if link_from is not None:
        src_lib = release_dir / link_from
        dst_ext = release_dir / "_spire_native.so"
        if not src_lib.is_file():
            return False
        tmp_link = release_dir / f"._spire_native.so.{os.getpid()}.tmp"
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        tmp_link.symlink_to(link_from)
        os.replace(tmp_link, dst_ext)
    if not _verify_native(py_bin, release_dir, expected_ruleset=expected_ruleset):
        return False
    ruleset = expected_ruleset
    if ruleset is None and staged_identity is not None and _is_valid_ruleset(staged_identity.get("ruleset")):
        ruleset = str(staged_identity["ruleset"])
    if ruleset is None:
        ruleset = _probe_native_ruleset(py_bin, release_dir)
    if ruleset is not None:
        _write_native_identity(
            release_dir,
            _build_identity_record(
                key=key,
                ruleset=ruleset,
                portable_key=portable_key,
                source_hash=source_hash,
            ),
        )
    _write_native_stamp(release_dir, key)
    return True


def _download_file(url: str, dest: Path, *, timeout: float = 30.0) -> None:
    with urllib.request.urlopen(url, timeout=timeout) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def _download_prebuilt(
    py_bin: Path,
    release_dir: Path,
    release_base: str,
    *,
    key: str | None = None,
) -> bool:
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        return False
    lib, ver = platform.libc_ver()
    parts = tuple(int(x) for x in ver.split(".")[:2]) if ver else (0, 0)
    if lib != "glibc" or parts < (2, 35):
        return False
    src_hash = native_source_hash()
    portable_key = native_key(portable=True, source_hash=src_hash)
    print(f"[native] Checking prebuilt native extension: {portable_key}.tar.gz", flush=True)
    base = release_base.rstrip("/")
    with TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        tarball = tmp_dir / f"{portable_key}.tar.gz"
        sha_file = tmp_dir / f"{portable_key}.tar.gz.sha256"
        try:
            _download_file(f"{base}/{portable_key}.tar.gz", tarball, timeout=30.0)
            _download_file(f"{base}/{portable_key}.tar.gz.sha256", sha_file, timeout=30.0)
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
        if native_source_hash() != src_hash:
            return False
        local_key = key if key is not None else native_key(portable=False, source_hash=src_hash)
        return _publish_native(
            py_bin,
            release_dir,
            key=local_key,
            portable_key=portable_key,
            source_hash=src_hash,
            staging_dir=staging_dir,
        )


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


def _run_patched_unit_tests(build: Path, environment: dict[str, str]) -> None:
    """Compile and run standalone unit tests inside semantically patched upstream modules."""
    rustc = shutil.which("rustc", path=environment.get("PATH")) or "rustc"
    with TemporaryDirectory() as tmp:
        for rel in PATCHED_STANDALONE_TESTS:
            src = build / rel
            if not src.is_file():
                raise ValueError(f"Expected patched unit test source is missing: {src}")
            exe = Path(tmp) / f"{src.stem}-tests"
            run(rustc, "--edition=2021", "--test", str(src), "-o", str(exe), env=environment)
            run(str(exe), env=environment)


def _build_native(args: argparse.Namespace, *, extra_env: dict[str, str] | None = None) -> None:
    cache = ROOT / "target" / "campaign-upstream"
    source = args.source or cache
    if args.offline:
        os.environ["GIT_NO_LAZY_FETCH"] = "1"
    if not args.offline and not args.source:
        source = checkout(cache)
    build = ROOT / "target" / "campaign-build" / REV
    # Capture build input identity alongside prepare() from the same source snapshot.
    build_source_hash = native_source_hash()
    build_key = native_key(portable=False, source_hash=build_source_hash)
    build_portable_key = native_key(portable=True, source_hash=build_source_hash)
    ruleset = prepare(source, build)
    if native_source_hash() != build_source_hash:
        raise SystemExit("Native source tree changed during prepare; refusing to build inconsistent snapshot")
    subcmd = "test" if args.test else "build"
    enable_python = not args.test and not args.no_python
    command = ["cargo", subcmd, "--release", "-p", "spire-native",
               "--manifest-path", build / "Cargo.toml", "--target-dir", args.target_dir]
    if enable_python:
        command.extend(["--features", "spire-native/python"])
    if args.offline:
        command.append("--offline")
    environment = dict(extra_env or os.environ, SPIRE_RULESET_SHA256=ruleset)
    py_bin: Path | None = None
    if enable_python:
        py_bin = _resolve_python(args, environment)
        environment["PYO3_PYTHON"] = str(py_bin)
    local_tools = ROOT / "target/build-tools"
    compiler_bin = local_tools / "rust/bin"
    if shutil.which("cargo", path=environment.get("PATH")) is None and (compiler_bin / "cargo").is_file():
        environment["PATH"] = os.pathsep.join((str(compiler_bin), environment.get("PATH", os.defpath)))
    if args.offline and (local_tools / "cargo/registry").is_dir():
        environment.setdefault("CARGO_HOME", str(local_tools / "cargo"))
    release_dir = args.target_dir / "release"
    if not args.test:
        # Invalidate any cached stamp before cargo mutates release_dir so an interrupted
        # or non-python build can never leave behind a stale reuse stamp.
        _invalidate_native_stamp(release_dir)
    run(*command, env=environment)
    if args.test:
        _run_patched_unit_tests(build, environment)
    if enable_python:
        assert py_bin is not None
        # Re-verify source inputs did not drift while cargo was compiling before publishing.
        if native_source_hash() != build_source_hash:
            _invalidate_native_stamp(release_dir)
            raise SystemExit("Native source tree changed during build; refusing to publish mismatched binary")
        lib_name = "libspire_native.dylib" if os.uname().sysname == "Darwin" else "libspire_native.so"
        if not _publish_native(
            py_bin,
            release_dir,
            key=build_key,
            portable_key=build_portable_key,
            source_hash=build_source_hash,
            expected_ruleset=ruleset,
            link_from=lib_name,
        ):
            raise SystemExit("Built native extension failed verification")


def _try_reuse_slim_runtime(py_bin: Path, release_dir: Path) -> str | None:
    """In a slim runtime image without full native sources, verify the saved build-input identity."""
    if _is_full_source_tree():
        return None
    identity = _read_native_identity(release_dir)
    if identity is None or not _identity_matches_current_abi(identity):
        return None
    expected_key = str(identity["key"])
    expected_ruleset = str(identity["ruleset"])
    stamp = _stamp_path(release_dir)
    if not stamp.is_file() or stamp.read_text().strip() != expected_key:
        return None
    if not _verify_native(py_bin, release_dir, expected_ruleset=expected_ruleset):
        return None
    return expected_key


def _resolved_print_native_key(target_dir: Path) -> str:
    if not _is_full_source_tree():
        release_dir = target_dir / "release"
        identity = _read_native_identity(release_dir)
        stamp = _stamp_path(release_dir)
        if (
            identity is not None
            and _identity_matches_current_abi(identity)
            and stamp.is_file()
            and stamp.read_text().strip() == str(identity["key"])
        ):
            return str(identity["key"])
    return native_key(portable=False)


def publish_staging(args: argparse.Namespace) -> None:
    py_bin = _resolve_python(args)
    release_dir = args.target_dir / "release"
    staging_dir = args.publish_staging
    if not staging_dir.is_dir():
        raise SystemExit(f"Staging directory does not exist: {staging_dir}")
    src_hash = native_source_hash()
    key = args.expected_key or native_key(portable=False, source_hash=src_hash)
    portable_key = native_key(portable=True, source_hash=src_hash)
    staged_identity = _read_native_identity(staging_dir)
    expected_ruleset: str | None = None
    if staged_identity is not None:
        if not _identity_matches_current_abi(staged_identity) or staged_identity.get("key") != key:
            raise SystemExit("Staged native archive identity does not match expected key/ABI")
        expected_ruleset = str(staged_identity["ruleset"])
    if not _verify_native(py_bin, staging_dir, expected_ruleset=expected_ruleset):
        raise SystemExit("Staged native extension failed pre-publish verification")
    if _is_full_source_tree() and native_source_hash() != src_hash:
        raise SystemExit("Native source tree changed while publishing cached archive")
    if not _publish_native(
        py_bin,
        release_dir,
        key=key,
        expected_ruleset=expected_ruleset,
        portable_key=portable_key,
        source_hash=src_hash,
        staging_dir=staging_dir,
    ):
        raise SystemExit("Failed to publish staged native extension")


def ensure_native(args: argparse.Namespace) -> None:
    if args.test or args.no_python:
        raise SystemExit("--ensure-native cannot be combined with --test or --no-python")
    py_bin = _resolve_python(args)
    release_dir = args.target_dir / "release"
    stamp = _stamp_path(release_dir)
    reused_slim_key = _try_reuse_slim_runtime(py_bin, release_dir)
    if reused_slim_key is not None:
        print(f"[native] Reusing container native extension ({reused_slim_key})", flush=True)
        return
    key = native_key(portable=False)
    identity = _read_native_identity(release_dir)
    expected_ruleset: str | None = None
    identity_ok = True
    if identity is not None:
        identity_ok = _identity_matches_current_abi(identity) and identity.get("key") == key
        if identity_ok:
            expected_ruleset = str(identity["ruleset"])
    if (
        stamp.is_file()
        and stamp.read_text().strip() == key
        and identity_ok
        and _verify_native(py_bin, release_dir, expected_ruleset=expected_ruleset)
    ):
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
    if not no_prebuilt and _download_prebuilt(py_bin, release_dir, args.release_base, key=key):
        print("[native] Installed prebuilt native extension", flush=True)
        return
    print("[native] Prebuilt native extension unavailable; building locally...", flush=True)
    for tool in ("git", "patch", "cc"):
        if shutil.which(tool) is None:
            raise SystemExit(f"Missing build tool: {tool}")
    env = _ensure_cargo(args.runtime_dir)
    _build_native(args, extra_env=env)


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
    parser.add_argument("--publish-staging", type=Path, help="Verify a staged native release directory and publish it atomically")
    parser.add_argument("--expected-key", help="Expected native cache key when publishing a staged archive")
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
        print(_resolved_print_native_key(args.target_dir))
        sys.exit(0)
    if args.publish_staging is not None:
        publish_staging(args)
        sys.exit(0)
    if args.ensure_native:
        ensure_native(args)
        sys.exit(0)
    _build_native(args)
