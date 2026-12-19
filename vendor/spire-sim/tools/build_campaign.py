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
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
REV = "7d6d9e97d5a21e307c4afcd0b2d3eca1c4fecbbb"
UPSTREAM = "https://github.com/tfriedel/spire-mentor.git"
CRATES = ("sts2-core", "sts2-content", "sts2-srchash")
PATCHES = {
    "sts2-core/src/run_manager.rs": ("treasure-open.patch", "run_manager-ancient.patch", "empty-final-boss-rewards.patch", "chest-relic-on-entry.patch", "sphere-finish.patch", "wing-reward-roll.patch", "driftwood-manager.patch", "critic-room.patch"),
    "sts2-core/src/monster_ai.rs": ("critic-monster-ai.patch",),
    "sts2-core/src/card_effects.rs": ("batch-hand.patch",),
    "sts2-content/src/cards/fool/generate.rs": ("punch-joy.patch",),
    "sts2-content/src/cards/draw_then.rs": ("second-wind-interleaved-block.patch",),
    "sts2-content/src/cards/defect/compact.rs": ("compact-hand.patch",),
    "sts2-core/src/fool.rs": ("melody-turn.patch",),
    "sts2-core/src/parity.rs": ("entropy-parity.patch",),
    "sts2-core/src/runstate.rs": ("runstate-ancient.patch", "runstate-flag.patch", "driftwood-runstate.patch"),
    "sts2-content/src/run_callbacks.rs": ("driftwood-callbacks.patch",),
    "sts2-core/src/lib.rs": ("combat-selector-state.patch", "entropy-dispatch.patch"),
    "sts2-core/src/combat_loop.rs": ("combat-selector-timing.patch", "entropy-choice.patch"),
    "sts2-content/src/run_bridge.rs": ("combat-selector-bridge.patch",),
    "sts2-content/src/events/act2_hive.rs": ("sphere-entry.patch",),
    "sts2-content/src/events/crystal_sphere.rs": ("sphere-model.patch",),
    "sts2-content/src/cards/v0111.rs": ("canonical-keywords.patch",),
    "sts2-core/src/energy_cost.rs": ("native-cost-history.patch",),
    "sts2-core/src/cards.rs": ("quest-energy.patch", "star-modifier-history.patch"),
    "sts2-core/src/dotnet_rng.rs": ("rng-state.patch",),
}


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
    for oid, rel in selected:
        data = (source / prefix / rel).read_bytes()
        git_hash = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest().encode()
        if oid != git_hash:
            raise ValueError(f"Source differs from the pinned commit at {rel}")
        patch_names = PATCHES.get(rel.as_posix(), ())
        for group in ("public_items", "card_history", "public_actors", "play_targets", "relic_observations", "value_boundaries", "public_memory", "reloaded_maps", "reward_rerolls", "initial_arrows", "meat_display", "orb_observations", "draw_autoplay"):
            observation_patch = Path(group) / (rel.as_posix() + ".patch")
            if (ROOT / "campaign/patches" / observation_patch).is_file():
                patch_names = (*patch_names, observation_patch)
        if patch_names:
            with TemporaryDirectory() as temporary:
                original = Path(temporary) / rel.name
                for name in patch_names:
                    original.write_bytes(data)
                    patch = ROOT / "campaign" / "patches" / name
                    data = run("patch", "--batch", "--silent", "--fuzz=0", "--output=-",
                               original, patch, cwd=temporary, stdout=subprocess.PIPE).stdout
        if rel.name == "Cargo.toml":
            # The independent runtime needs the production library and build-script dependencies.
            data = data.split(b"[dev-dependencies]", 1)[0]
        stage(Path("crates") / rel, data)
    for name in ("LICENSE", "NOTICE", "PROVENANCE.md", "sts2-rs/LICENSE"):
        text = run("git", "show", f"{REV}:{name}", cwd=source, stdout=subprocess.PIPE).stdout
        write(build / "upstream-notices" / name, text)
    for path in sorted((ROOT / "versions").glob("*.actors.json")):
        stage(path.relative_to(ROOT), path.read_bytes())
    # A Nightmare power holds its own clone without a pile reference. Embed only
    # the public card-face fields used by the host's witnessed selection snapshot.
    saved_fields = {"entity_type", "content_id", "card_type", "rarity", "target_type", "upgrade_level", "upgraded",
                    "cost", "x_cost", "star_cost", "base_star_cost", "stars_x", "keywords", "retain",
                    "exhaust_on_next_play", "stats", "growth_scope", "rider_effect"}
    for path in sorted((ROOT / "versions").glob("*.public-cards.json.gz")):
        with gzip.open(path, "rt") as stream:
            cards = json.load(stream)["cards"]
        faces = {card: [{k: v for k, v in form.items() if k in saved_fields} for form in forms]
                 for card, forms in cards.items()}
        target = path.name.removesuffix(".public-cards.json.gz") + ".saved-cards.json"
        stage(Path("versions") / target, json.dumps(faces, sort_keys=True, separators=(",", ":")).encode())
    for path in sorted((ROOT / "versions").glob("*.public-*.json.gz")):
        with gzip.open(path, "rb") as stream:
            raw = stream.read()
        target = path.name.removesuffix(".gz")
        stage(Path("versions") / target, raw)
    for path in sorted((ROOT / "campaign/src").rglob("*.rs")):
        stage(path.relative_to(ROOT), path.read_bytes())
    stage(Path("campaign/Cargo.toml"), (ROOT / "campaign/Cargo.toml").read_bytes())
    if (ROOT / "spire_native/Cargo.toml").is_file():
        for path in sorted((ROOT / "spire_native/src").rglob("*.rs")):
            stage(path.relative_to(ROOT), path.read_bytes())
        if (ROOT / "spire_native/build.rs").is_file():
            stage(Path("spire_native/build.rs"), (ROOT / "spire_native/build.rs").read_bytes())
        stage(Path("spire_native/Cargo.toml"), (ROOT / "spire_native/Cargo.toml").read_bytes())
    stage(Path("Cargo.toml"), (ROOT / "tools/campaign-workspace.toml").read_bytes())
    stage(Path("Cargo.lock"), (ROOT / "campaign/Cargo.lock").read_bytes())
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
    args = parser.parse_args()
    if args.print_portable_key:
        print(native_key(portable=True))
        sys.exit(0)
    if args.print_native_key:
        print(native_key(portable=False))
        sys.exit(0)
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
    command = ["cargo", subcmd, "--release", "-p", "spire-campaign", "-p", "spire-native",
               "--manifest-path", build / "Cargo.toml", "--target-dir", args.target_dir]
    if enable_python:
        command.extend(["--features", "spire-native/python"])
    if args.offline:
        command.append("--offline")
    environment = dict(os.environ, SPIRE_RULESET_SHA256=ruleset)
    if enable_python:
        repo_venv = ROOT.parents[1] / ".venv" / "bin" / "python"
        py_bin = args.python or (Path(environment["PYO3_PYTHON"]) if environment.get("PYO3_PYTHON") else None)
        if py_bin is None:
            py_bin = repo_venv if repo_venv.is_file() else Path(os.sys.executable)
        environment["PYO3_PYTHON"] = str(py_bin)
    local_tools = ROOT / "target/build-tools"
    compiler_bin = local_tools / "rust/bin"
    if shutil.which("cargo") is None and (compiler_bin / "cargo").is_file():
        environment["PATH"] = os.pathsep.join((str(compiler_bin), os.environ.get("PATH", os.defpath)))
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
