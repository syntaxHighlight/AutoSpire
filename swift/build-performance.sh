#!/bin/bash
set -euo pipefail

package="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
scratch="$(dirname "$package")/.local/swift-build-performance"
jobs=6
sandbox=()

usage() {
    echo 'Usage: swift/build-performance.sh [--package-path PATH] [--scratch-path PATH] [--jobs N] [--disable-sandbox]'
}

while (( $# > 0 )); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --disable-sandbox) sandbox=(--disable-sandbox); shift ;;
        --package-path|--scratch-path|--jobs)
            if (( $# < 2 )); then usage >&2; exit 2; fi
            case "$1" in
                --package-path) package="$2" ;;
                --scratch-path) scratch="$2" ;;
                --jobs) jobs="$2" ;;
            esac
            shift 2
            ;;
        *) usage >&2; exit 2 ;;
    esac
done

if [[ "$(uname -s):$(uname -m)" != Darwin:arm64 ]]; then
    echo 'The performance build requires macOS on Apple silicon.' >&2
    exit 1
fi

package="$(cd "$package" && pwd -P)"
mkdir -p "$scratch"
scratch="$(cd "$scratch" && pwd -P)"
lock="$scratch/.performance-build.lock"
if ! mkdir "$lock"; then
    echo "A performance build owns $lock." >&2
    exit 1
fi
trap 'rm -rf "$lock"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

evidence="$(mktemp -d "$scratch/provenance.XXXXXX")"
echo "Performance build evidence: $evidence" >&2

build=(env AUTOSPIRE_SWIFT_MODEL_WMO=1 swift build --package-path "$package" --scratch-path "$scratch"
    --configuration debug --build-system native --only-use-versions-from-resolved-file
    --jobs "$jobs" --product autospire-model
    -Xswiftc -O -Xswiftc -assert-config -Xswiftc Debug -Xswiftc -g
    -Xcc -O2 -Xcc -g -Xcc -UNDEBUG
    -Xcxx -O2 -Xcxx -g -Xcxx -UNDEBUG
    ${sandbox[@]+"${sandbox[@]}"})

{
    date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
    sw_vers
    uname -m
    getconf _NPROCESSORS_ONLN
    xcode-select -p
    xcodebuild -version
    xcrun --sdk macosx --show-sdk-build-version
    swift --version
    xcrun clang --version
    printf 'Command '
    printf '%q ' "${build[@]}" --verbose
    printf '\n'
} > "$evidence/toolchain.txt" 2>&1
(
    cd "$package"
    find Sources \( -type f -o -type l \) -print0 |
        xargs -0 shasum -a 256 | LC_ALL=C sort
    shasum -a 256 Package.swift Package.resolved
) > "$evidence/sources.sha256"
cp "$package/Package.resolved" "$evidence/"

if ! "${build[@]}" --verbose > "$evidence/swift-build.log" 2>&1; then
    tail -30 "$evidence/swift-build.log" >&2
    exit 1
fi
bin="$("${build[@]}" --show-bin-path 2>> "$evidence/swift-build.log")"
cp "$scratch/debug.yaml" "$scratch/workspace-state.json" "$bin/description.json" "$evidence/"

# SwiftPM's native build leaves Metal compilation to the caller. Use the official
# release shader from the same upstream revision as Cmlx's pinned MLX submodule.
mlx_swift="$scratch/checkouts/mlx-swift"
mlx="$mlx_swift/Source/Cmlx/mlx"
mlx_revision=36969c094354086e15d2a327a9c50feb20b9cf11
if [[ "$(git -C "$mlx" rev-parse HEAD)" != "$mlx_revision" ]] ||
    [[ -n "$(git -C "$mlx_swift" --no-optional-locks status --porcelain --untracked-files=no)" ]]; then
    echo 'Cmlx must use the clean checkout matching the pinned mlx-metal release.' >&2
    exit 1
fi

macos="$(sw_vers -productVersion)"
case "${macos%%.*}" in
    14)
        wheel_platform=14
        wheel_sha=8019b2db622599267d66cc168b2f0dbf5af929790a6c3b3913e00eabc42a7947
        library_sha=d70ab213d4cfa9f2673e4db2c2a4474c86ad9cc7674564bec4dd4ac9409da675
        wheel_dir=77/24/7e5b7ed5d28abacab4577c7a8dd1fca6e9058504f5f95ae4333c09420e2e
        ;;
    15)
        wheel_platform=15
        wheel_sha=9f0a3cc26d89724434d9684932fc6f3e4e83669d2a895d858ed2c8a55eb84e8b
        library_sha=f36b01c44dd5f2d9020deb1ac6ad53dc085de81af19396694c5963ef3a12137f
        wheel_dir=54/8c/9754dd6c4db485037f59cc8be6495738e14cdeb8bf19d5bddb5e96da890f
        ;;
    *)
        wheel_platform=26
        wheel_sha=514df92d41a286895d2564b4b18f4da45096bd7a4a0c47e1042f345ad5a7f936
        library_sha=c6d7a3facb83568f6e4cb2cf4a8c736ee29302571a48343cb9a3a4d1cd3e3893
        wheel_dir=2a/d6/4340ed6e184f71693d7f531c9ae55d677451351245760d71f8dd714dcbe5
        ;;
esac
wheel="mlx_metal-0.32.4-py3-none-macosx_${wheel_platform}_0_arm64.whl"
wheel_url="https://files.pythonhosted.org/packages/$wheel_dir/$wheel"
wheel_member=mlx/lib/mlx.metallib
library="$bin/mlx.metallib"

matches_sha() {
    [[ -f "$2" ]] && printf '%s  %s\n' "$1" "$2" | shasum -a 256 --check --status
}

if [[ -L "$library" ]] || ! matches_sha "$library_sha" "$library"; then
    curl --fail --silent --show-error --location "$wheel_url" -o "$lock/$wheel"
    if ! matches_sha "$wheel_sha" "$lock/$wheel"; then
        echo "Checksum mismatch for $wheel_url." >&2
        exit 1
    fi
    unzip -p "$lock/$wheel" "$wheel_member" > "$lock/mlx.metallib"
    if ! matches_sha "$library_sha" "$lock/mlx.metallib"; then
        echo "Checksum mismatch for $wheel_member in $wheel." >&2
        exit 1
    fi
    mv -f "$lock/mlx.metallib" "$library"
fi

{
    printf 'mlx-swift revision %s\n' "$(git -C "$mlx_swift" rev-parse HEAD)"
    git -C "$mlx_swift" submodule status --recursive
    printf 'Wheel URL %s\nWheel SHA-256 %s\nWheel entry %s\n' "$wheel_url" "$wheel_sha" "$wheel_member"
    printf '%s  %s\n' "$library_sha" "$library"
    shasum -a 256 "$bin/autospire-model"
    xcrun dwarfdump --uuid "$bin/autospire-model"
} > "$evidence/products.txt"

printf '%s\n' "$bin/autospire-model"
