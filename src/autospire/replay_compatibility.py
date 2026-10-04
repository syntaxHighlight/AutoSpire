"""Game-version admission shared by replay acquisition and conversion."""

from collections.abc import Mapping

GAME_VERSION = "v0.111.0"
LEGACY_BUILD_ALIAS = "0.1.0+41cef1ea4657c524aa50e870df009e56337e8c32"


def game_version_matches(header: Mapping[str, object], listed_build: object = None) -> bool:
    """Ignore build suffixes, retaining an explicit alias for legacy labels.

    The legacy label requires corroboration from the public run index; arbitrary
    0.1.0 builds must not be admitted solely because their index row matches.
    This is candidate admission, not proof of engine equivalence.
    """
    full = header.get("build_id_full")
    short = header.get("build_id")
    if full == LEGACY_BUILD_ALIAS and short in (None, "0.1.0"):
        return listed_build == GAME_VERSION
    versions = [v.split("+", 1)[0] for v in (short, full) if isinstance(v, str) and v]
    return bool(versions) and all(v == GAME_VERSION for v in versions)
