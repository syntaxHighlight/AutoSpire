"""Versioned native runtime inputs, shared by validation, identity and freezing.

The engine resolves assemblies from its output directory and lib, and enumerates
both localization directories. Source, build intermediates and historical logs
are not inputs to the already-built headless executable.
"""

import json
from pathlib import Path

RUNTIME_MANIFEST_VERSION = 'autospire-native-runtime-v1'
OUTPUT_DIRECTORY = 'src/Sts2Headless/bin/Debug/net9.0'

# Baseline of the supported game/headless build. Dynamic additions below still
# participate in identity; deleting a baseline dependency is never a new build.
_ASSEMBLIES = (
    '0Harmony', 'MonoMod.Backports', 'MonoMod.ILHelpers', 'Sentry.Godot', 'Sentry',
    'SmartFormat.ZString', 'SmartFormat', 'Steamworks.NET', 'System.IO.Hashing', 'sts2',
)
_LOCALIZATION_TABLES = (
    'achievements', 'acts', 'afflictions', 'ancients', 'ascension', 'badges', 'bestiary',
    'card_keywords', 'card_library', 'card_reward_ui', 'card_selection', 'cards', 'characters',
    'combat_messages', 'credits', 'enchantments', 'encounters', 'epochs', 'eras', 'events',
    'extensions', 'ftues', 'game_modes', 'game_over_screen', 'gameplay_ui', 'inspect_relic_screen',
    'intents', 'main_menu_ui', 'map', 'merchant_room', 'modifiers', 'monsters', 'orbs',
    'potion_lab', 'potions', 'powers', 'relic_collection', 'relics', 'rest_site_ui',
    'rich_presence', 'run_history', 'settings_ui', 'static_hover_tips', 'stats_screen',
    'timeline', 'vfx',
)
REQUIRED_RUNTIME_FILES = (
    *(f'{OUTPUT_DIRECTORY}/{name}' for name in (
        'Sts2Headless.dll', 'GodotSharp.dll', 'Sts2Headless.deps.json',
        'Sts2Headless.runtimeconfig.json')),
    *(f'lib/{name}.dll' for name in _ASSEMBLIES),
    *(f'localization_{language}/{name}.json'
      for language in ('eng', 'zhs') for name in _LOCALIZATION_TABLES),
)


def runtime_files(engine: Path) -> dict[str, Path]:
    """Return the complete effective native input set with stable relative names."""
    for relative in REQUIRED_RUNTIME_FILES:
        if not (engine / relative).is_file():
            raise ValueError(f'missing runtime dependency: {relative}')
    selected = set(engine.glob('lib/*.dll'))
    for language in ('eng', 'zhs'):
        selected.update(engine.glob(f'localization_{language}/*.json'))
    for path in (engine / OUTPUT_DIRECTORY).rglob('*'):
        if path.is_symlink() and path.is_dir():
            raise ValueError(f'runtime directory symlink is unsupported: {path}')
        if path.is_file() and path.suffix != '.pdb' and path.name != 'Sts2Headless':
            selected.add(path)
    root = engine.resolve()
    for path in selected:
        if not path.resolve().is_relative_to(root):
            raise ValueError(f'runtime dependency outside engine: {path}')
        if path.suffix == '.json':
            try:
                contents = json.loads(path.read_text(encoding='utf-8'))
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f'invalid runtime JSON: {path}') from exc
            if not isinstance(contents, dict):
                raise ValueError(f'invalid runtime JSON object: {path}')
    return {str(path.relative_to(engine)): path for path in sorted(selected)}
