import { closeSync, openSync } from 'node:fs';
import { readPck } from '../../pck-reader.mjs';

const input = process.argv[2];
if (!input) throw Error('Usage: node resources.mjs <original PCK>');
const fd = openSync(input, 'r');
const expectedDirectory = '5f3b15c4d01f6574ee4c450053ab29b3f4632f3868b214f321b7fe77dd7bfafe';
const paths = new Set([
  'scenes/run.tscn',
  'scenes/ui/top_bar.tscn',
  'scenes/ui/top_bar/top_bar_settings_button.tscn',
  'scenes/screens/capstone_submenu_stack.tscn',
  'scenes/screens/pause_menu/pause_menu.tscn',
  'scenes/screens/compendium_submenu.tscn',
  'scenes/screens/game_over_screen.tscn',
]);
try {
  const { indexSHA256, rows, readMember } = readPck(fd, 32e6);
  const selected = new Map(rows.filter(entry => paths.has(entry.path)).map(entry => [entry.path, entry]));
  if (indexSHA256 !== expectedDirectory || selected.size !== paths.size) {
    throw Error('Original directory identity or target paths differ');
  }
  const snippets = [];
  for (const [name, entry] of selected) {
    const { size, md5, flags } = entry;
    if (flags !== 0 || size > 75_000) throw Error('Unexpected scene size or flags ' + name);
    const data = readMember(entry);
    const rows = [];
    let current;
    for (const line of data.toString('utf8').split('\n')) {
      if (line.startsWith('[node ')) {
        const node = /name="([^"]+)"/.exec(line)?.[1];
        const parent = /parent="([^"]+)"/.exec(line)?.[1];
        const keyNodes = /^(?:Run|GlobalUi|TopBar|PauseButton|Compendium|CardLibraryButton|RelicCollectionButton|PotionLabButton|BestiaryButton|PauseMenu|CompendiumSubmenu|GameOverScreen|OverlayScreensContainer|OverlayBackstop|CapstoneContainer|Backstop|FullBlackBackstop|SummaryBackstop|Submenus|TopBarSettingsButton)$/i;
        current = parent === undefined || keyNodes.test(node)
          ? { node, parent: parent ?? null, properties: {} }
          : undefined;
        if (current) rows.push(current);
      } else if (line.startsWith('[')) current = undefined;
      else if (current && /^(mouse_filter|process_mode|visible|focus_mode|unique_name_in_owner|z_index|z_as_relative|script|anchors_preset|anchor_top|anchor_bottom|offset_top|offset_bottom) = /.test(line)) {
        const [key, value] = line.split(' = ', 2);
        current.properties[key] = value;
      }
    }
    snippets.push({ name, size, md5, nodes: rows });
  }
  console.log(JSON.stringify({ directory: expectedDirectory, scenes: snippets }, null, 2));
} finally {
  closeSync(fd);
}
