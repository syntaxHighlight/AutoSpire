import { closeSync, fstatSync, openSync, readSync } from 'node:fs';
import { createHash } from 'node:crypto';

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
function read(at, size) {
  const buffer = Buffer.alloc(size);
  if (readSync(fd, buffer, 0, size, at) !== size) throw Error('Truncated fixed PCK');
  return buffer;
}
const hash = (algorithm, bytes) => createHash(algorithm).update(bytes).digest('hex');
try {
  const header = read(0, 40);
  if (header.readUInt32LE(0) !== 0x43504447 || header.readUInt32LE(4) !== 3 || header.readUInt32LE(20) & 1) {
    throw Error('Unsupported original PCK');
  }
  const base = Number(header.readBigUInt64LE(24));
  const directoryAt = Number(header.readBigUInt64LE(32));
  const remaining = fstatSync(fd).size - directoryAt;
  if (remaining < 4 || remaining > 32e6) throw Error('Unexpected PCK directory bounds');
  const directory = read(directoryAt, remaining);
  const count = directory.readUInt32LE(0);
  const selected = new Map();
  let cursor = 4;
  for (let i = 0; i < count; i++) {
    const length = directory.readUInt32LE(cursor);
    const name = directory.subarray(cursor + 4, cursor + 4 + length).toString('utf8')
      .replace(/\0+$/, '').replace(/^res:\/\//, '');
    const start = cursor + 4 + length;
    if (paths.has(name)) selected.set(name, {
      offset: Number(directory.readBigUInt64LE(start)),
      size: Number(directory.readBigUInt64LE(start + 8)),
      md5: directory.subarray(start + 16, start + 32).toString('hex'),
      flags: directory.readUInt32LE(start + 32),
    });
    cursor += 40 + length;
  }
  if (hash('sha256', directory.subarray(0, cursor)) !== expectedDirectory || selected.size !== paths.size) {
    throw Error('Original directory identity or target paths differ');
  }
  const snippets = [];
  for (const [name, { offset, size, md5, flags }] of selected) {
    if (flags !== 0 || size > 75_000) throw Error('Unexpected scene size or flags ' + name);
    const data = read(base + offset, size);
    if (hash('md5', data) !== md5) throw Error('Original scene does not match directory ' + name);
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
