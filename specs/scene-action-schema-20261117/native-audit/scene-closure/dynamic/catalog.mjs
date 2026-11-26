import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

const [packIndexPath, sourcesPath, mode = '--catalog'] = process.argv.slice(2);
if (!packIndexPath || !sourcesPath || !['--catalog', '--totals', '--unmatched'].includes(mode)) {
  throw Error('Usage: node catalog.mjs pck.json sources.tsv [--catalog|--totals|--unmatched]');
}
const packIndex = JSON.parse(readFileSync(packIndexPath, 'utf8'));
const staticMembers = readFileSync(new URL('../scenes.tsv', import.meta.url), 'utf8')
  .trimEnd().split('\n').map(line => line.split('\t')[0]);
const sourceText = readFileSync(sourcesPath, 'utf8').trimEnd().split('\n');
const [sourceId, sourceHeader, ...sourceRows] = sourceText;
const all = new Set(packIndex.sceneNames);
const roots = new Set(packIndex.scenes.map(scene => scene.path));
const staticChildren = new Set(staticMembers);
const seen = new Set([...roots, ...staticChildren]);
const setHash = values => createHash('sha256').update([...values].sort().join('\n') + '\n').digest('hex');

if (packIndex.indexSHA256 !== '5f3b15c4d01f6574ee4c450053ab29b3f4632f3868b214f321b7fe77dd7bfafe'
    || all.size !== 1037 || packIndex.sceneNames.length !== all.size
    || setHash(all) !== 'e19af05b9052311f7d605ebf7cd446643c03973d86517999eeaf3b995e402891'
    || setHash(roots) !== '42d498d4ec504bd07a955bed5b9f5c4b82c7fdff02421a57b3fcb71323f328bf'
    || roots.size !== 26 || staticChildren.size !== 52 || seen.size !== 78
    || [...seen].some(path => !all.has(path))) {
  throw Error('Unexpected verified scene directory or static scene inventory');
}
if (sourceId !== '# sha256=9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4 mvid=57785517-0b16-42b9-8b36-bad6fb28384b'
    || sourceHeader !== 'kind\ttoken\toffset\tmember\treference_json') {
  throw Error('Unexpected DLL source inventory');
}
const directKinds = new Set(['scene_constant', 'scene_literal', 'scene_helper_literal']);
const exactRefs = new Map();
const unmatched = new Set();
const sourceCounts = new Map();
for (const line of sourceRows) {
  const fields = line.split('\t');
  if (fields.length !== 5) throw Error('Invalid source row');
  const [kind, , , , reference] = fields;
  sourceCounts.set(kind, (sourceCounts.get(kind) ?? 0) + 1);
  if (!directKinds.has(kind)) continue;
  const path = JSON.parse(reference).replace(/^res:\/\//, '');
  if (!all.has(path)) unmatched.add(path);
  else exactRefs.set(path, (exactRefs.get(path) ?? 0) + 1);
}

const verified = new Map([
  ['scenes/screens/inspect_relic_screen/inspect_relic_screen.tscn', 'verified_live_inspection'],
  ['scenes/screens/card_pile_screen.tscn', 'verified_live_inspection'],
  ['scenes/ui/hover_tip_set.tscn', 'verified_inspection_carrier'],
  ['scenes/ui/hover_tip.tscn', 'verified_inspection_carrier'],
  ['scenes/ui/card_hover_tip.tscn', 'verified_inspection_carrier'],
  ['scenes/ui/map_dot.tscn', 'verified_visual_shell'],
  ['scenes/vfx/vfx_rolling_boulder.tscn', 'verified_gameplay_vfx'],
  ['scenes/ui/abandon_run_confirm_popup.tscn', 'interactive_review_candidate'],
  ['scenes/ui/card_reward_alternative_button.tscn', 'interactive_review_candidate'],
]);
const prefixRules = [
  [/^(RiderTestRunner\/|addons\/|src\/|scenes\/debug\/)/, 'tool_or_debug_candidate'],
  [/^scenes\/(backgrounds\/|events\/background_scenes\/)/, 'background_visual_candidate'],
  [/^scenes\/encounters\//, 'encounter_layout_candidate'],
  [/^scenes\/creature_visuals\//, 'creature_visual_candidate'],
  [/^scenes\/(merchant\/characters\/|rest_site\/characters\/|orbs\/orb_visuals\/)/, 'subject_visual_candidate'],
  [/^scenes\/(cards\/overlays\/|vfx\/(cards\/|ui\/card\/))/, 'card_vfx_candidate'],
  [/^scenes\/vfx\//, 'vfx_candidate'],
  [/^scenes\/(cards\/holders\/|ui\/)/, 'widget_shell_candidate'],
  [/^scenes\/(screens\/(bestiary\/|card_library\/|main_menu\/|potion_lab\/|profiles\/|relic_collection\/|stats_screen\/)|timeline_screen\/)/,
    'reference_or_menu_candidate'],
  [/^scenes\/ftue\//, 'tutorial_candidate'],
];
const rows = [...all].filter(path => !seen.has(path)).sort().map(path => ({
  path,
  category: verified.get(path) ?? prefixRules.find(([pattern]) => pattern.test(path))?.[1] ?? 'interactive_review_candidate',
  references: exactRefs.get(path) ?? 0,
}));
if (rows.length !== 959 || [...verified.keys()].some(path => !rows.some(row => row.path === path))) {
  throw Error('Dynamic review roots differ from the remaining directory');
}

if (mode === '--catalog') {
  console.log('path\tcategory\texact_il_references');
  for (const { path, category, references } of rows) console.log(`${path}\t${category}\t${references}`);
} else if (mode === '--unmatched') {
  for (const path of [...unmatched].sort()) console.log(path);
} else {
  console.log('kind\tname\tcount');
  for (const [kind, count] of [...sourceCounts].sort()) console.log(`source\t${kind}\t${count}`);
  const counts = new Map();
  for (const { category } of rows) counts.set(category, (counts.get(category) ?? 0) + 1);
  for (const [category, count] of [...counts].sort()) console.log(`remaining\t${category}\t${count}`);
  console.log(`matched\tall_paths\t${exactRefs.size}`);
  console.log(`matched\tremaining_paths\t${rows.filter(row => row.references > 0).length}`);
  console.log(`unmatched\tspelled_il_paths\t${unmatched.size}`);
}
