import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';

const [indexPath, ruleSitesPath, mode, baselinePath] = process.argv.slice(2);
if (!indexPath || !ruleSitesPath || !['--emit', '--summary', '--check'].includes(mode) || (mode === '--check' && !baselinePath)) {
  throw Error('node selector-ledger.mjs <selector-index.json> <rule-sites.json> --emit|--summary|--check [members.tsv]');
}
const index = JSON.parse(readFileSync(indexPath, 'utf8'));
const original = JSON.parse(readFileSync(ruleSitesPath, 'utf8'));
assert.equal(index.mvid, original.mvid);
const short = s => s.replaceAll('MegaCrit.Sts2.Core.', '').replaceAll('System.Collections.Generic.', 'scg.');
const location = s => short(s.caller) + '@' + s.il.toString(16).padStart(4, '0');
const method = s => s.slice(s.lastIndexOf('::') + 2).split('(')[0];
const sorted = iterable => [...iterable].sort();
const isCall = s => ['call', 'callvirt'].includes(s.opcode);
const directIdentity = s => location(s) + '>' + short(s.target);
assert.deepEqual(sorted(index.sites.filter(isCall).map(directIdentity)), sorted(original.selectors.map(directIdentity)));

const procedures = new Map(Object.entries({
  FromChooseACardScreen:'choose-one',FromSimpleGridForRewards:'reward-grid',FromSimpleGrid:'simple-grid',
  FromCombatPile:'combat-pile',FromDeckForUpgrade:'deck-upgrade',FromDeckForTransformation:'deck-transform',
  FromDeckForEnchantment:'deck-enchant',FromDeckForRemoval:'deck-remove',FromDeckGeneric:'deck-generic',
  FromHand:'hand',FromHandForDiscard:'hand-discard',FromHandForUpgrade:'hand-upgrade',
  FromChooseABundleScreen:'bundle',FromChooseARelicScreen:'relic',ShouldSelectLocalCard:'local-gate',
  ShouldSelectLocalRelic:'local-gate',get_Selector:'selector-stack',get_LocalSelector:'local-test-stack',
  PushSelector:'push-selector',UseSelector:'use-selector',SuspendSelectorForTest:'suspend-test-selector',
  Reset:'reset',LogChoice:'log',ReportSoftlock:'empty-softlock',UndoEndTurnIfNecessary:'undo-ready','.cctor':'init',
}));
const statusId = s => {
  const key = method(s.target);
  const type = s.owner.split('.').at(-1);
  if (!isCall(s)) return 'unresolved-indirection';
  if (!key.startsWith('From')) return type === 'AutoSlayer' ? 'out-of-scope-autoslay' : 'explained-service';
  if (type === 'CardSelectCmd') return 'explained-forwarding';
  if (type === 'SealedDeck') return 'out-of-scope-modifier';
  return 'known-parameter-source';
};
const specific = new Map([
  ['ForegoneConclusionPower','ordered-grid-to-hand'],['StratagemPower','ordered-grid-to-hand'],
  ['KnowledgeDemon','choose-required-curse'],['Toolbox','choose-required-generated'],['Abundance','choose-required-generated'],
  ['GnarledHammer','enchant-nonempty'],['Kifuda','enchant-nonempty'],['Claws','transform-maul-preview'],
  ['TouchOfInsanity','make-free'],['SelfHelpBook','enchant-event'],['ScrollBoxes','confirm-bundle'],
  ['SmithRestSiteOption','cancel-smith'],['CookRestSiteOption','cancel-cook'],['OneOffSynchronizer','cancel-remove-param'],
  ['RewardSynchronizer','cancel-remove-reward'],['GamblingChip','confirm-empty-discard'],['WhisperingEarring','forced-vakuu'],
  ['EventModel','forward-event-grid'],['MockDiscardAndAddShivsPotion','excluded-potion-factory'],
]);
const rows = new Map();
function add(type, member, fields) {
  const key = type + '\t' + member;
  assert(!rows.has(key), 'duplicate key ' + key);
  rows.set(key, JSON.stringify(fields));
}
for (const m of index.methods) {
  const rule = procedures.get(m.symbol);
  assert(rule, 'unclassified selector method ' + m.signature);
  const directReferences = index.sites.filter(s => s.target === m.signature && isCall(s)).length;
  add('method', short(m.signature), { rule, access:m.access, parameters:m.parameters, directReferences });
}
for (const s of index.sites) {
  assert(procedures.has(method(s.target)), 'new target ' + s.target);
  const type = s.owner.split('.').at(-1);
  const fields = { status:statusId(s), rule:procedures.get(method(s.target)), owner:short(s.owner), opcode:s.opcode, target:short(s.target) };
  const exception = specific.get(type);
  if (exception) fields.exception = exception;
  if (s.canSkip !== null) fields.canSkip = s.canSkip;
  if (s.parameters !== null) Object.assign(fields, s.parameters);
  add('site', location(s), fields);
}
if (mode === '--emit') {
  for (const key of sorted(rows.keys())) process.stdout.write(key + '\t' + rows.get(key) + '\n');
} else if (mode === '--summary') {
  const count = values => Object.fromEntries([...new Set(values)].sort().map(key => [key,values.filter(v => v === key).length]));
  const choices = index.sites.filter(s => s.parameters);
  console.log(JSON.stringify({
    methodDefinitions:index.methods.length, methodOperands:index.sites.length,
    opcode:count(index.sites.map(s => s.opcode)), siteDisposition:count(index.sites.map(statusId)),
    chooseOneOriginalCanSkip:count(index.sites.filter(s=>s.canSkip!==null).map(s=>s.canSkip)),
    externalChoiceCalls:choices.length, preferenceConstructors:choices.filter(s=>s.parameters.prefs.length).length,
    preferenceForwarding:choices.filter(s=>Object.hasOwn(s.parameters.inputs,'prefs')).length,
    syntacticCommandContinuations:choices.filter(s=>s.parameters.subsequentCommandExpressions.length).length,
  }, null, 2));
} else {
  const previous = new Map();
  for (const line of readFileSync(baselinePath, 'utf8').trimEnd().split('\n')) {
    const [collection, member, value, ...tail] = line.split('\t');
    assert(collection && member && value && !tail.length, 'malformed ledger');
    const key=collection + '\t' + member;
    assert(!previous.has(key), 'duplicate recorded member ' + key);
    previous.set(key, value);
  }
  const originalOnly = sorted(rows.keys()).filter(k => !previous.has(k));
  const ledgerOnly = sorted(previous.keys()).filter(k => !rows.has(k));
  const changed = sorted(rows.keys()).filter(k => previous.has(k) && rows.get(k)!==previous.get(k)).map(key=>({key, before:JSON.parse(previous.get(key)), now:JSON.parse(rows.get(key))}));
  console.log(JSON.stringify({originalOnly,ledgerOnly,changed},null,2));
  if (originalOnly.length || ledgerOnly.length || changed.length) process.exitCode=1;
}
