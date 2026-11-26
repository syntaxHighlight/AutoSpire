import { readdir, readFile } from 'node:fs/promises';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

const sourceRoot = fileURLToPath(new URL('../../../../vendor/sts2-cli/src/', import.meta.url));
const header = 'kind\tfile\tsource';
const runtimeHeader = 'owner\tkind\tassembly\ttarget\tcallback';
const patterns = [
  ['bootstrap', /\b(?:InitializeModelDb|AutoSpireProgressProfile\.Initialize)\b/g],
  ['runtime-bind', /\b(?:saves\.Progress|manager\.ForceDiscoveryOrderModifications)\s*=(?!=)|\bSetUpNewSingleplayer\b/g],
  ['owner', /\bnew\s+Harmony\s*\(\s*"([^"]+)"\s*\)/g],
  ['patch-api', /\bnew\s+Harmony\s*\(|\.(?:Patch|PatchAll|PatchAllUncategorized|PatchCategory|ReversePatch|CreateReversePatcher|CreateProcessor|CreateClassProcessor|AddPrefix|AddPostfix|AddTranspiler|AddFinalizer|Unpatch|UnpatchAll)\b|\[\s*(?:HarmonyLib\.)?Harmony(?:Patch|PatchAll|Prefix|Postfix|Transpiler|Finalizer|ReversePatch)\b|\b(?:NativeDetour|Detour|RuntimeDetour|ILHook|DynamicMethod|ModuleInitializer|UnsafeAccessor)\b/g],
  ['patch-expansion', /(?<!\.)\b(?:Patch|PatchMethod|PatchHandChoice)\s*\(|\bPotentialPreviewContainerWriters\b/g],
  ['patch-callback', /\b(?:prefix|postfix|transpiler):\s*new\s+HarmonyMethod\(typeof\(RunSimulator\),\s*nameof\((?:CaptureNativeRun(?:Outcome|EndBadges)|ObserveDummyCombatResume|ObserveDummyUpgradeCall|ObservePandorasBoxScreen|MarkNativeMerchantRemovalUsed)\)\)/g],
  ['bootstrap', /\b(?:EnsureModelDbInitialized|InstallHeadlessAdapters|PatchTaskYield|PatchTalkCmd|PatchWhisperingEarringTalk|PatchHeadless[A-Za-z]+|PatchTreasureExecution|PatchNativeRunOutcome|PatchNativeMapHistoryStats|PatchRollingBoulderFidelity|PatchDummyCombatResume|PatchCardDisclosures|PatchAstrolabeDisclosure|PatchPandorasBoxDisclosure|InstallRunReuseEndingObservation|PatchSelectionPreferences|PatchOwnedChoiceContext|PatchCombatPileChoiceContext|PatchCombatCompletion|PatchCrystalSphereScreen|PatchMerchant(?:PotionPrice|History|CardRemovalUse)|InitLocManager|ResolveLibDirectory)\s*\(|\bwait\?\.GetMethodBody\(\)\?\.GetILAsByteArray\(\)/g],
  ['runtime-bind', /\b(?:DependencyPath|LoadFromAssemblyPath|FieldRefAccess|MethodDelegate|CreateDelegate|GetUninitializedObject|SetValue|TrySetPropertyValue|SetSynchronizationContext|SetDllImportResolver|UseSelector|BindOwnedSelector|BindOwnedRewardSelector|BindOwnedCombatSubscriptions|ReleaseOwnedLifetime|SetUpTest|SetUpSavedSingleplayer)\b|"sts2\.dll\.original"|\b(?:_bundleSimRef|testSelector|SuppressYield|TestMode\.IsOn|LocalContext\.NetId)\s*=(?!=)|\.\w+\s*(?:\+=|-=)/g],
];
const directRuntimeInputs = new Set(['--print-source', '--verify']);
const [mode, registrationFile] = process.argv.slice(2);
if (!directRuntimeInputs.has(mode) || (mode === '--verify' && !registrationFile)) {
  throw new Error('Use --print-source or --verify <generated registrations.tsv>');
}

// Keep quoted constants while discarding prose comments. Matched snippets
// identify source sites without depending on their line numbers.
function stripComments(text) {
  return text.replace(/"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\/\/[^\n]*|\/\*[\s\S]*?\*\//g,
    token => token.startsWith('/') ? token.replace(/[^\n]/g, ' ') : token);
}

async function sourceFiles(directory) {
  const entries = await readdir(directory, { withFileTypes: true });
  const files = await Promise.all(entries.map(async entry => {
    const path = join(directory, entry.name);
    if (entry.isDirectory() && !['bin', 'obj'].includes(entry.name)) return sourceFiles(path);
    return entry.isFile() && entry.name.endsWith('.cs') ? [path] : [];
  }));
  return files.flat();
}

const owners = new Set();
const sites = [];
for (const path of await sourceFiles(sourceRoot)) {
  const code = stripComments(await readFile(path, 'utf8'));
  for (const [kind, pattern] of patterns) {
    for (const match of code.matchAll(pattern)) {
      if (kind === 'owner') {
        if (owners.has(match[1])) throw new Error('Repeated Harmony owner ' + match[1]);
        owners.add(match[1]);
        continue;
      }
      const start = code.lastIndexOf('\n', match.index) + 1;
      const end = code.indexOf('\n', match.index + match[0].length);
      const snippet = code.slice(start, end < 0 ? undefined : end).trim().replace(/\s+/g, ' ');
      sites.push([kind, relative(sourceRoot, path), snippet].join('\t'));
    }
  }
}

function body(text, expectedHeader) {
  const [actualHeader, ...entries] = text.trimEnd().split('\n');
  if (actualHeader !== expectedHeader) throw new Error('Invalid TSV header: ' + actualHeader);
  return entries;
}

// Retain multiplicity: a repeated registration or binding site matters even
// if the API name and line text coincide.
function compare(label, actual, expected) {
  const difference = new Map();
  for (const row of actual) difference.set(row, (difference.get(row) ?? 0) + 1);
  for (const row of expected) difference.set(row, (difference.get(row) ?? 0) - 1);
  const extras = [...difference].filter(([, n]) => n !== 0);
  if (extras.length) {
    throw new Error(label + ' mismatch\n' + extras.map(([row, n]) => (n > 0 ? '+' : '') + n + '\t' + row).join('\n'));
  }
}

if (mode === '--print-source') {
  process.stdout.write([header, ...sites.sort()].join('\n') + '\n');
} else {
  const expectedSites = body(await readFile(new URL('source-sites.tsv', import.meta.url), 'utf8'), header);
  const expectedRegistrations = body(await readFile(new URL('registrations.tsv', import.meta.url), 'utf8'), runtimeHeader);
  const actualRegistrations = body(await readFile(registrationFile, 'utf8'), runtimeHeader);
  compare('Source sites', sites, expectedSites);
  compare('Runtime registrations', actualRegistrations, expectedRegistrations);
  const runtimeOwners = new Set(actualRegistrations.map(row => row.split('\t')[0]));
  compare('Source and runtime owners', [...runtimeOwners], [...owners]);
  const targets = new Set(actualRegistrations.map(row => row.split('\t').slice(2, 4).join('\t')));
  console.log(JSON.stringify({ source_sites: sites.length, owners: owners.size, targets: targets.size,
    callbacks: actualRegistrations.length, bidirectional_differences: 0 }));
}
