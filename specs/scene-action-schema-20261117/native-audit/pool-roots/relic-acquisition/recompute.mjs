import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const [tracePath, inventoryPath, mode] = process.argv.slice(2);
if (!tracePath || !inventoryPath || ![undefined, "--verify"].includes(mode)) {
  throw new Error("Usage: node recompute.mjs <trace.json> <definition-inventory.json> [--verify]");
}

const { sha256, mvid, definitions, references, dispatch } = JSON.parse(readFileSync(tracePath, "utf8"));
assert.equal(sha256, "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4");
assert.equal(mvid, "57785517-0b16-42b9-8b36-bad6fb28384b");
const inventory = JSON.parse(readFileSync(inventoryPath, "utf8"));
const inventoryRelics = new Map(inventory.definitions.filter(row => row.kind === "RELIC").map(row => [row.model_id, row]));
assert.equal(definitions.length, 299);
assert.equal(inventoryRelics.size, definitions.length);
for (const { id, rarity } of definitions) {
  const row = inventoryRelics.get(id);
  const field = row?.fields.find(field => field.key === "native/rarity");
  assert.equal(field?.status, 0, id);
  assert.equal(field.value.toUpperCase(), rarity.toUpperCase(), id);
}

const eventPrefix = "MegaCrit.Sts2.Core.Models.Events.";
const rootCounts = { Neow: 30, Darv: 12, Nonupeipe: 10, Orobas: 10, Pael: 10, Tanx: 10, Tezcatara: 10, Vakuu: 10 };
const excludedCatalogTokens = new Set(["06003532", "060035df"]);
const qualifiers = {
  "RELIC.ARCHAIC_TOOTH": "eligible_starter_card",
  "RELIC.BEAUTIFUL_BRACELET": "at_least_four_swift_targets",
  "RELIC.DUSTY_TOME": "random_extra_option",
  "RELIC.ECTOPLASM": "act_two_only",
  "RELIC.KALEIDOSCOPE": "all_character_pools_unlocked",
  "RELIC.MASSIVE_SCROLL": "requires_more_than_one_player_at_neow_or_neows_bones",
  "RELIC.NUTRITIOUS_SOUP": "basic_strike_tag_in_deck",
  "RELIC.PAELS_CLAW": "at_least_three_goopy_targets",
  "RELIC.PAELS_LEGION": "no_event_pet",
  "RELIC.PAELS_TOOTH": "at_least_five_removable_cards",
  "RELIC.PANDORAS_BOX": "no_active_modifier_clearing_deck",
  "RELIC.PHILOSOPHERS_STONE": "act_two_or_later",
  "RELIC.PRISMATIC_GEM": "teamed_with_sea_glass_random_branch",
  "RELIC.SCROLL_BOXES": "enough_unlocked_common_and_uncommon_cards",
  "RELIC.SEA_GLASS": "configured_unlocked_character_random_branch",
  "RELIC.SERE_TALON": "cost_nine_max_hp",
  "RELIC.SILVER_CRUCIBLE": "single_player_at_neow_or_neows_bones",
  "RELIC.SOZU": "act_two_only",
  "RELIC.TOUCH_OF_OROBAS": "eligible_starter_relic",
  "RELIC.TRI_BOOMERANG": "at_least_three_instinct_targets",
  "RELIC.VELVET_CHOKER": "act_two_or_later",
  "RELIC.WINGED_BOOTS": "single_player_at_neow_or_neows_bones",
};

const ancientDefinitions = definitions.filter(row => row.rarity === "Ancient");
assert.equal(ancientDefinitions.length, 102);
const ancientIds = new Set(ancientDefinitions.map(row => row.id));
for (const id of Object.keys(qualifiers)) assert(ancientIds.has(id), id);
const roots = new Map();
const eventPool = new Set();
for (const { id, site } of references) {
  if (site.owner.endsWith(".EventRelicPool")) eventPool.add(id);
  if (!site.owner.startsWith(eventPrefix) || !Object.hasOwn(rootCounts, site.owner.slice(eventPrefix.length))
      || excludedCatalogTokens.has(site.token) || !/::(?:RelicOption|Relic)</u.test(site.target)) continue;
  assert(!roots.has(id), "Multiple live primary roots for " + id);
  roots.set(id, site);
}
assert.deepEqual(new Set(roots.keys()), ancientIds);
for (const [model, count] of Object.entries(rootCounts)) {
  assert.equal([...roots.values()].filter(site => site.owner === eventPrefix + model).length, count, model);
}
assert.deepEqual(ancientDefinitions.filter(row => !eventPool.has(row.id)).map(row => row.id),
  ["RELIC.LOOMING_FRUIT", "RELIC.VERY_HOT_COCOA"]);
assert.deepEqual([...new Set(references.filter(({ site }) => site.owner.endsWith(".SharedRelicPool")).map(row => row.id))],
  ["RELIC.LOOMING_FRUIT", "RELIC.VERY_HOT_COCOA"]);
assert.deepEqual(references.filter(row => row.id === "RELIC.MASSIVE_SCROLL").map(({ site }) => site.token + "@" + site.offset),
  ["060023bd@0283", "060035c0@0099"]);
const massive = ancientDefinitions.find(row => row.id === "RELIC.MASSIVE_SCROLL");
assert.equal(massive.neowToken, "06001bc5");
assert.equal(massive.allowedToken, "06001fa6");
const dispatchKeys = new Set(dispatch.map(site => site.token + "@" + site.offset));
for (const key of ["0600c97f@0023", "060035cd@0012", "060035ce@0012", "06009ce8@0014", "06002008@0007",
  "06009dc4@006f", "06009dd8@0089", "06000789@0001", "060053f7@00e1", "0600bb6a@0892"]) {
  assert(dispatchKeys.has(key), "Missing acquisition boundary " + key);
}
assert.deepEqual(dispatch.filter(site => site.target.includes("::set_DebugOption")).map(site => site.owner),
  ["MegaCrit.Sts2.Core.DevConsole.ConsoleCommands.AncientConsoleCmd"]);
assert(!dispatch.some(site => /TestRngInjector::SetRelic(?:Rarity)?Override/u.test(site.target)));

const header = ["model_id", "full_type", "ordinary_owner", "rarity_getter", "caller", "offset", "target", "scope", "qualifier"];
const rows = ancientDefinitions.map(({ id, type, rarityToken }) => {
  const site = roots.get(id);
  const scope = id === "RELIC.MASSIVE_SCROLL" ? "multiplayer_only" : "local_singleplayer";
  return [id, type, site.owner, rarityToken, site.caller, site.token + "@" + site.offset, site.target,
    scope, qualifiers[id] ?? "live_pool"];
});
const tsv = [header, ...rows].map(row => row.join("\t")).join("\n") + "\n";
if (mode === "--verify") {
  assert.equal(readFileSync(new URL("sites.tsv", import.meta.url), "utf8"), tsv);
  console.log(`Verified ${definitions.length} registered relics, ${rows.length} Ancient roots, ${references.length} typed/literal references and ${dispatch.length} dispatch anchors`);
} else {
  process.stdout.write(tsv);
}
