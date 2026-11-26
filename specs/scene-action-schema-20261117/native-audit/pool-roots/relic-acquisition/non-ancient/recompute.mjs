import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const [sourcePath, parentPath, inventoryPath, mode] = process.argv.slice(2);
if (!sourcePath || !parentPath || !inventoryPath || ![undefined, "--verify"].includes(mode)) {
  throw new Error("Usage: node recompute.mjs <source.json> <parent-trace.json> <definition-inventory.json> [--verify]");
}

const readJson = path => JSON.parse(readFileSync(path, "utf8"));
const { sha256, mvid, definitions, references, shopGuards, flows } = readJson(sourcePath);
const parent = readJson(parentPath);
assert.equal(sha256, "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4");
assert.equal(mvid, "57785517-0b16-42b9-8b36-bad6fb28384b");
assert.equal(parent.sha256, sha256);
assert.equal(parent.mvid, mvid);
assert.deepEqual(definitions, parent.definitions.filter(row => row.rarity !== "Ancient"));
assert.deepEqual(Object.fromEntries(Object.entries(Object.groupBy(definitions, row => row.rarity))
  .map(([rarity, rows]) => [rarity, rows.length])),
{ Common: 30, Uncommon: 40, Rare: 50, Shop: 30, Event: 35, Starter: 10, None: 2 });

const core = "MegaCrit.Sts2.Core.";
const poolPrefix = core + "Models.RelicPools.";
const characterPrefix = core + "Models.Characters.";
const mapById = Object.groupBy(references, row => row.id);
const inventoryRelics = new Map(readJson(inventoryPath).definitions.filter(row => row.kind === "RELIC")
  .map(row => [row.model_id, row.fields]));
assert.deepEqual(new Set(inventoryRelics.keys()), new Set(parent.definitions.map(row => row.id)));
const byKey = Object.groupBy([...flows, ...parent.dispatch], nativeKey);
const randomRarities = new Set(["Common", "Uncommon", "Rare", "Shop"]);

function nativeKey(site) {
  return site.token + "@" + site.offset;
}

function grant(key, targetPart) {
  assert(byKey[key]?.some(site => site.target.includes(targetPart)), "Missing dispatch " + key + " " + targetPart);
  return key;
}

function choose(sites, predicate, id) {
  const roots = sites.filter(predicate);
  assert.equal(roots.length, 1, id + " acquisition root");
  return roots[0];
}

function poolId(site) {
  const short = site.owner.slice(poolPrefix.length).replace(/[a-z][A-Z]/gu, match => match[0] + "_" + match[1]);
  return "RELIC_POOL." + short.toUpperCase();
}

const randomPools = new Set(["Shared", "Ironclad", "Silent", "Regent", "Necrobinder", "Defect"]
  .map(name => poolPrefix + name + "RelicPool"));
const lateGates = new Map(flows.filter(site => site.target.includes("::IsBeforeAct3TreasureChest"))
  .map(site => [site.owner, site.token]));
const merchantGates = new Map(shopGuards.filter(row => !row.allowed).map(row => [row.id, row.token]));
assert.equal(lateGates.size, 17);
assert.equal(merchantGates.size, 5);
assert.equal(shopGuards.length, 5);
assert.equal(merchantGates.has("RELIC.THE_COURIER"), true);
for (const key of ["06000b8f@001e", "06000b8f@003b", "06000b99@002a", "0600b0a4@0019", "0600151e@0099", "06005179@0039"])
  assert(byKey[key], "Missing eligibility boundary " + key);

const directEventQualifiers = {
  "RELIC.BIG_MUSHROOM": "hungry_for_mushrooms_big",
  "RELIC.BONE_TEA": "tea_master_bone_tea_pay",
  "RELIC.BYRDPIP": "byrdonis_egg_then_rest_site_hatch",
  "RELIC.CHOSEN_CHEESE": "room_full_of_cheese_search",
  "RELIC.EMBER_TEA": "tea_master_ember_tea_pay",
  "RELIC.FORGOTTEN_SOUL": "grave_all_have_soulspower_target_then_accept",
  "RELIC.FRAGRANT_MUSHROOM": "hungry_for_mushrooms_fragrant",
  "RELIC.HISTORY_COURSE": "lantern_key_act_three_event_override_then_unlock_cage",
  "RELIC.LOST_WISP": "lost_wisp_claim_and_curse",
  "RELIC.POLLINOUS_CORE": "colossal_flower_reach_deeper_twice_and_damage",
  "RELIC.ROYAL_POISON": "round_tea_party_enjoy_tea",
  "RELIC.SWORD_OF_STONE": "sunken_statue_grab_sword",
  "RELIC.TEA_OF_DISCOURTESY": "tea_master_discourtesy_option",
  "RELIC.WONGOS_MYSTERY_TICKET": "wongo_act_two_mystery_box_pay",
  "RELIC.WONGO_CUSTOMER_APPRECIATION_BADGE": "wongo_points_mod_2000_plus_purchase_reaches_2000",
};

const fixedEventCandidates = [
  { token: "06003557", grantKey: "0600a5bb@002e", target: "RelicCmd::Obtain(", qualifier: "act_two_doll_room_actual_doll_choice", count: 3 },
  { token: "06003587", grantKey: "0600b0a5@00d4", target: "RelicCmd::Obtain(", qualifier: "fake_merchant_shuffled_six_buy_or_foul_potion_battle", count: 9 },
  { token: "060036f9", grantKey: "0600a6f3@00ba", target: "RelicCmd::Obtain(", qualifier: "trash_heap_dive_in_take_damage_then_rng_five", count: 5 },
  { token: "0600a5ca", grantKey: "0600a5ca@00a4", target: "RelicCmd::Obtain(", qualifier: "drowning_beacon_climb", count: 1 },
  { token: "0600a5ed", grantKey: "0600a5ed@00a4", target: "RelicReward::.ctor(", qualifier: "fake_merchant_foul_potion_battle_rug_reward", count: 1 },
];
const matchedCandidateCounts = new Map();

const header = ["model_id", "full_type", "rarity", "rarity_getter", "pool_ids", "epochs", "ordinary_owner", "caller",
  "offset", "target", "grant_key", "scope", "source_kind", "qualifier"];
const rows = definitions.map(({ id, type, rarity, rarityToken, allowedToken }) => {
  const sites = mapById[id].map(entry => entry.site);
  const poolSites = sites.filter(site => site.owner.startsWith(poolPrefix) && site.caller.includes("::GenerateAllRelics("));
  const pools = poolSites.map(poolId).sort();
  const fields = inventoryRelics.get(id);
  const rarityField = fields.find(field => field.key === "native/rarity");
  assert.equal(rarityField.status, 0, id);
  assert.equal(rarity, rarityField.value, id);
  assert.deepEqual(pools, fields.filter(field => field.key === "native/pool_ids" && field.token_type === "set_member"
    && field.status === 0).map(field => field.value).sort(), id);
  const epochs = sites.filter(site => site.owner.startsWith(core + "Timeline.Epochs.") && site.caller.includes("::get_Relics("))
    .map(site => site.owner.split(".").at(-1)).sort();
  const entry = findSupply();
  const { site, grantKey, kind, qualifier, scope = "local_singleplayer", owner = site.owner } = entry;
  return [id, type, rarity, rarityToken, pools.join(",") || "-", epochs.join(",") || "-", owner, site.caller,
    nativeKey(site), site.target, grantKey, scope, kind, qualifier];

  function findSupply() {
    if (randomRarities.has(rarity)) {
      const site = choose(poolSites, site => randomPools.has(site.owner), id);
      assert.equal(lateGates.has(type), allowedToken !== "06001bc4", id);
      if (lateGates.has(type)) assert.equal(lateGates.get(type), allowedToken, id);
      const qualifier = [site.owner.endsWith(".SharedRelicPool") ? "shared" : "matching_character"];
      if (lateGates.has(type)) qualifier.push("total_floor_lt_41");
      if (id === "RELIC.LASTING_CANDY") qualifier.push("excludes_zero_run_ironclad");
      if (merchantGates.has(id)) qualifier.push("excluded_from_shop_filter");
      if (rarity === "Shop") {
        assert(!merchantGates.has(id), id);
        return { site, grantKey: grant("0600518d@0021", "PullNextRelicFromBack"), kind: "shop_slot",
          owner: core + "Entities.Merchant.MerchantInventory", qualifier: qualifier.join(",") };
      }
      return { site, grantKey: grant("06004f21@0017", "RelicGrabBag::PullFromFront"), kind: "ordinary_roll",
        owner: core + "Runs.RelicGrabBag", qualifier: qualifier.join(",") };
    }
    if (rarity === "Starter") {
      const starting = sites.filter(site => site.owner.startsWith(characterPrefix) && site.caller.includes("::get_StartingRelics("));
      if (starting.length !== 0) {
        const site = choose(starting, () => true, id);
        return { site, grantKey: grant("0600508e@0032", "PopulateStartingRelics"), kind: "starter",
          qualifier: "matching_character" };
      }
      const site = choose(sites, site => site.caller.includes("TouchOfOrobas::get_RefinementUpgrades("), id);
      return { site, grantKey: grant("06009dd8@0089", "RelicCmd::Replace"), kind: "replacement",
        qualifier: "orobas_touch_replaces_matching_starter" };
    }
    if (rarity === "Event") {
      if (id === "RELIC.SWORD_OF_JADE") {
        const site = choose(sites, site => site.caller.includes("SwordOfStone/<AfterCombatVictory>"), id);
        return { site, grantKey: grant("06009dc4@006f", "RelicCmd::Replace"), kind: "replacement",
          qualifier: "sword_of_stone_victory_condition" };
      }
      if (Object.hasOwn(directEventQualifiers, id)) {
        const site = choose(sites, site => site.target.includes("RelicCmd::Obtain<"), id);
        return { site, grantKey: grant(nativeKey(site), "RelicCmd::Obtain<"), kind: "fixed_event",
          qualifier: directEventQualifiers[id] };
      }
      const site = choose(sites, site => fixedEventCandidates.some(source => source.token === site.token)
        && site.target.includes("ModelDb::Relic<"), id);
      const source = fixedEventCandidates.find(source => source.token === site.token);
      matchedCandidateCounts.set(source.token, (matchedCandidateCounts.get(source.token) ?? 0) + 1);
      return { site, grantKey: grant(source.grantKey, source.target), kind: "fixed_event_set", qualifier: source.qualifier };
    }
    if (id === "RELIC.CIRCLET") {
      const site = choose(sites, site => site.caller.includes("RelicFactory::get_FallbackRelic("), id);
      return { site, grantKey: grant("06004f21@0020", "get_FallbackRelic"), kind: "fallback",
        qualifier: "native_bag_exhausted_or_unavailable" };
    }
    assert.equal(id, "RELIC.DEPRECATED_RELIC");
    assert.deepEqual(sites.map(nativeKey), ["06000789@000a", "060023ba@0000", "06007013@00a5"]);
    const site = choose(sites, site => site.owner.endsWith(".SaveUtil"), id);
    return { site, grantKey: grant("06001be9@0006", "RelicOrDeprecated"), kind: "deprecated",
      qualifier: "unknown_legacy_relic_id_or_explicit_lookup", scope: "legacy_restore_only" };
  }
});
for (const { token, count } of fixedEventCandidates) assert.equal(matchedCandidateCounts.get(token), count, token);
assert.equal(rows.filter(row => row[11] === "local_singleplayer").length, 196);
assert.deepEqual(Object.fromEntries(Object.entries(Object.groupBy(rows, row => row[12])).map(([key, group]) => [key, group.length])),
  { ordinary_roll: 120, shop_slot: 30, starter: 5, replacement: 6, fixed_event: 15, fixed_event_set: 19, fallback: 1, deprecated: 1 });

const tsv = [header, ...rows].map(row => row.join("\t")).join("\n") + "\n";
if (mode === "--verify") {
  assert.equal(readFileSync(new URL("sites.tsv", import.meta.url), "utf8"), tsv);
  console.log(`Verified ${rows.length} non-Ancient relics, ${references.length} typed/literal references and ${flows.length} supply anchors`);
} else {
  process.stdout.write(tsv);
}
