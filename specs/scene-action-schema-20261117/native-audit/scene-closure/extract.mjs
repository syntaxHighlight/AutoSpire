import { createHash } from 'node:crypto';
import { closeSync, fstatSync, openSync, readFileSync, readSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { memberScriptScenes, pckIndexSHA256 as fixedIndex, registeredScriptTypes, rootScriptScenes, savedScriptScenes, verifyScriptPaths } from './script-paths.mjs';

const here = new URL('./', import.meta.url);
const args = process.argv.slice(2);
const json = file => JSON.parse(readFileSync(file, 'utf8'));
if (args[0] === '--cached-paths') {
  if (args.length !== 3) throw Error('Usage: node extract.mjs --cached-paths <verified pck.json> <native.json>');
  const scenes = savedScriptScenes(rootScriptScenes(json(args[1])));
  console.log(JSON.stringify(verifyScriptPaths(registeredScriptTypes(json(args[2])), scenes)));
  process.exit(0);
}
const cardSelection = args.at(-1) === '--card-selection';
const [pack, priorPath, mode = '--check', nativeIndex] = cardSelection ? args.slice(0, -1) : args;
if (!pack || !priorPath || !['--estimate', '--check', '--emit'].includes(mode))
  throw Error('Usage: node extract.mjs <game.pck> <verified pck.json> [--estimate|--check|--emit] [native.json] [--card-selection]');

function sameMembers(expected, actual, name) {
  const missing = [...expected].filter(key => !actual.has(key));
  const extra = [...actual].filter(key => !expected.has(key));
  if (missing.length || extra.length) throw Error(name + ' ' + JSON.stringify({ missing, extra }));
}

const digest = (algorithm, bytes) => createHash(algorithm).update(bytes).digest('hex');
const rootPath = uri => uri.replace(/^res:\/\//, '');
const field = (line, name) => new RegExp('(?:^|\\s)' + name + '="([^"]+)"').exec(line)?.[1];
const checkFile = name => readFileSync(new URL(name, here), 'utf8').trimEnd().split('\n');
const row = (...fields) => {
  if (fields.some(v => typeof v !== 'string' || !v || /[\t\r\n]/.test(v))) throw Error('Invalid member field');
  return fields.join('\t');
};

function directoryAt(fd) {
  function read(at, length) {
    const bytes = Buffer.alloc(length);
    if (readSync(fd, bytes, 0, length, at) !== length) throw Error('Short PCK read');
    return bytes;
  }
  const header = read(0, 40), size = fstatSync(fd).size;
  const base = Number(header.readBigUInt64LE(24)), dir = Number(header.readBigUInt64LE(32));
  if (header.readUInt32LE(0) !== 0x43504447 || header.readUInt32LE(4) !== 3 || header.readUInt32LE(20) & 1 ||
      size <= dir || size - dir > 32 * 1024 * 1024) throw Error('Unexpected PCK format');
  const data = read(dir, size - dir), files = new Map();
  let cursor = 4;
  for (let i = 0; i < data.readUInt32LE(0); i++) {
    const len = data.readUInt32LE(cursor);
    const at = cursor + 4 + len;
    const path = rootPath(data.subarray(cursor + 4, at).toString('utf8').replace(/\0+$/, ''));
    if (files.has(path)) throw Error('Duplicate PCK path ' + path);
    files.set(path, { offset: Number(data.readBigUInt64LE(at)), size: Number(data.readBigUInt64LE(at + 8)),
      md5: data.subarray(at + 16, at + 32).toString('hex'), flags: data.readUInt32LE(at + 32) });
    cursor = at + 36;
  }
  if (digest('sha256', data.subarray(0, cursor)) !== fixedIndex) throw Error('Unverified PCK directory');
  function sceneBody(path) {
    const file = files.get(path);
    if (!path.endsWith('.tscn') || !file || file.flags) throw Error('Unsupported scene ' + path);
    const bytes = read(base + file.offset, file.size);
    if (digest('md5', bytes) !== file.md5) throw Error('PCK payload checksum failed ' + path);
    return bytes.toString('utf8');
  }
  return { size, files, sceneBody };
}

function parseScene(path, body) {
  const resources = new Map(), scripts = [], bindings = [], connections = [];
  let node = null;
  const bind = (id, kind, type) => {
    const resource = resources.get(id);
    if (resource?.type !== type) throw Error('Unresolved ' + kind + ' in ' + path + ': ' + id);
    bindings.push({ node, kind, target: resource.path });
  };
  for (const line of body.split('\n')) {
    if (line.startsWith('[')) node = null;
    if (line.startsWith('[ext_resource ')) {
      const id = field(line, 'id'), uri = field(line, 'path'), type = field(line, 'type');
      if (!id || !uri || !type || resources.has(id)) throw Error('Invalid ext_resource in ' + path);
      resources.set(id, { type, path: uri });
      if (type === 'Script') scripts.push(uri);
    } else if (line.startsWith('[node ')) {
      const name = field(line, 'name'), parent = field(line, 'parent');
      if (!name) throw Error('Unnamed node in ' + path);
      node = parent === undefined ? '.' : parent === '.' ? name : parent + '/' + name;
      const instance = /\binstance=ExtResource\("([^"]+)"\)/.exec(line);
      if (instance) bind(instance[1], 'instance', 'PackedScene');
      else if (/\b(?:instance|instance_placeholder)=/.test(line)) throw Error('Unresolved instance in ' + path + '>' + node);
    } else {
      const script = /^script\s*=\s*ExtResource\("([^"]+)"\)/.exec(line);
      if (script && node !== null) bind(script[1], 'script', 'Script');
      else if (node !== null && /^script\s*=/.test(line)) throw Error('Unsupported script override ' + path + '>' + node);
      if (line.startsWith('[connection ')) connections.push(line);
      for (const match of line.matchAll(/ExtResource\("([^"]+)"\)/g)) {
        if (resources.get(match[1])?.type === 'PackedScene') throw Error('Indirect PackedScene property ' + path + ': ' + line);
      }
    }
  }
  return { path, scripts, bindings, connections };
}

function memberLines(scene) {
  return [
    ...scene.scripts.map(uri => row('script-declaration', scene.path, uri)),
    ...scene.bindings.map(b => row('node-' + b.kind, scene.path, b.node, b.target)),
    ...scene.connections.map(c => row('connection', scene.path, c)),
  ];
}

const prior = json(priorPath);
const rootRecords = rootScriptScenes(prior);
const rootEdges = prior.scenes.flatMap(s => s.bindings.filter(b => b.kind === 'instance').map(b => row(s.path, b.node, b.target)));
const previousEdges = checkFile('../rule-ledger/members.tsv').filter(line => line.startsWith('scene-node-instance\t')).map(line => {
  const [, member, , , target] = line.split('\t'), split = member.indexOf('>');
  return row(member.slice(0, split), member.slice(split + 1), target);
});
sameMembers(new Set(previousEdges), new Set(rootEdges), 'Root instance binding');
const roots = new Set(prior.scenes.map(s => s.path));
if (rootEdges.length !== 79) throw Error('Unexpected root instance binding count');

const fd = openSync(pack, 'r');
try {
  const index = directoryAt(fd);
  if (index.size !== prior.size) throw Error('PCK length differs from verified roots');
  const sceneDirectory = [...index.files.keys()].filter(p => p.endsWith('.tscn'));
  sameMembers(new Set(prior.sceneNames), new Set(sceneDirectory), 'Scene directory');
  const seen = new Set(roots), lines = [], levels = [], addedPaths = new Set();
  let frontier = prior.scenes, volume = 0, selectionScreens = 0;
  if (cardSelection) {
    // The previous static closure already checked every child of these scenes.
    for (const line of checkFile('members.tsv')) {
      const [kind, path, , size, md5] = line.split('\t');
      if (kind !== 'scene') continue;
      const file = index.files.get(path);
      if (!file || file.size !== Number(size) || file.md5 !== md5 || seen.has(path))
        throw Error('Stale prior scene: ' + path);
      seen.add(path);
    }
    const screens = sceneDirectory.filter(path => path.startsWith('scenes/screens/card_selection/'));
    if (!screens.length) throw Error('Missing card-selection screens');
    selectionScreens = screens.length;
    frontier = [{ bindings: screens.map(target => ({ kind: 'instance', target })) }];
  }
  while (frontier.length) {
    const next = new Set();
    for (const record of frontier) for (const binding of record.bindings) {
      if (binding.kind !== 'instance') continue;
      const path = rootPath(binding.target);
      if (!index.files.has(path) || !path.endsWith('.tscn')) throw Error('Unsupported instance target ' + path);
      if (!seen.has(path)) next.add(path);
    }
    if (!next.size) break;
    const paths = [...next].sort();
    const bytes = paths.reduce((sum, path) => sum + index.files.get(path).size, 0);
    const depth = levels.length + 1;
    levels.push({ depth, scenes: paths.length, bytes });
    if (mode === '--estimate') {
      console.log(JSON.stringify({ indexSHA256: fixedIndex, firstFrontier: levels[0], paths }, null, 2));
      break;
    }
    if (addedPaths.size + paths.length > 180 || volume + bytes > 6 * 1024 * 1024) throw Error('Unreviewed large resource expansion');
    console.error('Planned unread bodies ' + JSON.stringify(levels.at(-1)));
    volume += bytes;
    frontier = paths.map(path => {
      const scene = parseScene(path, index.sceneBody(path)), info = index.files.get(path);
      seen.add(path);
      addedPaths.add(path);
      lines.push(row('scene', path, String(depth), String(info.size), info.md5), ...memberLines(scene));
      return scene;
    });
  }
  if (mode !== '--estimate') {
    if (!cardSelection) {
      const groups = checkFile('scenes.tsv').map(line => line.split('\t'));
      if (!groups.every(fields => fields.length === 2 && fields.every(Boolean)) || new Set(groups.map(fields => fields[0])).size !== groups.length)
        throw Error('Invalid or duplicate scene review');
      sameMembers(new Set(groups.map(fields => fields[0])), addedPaths, 'Scene classification');
    }
    const generated = new Set(lines);
    if (generated.size !== lines.length) throw Error('Duplicate extracted member');
    const scriptUris = new Set(lines.filter(line => line.startsWith('script-declaration\t')).map(line => line.split('\t')[2]));
    const checkedScenes = [...rootRecords,
      ...(cardSelection ? memberScriptScenes(checkFile('members.tsv')) : []), ...memberScriptScenes(lines)];
    const registered = registeredScriptTypes(json(nativeIndex ?? join(dirname(priorPath), 'native.json')));
    const scriptPathCoverage = verifyScriptPaths(registered, checkedScenes);
    if (mode === '--emit') console.log(lines.sort().join('\n'));
    else {
      const saved = checkFile(cardSelection ? 'card-selection-members.tsv' : 'members.tsv');
      if (new Set(saved).size !== saved.length) throw Error('Duplicate persisted member');
      sameMembers(new Set(saved), generated, 'Scene closure');
      console.log(JSON.stringify({ roots: roots.size, rootBindings: rootEdges.length,
        ...(cardSelection ? { selectionScreens } : {}), levels, newBodyBytes: volume,
        auditedBodies: seen.size, unreadBodies: sceneDirectory.length - seen.size, members: generated.size,
        scriptUris: scriptUris.size, scriptPathCoverage }));
    }
  }
} finally { closeSync(fd); }
