import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

export const pckIndexSHA256 = '5f3b15c4d01f6574ee4c450053ab29b3f4632f3868b214f321b7fe77dd7bfafe';

export function rootScriptScenes(pck) {
  const paths = pck.scenes.map(scene => scene.path).sort();
  const rootDigest = createHash('sha256').update(paths.join('\n') + '\n').digest('hex');
  if (pck.indexSHA256 !== pckIndexSHA256 || pck.scenes.length !== 26
      || rootDigest !== '42d498d4ec504bd07a955bed5b9f5c4b82c7fdff02421a57b3fcb71323f328bf')
    throw Error('Unexpected root scene inventory');
  return pck.scenes.map(scene => ({
    path: scene.path,
    scripts: scene.scripts.map(line => {
      const uri = /\bpath="([^"]+)"/.exec(line)?.[1];
      if (!uri) throw Error('Missing Script declaration path in ' + scene.path);
      return uri;
    }),
    bindings: scene.bindings,
  }));
}

export function memberScriptScenes(lines) {
  const scenes = new Map();
  for (const line of lines) {
    const [kind, path] = line.split('\t');
    if (kind !== 'scene') continue;
    if (scenes.has(path)) throw Error('Duplicate saved scene ' + path);
    scenes.set(path, { path, scripts: [], bindings: [] });
  }
  for (const line of lines) {
    const [kind, path, field, target] = line.split('\t');
    if (kind !== 'script-declaration' && kind !== 'node-script') continue;
    const scene = scenes.get(path);
    if (!scene) throw Error('Script in unlisted scene ' + path);
    if (kind === 'script-declaration') scene.scripts.push(field);
    else scene.bindings.push({ kind: 'script', node: field, target });
  }
  return [...scenes.values()];
}

export function savedScriptScenes(roots) {
  const batches = [roots];
  for (const [name, expected] of [['members.tsv', 52], ['card-selection-members.tsv', 10]]) {
    const lines = readFileSync(new URL(name, import.meta.url), 'utf8').trimEnd().split('\n');
    const scenes = memberScriptScenes(lines);
    if (scenes.length !== expected) throw Error('Unexpected saved scene inventory in ' + name);
    batches.push(scenes);
  }
  return batches.flat();
}

export function registeredScriptTypes(native) {
  if (native.mvid !== '57785517-0b16-42b9-8b36-bad6fb28384b') throw Error('Unexpected native module');
  const registered = new Map();
  for (const { type, fqcn, scriptPath } of native.uiTypes) {
    if (scriptPath === null) continue; // Node-namespace helpers have no Godot script path.
    if (typeof scriptPath !== 'string' || !scriptPath.startsWith('res://')
        || !scriptPath.endsWith('.cs') || registered.has(scriptPath))
      throw Error('Missing, invalid or duplicate ScriptPath for ' + fqcn + '. Rebuild native.json.');
    registered.set(scriptPath, type);
  }
  if (registered.size !== 709) throw Error('Unexpected registered C# script count: ' + registered.size);
  return registered;
}

export function verifyScriptPaths(registered, scenes) {
  const paths = { csharp: new Set(), gdscript: new Set() };
  const counts = { csharp: { declarations: 0, nodeBindings: 0 }, gdscript: { declarations: 0, nodeBindings: 0 } };
  const seen = new Set();
  for (const scene of scenes) {
    if (seen.has(scene.path)) throw Error('Duplicate scene ' + scene.path);
    seen.add(scene.path);
    const declared = new Set(scene.scripts);
    const check = (uri, field, owner) => {
      if (typeof uri !== 'string' || !uri.startsWith('res://')) throw Error('Invalid Script URI in ' + owner);
      const language = uri.endsWith('.gd') ? 'gdscript' : uri.endsWith('.cs') ? 'csharp' : null;
      if (!language) throw Error('Unknown Script language in ' + owner + ': ' + uri);
      if (language === 'csharp' && !registered.has(uri)) throw Error('Unregistered ScriptPath in ' + owner + ': ' + uri);
      paths[language].add(uri);
      counts[language][field]++;
    };
    for (const uri of scene.scripts) check(uri, 'declarations', scene.path);
    for (const { kind, node, target } of scene.bindings) {
      if (kind !== 'script') continue;
      const owner = scene.path + '>' + node;
      check(target, 'nodeBindings', owner);
      if (!declared.has(target)) throw Error('Undeclared Script binding in ' + owner + ': ' + target);
    }
  }
  return { scenes: seen.size, registeredCSharp: registered.size,
    csharp: { ...counts.csharp, distinctPaths: paths.csharp.size },
    gdscript: { ...counts.gdscript, paths: [...paths.gdscript].sort() } };
}
