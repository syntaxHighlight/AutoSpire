import fs from 'node:fs';
import crypto from 'node:crypto';
import path from 'node:path';
const pck = fs.openSync(process.argv[2]);
const root = process.argv[3];
const size = fs.fstatSync(pck).size;
function read(at, length) {
 const bytes = Buffer.alloc(length);
 if (fs.readSync(pck, bytes, 0, length, at) !== length) throw Error('Short read');
 return bytes;
}
const header = read(0,40);
const version = header.readUInt32LE(4);
if (header.readUInt32LE(0) !== 0x43504447 || version !== 3 || header.readUInt32LE(20) & 1) throw Error('Unexpected PCK');
const base = Number(header.readBigUInt64LE(24));
const dir = Number(header.readBigUInt64LE(32));
if (size-dir > 32e6) throw Error('Expected a bounded directory at EOF');
const data = read(dir, size-dir);
const count = data.readUInt32LE(0);
let pos = 4;
const rows = Array.from({length:count}, () => {
 const len = data.readUInt32LE(pos);
 const path = data.subarray(pos+4,pos+4+len).toString('utf8').replace(/\0+$/, '').replace(/^res:\/\//,'');
 const offset = Number(data.readBigUInt64LE(pos+4+len));
 const size = Number(data.readBigUInt64LE(pos+12+len));
 const md5 = data.subarray(pos+20+len,pos+36+len).toString('hex');
 const flags = data.readUInt32LE(pos+36+len);
 pos += len + 40;
 return {path,offset,size,md5,flags};
});
function payload(row) {
 if (row.flags !== 0) throw Error('Unsupported flags ' + row.path);
 const buf = read(base+row.offset,row.size);
 if (crypto.createHash('md5').update(buf).digest('hex') !== row.md5) throw Error('Bad checksum ' + row.path);
 return buf;
}
const locales = rows.filter(({path}) => /^localization\/(eng|zhs)\/[^/]+\.json$/.test(path));
const targets = new Set();
const mismatches = [];
for (const row of locales) {
 const parts = row.path.split('/');
 const target = path.join(root, 'localization_'+parts[1], parts[2]);
 targets.add(target);
 if (!fs.existsSync(target) || !payload(row).equals(fs.readFileSync(target))) mismatches.push(target);
}
const cliExtra = ['eng','zhs'].flatMap(lang => {
 const dir = path.join(root, 'localization_'+lang);
 return fs.readdirSync(dir).filter(name => name.endsWith('.json')).map(name => path.join(dir,name));
}).filter(name => !targets.has(name));
const sceneNames = rows.filter(row => row.path.endsWith('.tscn'));
const expr = /(?:map_point|map_screen|combat_room|event_room|crystal_sphere|merchant_room|rest_site_room|treasure_room|rewards_screen|card_reward_selection|deck_card_select|pause_menu|character_select|game_over_screen|compendium_submenu)/;
const scenes = sceneNames.filter(row => expr.test(path.basename(row.path))).map(row => {
 const body = payload(row).toString('utf8');
 const lines = body.split('\n');
 const resources = new Map();
 const bindings = [];
 let node = null;
 for (const line of lines) {
   if (line.startsWith('[ext_resource ')) {
     const id = /\bid="([^"]+)"/.exec(line)?.[1];
     const path = /\bpath="([^"]+)"/.exec(line)?.[1];
     if (id && path) resources.set(id, path);
   }
   if (line.startsWith('[')) {
     node = null;
     if (line.startsWith('[node ')) {
       const name = /\bname="([^"]+)"/.exec(line)?.[1];
       const parent = /\bparent="([^"]+)"/.exec(line)?.[1];
       if (!name) throw Error('Untitled node in ' + row.path);
       node = parent === undefined ? '.' : parent === '.' ? name : parent + '/' + name;
       addBinding('instance', /\binstance=ExtResource\("([^"]+)"\)/.exec(line)?.[1]);
     }
   } else if (node !== null) {
     addBinding('script', /^script\s*=\s*ExtResource\("([^"]+)"\)/.exec(line)?.[1]);
   }
 }
 function addBinding(kind, id) {
   if (!id) return;
   if (!resources.has(id)) throw Error('Missing external resource ' + id + ' in ' + row.path);
   bindings.push({ node, kind, target: resources.get(id) });
 }
 return {path:row.path,scripts:lines.filter(line => line.startsWith('[ext_resource') && line.includes('type="Script"')),
         connections:lines.filter(line => line.startsWith('[connection')),bindings};
});
console.log(JSON.stringify({version,size,base,dir,directoryBytes:pos,indexSHA256:crypto.createHash('sha256').update(data.subarray(0,pos)).digest('hex'),
 count,sceneNames:sceneNames.map(row => row.path),eng:locales.filter(row=>row.path.includes('/eng/')).length,zhs:locales.filter(row=>row.path.includes('/zhs/')).length,
 mismatches,cliExtra,scenes},null,2));
