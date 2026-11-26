import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { test } from 'node:test';

const runtime = process.env.AUTOSPIRE_PROGRESS_TEST_RUNTIME;
const cli = process.env.AUTOSPIRE_PROGRESS_TEST_CLI;
const skip = (!runtime || !cli) && 'Provide AUTOSPIRE_PROGRESS_TEST_RUNTIME and AUTOSPIRE_PROGRESS_TEST_CLI';
const fork = resolve('vendor/sts2-cli');
const key = 'AUTOSPIRE_PROGRESS_FILE';
const currentVersion = 24;
const profile = { schema_version: currentVersion, unique_id: 'AUTOSPI',
  character_stats: [{ id: 'CHARACTER.IRONCLAD', total_losses: 1 }] };
const digest = value => createHash('sha256').update(value).digest('hex');
const source = value => ({ source: 'native_progress_copy', sha256: digest(value) });
const identity = { cmd: 'autospire_runtime_identity' };

async function withCli(t, path, check) {
  const env = { ...process.env, STS2_LIB: join(fork, 'lib') };
  if (path === undefined) delete env[key];
  else env[key] = path;
  const child = spawn(resolve(runtime), [resolve(cli)], { cwd: fork, env, signal: t.signal });
  const closed = once(child, 'close');
  const replies = createInterface({ input: child.stdout, crlfDelay: Infinity })[Symbol.asyncIterator]();
  let logs = '';
  child.stderr.setEncoding('utf8').on('data', text => { logs += text; });
  const next = async () => {
    const line = await replies.next();
    assert.equal(line.done, false, logs);
    return JSON.parse(line.value);
  };
  try {
    const ready = await next();
    assert.equal(ready.type, 'ready');
    assert.equal(ready.run_progress_scope, 'per_run_v1');
    assert.equal(ready.run_reuse_version, 2);
    await check(command => {
      child.stdin.write(JSON.stringify(command) + '\n');
      return next();
    });
  } finally {
    child.stdin.end();
    const [code, signal] = await closed;
    assert.equal(code, 0, signal ?? logs);
  }
  return logs;
}

function fixtureDirectory(t) {
  const directory = mkdtempSync(join(tmpdir(), 'autospire-progress-native-test-'));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  return directory;
}

test('missing and empty profile settings keep runtime identity cold and isolated', { skip, timeout: 20000 }, async t => {
  for (const path of [undefined, '']) {
    const logs = await withCli(t, path, async send => {
      const reply = await send(identity);
      assert.equal(reply.type, 'runtime_identity');
      assert.deepEqual(reply.runtime_identity.progress_profile, { source: 'isolated_default' });
    });
    assert.doesNotMatch(logs, /ModelDb:|Creating RunState/);
  }
});

test('prestart identity and loaded native progress share one immutable file snapshot', { skip, timeout: 20000 }, async t => {
  const path = join(fixtureDirectory(t), 'explicit-copy.json');
  const copy = Buffer.from(JSON.stringify(profile));
  const external = Buffer.from(JSON.stringify({ ...profile, character_stats: [] }));
  writeFileSync(path, copy);
  await withCli(t, path, async send => {
    const first = await send(identity);
    assert.equal(first.type, 'runtime_identity', first.message);
    assert.deepEqual(first.runtime_identity.progress_profile, source(copy));
    assert.equal(JSON.stringify(first).includes(path), false);
    assert.deepEqual(readFileSync(path), copy);

    writeFileSync(path, external);
    const opening = await send({ cmd: 'start_run', seed: 'profile-snapshot-regression', character: 'Ironclad' });
    assert.equal(opening.type, 'decision', opening.message);
    assert.equal(Object.hasOwn(opening.autospire, 'compendium_access'), false);
    const catalogue = await send({ cmd: 'autospire_static_catalog' });
    assert.equal(catalogue.type, 'static_catalog', catalogue.message);
    assert.deepEqual(catalogue.runtime_identity, first.runtime_identity);
    assert.deepEqual(await send(identity), first);
  });
  assert.deepEqual(readFileSync(path), external);
});

test('native lossless migration binds the original source bytes without rewriting the copy', { skip, timeout: 20000 }, async t => {
  const path = join(fixtureDirectory(t), 'version-23.json');
  const copy = Buffer.from(JSON.stringify({ ...profile, schema_version: currentVersion - 1 }));
  writeFileSync(path, copy);
  const logs = await withCli(t, path, async send => {
    const reply = await send(identity);
    assert.equal(reply.type, 'runtime_identity', reply.message);
    assert.deepEqual(reply.runtime_identity.progress_profile, source(copy));
  });
  assert.deepEqual(readFileSync(path), copy);
  assert.match(logs, /Successfully migrated SerializableProgress from v23 to v24/);
  assert.doesNotMatch(logs, /Creating RunState/);
});

test('invalid explicit profiles fail before either identity or start can succeed', { skip, timeout: 25000 }, async t => {
  const directory = fixtureDirectory(t);
  const invalidProfiles = [
    ['missing', null],
    ['malformed', Buffer.from('{"schema_version":24,"character_stats":[')],
    ['future', Buffer.from(JSON.stringify({ ...profile, schema_version: currentVersion + 1 }))],
    ['invalid-utf8', Buffer.from([0xC0, 0xAF])],
  ];
  for (const [name, copy] of invalidProfiles) {
    const path = join(directory, name + '.save');
    if (copy) writeFileSync(path, copy);
    await withCli(t, path, async send => {
      const invalid = await send(identity);
      assert.equal(invalid.type, 'error', name);
      assert.match(invalid.message, /AUTOSPIRE_PROGRESS_FILE/);
      assert.equal(JSON.stringify(invalid).includes(path), false);
      if (copy) assert.deepEqual(readFileSync(path), copy);
      if (name !== 'missing') return;

      writeFileSync(path, JSON.stringify(profile));
      assert.equal((await send(identity)).type, 'error', 'The process must keep its failed import');
      assert.equal((await send({ cmd: 'start_run', seed: 'unreachable', character: 'Ironclad' })).type, 'error');
    });
  }
});
