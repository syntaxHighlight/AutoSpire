import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, realpathSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

const workers = new WeakMap();
const fileHashes = new Map();
const project = fileURLToPath(new URL('../../../', import.meta.url));
const localFork = join(project, 'vendor/sts2-cli');
const releaseDir = 'src/Sts2Headless/bin/Release/net9.0';
const originalGame = '9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4';
const detailOf = error => error instanceof Error ? error.message : String(error);
const now = () => performance.now();

function fileIdentity(path) {
  const actual = realpathSync(path);
  const stat = statSync(actual, { bigint: true });
  if (!stat.isFile()) throw new Error('Expected a regular native runtime file');
  return { path: actual, state: [stat.dev, stat.ino, stat.size, stat.mtimeNs, stat.ctimeNs].join(':') };
}

function fileSha(file) {
  const current = fileIdentity(file.path);
  if (current.state !== file.state) throw new Error('Native runtime file changed after launch');
  const cached = fileHashes.get(file.path);
  if (cached?.state === file.state) return cached.sha256;
  const sha256 = createHash('sha256').update(readFileSync(file.path)).digest('hex');
  if (fileIdentity(file.path).state !== file.state) throw new Error('Native runtime file changed while hashing');
  fileHashes.set(file.path, { state: file.state, sha256 });
  return sha256;
}

function trustedRuntime({ fork, dotnet }, assembly) {
  try {
    const host = realpathSync(dotnet);
    const installed = [join(project, '.local/runtime/dotnet/dotnet'), join(homedir(), '.dotnet/dotnet'),
      '/usr/bin/dotnet', '/usr/share/dotnet/dotnet', '/usr/local/share/dotnet/dotnet',
      '/opt/homebrew/bin/dotnet', '/usr/local/bin/dotnet'];
    if (process.platform === 'win32') installed.push(join(process.env.ProgramFiles ?? 'C:/Program Files', 'dotnet/dotnet.exe'));
    if (!installed.some(path => existsSync(path) && realpathSync(path) === host)) return null;
    const lib = join(fork, 'lib');
    const savedOriginal = join(lib, 'sts2.dll.original');
    const steam = process.env.STS2_GAME_DIR?.trim();
    const installedOriginal = steam && join(steam, 'sts2.dll');
    const gamePath = existsSync(savedOriginal) ? savedOriginal
      : installedOriginal && existsSync(installedOriginal) ? installedOriginal : join(lib, 'sts2.dll');
    const engine = fileIdentity(assembly);
    const reference = fileIdentity(join(localFork, releaseDir, 'Sts2Headless.dll'));
    const game = fileIdentity(gamePath);
    const runtimeHost = fileIdentity(host);
    // The caller trusts the deployed runtime and any instrumentation it loads.
    // The provenance check ties the observed channel to the actual launch and
    // admits byte-identical Release copies outside the main checkout.
    return identity => {
      if (fileIdentity(host).state !== runtimeHost.state
          || typeof identity?.headless?.path !== 'string' || realpathSync(identity.headless.path) !== engine.path
          || typeof identity?.game?.path !== 'string' || realpathSync(identity.game.path) !== game.path
          || identity.game.sha256 !== originalGame || fileSha(game) !== originalGame
          || identity.headless.sha256 !== fileSha(engine) || fileSha(reference) !== identity.headless.sha256) return null;
      return Object.freeze({ producer: 'local_fork_release_v1', game_build: '24724944',
        engine_sha256: identity.headless.sha256, game_sha256: originalGame });
    };
  } catch {
    return null;
  }
}

function withinDeadline(promise, message = 'No CLI response within 30 seconds') {
  let timer;
  const deadline = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(message)), 30_000);
  });
  return Promise.race([promise, deadline]).finally(() => clearTimeout(timer));
}

export function onlineEnginePaths({ forkPath, dotnetPath }) {
  return {
    fork: resolve(forkPath),
    dotnet: resolve(dotnetPath),
    crystalCache: process.env.AUTOSPIRE_CRYSTAL_APPEARANCE ? resolve(process.env.AUTOSPIRE_CRYSTAL_APPEARANCE) : '',
    progressFile: process.env.AUTOSPIRE_PROGRESS_FILE ? resolve(process.env.AUTOSPIRE_PROGRESS_FILE) : '',
  };
}

export function createOnlineLaneProcess(options) {
  const paths = onlineEnginePaths(options);
  const { fork, dotnet, crystalCache, progressFile } = paths;
  const assembly = join(fork, releaseDir, 'Sts2Headless.dll');
  const attest = trustedRuntime(paths, assembly);
  const startedAt = now();
  const child = spawn(dotnet, [assembly], {
    cwd: fork, env: { ...process.env, STS2_LIB: join(fork, 'lib'), AUTOSPIRE_COMMAND_TIMING: '1',
      AUTOSPIRE_CRYSTAL_APPEARANCE: crystalCache, ...(progressFile ? { AUTOSPIRE_PROGRESS_FILE: progressFile } : {}) },
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  const stdout = createInterface({ input: child.stdout, crlfDelay: Infinity });
  const lines = stdout[Symbol.asyncIterator]();
  const stderr = createInterface({ input: child.stderr, crlfDelay: Infinity });
  let phase = 'new';
  let closed = false;
  let ready;
  let catalog;
  let crystalSha;
  let provenance;
  let sequence = 0;
  let lastTimingSequence = 0;
  let native = new Map();
  let logTail = [];
  let timingError;
  let transportError;
  let wakeTiming;
  let stopping;

  const exited = new Promise(resolveExit => child.once('close', (code, signal) => {
    closed = true;
    wakeTiming?.();
    stdout.close();
    stderr.close();
    resolveExit({ code, signal });
  }));
  function transportFailed(error) {
    transportError ??= detailOf(error);
    wakeTiming?.();
  }
  child.on('error', transportFailed);
  child.stdin.on('error', transportFailed);
  stderr.on('error', transportFailed);
  stderr.on('line', line => {
    const prefix = '[AUTOSPIRE_TIMING] ';
    if (!line.startsWith(prefix)) {
      logTail.push(line);
      if (logTail.length > 12) logTail.shift();
      return;
    }
    try {
      const timing = JSON.parse(line.slice(prefix.length));
      const number = timing.sequence;
      if (!Number.isSafeInteger(number) || number <= lastTimingSequence || number > sequence)
        throw new Error('unexpected process command sequence');
      lastTimingSequence = number;
      native.set(number, timing);
    } catch (error) {
      timingError ??= 'Invalid native timing record: ' + detailOf(error);
    }
    wakeTiming?.();
  });

  function live() {
    return !closed && !transportError && child.exitCode === null && child.signalCode === null;
  }

  async function readReply() {
    const { value, done } = await lines.next();
    if (done) throw new Error(transportError ?? 'CLI closed before publishing a response');
    return value;
  }

  async function exchange(command, trace, wrote) {
    trace.sequence = ++sequence;
    trace.command = command.cmd;
    trace.action = command.action;
    const encodeStart = now();
    const request = Buffer.from(JSON.stringify(command) + '\n');
    const submitted = now();
    trace.request_encoding_ms = submitted - encodeStart;
    trace.request_bytes = request.length;
    try {
      if (!live()) throw new Error(transportError ?? 'CLI process is no longer live');
      child.stdin.write(request);
      wrote?.();
      return await withinDeadline(readReply());
    } catch (error) {
      transportFailed(error);
      throw error;
    } finally {
      trace.round_trip_ms = now() - submitted;
    }
  }

  function shutdown(quitTrace) {
    if (stopping) return stopping;
    phase = 'closing';
    stopping = (async () => {
      let failure;
      if (live() && ready) {
        try {
          const trace = quitTrace ?? {};
          const text = await exchange({ cmd: 'quit' }, trace);
          const parseStart = now();
          trace.response_bytes = Buffer.byteLength(text) + 1;
          trace.response_type = JSON.parse(text).type;
          trace.response_parse_ms = now() - parseStart;
          if (trace.response_type !== 'quit_result') throw new Error('Expected CLI quit response');
        } catch (error) { failure = detailOf(error); }
      }
      child.stdin.end();
      if (transportError) child.kill();
      let exit;
      try {
        exit = await withinDeadline(exited, 'CLI did not exit within 30 seconds of shutdown');
      } catch (error) {
        failure ??= detailOf(error);
        child.kill('SIGKILL');
        exit = await exited;
      }
      phase = 'closed';
      catalog = undefined;
      return { exit, failure, transportError };
    })();
    return stopping;
  }

  const owner = Object.freeze({ async close() {
    if (phase === 'busy') throw new Error('Cannot close a CLI process during an active episode');
    const { exit } = await shutdown();
    return exit;
  } });
  workers.set(owner, {
    claim(requested) {
      if (phase !== 'new' && phase !== 'reusable') throw new Error('CLI process is not available for a new episode');
      if (Object.keys(paths).some(key => paths[key] !== requested[key]))
        throw new Error('CLI process belongs to a different runtime configuration');
      const reused = phase === 'reusable';
      phase = 'busy';
      native = new Map();
      logTail = [];
      return {
        owner, startedAt: reused ? now() : startedAt, reused, catalog, live,
        crystalSha(read) { return crystalSha ??= read(); },
        provenance(identity) {
          if (provenance === undefined) {
            try { provenance = attest?.(identity) ?? null; }
            catch { provenance = null; }
          }
          return provenance;
        },
        async ready() {
          if (!ready) {
            try {
              const frame = JSON.parse(await withinDeadline(readReply()));
              if (frame?.type !== 'ready') throw new Error('Expected CLI ready frame');
              ready = frame;
            } catch (error) {
              transportFailed(error);
              throw error;
            }
          }
          return ready;
        },
        exchange, shutdown,
        canSendQuit: () => live() && Boolean(ready),
        async waitForTiming(number) {
          if (lastTimingSequence >= number || !live() || timingError) return;
          try {
            await withinDeadline(new Promise(resolveTiming => {
              wakeTiming = () => {
                if (lastTimingSequence >= number || !live() || timingError) resolveTiming();
              };
            }), 'Missing native timing before reusing the CLI process');
          } catch (error) { timingError ??= detailOf(error); }
          finally { wakeTiming = undefined; }
        },
        timing: () => ({ native, logTail, error: timingError }),
        retain(verifiedCatalog) {
          catalog = verifiedCatalog;
          native.clear();
          logTail = [];
          phase = 'reusable';
        },
      };
    },
  });
  return owner;
}

export function claimOnlineLaneProcess(owner, paths) {
  const worker = workers.get(owner);
  if (!worker) throw new Error('Invalid CLI process owner');
  return worker.claim(paths);
}
