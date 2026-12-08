import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { createInterface } from 'node:readline';

const params = JSON.parse(process.argv[2]);
const emit = (message) => process.stdout.write(JSON.stringify(message) + '\n');
const fail = (message) => {
  process.stderr.write(String(message) + '\n');
  process.exitCode = 1;
};

globalThis.self = {
  location: { href: new URL(params.assets.engineJs).href },
  crossOriginIsolated: false,
  postMessage: emit,
  onmessage: null,
};

globalThis.fetch = async (input) => {
  const url = input instanceof Request ? new URL(input.url) : new URL(input);
  if (url.protocol !== 'file:') {
    throw new Error(`expected a local Kirameki asset, got ${url.protocol}`);
  }
  return new Response(await readFile(fileURLToPath(url)));
};

// Keep the stdout protocol clean even if the bundled worker logs.
console.log = (...values) => console.error(...values);

let directEnginePromise = null;
async function directEngine() {
  if (directEnginePromise === null) {
    directEnginePromise = (async () => {
      const module = await import(params.assets.engineJs);
      const wasm = fileURLToPath(params.assets.engineWasm);
      return module.default({
        locateFile: (name) => (name.endsWith('.wasm') ? wasm : name),
      });
    })();
  }
  return directEnginePromise;
}

async function probeMate(message) {
  const engine = await directEngine();
  const game = new engine.Game(message.seed);
  try {
    for (const usi of message.moves ?? []) {
      const index = game.legalIndexOfUsi(usi);
      if (index < 0 || !game.applyLegalIndex(index)) {
        throw new Error(`illegal replay move: ${usi}`);
      }
    }
    if (game.isGameOver()) {
      return { attempted: false, proven: false, reason: 'terminal' };
    }
    const legal = JSON.parse(game.legalActionsJson());
    const probe = engine.rootMateProbe(
      game,
      message.ms,
      message.previousValue ?? null,
      message.depth,
    );
    return {
      ...probe,
      currentPlayer: game.currentPlayer(),
      legalUsi: legal.map((action) => action.usi),
      provenUsi:
        probe?.proven
          ? legal.find((action) => action.id === probe.actionId)?.usi ?? null
          : null,
    };
  } finally {
    game.delete?.();
  }
}

// The frozen site's interactive game pads every AI action to two seconds.
// Inject its own no-op wait dependency, as used by the bundled benchmark game.
const workerSource = await readFile(fileURLToPath(params.assets.workerJs), 'utf8');
const interactiveGame = 'new he({engine:K(),ort:I,sessionFor:We,tuning:fe})';
const sites = workerSource.split(interactiveGame);
if (sites.length !== 2) throw new Error('Kirameki worker differs from the supported release');
const offlineGame = 'new he({engine:K(),ort:I,sessionFor:We,tuning:fe,wait:async()=>{}})';
await import(`data:text/javascript;base64,${Buffer.from(sites.join(offlineGame)).toString('base64')}`);
createInterface({ input: process.stdin }).on('line', (line) => {
  if (!line.trim()) return;
  let message;
  try {
    message = JSON.parse(line);
  } catch (error) {
    fail(`bad host request: ${String(error)}`);
    return;
  }
  if (message.cmd === 'probeMate') {
    probeMate(message).then(
      (result) => emit({ cmd: 'result', rid: message.rid, result }),
      (error) => emit({
        cmd: 'error',
        rid: message.rid,
        message: error instanceof Error ? error.message : String(error),
      }),
    );
    return;
  }
  if (typeof self.onmessage !== 'function') {
    emit({ cmd: 'error', rid: message.rid, message: 'worker has no message handler' });
    return;
  }
  self.onmessage({ data: message });
});
