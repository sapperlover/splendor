import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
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

async function setupWebGpu() {
  const require = createRequire(join(params.webgpuPackageDir, 'package.json'));
  let entry;
  try {
    entry = pathToFileURL(require.resolve('webgpu'));
  } catch (error) {
    throw new Error(`Dawn webgpu is missing from ${params.webgpuPackageDir}`, { cause: error });
  }
  const { create, globals } = await import(entry.href);
  const { version } = JSON.parse(await readFile(new URL('./package.json', entry), 'utf8'));
  Object.assign(globalThis, globals);
  const options = ['backend=vulkan'];
  if (params.webgpuAdapter !== null) options.push(`adapter=${params.webgpuAdapter}`);
  const gpu = create(options);
  Object.defineProperty(navigator, 'gpu', { value: gpu });
  const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
  const info = adapter?.info;
  if (
    !info?.vendor || adapter.isFallbackAdapter || info.isFallbackAdapter ||
    /llvmpipe|lavapipe|swiftshader|software|basic render/i.test(
      `${info.vendor} ${info.architecture} ${info.description}`,
    )
  ) {
    throw new Error('Kirameki WebGPU requires a physical Vulkan adapter');
  }
  globalThis.kiramekiGpuAdapter = adapter;
  globalThis.kiramekiGpuInfo = {
    backend: 'webgpu',
    dawn_version: version,
    node_version: process.version,
    vendor: info.vendor,
    architecture: info.architecture,
    device: info.device,
    description: info.description,
  };
}

function patchWorker(source, start, end, replacement) {
  const index = source.indexOf(start);
  const stop = end ? source.indexOf(end, index + start.length) : index + start.length;
  if (index < 0 || source.indexOf(start, index + start.length) >= 0 || stop < 0) {
    throw new Error(`Kirameki worker differs from the supported release at ${start}`);
  }
  return source.slice(0, index) + replacement + source.slice(stop);
}

let workerSource = await readFile(fileURLToPath(params.assets.workerJs), 'utf8');
// The frozen site's interactive game pads every AI action to two seconds.
workerSource = patchWorker(
  workerSource,
  'new he({engine:K(),ort:I,sessionFor:We,tuning:fe})',
  null,
  'new he({engine:K(),ort:I,sessionFor:We,tuning:fe,wait:async()=>{}})',
);
if (!params.noGpu) {
  await setupWebGpu();
  // Use the site's WebGPU session and fixed-batch adapter without its CPU
  // benchmark or fallback. Warm the configured model before the first game.
  workerSource = patchWorker(
    workerSource,
    'async function cs(t,e,n){',
    'var sr=new Map',
    `async function cs(modelId,bytes,stateDim) {
      if (!ie) throw new Error('Kirameki Worker could not enable WebGPU');
      I.env.webgpu.adapter = globalThis.kiramekiGpuAdapter;
      const batch = Dt(modelId,fe);
      const rows = oe(batch);
      const session = await ge(I,bytes,'webgpu',rows);
      const padded = He(session,rows);
      try {
        await wt(padded,batch,stateDim);
      } catch (error) {
        await session.release().catch(() => {});
        throw error;
      }
      sr.set(modelId,'webgpu');
      return padded;
    }`,
  );
  workerSource = patchWorker(
    workerSource,
    'case"newGame":',
    null,
    'case"warmModel":await We(t.modelId);return globalThis.kiramekiGpuInfo;case"newGame":',
  );
}
await import(`data:text/javascript;base64,${Buffer.from(workerSource).toString('base64')}`);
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
