import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import net from 'node:net';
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

// Binary IPC client talking to Python GPU owner/worker over UNIX socketpair fd.
// Request header (24 bytes, u32 LE): [REQ_MAGIC, reqId, mode, rows, stateDim, totalLegal]
// Request body: features(f32[rows*stateDim]), legalIds(i32[totalLegal]), offsets(i32[rows+1])
// Reply header (20 bytes, u32 LE): [REP_MAGIC, reqId, status, rows, totalLegal]
// Reply body: scores(f32[totalLegal]), values(f32[rows])
const REQ_MAGIC = 0x4B495251;
const REP_MAGIC = 0x4B495250;

function createExternalInferenceSession(fd, maxRows, stats) {
  const sock = new net.Socket({ fd, readable: true, writable: true });
  sock.setNoDelay?.(true);
  let nextReqId = 1;
  const inflight = new Map();
  let rxChunks = [];
  let rxBytes = 0;

  function consumeBytes(n) {
    if (rxChunks.length === 1 && rxChunks[0].length === n) {
      const out = rxChunks[0];
      rxChunks = [];
      rxBytes = 0;
      return out;
    }
    const combined = Buffer.concat(rxChunks, rxBytes);
    const out = combined.subarray(0, n);
    if (n === rxBytes) {
      rxChunks = [];
      rxBytes = 0;
    } else {
      rxChunks = [combined.subarray(n)];
      rxBytes -= n;
    }
    return out;
  }

  function peekHeader() {
    if (rxBytes < 20) return null;
    if (rxChunks[0].length >= 20) return rxChunks[0];
    const combined = Buffer.concat(rxChunks, rxBytes);
    rxChunks = [combined];
    return combined;
  }

  sock.on('data', (chunk) => {
    rxChunks.push(chunk);
    rxBytes += chunk.length;
    while (rxBytes >= 20) {
      const hdr = peekHeader();
      const magic = hdr.readUInt32LE(0);
      if (magic !== REP_MAGIC) {
        const err = new Error(`bad external inference reply magic: 0x${magic.toString(16)}`);
        for (const entry of inflight.values()) entry.reject(err);
        inflight.clear();
        sock.destroy(err);
        return;
      }
      const reqId = hdr.readUInt32LE(4);
      const status = hdr.readUInt32LE(8);
      const rows = hdr.readUInt32LE(12);
      const totalLegal = hdr.readUInt32LE(16);
      const bodyBytes = status === 0 ? (totalLegal + rows) * 4 : totalLegal;
      const frameBytes = 20 + bodyBytes;
      if (rxBytes < frameBytes) break;
      const frame = consumeBytes(frameBytes);
      const entry = inflight.get(reqId);
      inflight.delete(reqId);
      if (!entry) continue;
      if (status !== 0) {
        const msg = frame.subarray(20, frameBytes).toString('utf8');
        entry.reject(new Error(`external inference error: ${msg}`));
        continue;
      }
      // Copy body into a 4-byte-aligned ArrayBuffer so Float32Array views are safe.
      const ab = new ArrayBuffer(bodyBytes);
      frame.copy(Buffer.from(ab), 0, 20, frameBytes);
      const scores = new Float32Array(ab, 0, totalLegal);
      const values = new Float32Array(ab, totalLegal * 4, rows);
      entry.resolve({ scores, values });
    }
  });

  const onSocketError = (err) => {
    for (const entry of inflight.values()) entry.reject(err);
    inflight.clear();
  };
  sock.on('error', onSocketError);
  sock.on('close', () => {
    if (inflight.size > 0) {
      onSocketError(new Error('external inference socket closed with pending requests'));
    }
  });

  function sendRaw(mode, features, legalIds, offsets, rows, stateDim) {
    const reqId = nextReqId++;
    const totalLegal = legalIds.length;
    const header = Buffer.allocUnsafe(24);
    header.writeUInt32LE(REQ_MAGIC, 0);
    header.writeUInt32LE(reqId, 4);
    header.writeUInt32LE(mode, 8);
    header.writeUInt32LE(rows, 12);
    header.writeUInt32LE(stateDim, 16);
    header.writeUInt32LE(totalLegal, 20);
    const featBuf = Buffer.from(features.buffer, features.byteOffset, rows * stateDim * 4);
    const legalBuf = Buffer.from(legalIds.buffer, legalIds.byteOffset, totalLegal * 4);
    const offBuf = Buffer.from(offsets.buffer, offsets.byteOffset, (rows + 1) * 4);
    const started = performance.now();
    return new Promise((resolve, reject) => {
      inflight.set(reqId, {
        resolve(result) {
          stats.inference_ms += performance.now() - started;
          stats.batches++;
          stats.rows += rows;
          stats.max_rows = Math.max(stats.max_rows, rows);
          resolve(result);
        },
        reject,
      });
      sock.cork();
      sock.write(header);
      sock.write(featBuf);
      sock.write(legalBuf);
      sock.write(offBuf);
      sock.uncork();
    });
  }

  // Coalesce concurrent requests of the same mode (0=search priors, 1=greedy logits)
  // within each event-loop turn, allowing multiple pipelined frames in flight.
  const queues = [ [], [] ];
  const scheduled = [ false, false ];

  function flushMode(mode) {
    scheduled[mode] = false;
    const q = queues[mode];
    while (q.length > 0) {
      let count = 0;
      let totalRows = 0;
      let totalLegal = 0;
      while (count < q.length && (count === 0 || totalRows + q[count].rows <= maxRows)) {
        totalRows += q[count].rows;
        totalLegal += q[count].legalIds.length;
        count++;
      }
      const batch = q.splice(0, count);
      const stateDim = batch[0].features.length / batch[0].rows;
      let features, legalIds, offsets;
      if (batch.length === 1) {
        features = batch[0].features;
        legalIds = batch[0].legalIds;
        offsets = batch[0].offsets;
      } else {
        features = new Float32Array(totalRows * stateDim);
        legalIds = new Int32Array(totalLegal);
        offsets = new Int32Array(totalRows + 1);
        let rowCursor = 0;
        let legalCursor = 0;
        offsets[0] = 0;
        for (const item of batch) {
          features.set(item.features, rowCursor * stateDim);
          legalIds.set(item.legalIds, legalCursor);
          for (let r = 0; r < item.rows; r++) {
            offsets[rowCursor + r + 1] = legalCursor + item.offsets[r + 1];
          }
          rowCursor += item.rows;
          legalCursor += item.legalIds.length;
        }
      }
      sendRaw(mode, features, legalIds, offsets, totalRows, stateDim).then(
        ({ scores, values }) => {
          let rowCursor = 0;
          let legalCursor = 0;
          for (const item of batch) {
            const m = item.legalIds.length;
            const r = item.rows;
            item.resolve({
              priors: scores.subarray(legalCursor, legalCursor + m),
              value: values.subarray(rowCursor, rowCursor + r),
            });
            rowCursor += r;
            legalCursor += m;
          }
        },
        (err) => {
          for (const item of batch) item.reject(err);
        },
      );
    }
  }

  return {
    rows: maxRows,
    runLegal(features, legalIds, offsets, rows, mode = 0) {
      return new Promise((resolve, reject) => {
        queues[mode].push({ features, legalIds, offsets, rows, resolve, reject });
        if (!scheduled[mode]) {
          scheduled[mode] = true;
          setImmediate(() => flushMode(mode));
        }
      });
    },
    close() {
      sock.destroy();
    },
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

// The downloaded Worker owns all game state. Its existing multi-request ORT
// adapter (Rt) coalesces rows from independent trees, never within a tree.
function installBatch({ GameHost, engine, ort, sessionFor, combine, tuning, seedFor, defaults }) {
  const games = new Map();
  const stats = { batches: 0, rows: 0, max_rows: 0, inference_ms: 0 };
  // Fail at the call site if the website ever tries to probe in these modes.
  const guarded = Object.create(engine);
  guarded.rootMateProbe = () => { throw new Error('mate probe disabled'); };
  let shared;
  async function load(modelId) {
    if (params.externalInference) {
      return createExternalInferenceSession(params.inferFd, params.batchRows, stats);
    }
    const session = await sessionFor(modelId);
    return combine({
      rows: params.batchRows,
      async run(inputs) {
        const rows = inputs.state.dims[0];
        const start = performance.now();
        const result = await session.run(inputs);
        stats.inference_ms += performance.now() - start;
        stats.batches++;
        stats.rows += rows;
        stats.max_rows = Math.max(stats.max_rows, rows);
        return result;
      },
    }, ort.Tensor);
  }
  const deps = { engine: guarded, ort, tuning, wait: async () => {},
    sessionFor: (modelId) => shared ??= load(modelId) };

  // Only the WASM search object exposes the site's observer-specific encoder.
  // Read its initial root, without applying a value, selecting a child or
  // consulting visits. Copy both views before another game can grow WASM memory.
  async function greedy(host) {
    const game = host.requireGame();
    const seat = game.currentPlayer();
    const session = await deps.sessionFor(host.seats[seat].modelId);
    const root = new engine.Search(defaults);
    let state, ids;
    try {
      root.begin(game, [], 1, seedFor(host.req.seed, host.moves.length), seat);
      if (root.collect() !== 1 || root.completed() !== 0) {
        throw new Error('expected exactly one unexpanded policy root');
      }
      state = new Float32Array(root.features());
      ids = new Int32Array(root.legalIds());
    } finally {
      root.delete();
    }
    let best = -1;
    let score = -Infinity;
    if (session.runLegal) {
      const offsets = new Int32Array([0, ids.length]);
      const { priors: legalLogits } = await session.runLegal(state, ids, offsets, 1, 1);
      for (let i = 0; i < ids.length; i++) {
        const value = legalLogits[i];
        if (!Number.isFinite(value)) throw new Error('invalid legal policy logit');
        if (value > score) { best = ids[i]; score = value; }
      }
    } else {
      const { logits } = await session.run({ state: new ort.Tensor('float32', state, [1, state.length]) });
      for (const id of ids) {
        const value = logits.data[id];
        if (!Number.isFinite(value)) throw new Error('invalid legal policy logit');
        if (value > score) { best = id; score = value; }
      }
    }
    const index = game.legalIndexOfActionId(best);
    if (index < 0) throw new Error('illegal greedy action');
    host.apply(index);
    return host.payload();
  }

  async function step({ slot, seed, seat, moves, index }) {
    let entry = games.get(slot);
    let result;
    if (seed !== undefined) {
      if (entry) throw new Error('game slot already occupied');
      const host = new GameHost(deps);
      entry = { host, sent: 0, counts: {
        decisions: 0, simulations: 0, search_decisions: 0, greedy_decisions: 0,
        reused_visits: 0, model_positions: 0, mate_probe_calls: 0,
      }};
      games.set(slot, entry);
      const levelIds = [null, null];
      levelIds[1 - seat] = params.levelId;
      result = await host.newGame({
        seed, mode: 'human-vs-ai', humanSeat: seat, levelIds, moves: moves ?? [],
        humanClock: 'unlimited', ranked: false, startedAt: new Date().toISOString(),
      });
    } else if (index !== undefined) {
      result = await entry.host.humanAction(index);
    } else {
      const { host, counts } = entry;
      const game = host.requireGame();
      if (host.over || game.currentPlayer() === host.req.humanSeat) throw new Error('not AI turn');
      counts.decisions++;
      if (params.mode === 'greedy' || game.waitingReturn() || game.waitingNoble() || game.legalCount() === 1) {
        result = await greedy(host);
        counts.greedy_decisions++;
        counts.model_positions++;
      } else {
        const side = host.seats[game.currentPlayer()];
        const tree = await host.searcherOf(side);
        const before = tree.stats.rows;
        result = await host.aiAction();
        const search = host.lastSearch;
        const expectedLeafBatch = side.play.leafBatch ?? tree.settings.leaf_batch_size;
        if (search.simulations !== side.play.simulations || tree.settings.leaf_batch_size !== expectedLeafBatch) {
          throw new Error('unexpected search budget or leaf batch');
        }
        counts.search_decisions++;
        counts.simulations += search.simulations;
        counts.reused_visits += search.reused;
        counts.model_positions += tree.stats.rows - before;
      }
    }
    // Send only new moves. Python reconstructs the full USI history for
    // pending decisions, repetition, replay and the terminal digest.
    const delta = result.moves.slice(entry.sent).map(({player, usi}) => ({player, usi}));
    entry.sent = result.moves.length;
    const terminal = result.termination_reason !== null || result.state.board.game_over;
    if (terminal) {
      entry.host.dispose();
      games.delete(slot);
    } else if (result.state.board.current_player !== result.human_seat) {
      result.state = { board: result.state.board };
    }
    return { human_seat: result.human_seat, state: result.state, moves: delta,
      termination_reason: result.termination_reason, counts: entry.counts,
      public_reserved_card_ids: result.public_reserved_card_ids,
      hidden_reserved_levels: result.hidden_reserved_levels };
  }

  // Expose non-blocking per-slot submission so Python can overlap local search
  // and site search without waiting for all slots in a wave to finish.
  globalThis.kiramekiBatchSubmitSlots = (items) => {
    for (const item of items) {
      step(item).then(
        (result) => emit({ cmd: 'slotDone', slot: item.slot, result }),
        (error) => emit({
          cmd: 'slotError',
          slot: item.slot,
          message: error instanceof Error ? error.message : String(error),
        }),
      );
    }
  };
  globalThis.kiramekiBatchStats = () => stats;

  return async (items) => ({ results: await Promise.all(items.map(step)), stats });
}

let workerSource = await readFile(fileURLToPath(params.assets.workerJs), 'utf8');
// The frozen site's interactive game pads every AI action to two seconds.
workerSource = patchWorker(
  workerSource,
  'new he({engine:K(),ort:I,sessionFor:We,tuning:fe})',
  null,
  'new he({engine:K(),ort:I,sessionFor:We,tuning:fe,wait:async()=>{}})',
);
if (params.mode !== 'website') {
  // Resolve bindings inside the pinned Worker module after init.
  globalThis.installKiramekiBatch = installBatch;
  workerSource = patchWorker(
    workerSource, 'case"newGame":', null,
    `case"batchStep":return (globalThis.kiramekiBatch ??= globalThis.installKiramekiBatch({
       GameHost:he,engine:K(),ort:I,sessionFor:We,combine:Rt,tuning:fe,
       seedFor:(seed,ply)=>N(Q(seed),ply),defaults:or
     }))(t.items);case"installBatch":return (globalThis.kiramekiBatch ??= globalThis.installKiramekiBatch({
       GameHost:he,engine:K(),ort:I,sessionFor:We,combine:Rt,tuning:fe,
       seedFor:(seed,ply)=>N(Q(seed),ply),defaults:or
     })),{ok:true};case"newGame":`,
  );
}
if (params.externalInference) {
  // Skip loading 14MB ort-wasm and WebGPU entirely; only instantiate csplendor.wasm.
  workerSource = patchWorker(
    workerSource,
    'async function us(t){',
    'async function wt(',
    `async function us(t){
      let e=t.assets;xt=t.bench,fe=t.tuning,ie=!1;
      let[r,i]=await Promise.all([import(e.engineJs),Oe(e.engineWasm)]);
      I={Tensor:function(type,data,dims){this.type=type;this.data=data;this.dims=dims;},env:{wasm:{numThreads:1}}};
      vt=await r.default({instantiateWasm:(a,l)=>(WebAssembly.instantiate(i,a).then(u=>l(u.instance)),{})});
      De=t.models;
      return{threads:1,crossOriginIsolated:!1};
    }`,
  );
  // Use GPU-computed legal priors directly in Search.think() without transferring [B, 3049] logits.
  workerSource = patchWorker(
    workerSource,
    'let b=new Float32Array(this.search.features()),k=new Int32Array(this.search.legalIds()),R=new Int32Array(this.search.offsets()),g=performance.now(),_=await this.session.run({state:new this.ort.Tensor("float32",b,[h,this.stateDim])});this.stats.inferMs+=performance.now()-g,this.stats.rows+=h,this.stats.batches+=1;let E=_.logits.data,T=_.logits.dims[1],$=new Float32Array(k.length);for(let w=0;w<h;w++){let S=R[w],M=R[w+1],v=w*T,x=-1/0;for(let P=S;P<M;P++)x=Math.max(x,E[v+k[P]]);let L=0;for(let P=S;P<M;P++)L+=$[P]=Math.exp(E[v+k[P]]-x);for(let P=S;P<M;P++)$[P]/=L}if(this.search.apply($,_.value.data)',
    null,
    'let b=new Float32Array(this.search.features()),k=new Int32Array(this.search.legalIds()),R=new Int32Array(this.search.offsets()),g=performance.now(),_=await this.session.runLegal(b,k,R,h,0);this.stats.inferMs+=performance.now()-g,this.stats.rows+=h,this.stats.batches+=1;if(this.search.apply(_.priors,_.value)',
  );
} else if (params.ortPackageDir) {
  const require = createRequire(join(params.ortPackageDir, 'package.json'));
  const native = require('onnxruntime-node');
  if (native.env.versions.node !== '1.22.0') throw new Error('expected onnxruntime-node 1.22.0');
  // Keep the worker's verified bytes, tree and legal-action mapping. Only
  // replace the ONNX session. Each process owns one single-thread CPU session.
  globalThis.createCpuSession = async (bytes) => {
    const session = await native.InferenceSession.create(bytes, {
      executionProviders: ['cpu'], intraOpNumThreads: 1, interOpNumThreads: 1,
      graphOptimizationLevel: 'all',
    });
    return {
      run: ({ state }) => session.run({ state: new native.Tensor('float32', state.data, state.dims) }),
    };
  };
  workerSource = patchWorker(
    workerSource, 'async function cs(t,e,n){', 'var sr=new Map',
    `async function cs(modelId,bytes) {
      const session = await globalThis.createCpuSession(bytes);
      sr.set(modelId,'ort_cpu');
      return session;
    }`,
  );
} else if (!params.noGpu) {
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
      const batch = ${params.mode === 'website' ? 'Dt(modelId,fe)' : params.batchRows};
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
  if (message.cmd === 'submitSlots') {
    if (typeof globalThis.kiramekiBatchSubmitSlots !== 'function') {
      emit({ cmd: 'error', rid: message.rid, message: 'batch host not installed' });
      return;
    }
    globalThis.kiramekiBatchSubmitSlots(message.items);
    return;
  }
  if (message.cmd === 'getBatchStats') {
    emit({ cmd: 'result', rid: message.rid, result: globalThis.kiramekiBatchStats?.() ?? null });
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
