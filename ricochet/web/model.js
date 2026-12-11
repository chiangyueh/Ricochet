function loadWeights(spec) {
  const W = {};
  for (const [name, t] of Object.entries(spec.tensors)) {
    const bytes = Uint8Array.from(atob(t.b64), (c) => c.charCodeAt(0));
    W[name] = tf.tensor(new Float32Array(bytes.buffer), t.shape);
  }
  return { cfg: spec.config, W, cache: null };
}

function layerNorm(x, g, b) {
  const { mean, variance } = tf.moments(x, -1, true);
  return x.sub(mean).mul(tf.rsqrt(variance.add(1e-5))).mul(g).add(b);
}

const lin = (x, W, b) => tf.matMul(x, W, false, true).add(b);
const gelu = (x) => x.mul(0.5).mul(tf.tanh(x.add(x.pow(3).mul(0.044715)).mul(0.7978845608028654)).add(1));


const BUCKETS = [1, 16, 32, 64, 128, 256, 512];


function forwardBatch(model, pz, robotsList) {
  const n = robotsList.length, B = BUCKETS.find((b) => b >= n);
  const r = forwardFixed(model, pz, robotsList.concat(Array(B - n).fill(robotsList[0])));
  return { logp: r.logp.slice(0, n), remain: r.remain.slice(0, n) };
}

function forwardFixed(model, pz, robotsList) {
  const { cfg, W } = model, d = cfg.d, H = cfg.heads, dh = d / H, T = 65, B = robotsList.length;
  if (!model.cache || model.cache.pz !== pz) {
    if (model.cache) model.cache.base.dispose();
    const tgt = new Int32Array(64);
    tgt[pz.target] = pz.target_robot + 1;
    const base = tf.tidy(() => tf.gather(W["wall.weight"], tf.tensor1d(pz.walls, "int32"))
      .add(tf.gather(W["tgt.weight"], tf.tensor1d(tgt, "int32")))
      .add(W["pos"].slice([0, 0], [64, d])));
    model.cache = { pz, base };
  }
  const out = tf.tidy(() => {
    const occ = new Int32Array(B * 64), idxRob = new Int32Array(B * 4), idxCls = new Int32Array(B);
    robotsList.forEach((R, b) => {
      R.forEach((p, r) => { occ[b * 64 + p] = r + 1; idxRob[b * 4 + r] = b * T + p; });
      idxCls[b] = b * T + 64;
    });
    let x = tf.gather(W["occ.weight"], tf.tensor1d(occ, "int32")).reshape([B, 64, d]).add(model.cache.base);
    const cls = W["pos"].slice([64, 0], [1, d]).reshape([1, 1, d]).tile([B, 1, 1]);
    x = tf.concat([x, cls], 1).reshape([B * T, d]);
    for (let l = 0; l < cfg.layers; l++) {
      const p = `blocks.${l}.`;
      const qkv = lin(layerNorm(x, W[p + "ln1.weight"], W[p + "ln1.bias"]), W[p + "qkv.weight"], W[p + "qkv.bias"])
        .reshape([B, T, 3, H, dh]).transpose([2, 0, 3, 1, 4]);
      const [q, k, v] = tf.unstack(qkv, 0);
      const att = tf.softmax(tf.matMul(q, k, false, true).mul(1 / Math.sqrt(dh)), -1);
      const y = tf.matMul(att, v).transpose([0, 2, 1, 3]).reshape([B * T, d]);
      x = x.add(lin(y, W[p + "proj.weight"], W[p + "proj.bias"]));
      const h = gelu(lin(layerNorm(x, W[p + "ln2.weight"], W[p + "ln2.bias"]), W[p + "fc1.weight"], W[p + "fc1.bias"]));
      x = x.add(lin(h, W[p + "fc2.weight"], W[p + "fc2.bias"]));
    }
    x = layerNorm(x, W["ln.weight"], W["ln.bias"]);
    const policy = lin(tf.gather(x, tf.tensor1d(idxRob, "int32")), W["policy.weight"], W["policy.bias"]).reshape([B, 16]);
    const value = lin(tf.gather(x, tf.tensor1d(idxCls, "int32")), W["value.weight"], W["value.bias"]);
    return [tf.logSoftmax(policy, -1), tf.softmax(value, -1).mul(tf.range(0, value.shape[1])).sum(-1)];
  });
  const [logp, remain] = out.map((t) => t.arraySync());
  out.forEach((t) => t.dispose());
  return { logp, remain };
}


async function beamSolve(model, pz, start, width, onDepth) {
  const stop = wallStop(pz.walls), seen = new Set([encodeState(start)]);
  let beams = [{ s: 0, R: start, path: [] }];
  let logp = forwardBatch(model, pz, [start]).logp;
  for (let depth = 1; depth <= 20; depth++) {
    await onDepth(depth);
    const cands = [];
    for (let a = 0; a < 16; a++)
      beams.forEach((b, j) => {
        const Q = moveRobots(stop, b.R, a);
        if (Q) cands.push({ s: b.s + logp[j][a], R: Q, path: b.path.concat(a) });
      });
    cands.sort((p, q) => q.s - p.s);
    const next = [];
    for (const c of cands) {
      if (c.R[pz.target_robot] === pz.target) return c.path;
      const code = encodeState(c.R);
      if (seen.has(code)) continue;
      seen.add(code); next.push(c);
      if (next.length === 2 * width) break;
    }
    if (!next.length) return null;
    const r = forwardBatch(model, pz, next.map((c) => c.R));
    const order = next.map((c, i) => [c.s - r.remain[i], i])
      .sort((p, q) => q[0] - p[0] || p[1] - q[1]).slice(0, width).map((e) => e[1]);
    beams = order.map((i) => next[i]);
    logp = order.map((i) => r.logp[i]);
  }
  return null;
}


async function aiSolve(model, pz, start, widths, onProgress) {
  for (const w of widths) {
    const plan = await beamSolve(model, pz, start, w, (n) => onProgress(w, n));
    if (plan) return plan;
  }
  return null;
}


async function initBackend() {
  const gl = document.createElement("canvas").getContext("webgl2");
  const info = gl && gl.getExtension("WEBGL_debug_renderer_info");
  const renderer = info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : "";
  if (gl && !/swiftshader|llvmpipe|software|basic render/i.test(renderer)) {
    tf.env().set("WEBGL_USE_SHAPES_UNIFORMS", true);
    await tf.setBackend("webgl");
    return "WebGL";
  }
  const url = (n) => URL.createObjectURL(new Blob([Uint8Array.from(atob(WASM_B64[n]), (c) => c.charCodeAt(0))], { type: "application/wasm" }));
  const simd = url("tfjs-backend-wasm-simd.wasm");
  tf.wasm.setWasmPaths({ "tfjs-backend-wasm.wasm": url("tfjs-backend-wasm.wasm"),
    "tfjs-backend-wasm-simd.wasm": simd, "tfjs-backend-wasm-threaded-simd.wasm": simd });
  await tf.setBackend("wasm");
  return "WASM";
}
