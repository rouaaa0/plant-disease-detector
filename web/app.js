// In-browser plant disease demo: same preprocessing as the Python code
// (resize shorter side to 255 px, centre-crop 224, ImageNet normalisation),
// then ONNX Runtime runs the model and we draw the class activation map.

const SIZE = 224, RESIZE = 255;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const EXAMPLES = [
  "apple_cedar_apple_rust", "corn_maize_common_rust", "grape_black_rot", "potato_late_blight",
  "squash_powdery_mildew", "strawberry_healthy", "tomato_early_blight", "tomato_tomato_mosaic_virus",
];

const $ = (id) => document.getElementById(id);
let session, classes, leafThreshold;

async function init() {
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  let meta;
  [session, meta] = await Promise.all([
    ort.InferenceSession.create("model.onnx", { executionProviders: ["wasm"] }),
    fetch("classes.json").then((r) => r.json()),
  ]);
  classes = meta.classes;
  leafThreshold = meta.leaf_threshold;
  $("verdict").textContent = "Ready: choose a leaf photo.";
  for (const name of EXAMPLES) {
    const img = document.createElement("img");
    img.src = `examples/${name}.jpg`;
    img.alt = name.replaceAll("_", " ");
    img.title = "Try this photo";
    img.onclick = () => diagnose(img.src);
    $("examples").appendChild(img);
  }
  // Shareable links: ?example=corn_maize_common_rust opens straight on a diagnosis.
  const example = new URLSearchParams(location.search).get("example");
  if (EXAMPLES.includes(example)) diagnose(`examples/${example}.jpg`);
}

// Resize so the shorter side is 255 px, then cut the central 224x224 square.
function cropToCanvas(img) {
  const scale = RESIZE / Math.min(img.naturalWidth, img.naturalHeight);
  const w = Math.round(img.naturalWidth * scale), h = Math.round(img.naturalHeight * scale);
  const tmp = new OffscreenCanvas(w, h);
  const tctx = tmp.getContext("2d");
  tctx.imageSmoothingQuality = "high";
  tctx.drawImage(img, 0, 0, w, h);
  const ctx = $("crop").getContext("2d");
  ctx.drawImage(tmp, Math.floor((w - SIZE) / 2), Math.floor((h - SIZE) / 2), SIZE, SIZE, 0, 0, SIZE, SIZE);
  return ctx.getImageData(0, 0, SIZE, SIZE).data;
}

// RGBA pixels -> normalised float tensor laid out as (1, 3, 224, 224).
function toTensor(rgba) {
  const n = SIZE * SIZE, data = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) data[c * n + i] = (rgba[i * 4 + c] / 255 - MEAN[c]) / STD[c];
  }
  return new ort.Tensor("float32", data, [1, 3, SIZE, SIZE]);
}

function softmax(logits) {
  const max = Math.max(...logits), exps = logits.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

// Blue -> green -> yellow -> red colour scale for the heat-map.
function heatColor(t) {
  const stops = [[0, [30, 60, 200]], [0.35, [40, 200, 200]], [0.6, [120, 220, 60]], [0.8, [250, 210, 40]], [1, [230, 40, 30]]];
  for (let i = 1; i < stops.length; i++) {
    if (t <= stops[i][0]) {
      const [t0, c0] = stops[i - 1], [t1, c1] = stops[i], f = (t - t0) / (t1 - t0);
      return c0.map((v, k) => Math.round(v + f * (c1[k] - v)));
    }
  }
  return stops[stops.length - 1][1];
}

function drawCam(cams, classIndex) {
  // 7x7 map for the predicted class; keep positive evidence, scale to 0..1.
  const cells = 49, map = Array.from(cams.slice(classIndex * cells, (classIndex + 1) * cells), (v) => Math.max(v, 0));
  const max = Math.max(...map) || 1;
  const small = new OffscreenCanvas(7, 7), sctx = small.getContext("2d"), px = sctx.createImageData(7, 7);
  map.forEach((v, i) => {
    const [r, g, b] = heatColor(v / max);
    px.data.set([r, g, b, 255], i * 4);
  });
  sctx.putImageData(px, 0, 0);
  const ctx = $("cam").getContext("2d");
  ctx.drawImage($("crop"), 0, 0);
  ctx.globalAlpha = 0.5;
  ctx.imageSmoothingEnabled = true;          // smooth upscaling 7x7 -> 224x224
  ctx.drawImage(small, 0, 0, SIZE, SIZE);
  ctx.globalAlpha = 1;
}

function showResults(probs) {
  const top = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
  const [p, i] = top[0], cls = classes[i];
  if (p < 0.5) {
    $("verdict").innerHTML = `<span class="warn">⚠️ Not sure</span>`;
    $("sub").textContent = "Low confidence: try a closer, well-lit photo of a single leaf.";
  } else if (cls.healthy) {
    $("verdict").textContent = `🌿 ${cls.name}`;
    $("sub").textContent = `This leaf looks healthy (${Math.round(p * 100)}% confident).`;
  } else {
    $("verdict").textContent = cls.name;
    $("sub").textContent = `Most likely diagnosis (${Math.round(p * 100)}% confident).`;
  }
  $("bars").innerHTML = top.map(([q, k]) => `
    <div class="bar"><div class="row"><span>${classes[k].name}</span><span>${(q * 100).toFixed(1)}%</span></div>
    <div class="track"><div class="fill" style="width:${(q * 100).toFixed(1)}%"></div></div></div>`).join("");
  return i;
}

async function diagnose(src) {
  if (!session) return;
  const img = new Image();
  // Hosted example images may come from another domain (a CDN); asking for
  // CORS access lets us read their pixels without "tainting" the canvas.
  img.crossOrigin = "anonymous";
  img.src = src;
  await img.decode();
  const drop = $("drop");
  drop.querySelector("img")?.remove();
  drop.appendChild(img.cloneNode());
  $("verdict").textContent = "Thinking…";
  const out = await session.run({ image: toTensor(cropToCanvas(img)) });
  // Step 1: "is this even a leaf?" If not, don't pretend to diagnose it.
  if (out.leaf.data[0] < leafThreshold) {
    $("verdict").innerHTML = `<span class="warn">🚫 This doesn't look like a leaf</span>`;
    $("sub").textContent = "The model only knows plant leaves. Try a close-up photo of a single leaf.";
    $("bars").textContent = "";
    $("cam").getContext("2d").clearRect(0, 0, SIZE, SIZE);
    return;
  }
  // Step 2: which of the 38 classes?
  const best = showResults(softmax(Array.from(out.logits.data)));
  drawCam(out.cams.data, best);
}

$("file").onchange = (e) => e.target.files[0] && diagnose(URL.createObjectURL(e.target.files[0]));
const drop = $("drop");
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  const file = e.dataTransfer.files[0];
  if (file) diagnose(URL.createObjectURL(file));
};

init().catch((err) => { $("verdict").textContent = "Could not load the model."; console.error(err); });
