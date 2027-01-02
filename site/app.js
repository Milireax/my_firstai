const MEAN = 0.1307;
const STD = 0.3081;

const drawCanvas = document.getElementById("drawCanvas");
const dctx = drawCanvas.getContext("2d", { willReadFrequently: true });
const previewCanvas = document.getElementById("previewCanvas");
const pctx = previewCanvas.getContext("2d");
const barsEl = document.getElementById("bars");
const predEl = document.getElementById("predDigit");
const statusEl = document.getElementById("status");
const clearBtn = document.getElementById("clearBtn");
const autoNormEl = document.getElementById("autoNorm");

let session = null;
let drawing = false;
let timer = null;

// Инициализация баров 0-9
const barFills = [];
const barPcts = [];
const barRows = [];
for (let d = 0; d < 10; d++) {
  const row = document.createElement("div");
  row.className = "bar-row";
  row.innerHTML = `<span>${d}</span><div class="track"><div class="fill"></div></div><span class="pct">0%</span>`;
  barsEl.appendChild(row);
  barRows.push(row);
  barFills.push(row.querySelector(".fill"));
  barPcts.push(row.querySelector(".pct"));
}

function resetCanvas() {
  dctx.fillStyle = "#000000";
  dctx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  pctx.fillStyle = "#000000";
  pctx.fillRect(0, 0, 28, 28);
  predEl.textContent = "—";
  barFills.forEach((el, i) => {
    el.style.width = "0%";
    barPcts[i].textContent = "0%";
    barRows[i].classList.remove("top");
  });
}
resetCanvas();

function pos(e) {
  const r = drawCanvas.getBoundingClientRect();
  return [
    ((e.clientX - r.left) / r.width) * drawCanvas.width,
    ((e.clientY - r.top) / r.height) * drawCanvas.height,
  ];
}

drawCanvas.addEventListener("pointerdown", (e) => {
  drawing = true;
  drawCanvas.setPointerCapture(e.pointerId);
  const [x, y] = pos(e);
  dctx.strokeStyle = "#ffffff";
  dctx.lineWidth = 22;
  dctx.lineCap = "round";
  dctx.lineJoin = "round";
  dctx.beginPath();
  dctx.moveTo(x, y);
});

drawCanvas.addEventListener("pointermove", (e) => {
  if (!drawing) return;
  const [x, y] = pos(e);
  dctx.lineTo(x, y);
  dctx.stroke();
  schedulePredict();
});

drawCanvas.addEventListener("pointerup", () => {
  drawing = false;
  schedulePredict(0);
});

clearBtn.addEventListener("click", resetCanvas);

function schedulePredict(delay = 120) {
  clearTimeout(timer);
  timer = setTimeout(runInference, delay);
}

function build28x28() {
  const { width, height } = drawCanvas;
  const img = dctx.getImageData(0, 0, width, height).data;

  let minX = width, minY = height, maxX = -1, maxY = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (img[(y * width + x) * 4] > 20) {
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      }
    }
  }

  const out = document.createElement("canvas");
  out.width = 28;
  out.height = 28;
  const octx = out.getContext("2d");
  octx.fillStyle = "#000000";
  octx.fillRect(0, 0, 28, 28);

  if (maxX < minX) return octx.getImageData(0, 0, 28, 28).data;

  const boxW = maxX - minX + 1;
  const boxH = maxY - minY + 1;
  const scale = 20 / Math.max(boxW, boxH);
  const w = Math.max(1, Math.round(boxW * scale));
  const h = Math.max(1, Math.round(boxH * scale));

  const temp = document.createElement("canvas");
  temp.width = w;
  temp.height = h;
  temp.getContext("2d").drawImage(drawCanvas, minX, minY, boxW, boxH, 0, 0, w, h);

  let dx = Math.floor((28 - w) / 2);
  let dy = Math.floor((28 - h) / 2);

  if (autoNormEl.checked) {
    const tdata = temp.getContext("2d").getImageData(0, 0, w, h).data;
    let sum = 0, mx = 0, my = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const v = tdata[(y * w + x) * 4];
        sum += v;
        mx += x * v;
        my += y * v;
      }
    }
    if (sum > 0) {
      dx = Math.round(14 - mx / sum);
      dy = Math.round(14 - my / sum);
    }
  }

  octx.drawImage(temp, dx, dy);
  const finalData = octx.getImageData(0, 0, 28, 28);
  pctx.putImageData(finalData, 0, 0);
  return finalData.data;
}

function softmax(logits) {
  const max = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

async function runInference() {
  if (!session) return;
  const rgba = build28x28();
  const input = new Float32Array(28 * 28);
  let energy = 0;

  for (let i = 0; i < 28 * 28; i++) {
    const v = rgba[i * 4] / 255;
    energy += v;
    input[i] = (v - MEAN) / STD;
  }
  if (energy < 0.5) return;

  const tensor = new ort.Tensor("float32", input, [1, 1, 28, 28]);
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const res = await session.run({ [inputName]: tensor });
  const probs = softmax(Array.from(res[outputName].data));

  let best = 0;
  for (let i = 1; i < 10; i++) if (probs[i] > probs[best]) best = i;

  predEl.textContent = String(best);
  probs.forEach((p, i) => {
    const pct = (p * 100).toFixed(1);
    barFills[i].style.width = `${pct}%`;
    barPcts[i].textContent = `${pct}%`;
    barRows[i].classList.toggle("top", i === best);
  });
}

(async () => {
  try {
    session = await ort.InferenceSession.create("./model.onnx", {
      executionProviders: ["wasm"],
    });
    statusEl.textContent = "ONNX ready";
  } catch (err) {
    statusEl.textContent = "model.onnx missing";
    console.error(err);
  }
})();