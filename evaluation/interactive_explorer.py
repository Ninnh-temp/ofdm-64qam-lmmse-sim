"""
Trình tạo giao diện tương tác HTML5 (Interactive Signal-Chain Explorer) tối giản, trực quan.

Tệp HTML đầu ra (`results/interactive_signal_explorer.html`) cho phép điều chỉnh trực tiếp
SNR (0–40 dB), mô hình kênh (L=8, L=3, L=1, AWGN), độ dài Cyclic Prefix (N_CP = 0, 3, 7, 16)
và bộ cân bằng (No-Eq, ZF, Biased LMMSE, Unbiased LMMSE) để quan sát sự biến đổi của dạng sóng,
vùng ISI, phổ |H[k]|/|G[k]| và chòm sao 64-QAM.
"""

import json
from pathlib import Path
from typing import Optional
import numpy as np

from channel.rayleigh import generate_rayleigh_channel, get_pdp
from config import SimulationConfig


def generate_interactive_explorer(
    config: Optional[SimulationConfig] = None,
    results_dir: Optional[Path] = None,
) -> Path:
    """Sinh trang HTML tương tác tối giản nhúng sẵn các hiện thực kênh chuẩn từ Python."""
    cfg = config if config is not None else SimulationConfig()
    out_dir = results_dir if results_dir is not None else cfg.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(cfg.seed + 7)
    presets = {}
    for prof in ("exp_L8", "brief_L3", "flat_L1", "ideal_awgn"):
        pdp = get_pdp(prof, num_taps=cfg.num_taps, beta=cfg.pdp_decay_beta)
        if prof == "exp_L8":
            chosen = None
            for _ in range(100):
                ht, Hf = generate_rayleigh_channel(1, cfg.n_fft, pdp, rng=rng)
                mags = np.abs(Hf[0])
                if 0.08 < float(np.min(mags)) < 0.22 and int(np.sum(mags < 0.35)) >= 3:
                    chosen = ht[0]
                    break
            h_1d = chosen if chosen is not None else generate_rayleigh_channel(1, cfg.n_fft, pdp, rng=rng)[0][0]
        else:
            h_taps, _ = generate_rayleigh_channel(
                1, cfg.n_fft, pdp, rng=rng, ideal_awgn=(prof == "ideal_awgn")
            )
            h_1d = h_taps[0]

        presets[prof] = {
            "pdp": [round(float(v), 6) for v in pdp],
            "h_re": [round(float(v), 6) for v in h_1d.real],
            "h_im": [round(float(v), 6) for v in h_1d.imag],
        }

    presets_json = json.dumps(presets)

    html = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Mô Phỏng Tương Tác 64-QAM CP-OFDM</title>
<style>
  :root {
    --bg: #f1f5f9;
    --card: #ffffff;
    --navy: #0f294a;
    --teal: #0891b2;
    --coral: #e11d48;
    --emerald: #059669;
    --slate: #475569;
    --border: #cbd5e1;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--navy);
    line-height: 1.4;
    padding: 18px;
  }
  .header {
    background: linear-gradient(135deg, #0b192c, #0f294a 65%, #164e63);
    color: #fff;
    padding: 16px 22px;
    border-radius: 12px;
    margin-bottom: 14px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }
  .header h1 { font-size: 1.2rem; font-weight: 700; }
  .header p { font-size: 0.84rem; color: #cbd5e1; margin-top: 2px; }
  .badge {
    background: rgba(255,255,255,0.14);
    border: 1px solid rgba(255,255,255,0.25);
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
  }
  .controls {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 14px;
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 14px;
    align-items: end;
  }
  .ctrl-group label {
    display: flex;
    justify-content: space-between;
    font-size: 0.82rem;
    font-weight: 700;
    color: var(--slate);
    margin-bottom: 6px;
  }
  .ctrl-group label span.val { color: var(--teal); font-weight: 800; }
  input[type="range"] { width: 100%; accent-color: var(--teal); cursor: pointer; }
  select, button {
    width: 100%;
    padding: 8px 10px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: #fff;
    color: var(--navy);
    font-size: 0.85rem;
    font-weight: 600;
    cursor: pointer;
  }
  button.primary {
    background: var(--teal);
    color: #fff;
    border: none;
  }
  button.primary:hover { background: #0e7490; }
  .kpis {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px;
    margin-bottom: 14px;
  }
  .kpi {
    background: var(--card);
    border: 1px solid var(--border);
    border-left: 4px solid var(--teal);
    border-radius: 10px;
    padding: 10px 14px;
  }
  .kpi.warn { border-left-color: var(--coral); }
  .kpi.ok { border-left-color: var(--emerald); }
  .kpi .k-label { font-size: 0.74rem; color: var(--slate); font-weight: 700; text-transform: uppercase; }
  .kpi .k-val { font-size: 1.22rem; font-weight: 800; color: var(--navy); margin-top: 2px; }
  .kpi .k-sub { font-size: 0.74rem; color: var(--slate); }
  .grid {
    display: grid;
    grid-template-columns: 1.25fr 1fr;
    gap: 14px;
  }
  @media (max-width: 1080px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
  }
  .card h2 {
    font-size: 0.94rem;
    font-weight: 700;
    color: var(--navy);
    margin-bottom: 8px;
  }
  canvas {
    width: 100%;
    height: auto;
    display: block;
    border-radius: 6px;
    background: #ffffff;
  }
  .legend-row {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 0.78rem;
    color: var(--slate);
    margin-top: 8px;
  }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }
</style>
</head>
<body>
  <div class="header">
    <div>
      <h1>Mô Phỏng Tương Tác Chuỗi Tín Hiệu: SISO 64-QAM CP-OFDM</h1>
      <p>Biến đổi dạng sóng miền thời gian, biên Cyclic Prefix / ISI, đáp ứng tần số |H[k]| / |G[k]| và chòm sao 64-QAM</p>
    </div>
    <div class="badge">N = 64 | 64-QAM Gray (Es = 1)</div>
  </div>

  <div class="controls">
    <div class="ctrl-group">
      <label>SNR (Es/N0) <span class="val" id="snrLabel">20.0 dB</span></label>
      <input type="range" id="snrSlider" min="0" max="40" step="0.5" value="20" />
    </div>
    <div class="ctrl-group">
      <label>Mô hình kênh truyền</label>
      <select id="channelSelect">
        <option value="exp_L8" selected>Rayleigh L = 8 (PDP hàm mũ)</option>
        <option value="brief_L3">Rayleigh L = 3 (3 đường)</option>
        <option value="flat_L1">Rayleigh L = 1 (Fading phẳng)</option>
        <option value="ideal_awgn">AWGN (Không fading)</option>
      </select>
    </div>
    <div class="ctrl-group">
      <label>Độ dài Cyclic Prefix</label>
      <select id="cpSelect">
        <option value="16" selected>N_CP = 16</option>
        <option value="7">N_CP = 7</option>
        <option value="3">N_CP = 3</option>
        <option value="0">N_CP = 0</option>
      </select>
    </div>
    <div class="ctrl-group">
      <label>Bộ cân bằng</label>
      <select id="eqSelect">
        <option value="no_eq">Không cân bằng (No-Eq)</option>
        <option value="zf">Zero-Forcing (ZF)</option>
        <option value="lmmse_biased">Biased LMMSE</option>
        <option value="lmmse_unbiased" selected>Unbiased LMMSE</option>
      </select>
    </div>
    <div class="ctrl-group">
      <label>Hiện thực kênh</label>
      <button class="primary" id="regenBtn">Sinh kênh mới</button>
    </div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="k-label">BER (20 khung)</div><div class="k-val" id="kpiBer">--</div><div class="k-sub" id="kpiEbN0">Eb/N0 = -- dB</div></div>
    <div class="kpi"><div class="k-label">SER (1.280 ký hiệu)</div><div class="k-val" id="kpiSer">--</div><div class="k-sub">Lỗi mức ký hiệu</div></div>
    <div class="kpi"><div class="k-label">MSE miền tần số</div><div class="k-val" id="kpiMse">--</div><div class="k-sub">E{|X[k] - X̂[k]|²}</div></div>
    <div class="kpi"><div class="k-label">PAPR (Symbol #2)</div><div class="k-val" id="kpiPapr">--</div><div class="k-sub">Sau IFFT</div></div>
    <div class="kpi" id="kpiIsiCard"><div class="k-label">Trạng thái CP / ISI</div><div class="k-val" id="kpiIsi">--</div><div class="k-sub" id="kpiIsiSub">--</div></div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>1. Dạng Sóng Miền Thời Gian & Biên Cyclic Prefix (Symbol #2)</h2>
      <canvas id="cvTime" width="760" height="270"></canvas>
      <div class="legend-row">
        <span><i class="dot" style="background:#0f294a"></i>Phát Re{x_cp[n]}</span>
        <span><i class="dot" style="background:#0891b2"></i>Thu Re{y_cp[n]}</span>
        <span><i class="dot" style="background:#e11d48"></i>Đuôi ISI từ symbol trước |y_ISI[n]|</span>
      </div>
    </div>

    <div class="card">
      <h2>2. Chòm Sao 64-QAM (20 Khung = 1.280 Ký Hiệu)</h2>
      <canvas id="cvConst" width="540" height="410"></canvas>
    </div>

    <div class="card">
      <h2>3. Đáp Ứng Kênh |H[k]| & Độ Lợi Cân Bằng |G[k]|</h2>
      <canvas id="cvFreq" width="760" height="260"></canvas>
      <div class="legend-row">
        <span><i class="dot" style="background:#e11d48"></i>|H[k]|</span>
        <span><i class="dot" style="background:#0891b2"></i>|G[k]| (tỉ lệ 0.4×)</span>
        <span><i class="dot" style="background:#059669"></i>α[k] = |H|²/(|H|²+1/γ)</span>
      </div>
    </div>

    <div class="card">
      <h2>4. Khôi Phục Ký Hiệu Re{X̂[k]} vs Phát Gốc Re{X[k]} (Symbol #2)</h2>
      <canvas id="cvSub" width="540" height="260"></canvas>
      <div class="legend-row">
        <span><i class="dot" style="background:#0f294a"></i>Phát gốc Re{X[k]}</span>
        <span><i class="dot" style="background:#0891b2"></i>Sau cân bằng Re{X̂[k]}</span>
        <span><i class="dot" style="background:#e11d48"></i>Sóng mang lỗi bit</span>
      </div>
    </div>
  </div>

<script>
const N = 64;
const NORM = Math.sqrt(42.0);
const GRAY_MAP = [-7, -5, -1, -3, 7, 5, 1, 3];
const BIN_TO_GRAY = [[0,0,0],[0,0,1],[0,1,1],[0,1,0],[1,1,0],[1,1,1],[1,0,1],[1,0,0]];
const THRESH = [-6, -4, -2, 0, 2, 4, 6].map(v => v / NORM);
const IDEAL_LEVELS = [-7, -5, -3, -1, 1, 3, 5, 7].map(v => v / NORM);
const PRESETS = __PRESETS_JSON__;

function makeRng(seed) {
  let s = seed >>> 0;
  function rand() {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  function randn() {
    const u1 = Math.max(rand(), 1e-12);
    const u2 = rand();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  }
  return { rand, randn };
}

function dft(re, im, inverse) {
  const n = re.length;
  const outRe = new Float64Array(n), outIm = new Float64Array(n);
  const sign = inverse ? 1 : -1;
  const scale = inverse ? 1.0 / n : 1.0;
  for (let k = 0; k < n; k++) {
    let sr = 0, si = 0;
    for (let t = 0; t < n; t++) {
      const ang = sign * 2 * Math.PI * k * t / n;
      const c = Math.cos(ang), s = Math.sin(ang);
      sr += re[t] * c - im[t] * s;
      si += re[t] * s + im[t] * c;
    }
    outRe[k] = sr * scale; outIm[k] = si * scale;
  }
  return [outRe, outIm];
}

function slice3Bits(val) {
  let b = 0;
  while (b < 7 && val >= THRESH[b]) b++;
  return BIN_TO_GRAY[b];
}

function convolveLinear(xRe, xIm, hRe, hIm) {
  const M = xRe.length, L = hRe.length;
  const yRe = new Float64Array(M), yIm = new Float64Array(M);
  for (let n = 0; n < M; n++) {
    let sr = 0, si = 0;
    const maxL = Math.min(L - 1, n);
    for (let l = 0; l <= maxL; l++) {
      sr += hRe[l] * xRe[n - l] - hIm[l] * xIm[n - l];
      si += hRe[l] * xIm[n - l] + hIm[l] * xRe[n - l];
    }
    yRe[n] = sr; yIm[n] = si;
  }
  return [yRe, yIm];
}

let simSeed = 2026;
let state = {};

function rebuildRealization(usePresetFirst) {
  const prof = document.getElementById("channelSelect").value;
  const rng = makeRng(simSeed);
  const pdp = PRESETS[prof].pdp;
  const L = pdp.length;

  const hRe = new Float64Array(L), hIm = new Float64Array(L);
  if (usePresetFirst) {
    for (let l = 0; l < L; l++) { hRe[l] = PRESETS[prof].h_re[l]; hIm[l] = PRESETS[prof].h_im[l]; }
  } else if (prof === "ideal_awgn") {
    hRe[0] = 1.0; hIm[0] = 0.0;
  } else {
    for (let l = 0; l < L; l++) {
      const sd = Math.sqrt(pdp[l] / 2.0);
      hRe[l] = rng.randn() * sd; hIm[l] = rng.randn() * sd;
    }
  }

  const nFrames = 20;
  const frames = [];
  for (let f = 0; f < nFrames; f++) {
    const bits = new Uint8Array(N * 6);
    const Xre = new Float64Array(N), Xim = new Float64Array(N);
    for (let k = 0; k < N; k++) {
      for (let b = 0; b < 6; b++) bits[k * 6 + b] = rng.rand() < 0.5 ? 0 : 1;
      const iIdx = (bits[k*6]<<2) | (bits[k*6+1]<<1) | bits[k*6+2];
      const qIdx = (bits[k*6+3]<<2) | (bits[k*6+4]<<1) | bits[k*6+5];
      Xre[k] = GRAY_MAP[iIdx] / NORM; Xim[k] = GRAY_MAP[qIdx] / NORM;
    }
    const [xTdRe, xTdIm] = dft(Xre, Xim, true);
    const wUnitRe = new Float64Array(N + 16), wUnitIm = new Float64Array(N + 16);
    for (let i = 0; i < N + 16; i++) { wUnitRe[i] = rng.randn(); wUnitIm[i] = rng.randn(); }
    frames.push({ bits, Xre, Xim, xTdRe, xTdIm, wUnitRe, wUnitIm });
  }

  const hPadRe = new Float64Array(N), hPadIm = new Float64Array(N);
  for (let l = 0; l < L; l++) { hPadRe[l] = hRe[l]; hPadIm[l] = hIm[l]; }
  const [Hre, Him] = dft(hPadRe, hPadIm, false);

  state = { prof, L, hRe, hIm, Hre, Him, frames };
  updateAll();
}

function addCp(re, im, ncp) {
  const outRe = new Float64Array(N + ncp), outIm = new Float64Array(N + ncp);
  for (let i = 0; i < ncp; i++) { outRe[i] = re[N - ncp + i]; outIm[i] = im[N - ncp + i]; }
  for (let i = 0; i < N; i++) { outRe[ncp + i] = re[i]; outIm[ncp + i] = im[i]; }
  return [outRe, outIm];
}

function updateAll() {
  const snrDb = parseFloat(document.getElementById("snrSlider").value);
  const ncp = parseInt(document.getElementById("cpSelect").value, 10);
  const eqMode = document.getElementById("eqSelect").value;
  document.getElementById("snrLabel").textContent = snrDb.toFixed(1) + " dB";
  document.getElementById("kpiEbN0").textContent = "Eb/N0 = " + (snrDb - 7.78).toFixed(1) + " dB";

  const gamma = Math.pow(10, snrDb / 10);
  const sigmaTd = Math.sqrt(1.0 / (2.0 * N * gamma));
  const { L, hRe, hIm, Hre, Him, frames } = state;
  const symLen = N + ncp;

  const Gre = new Float64Array(N), Gim = new Float64Array(N), alpha = new Float64Array(N), Gmag = new Float64Array(N), Hmag = new Float64Array(N);
  for (let k = 0; k < N; k++) {
    const h2 = Hre[k]*Hre[k] + Him[k]*Him[k];
    Hmag[k] = Math.sqrt(h2);
    const a = h2 / (h2 + 1.0 / gamma);
    alpha[k] = a;
    if (eqMode === "no_eq") {
      Gre[k] = 1.0; Gim[k] = 0.0;
    } else if (eqMode === "zf") {
      const d = h2 + 1e-15;
      Gre[k] = Hre[k] / d; Gim[k] = -Him[k] / d;
    } else if (eqMode === "lmmse_biased") {
      const d = h2 + 1.0 / gamma;
      Gre[k] = Hre[k] / d; Gim[k] = -Him[k] / d;
    } else {
      const d = (h2 + 1.0 / gamma) * Math.max(a, 1e-15);
      Gre[k] = Hre[k] / d; Gim[k] = -Him[k] / d;
    }
    Gmag[k] = Math.hypot(Gre[k], Gim[k]);
  }

  const totalLen = frames.length * symLen;
  const streamRe = new Float64Array(totalLen), streamIm = new Float64Array(totalLen);
  const cpFrames = [];
  for (let f = 0; f < frames.length; f++) {
    const [cRe, cIm] = addCp(frames[f].xTdRe, frames[f].xTdIm, ncp);
    cpFrames.push([cRe, cIm]);
    streamRe.set(cRe, f * symLen);
    streamIm.set(cIm, f * symLen);
  }
  const [yStreamRe, yStreamIm] = convolveLinear(streamRe, streamIm, hRe, hIm);
  const [ySelf1Re, ySelf1Im] = convolveLinear(cpFrames[1][0], cpFrames[1][1], hRe, hIm);
  const sym1TxRe = cpFrames[1][0];
  const sym1RxRe = new Float64Array(symLen);
  const sym1IsiMag = new Float64Array(symLen);

  let totalBitErr = 0, totalSymErr = 0, totalSqErr = 0;
  const constRe = [], constIm = [];
  let sym1XhatRe = null, sym1ErrMask = null;

  for (let f = 0; f < frames.length; f++) {
    const off = f * symLen;
    const rxNoCpRe = new Float64Array(N), rxNoCpIm = new Float64Array(N);
    for (let i = 0; i < symLen; i++) {
      const yr = yStreamRe[off + i] + frames[f].wUnitRe[i] * sigmaTd;
      const yi = yStreamIm[off + i] + frames[f].wUnitIm[i] * sigmaTd;
      if (f === 1) {
        sym1RxRe[i] = yr;
        sym1IsiMag[i] = Math.hypot(yStreamRe[off + i] - ySelf1Re[i], yStreamIm[off + i] - ySelf1Im[i]);
      }
      if (i >= ncp) { rxNoCpRe[i - ncp] = yr; rxNoCpIm[i - ncp] = yi; }
    }
    const [Yre, Yim] = dft(rxNoCpRe, rxNoCpIm, false);
    const xhRe = new Float64Array(N), xhIm = new Float64Array(N);
    const errMask = new Uint8Array(N);
    for (let k = 0; k < N; k++) {
      xhRe[k] = Gre[k]*Yre[k] - Gim[k]*Yim[k];
      xhIm[k] = Gre[k]*Yim[k] + Gim[k]*Yre[k];
      constRe.push(xhRe[k]); constIm.push(xhIm[k]);

      const dRe = frames[f].Xre[k] - xhRe[k], dIm = frames[f].Xim[k] - xhIm[k];
      totalSqErr += dRe*dRe + dIm*dIm;

      const bi = slice3Bits(xhRe[k]), bq = slice3Bits(xhIm[k]);
      const rec = [bi[0], bi[1], bi[2], bq[0], bq[1], bq[2]];
      let symBad = 0;
      for (let b = 0; b < 6; b++) {
        if (rec[b] !== frames[f].bits[k * 6 + b]) { totalBitErr++; symBad = 1; }
      }
      if (symBad) { totalSymErr++; errMask[k] = 1; }
    }
    if (f === 1) { sym1XhatRe = xhRe; sym1ErrMask = errMask; }
  }

  const totalSyms = frames.length * N;
  const ber = totalBitErr / (totalSyms * 6);
  const ser = totalSymErr / totalSyms;
  const mse = totalSqErr / totalSyms;

  let peakP = 0, avgP = 0;
  for (let n = 0; n < N; n++) {
    const p = frames[1].xTdRe[n]*frames[1].xTdRe[n] + frames[1].xTdIm[n]*frames[1].xTdIm[n];
    if (p > peakP) peakP = p;
    avgP += p;
  }
  const paprDb = 10 * Math.log10(peakP / (avgP / N));

  document.getElementById("kpiBer").textContent = ber.toFixed(4);
  document.getElementById("kpiSer").textContent = ser.toFixed(4);
  document.getElementById("kpiMse").textContent = mse > 99 ? "> 99" : mse.toFixed(4);
  document.getElementById("kpiPapr").textContent = paprDb.toFixed(2) + " dB";

  const isiSafe = ncp >= (L - 1);
  const isiCard = document.getElementById("kpiIsiCard");
  isiCard.className = "kpi " + (isiSafe ? "ok" : "warn");
  document.getElementById("kpiIsi").textContent = isiSafe ? "0 ISI" : "Tràn ISI";
  document.getElementById("kpiIsiSub").textContent = `N_CP=${ncp} vs L-1=${L-1}`;

  drawTimePlot(sym1TxRe, sym1RxRe, sym1IsiMag, ncp);
  drawConstellation(constRe, constIm, eqMode);
  drawFreqPlot(Hmag, Gmag, alpha);
  drawSubcarrierPlot(frames[1].Xre, sym1XhatRe, sym1ErrMask);
}

function drawTimePlot(txRe, rxRe, isiMag, ncp) {
  const cv = document.getElementById("cvTime"), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, pad = {l: 48, r: 16, t: 18, b: 28};
  ctx.clearRect(0, 0, W, H);
  const M = txRe.length;
  let maxV = 0.05;
  for (let i = 0; i < M; i++) maxV = Math.max(maxV, Math.abs(txRe[i]), Math.abs(rxRe[i]), isiMag[i]);
  maxV *= 1.18;
  const xMap = i => pad.l + (i / Math.max(M - 1, 1)) * (W - pad.l - pad.r);
  const yMap = v => pad.t + (0.5 - v / (2 * maxV)) * (H - pad.t - pad.b);

  if (ncp > 0) {
    ctx.fillStyle = "rgba(225, 29, 72, 0.10)";
    ctx.fillRect(pad.l, pad.t, xMap(ncp) - pad.l, H - pad.t - pad.b);
  }
  ctx.fillStyle = "rgba(5, 150, 105, 0.07)";
  ctx.fillRect(xMap(ncp), pad.t, W - pad.r - xMap(ncp), H - pad.t - pad.b);

  ctx.strokeStyle = "#cbd5e1"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad.l, yMap(0)); ctx.lineTo(W - pad.r, yMap(0)); ctx.stroke();
  if (ncp > 0) {
    ctx.strokeStyle = "#e11d48"; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(xMap(ncp), pad.t); ctx.lineTo(xMap(ncp), H - pad.b); ctx.stroke();
    ctx.setLineDash([]);
  }

  ctx.fillStyle = "rgba(225, 29, 72, 0.45)";
  ctx.beginPath();
  ctx.moveTo(xMap(0), yMap(0));
  for (let i = 0; i < M; i++) ctx.lineTo(xMap(i), yMap(isiMag[i]));
  ctx.lineTo(xMap(M - 1), yMap(0));
  ctx.closePath(); ctx.fill();

  function strokeLine(arr, color, lw) {
    ctx.strokeStyle = color; ctx.lineWidth = lw;
    ctx.beginPath();
    for (let i = 0; i < M; i++) {
      if (i === 0) ctx.moveTo(xMap(i), yMap(arr[i]));
      else ctx.lineTo(xMap(i), yMap(arr[i]));
    }
    ctx.stroke();
  }
  strokeLine(txRe, "#0f294a", 1.7);
  strokeLine(rxRe, "#0891b2", 1.8);

  ctx.fillStyle = "#475569"; ctx.font = "11px Segoe UI";
  ctx.fillText("n = 0", pad.l, H - 9);
  if (ncp > 0) ctx.fillText(`CP (0..${ncp-1})`, pad.l + 4, pad.t + 14);
  ctx.fillStyle = "#059669";
  ctx.fillText(`FFT (${ncp}..${M-1})`, xMap(ncp) + 6, pad.t + 14);
  ctx.fillStyle = "#475569";
  ctx.fillText(`n = ${M-1}`, W - pad.r - 40, H - 9);
}

function drawConstellation(ptsRe, ptsIm, eqMode) {
  const cv = document.getElementById("cvConst"), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const size = Math.min(W, H) - 44;
  const cx = W / 2, cy = H / 2, lim = 1.65;
  const xMap = v => cx + (v / lim) * (size / 2);
  const yMap = v => cy - (v / lim) * (size / 2);

  ctx.strokeStyle = "#cbd5e1"; ctx.lineWidth = 1; ctx.setLineDash([4, 3]);
  for (const th of THRESH) {
    ctx.beginPath(); ctx.moveTo(xMap(th), yMap(-lim)); ctx.lineTo(xMap(th), yMap(lim)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(xMap(-lim), yMap(th)); ctx.lineTo(xMap(lim), yMap(th)); ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.strokeStyle = "#94a3b8"; ctx.strokeRect(xMap(-lim), yMap(lim), size, size);

  const col = eqMode === "no_eq" ? "rgba(71,85,105,0.42)"
            : eqMode === "zf" ? "rgba(225,29,72,0.42)"
            : eqMode === "lmmse_biased" ? "rgba(217,119,6,0.45)"
            : "rgba(8,145,178,0.42)";
  ctx.fillStyle = col;
  let clipped = 0;
  for (let i = 0; i < ptsRe.length; i++) {
    if (Math.abs(ptsRe[i]) > lim || Math.abs(ptsIm[i]) > lim) { clipped++; continue; }
    ctx.beginPath();
    ctx.arc(xMap(ptsRe[i]), yMap(ptsIm[i]), 2.2, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.strokeStyle = "#0f294a"; ctx.lineWidth = 1.3;
  for (const xi of IDEAL_LEVELS) {
    for (const xq of IDEAL_LEVELS) {
      const px = xMap(xi), py = yMap(xq);
      ctx.beginPath(); ctx.moveTo(px-3, py-3); ctx.lineTo(px+3, py+3);
      ctx.moveTo(px+3, py-3); ctx.lineTo(px-3, py+3); ctx.stroke();
    }
  }

  ctx.fillStyle = "#475569"; ctx.font = "11px Segoe UI";
  ctx.fillText("I", cx - 3, H - 6);
  ctx.fillText("Q", 10, cy + 4);
  if (clipped > 0) {
    ctx.fillStyle = "#e11d48"; ctx.font = "11px Segoe UI";
    ctx.fillText(`Vượt khung ±1.65: ${clipped}`, xMap(-lim) + 8, yMap(-lim) - 8);
  }
}

function drawFreqPlot(Hmag, Gmag, alpha) {
  const cv = document.getElementById("cvFreq"), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, pad = {l: 44, r: 18, t: 18, b: 28};
  ctx.clearRect(0, 0, W, H);
  const xMap = k => pad.l + (k / (N - 1)) * (W - pad.l - pad.r);
  const maxY = 4.0;
  const yMap = v => H - pad.b - (Math.min(v, maxY) / maxY) * (H - pad.t - pad.b);

  for (let k = 0; k < N; k++) {
    if (Hmag[k] < 0.35) {
      ctx.fillStyle = "rgba(225, 29, 72, 0.13)";
      ctx.fillRect(xMap(k) - 4, pad.t, 8, H - pad.t - pad.b);
    }
  }

  ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = 1;
  for (let y = 0; y <= 4; y++) {
    ctx.beginPath(); ctx.moveTo(pad.l, yMap(y)); ctx.lineTo(W - pad.r, yMap(y)); ctx.stroke();
    ctx.fillStyle = "#64748b"; ctx.font = "10px Segoe UI"; ctx.fillText(y.toFixed(1), 14, yMap(y) + 3);
  }

  function plotArr(arr, color, lw, scale=1.0) {
    ctx.strokeStyle = color; ctx.lineWidth = lw;
    ctx.beginPath();
    for (let k = 0; k < N; k++) {
      const px = xMap(k), py = yMap(arr[k] * scale);
      if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();
  }
  plotArr(Hmag, "#e11d48", 2.1);
  plotArr(Gmag, "#0891b2", 1.9, 0.4);
  plotArr(alpha, "#059669", 1.6);

  ctx.fillStyle = "#475569"; ctx.font = "11px Segoe UI";
  ctx.fillText("Sóng mang con k = 0 .. 63", pad.l, H - 8);
}

function drawSubcarrierPlot(Xre, XhatRe, errMask) {
  const cv = document.getElementById("cvSub"), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, pad = {l: 42, r: 14, t: 18, b: 28};
  ctx.clearRect(0, 0, W, H);
  const lim = 2.0;
  const xMap = k => pad.l + (k / (N - 1)) * (W - pad.l - pad.r);
  const yMap = v => pad.t + (0.5 - Math.max(-lim, Math.min(lim, v)) / (2 * lim)) * (H - pad.t - pad.b);

  ctx.strokeStyle = "#cbd5e1"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad.l, yMap(0)); ctx.lineTo(W - pad.r, yMap(0)); ctx.stroke();

  ctx.strokeStyle = "#0f294a"; ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (let k = 0; k < N; k++) { if (k===0) ctx.moveTo(xMap(k), yMap(Xre[k])); else ctx.lineTo(xMap(k), yMap(Xre[k])); }
  ctx.stroke();

  ctx.strokeStyle = "#0891b2"; ctx.lineWidth = 1.6;
  ctx.beginPath();
  for (let k = 0; k < N; k++) { if (k===0) ctx.moveTo(xMap(k), yMap(XhatRe[k])); else ctx.lineTo(xMap(k), yMap(XhatRe[k])); }
  ctx.stroke();

  ctx.fillStyle = "#e11d48";
  let errCount = 0;
  for (let k = 0; k < N; k++) {
    if (errMask[k]) {
      errCount++;
      ctx.beginPath(); ctx.arc(xMap(k), yMap(XhatRe[k]), 3.8, 0, Math.PI * 2); ctx.fill();
    }
  }
  ctx.fillStyle = "#475569"; ctx.font = "11px Segoe UI";
  ctx.fillText(`Sóng mang lỗi: ${errCount} / 64`, pad.l, H - 8);
}

document.getElementById("snrSlider").addEventListener("input", updateAll);
document.getElementById("cpSelect").addEventListener("change", updateAll);
document.getElementById("eqSelect").addEventListener("change", updateAll);
document.getElementById("channelSelect").addEventListener("change", () => rebuildRealization(true));
document.getElementById("regenBtn").addEventListener("click", () => { simSeed += 37; rebuildRealization(false); });

rebuildRealization(true);
</script>
</body>
</html>
""".replace("__PRESETS_JSON__", presets_json)

    out_path = out_dir / "interactive_signal_explorer.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path
