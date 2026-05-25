'use strict';

// ── Canvas Setup ──────────────────────────────────────
const canvas     = document.getElementById('drawCanvas');
const ctx        = canvas.getContext('2d');
const hint       = document.getElementById('canvasHint');
const predictBtn = document.getElementById('predictBtn');
const clearBtn   = document.getElementById('clearBtn');
const brushSize  = document.getElementById('brushSize');
const brushVal   = document.getElementById('brushVal');

let isDrawing = false;
let hasDrawn  = false;

// Retina support
const DPR = window.devicePixelRatio || 1;
(function initCanvas() {
  const rect = canvas.getBoundingClientRect();
  canvas.width  = 280 * DPR;
  canvas.height = 280 * DPR;
  ctx.scale(DPR, DPR);
  ctx.fillStyle = '#040810';
  ctx.fillRect(0, 0, 280, 280);
  ctx.lineCap    = 'round';
  ctx.lineJoin   = 'round';
  ctx.strokeStyle = '#ffffff';
})();

function getPos(e) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = 280 / rect.width;
  const scaleY = 280 / rect.height;
  if (e.touches) {
    return {
      x: (e.touches[0].clientX - rect.left) * scaleX,
      y: (e.touches[0].clientY - rect.top)  * scaleY
    };
  }
  return {
    x: (e.clientX - rect.left) * scaleX,
    y: (e.clientY - rect.top)  * scaleY
  };
}

function startDraw(e) {
  e.preventDefault();
  isDrawing = true;
  const {x, y} = getPos(e);
  ctx.beginPath();
  ctx.moveTo(x, y);
}

function draw(e) {
  e.preventDefault();
  if (!isDrawing) return;
  const {x, y} = getPos(e);
  ctx.lineWidth   = parseInt(brushSize.value);
  ctx.strokeStyle = '#ffffff';
  ctx.lineTo(x, y);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x, y);

  if (!hasDrawn) {
    hasDrawn = true;
    hint.classList.add('hidden');
    predictBtn.disabled = false;
  }
}

function endDraw(e) {
  e.preventDefault();
  isDrawing = false;
  ctx.beginPath();
}

canvas.addEventListener('mousedown',  startDraw);
canvas.addEventListener('mousemove',  draw);
canvas.addEventListener('mouseup',    endDraw);
canvas.addEventListener('mouseleave', endDraw);
canvas.addEventListener('touchstart', startDraw, {passive: false});
canvas.addEventListener('touchmove',  draw,      {passive: false});
canvas.addEventListener('touchend',   endDraw);

// ── Brush Size ────────────────────────────────────────
brushSize.addEventListener('input', () => {
  brushVal.textContent = brushSize.value + 'px';
});

// ── Clear ─────────────────────────────────────────────
clearBtn.addEventListener('click', () => {
  ctx.fillStyle = '#040810';
  ctx.fillRect(0, 0, 280, 280);
  hasDrawn = false;
  hint.classList.remove('hidden');
  predictBtn.disabled = true;
  resetResult();
});

// ── Predict ───────────────────────────────────────────
predictBtn.addEventListener('click', async () => {
  if (!hasDrawn) return;
  showLoading();

  // Export canvas as base64
  const tempCanvas = document.createElement('canvas');
  tempCanvas.width  = 280;
  tempCanvas.height = 280;
  const tempCtx = tempCanvas.getContext('2d');
  tempCtx.drawImage(canvas, 0, 0, 280, 280);
  const imageData = tempCanvas.toDataURL('image/png');

  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: imageData })
    });
    const data = await res.json();

    if (data.error) {
      showError(data.error);
    } else {
      showResult(data);
    }
  } catch (err) {
    showError('Connection error. Is the Flask server running?');
  }
});

// ── Result Rendering ──────────────────────────────────
const resultDisplay     = document.getElementById('resultDisplay');
const confidenceSection = document.getElementById('confidenceSection');
const barChart          = document.getElementById('barChart');

function resetResult() {
  resultDisplay.innerHTML = `
    <div class="result-idle">
      <div class="idle-icon">?</div>
      <p>Awaiting input...</p>
    </div>`;
  confidenceSection.style.display = 'none';
}

function showLoading() {
  resultDisplay.innerHTML = `<div class="loading-ring"></div>`;
  confidenceSection.style.display = 'none';
}

function showError(msg) {
  resultDisplay.innerHTML = `
    <div class="result-idle">
      <div class="idle-icon" style="color:var(--accent2);opacity:0.6">!</div>
      <p style="color:var(--accent2)">${msg}</p>
    </div>`;
}

function showResult(data) {
  const { digit, confidence, probabilities } = data;
  const confClass = confidence >= 80 ? 'high' : confidence >= 50 ? 'medium' : 'low';

  resultDisplay.innerHTML = `
    <div class="result-active">
      <div class="big-digit">${digit}</div>
      <div class="digit-meta">
        <div class="digit-label">PREDICTED DIGIT</div>
        <div class="digit-value">${digit}</div>
        <span class="conf-pill ${confClass}">${confidence.toFixed(1)}% CONFIDENCE</span>
      </div>
    </div>`;

  // Bar chart
  barChart.innerHTML = '';
  const maxProb = Math.max(...Object.values(probabilities));

  for (let i = 0; i <= 9; i++) {
    const pct  = probabilities[i];
    const isTop = i === digit;
    const row  = document.createElement('div');
    row.className = 'bar-row';
    row.innerHTML = `
      <span class="bar-digit">${i}</span>
      <div class="bar-track">
        <div class="bar-fill ${isTop ? 'top' : ''}"
             style="width:${pct}%; animation-delay:${i * 0.04}s"></div>
      </div>
      <span class="bar-pct">${pct.toFixed(1)}%</span>`;
    barChart.appendChild(row);
  }

  confidenceSection.style.display = 'flex';
}

// ── Model Status Check ────────────────────────────────
(async function checkModel() {
  try {
    const res  = await fetch('/model_info');
    const data = await res.json();
    const el   = document.getElementById('model-status');
    const dot  = document.querySelector('.dot');
    if (data.status !== 'loaded') {
      el.textContent = 'MODEL NOT LOADED';
      el.style.color = 'var(--accent2)';
      dot.classList.remove('active');
      dot.style.background = 'var(--accent2)';
    }
  } catch (_) {}
})();
