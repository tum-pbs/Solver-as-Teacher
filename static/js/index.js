$(document).ready(function () {
  // Bulma navbar burger toggle
  $('.navbar-burger').click(function () {
    $('.navbar-burger').toggleClass('is-active');
    $('.navbar-menu').toggleClass('is-active');
  });

  initAlphaDemo();
  initDispatchDemo();
  initGradientDemo();
  initRollouts();
});


/* Rollout gallery: show the figure of the selected button. */
function initRollouts() {
  var root = document.getElementById('rollouts');
  if (!root) return;
  var img = root.querySelector('img');
  var caption = root.querySelector('.caption');
  var buttons = root.querySelectorAll('button');
  buttons.forEach(function (button) {
    button.addEventListener('click', function () {
      buttons.forEach(function (other) {
        other.classList.toggle('is-dark', other === button);
        other.setAttribute('aria-pressed', String(other === button));
      });
      img.src = button.dataset.src;
      img.alt = button.dataset.caption;
      caption.textContent = button.dataset.caption;
    });
  });
}


/* ────────────────────────────────────────────────────────────────
 *  Alpha-slider (SaT loss spectrum)
 * ──────────────────────────────────────────────────────────────── */
function initAlphaDemo() {
  var slider   = document.getElementById('alpha-slider');
  if (!slider) return;
  var output   = document.getElementById('alpha-output');
  var dynSeg   = document.getElementById('alpha-dyn-seg');
  var anchSeg  = document.getElementById('alpha-anchor-seg');
  var dynVal   = document.getElementById('alpha-dyn-val');
  var anchVal  = document.getElementById('alpha-anchor-val');
  var explain  = document.getElementById('alpha-explainer');
  var presets  = document.querySelectorAll('#alpha-demo .rebase-angle');

  function describe(alpha) {
    if (alpha <= 0.001) {
      return '<strong>SaT-0 &mdash; pure on-policy solver correction.</strong> The student learns exclusively from the teacher\'s evaluation of its own visited states. Best on 6 of 7 in-distribution tasks and on all 7 OOD tasks.';
    }
    if (alpha >= 0.999) {
      return '<strong>SaT-1 &mdash; uniformly weighted unrolled SFT.</strong> No on-policy correction signal; the targets come from the pre-computed reference trajectory.';
    }
    if (Math.abs(alpha - 0.5) < 0.02) {
      return '<strong>SaT-.5 &mdash; balanced.</strong> The dynamics loss teaches the model to recover from its own errors; the anchor loss guides it back toward the reference trajectory. Best on KS3D and on several 2D model&ndash;task pairs.';
    }
    if (alpha < 0.5) {
      return 'Mostly on-policy dynamics loss with a small reference anchor. Closer to SaT-0; the student is corrected primarily on its own visited states, with a light off-policy nudge toward the reference trajectory.';
    }
    return 'Mostly off-policy anchor loss with a small dynamics correction. Closer to SaT-1; the student is mainly aligned to the reference trajectory, with a light on-policy correction signal.';
  }

  function update(alpha) {
    var dyn    = 1 - alpha;
    var dynPct = Math.round(dyn * 100);
    var ancPct = 100 - dynPct;
    output.textContent  = alpha.toFixed(2);
    dynSeg.style.flex   = dyn + ' 0 0';
    anchSeg.style.flex  = alpha + ' 0 0';
    dynVal.textContent  = dynPct + '%';
    anchVal.textContent = ancPct + '%';
    explain.innerHTML   = describe(alpha);
    presets.forEach(function (b) {
      var a = parseFloat(b.getAttribute('data-alpha'));
      b.classList.toggle('is-active', Math.abs(a - alpha) < 0.005);
    });
  }

  slider.addEventListener('input', function () {
    update(parseInt(slider.value, 10) / 100);
  });
  presets.forEach(function (b) {
    b.addEventListener('click', function () {
      var a = parseFloat(b.getAttribute('data-alpha'));
      slider.value = Math.round(a * 100);
      update(a);
    });
  });
  update(0);
}


/* ────────────────────────────────────────────────────────────────
 *  Multi-step branching + dispatch (SVG)
 * ──────────────────────────────────────────────────────────────── */
function initDispatchDemo() {
  var dRoot = document.getElementById('sat-dispatch-demo');
  if (!dRoot) return;

  var dCanvas   = document.getElementById('dsp-canvas');
  var dKSlider  = document.getElementById('dsp-K');
  var dMSlider  = document.getElementById('dsp-M');
  var dKOut     = document.getElementById('dsp-K-val');
  var dMOut     = document.getElementById('dsp-M-val');
  var dPrev     = document.getElementById('dsp-prev');
  var dNext     = document.getElementById('dsp-next');
  var dPlay     = document.getElementById('dsp-play');
  var dReset    = document.getElementById('dsp-reset');
  var dStepLbl  = document.getElementById('dsp-step-label');
  var dModeBtns = dRoot.querySelectorAll('.sat-mode-btn');
  var dMks      = document.getElementById('dsp-mks');
  var dTotal    = document.getElementById('dsp-total');
  var dCount    = document.getElementById('dsp-count');
  var dBatches  = document.getElementById('dsp-batches');

  var SUB = '₀₁₂₃₄₅₆₇₈₉';
  var SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹';
  function sub(n) { return String(n).split('').map(function (c) { return SUB[+c] || c; }).join(''); }
  function sup(n) { return String(n).split('').map(function (c) { return SUP[+c] || c; }).join(''); }

  // Visual constants
  var CELL = 64;
  var GAP_X = 36;
  var GAP_Y = 34;
  var PAD_X = 18;
  var PAD_TOP = 34;       // room for dispatch label above grid
  var PAD_BOTTOM = 18;

  // Palette
  var STU_FILL = '#cfe1f3';
  var STU_STROKE = '#4f86b9';
  var STU_TEXT = '#15324a';
  var SOL_FILL = '#fbe3cf';
  var SOL_STROKE = '#c97744';
  var SOL_TEXT = '#6a2b0c';
  var ACT_STROKE = '#d95d39';
  var ACT_GLOW = '#d95d39';
  var STU_ARROW = '#4f86b9';
  var SOL_ARROW = '#c97744';

  // State
  var dState = {
    K: parseInt(dKSlider.value, 10) || 6,
    M: parseInt(dMSlider.value, 10) || 3,
    mode: 'state',
    step: 0,
  };
  var playInterval = null;
  var PLAY_MS = 850;

  function mk(k, K, M) { return Math.min(M, K - k); }

  function makeSchedule(K, M, mode) {
    var dispatches = [];
    if (mode === 'state') {
      for (var j = 1; j <= M; j++) {
        var cells = [];
        for (var k = 0; k < K; k++) if (mk(k, K, M) >= j) cells.push([k, j]);
        if (cells.length > 0) {
          dispatches.push({
            label: 'depth j = ' + j,
            cells: cells,
            kind: 'state',
            shape: 'row',
          });
        }
      }
    } else {
      for (var kk = 0; kk < K; kk++) {
        var m = mk(kk, K, M);
        var ccells = [];
        for (var jj = 1; jj <= m; jj++) ccells.push([kk, jj]);
        if (ccells.length > 0) {
          dispatches.push({
            label: 'worker k = ' + kk,
            cells: ccells,
            kind: 'solver',
            shape: 'col',
          });
        }
      }
    }
    return dispatches;
  }

  // SVG coordinate helpers
  function colX(c) { return PAD_X + c * (CELL + GAP_X) + CELL / 2; }
  function rowY(r) { return PAD_TOP + r * (CELL + GAP_Y) + CELL / 2; }

  function escTxt(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  function renderSvg(K, M, mode, step, disp) {
    var W = (K + 1) * CELL + K * GAP_X + 2 * PAD_X;
    var H = (M + 1) * CELL + M * GAP_Y + PAD_TOP + PAD_BOTTOM;

    var svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="xMidYMin meet" xmlns="http://www.w3.org/2000/svg" role="img">';

    // Definitions: arrow markers and glow filter
    svg += '<defs>';
    svg += '<marker id="arr-stu" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        +  '<path d="M0,0 L10,5 L0,10 Z" fill="' + STU_ARROW + '"/></marker>';
    svg += '<marker id="arr-sol" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        +  '<path d="M0,0 L10,5 L0,10 Z" fill="' + SOL_ARROW + '"/></marker>';
    svg += '<filter id="glow" x="-50%" y="-50%" width="200%" height="200%">'
        +  '<feGaussianBlur stdDeviation="3" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>'
        +  '</filter>';
    svg += '</defs>';

    // Active / done sets
    var activeSet = {}, doneSet = {};
    for (var s = 0; s < disp.length; s++) {
      var bag = (s === step) ? activeSet : (s < step ? doneSet : null);
      if (!bag) continue;
      for (var i = 0; i < disp[s].cells.length; i++) {
        var c = disp[s].cells[i];
        bag[c[0] + ':' + c[1]] = true;
      }
    }

    // Dispatch highlight bracket (drawn first, behind cells)
    if (disp.length > 0 && step < disp.length) {
      var dcur = disp[step];
      var minC = Infinity, maxC = -Infinity, minR = Infinity, maxR = -Infinity;
      for (var di = 0; di < dcur.cells.length; di++) {
        var dc = dcur.cells[di];
        minC = Math.min(minC, dc[0]); maxC = Math.max(maxC, dc[0]);
        minR = Math.min(minR, dc[1]); maxR = Math.max(maxR, dc[1]);
      }
      var bx = colX(minC) - CELL / 2 - 10;
      var by = rowY(minR) - CELL / 2 - 10;
      var bw = colX(maxC) - colX(minC) + CELL + 20;
      var bh = rowY(maxR) - rowY(minR) + CELL + 20;
      svg += '<rect x="' + bx + '" y="' + by + '" width="' + bw + '" height="' + bh + '" rx="14" ry="14" '
          +  'fill="rgba(217,93,57,0.07)" stroke="' + ACT_STROKE + '" stroke-width="2.5" stroke-dasharray="7 5"/>';

      // Dispatch label above bracket
      var lx = bx + bw / 2;
      var ly = by - 10;
      var batchTxt = (mode === 'state') ? (dcur.cells.length + '× B') : '1× B';
      svg += '<text x="' + lx + '" y="' + ly + '" text-anchor="middle" '
          +  'font-size="13" font-weight="800" fill="#b04020" font-family="Google Sans, Noto Sans, sans-serif">'
          +  'Dispatch ' + (step + 1) + ' / ' + disp.length + '  ·  ' + escTxt(dcur.label) + '  ·  batch ' + batchTxt
          +  '</text>';
    }

    // Student rollout arrows (horizontal)
    for (var c1 = 0; c1 < K; c1++) {
      var x1 = colX(c1) + CELL / 2 + 2;
      var x2 = colX(c1 + 1) - CELL / 2 - 6;
      var yh = rowY(0);
      svg += '<line x1="' + x1 + '" y1="' + yh + '" x2="' + x2 + '" y2="' + yh + '" '
          +  'stroke="' + STU_ARROW + '" stroke-width="2.4" marker-end="url(#arr-stu)"/>';
    }

    // Solver chain arrows (vertical): from row r down to row r+1 (r = 0..m_c-1)
    for (var c2 = 0; c2 < K; c2++) {
      var m_c = mk(c2, K, M);
      for (var r = 0; r < m_c; r++) {
        var vx = colX(c2);
        var y1v = rowY(r) + CELL / 2 + 2;
        var y2v = rowY(r + 1) - CELL / 2 - 6;
        svg += '<line x1="' + vx + '" y1="' + y1v + '" x2="' + vx + '" y2="' + y2v + '" '
            +  'stroke="' + SOL_ARROW + '" stroke-width="2.2" '
            +  (r === 0 ? '' : 'stroke-dasharray="5 3" ')
            +  'marker-end="url(#arr-sol)"/>';
      }
    }

    // Student cells (squares)
    for (var sc = 0; sc <= K; sc++) {
      var sx = colX(sc) - CELL / 2;
      var sy = rowY(0) - CELL / 2;
      svg += '<g>';
      svg += '<rect x="' + sx + '" y="' + sy + '" width="' + CELL + '" height="' + CELL + '" '
          +  'rx="9" ry="9" fill="' + STU_FILL + '" stroke="' + STU_STROKE + '" stroke-width="2"/>';
      svg += '<text x="' + colX(sc) + '" y="' + rowY(0) + '" text-anchor="middle" dominant-baseline="central" '
          +  'font-size="20" font-weight="700" fill="' + STU_TEXT + '" font-family="Google Sans, Noto Sans, sans-serif">'
          +  'û' + sub(sc) + '</text>';
      svg += '</g>';
    }

    // Solver cells (circles)
    for (var ck = 0; ck < K; ck++) {
      var mk_val = mk(ck, K, M);
      for (var jj = 1; jj <= mk_val; jj++) {
        var ccx = colX(ck);
        var ccy = rowY(jj);
        var key = ck + ':' + jj;
        var isActive = !!activeSet[key];
        var isDone = !!doneSet[key];

        var opacity = isDone ? 0.45 : 1;
        var strokeW = isActive ? 3.2 : 2;
        var stroke  = isActive ? ACT_STROKE : SOL_STROKE;

        svg += '<g opacity="' + opacity + '">';
        if (isActive) {
          svg += '<circle cx="' + ccx + '" cy="' + ccy + '" r="' + (CELL / 2 + 6) + '" '
              +  'fill="' + ACT_GLOW + '" opacity="0.16"/>';
        }
        svg += '<circle cx="' + ccx + '" cy="' + ccy + '" r="' + (CELL / 2) + '" '
            +  'fill="' + SOL_FILL + '" stroke="' + stroke + '" stroke-width="' + strokeW + '"'
            +  (isActive ? ' filter="url(#glow)"' : '')
            +  '/>';
        // Label: italic S + Unicode superscript + (û + subscript + )
        svg += '<text x="' + ccx + '" y="' + ccy + '" text-anchor="middle" dominant-baseline="central" '
            +  'font-size="15" font-weight="700" fill="' + SOL_TEXT + '" font-family="Google Sans, Noto Sans, sans-serif">'
            +  '<tspan font-style="italic" font-weight="800">S</tspan>'
            +  '<tspan font-size="11" baseline-shift="super">' + jj + '</tspan>'
            +  '(û<tspan font-size="11" baseline-shift="sub">' + ck + '</tspan>)'
            +  '</text>';
        svg += '</g>';
      }
    }

    svg += '</svg>';
    return svg;
  }

  function updateStats(K, M, mode, disp) {
    var mks = [], total = 0;
    for (var k = 0; k < K; k++) { var v = mk(k, K, M); mks.push(v); total += v; }
    dKOut.textContent = K;
    dMOut.textContent = M;
    dMks.textContent = mks.join(', ');
    dTotal.textContent = total + '  (= ' + mks.join(' + ') + ')';
    dCount.textContent = disp.length + '   (' + (mode === 'state' ? 'one per depth j' : 'one per branch k') + ')';
    if (mode === 'state') {
      dBatches.textContent = disp.map(function (d) { return d.cells.length + 'B'; }).join('   ·   ');
    } else {
      dBatches.textContent = K + ' workers × 1B  (parallel)';
    }
  }

  function render() {
    var K = dState.K, M = dState.M, mode = dState.mode;
    var disp = makeSchedule(K, M, mode);

    if (dState.step >= disp.length) dState.step = Math.max(0, disp.length - 1);
    if (dState.step < 0) dState.step = 0;

    dPrev.disabled = (dState.step === 0);
    dNext.disabled = (dState.step >= disp.length - 1);

    if (disp.length === 0) {
      dStepLbl.textContent = '—';
    } else {
      var d = disp[dState.step];
      var batchTxt = (mode === 'state') ? (d.cells.length + 'B') : '1B';
      dStepLbl.textContent = 'Dispatch ' + (dState.step + 1) + ' / ' + disp.length +
                             '  ·  ' + d.label + '  ·  batch ' + batchTxt;
    }

    updateStats(K, M, mode, disp);
    dCanvas.innerHTML = renderSvg(K, M, mode, dState.step, disp);
  }

  function setMode(mode) {
    if (dState.mode === mode) return;
    dState.mode = mode;
    dState.step = 0;
    dModeBtns.forEach(function (b) {
      b.classList.toggle('is-active', b.getAttribute('data-mode') === mode);
    });
    stopPlay();
    render();
  }

  function stepDelta(delta) {
    var disp = makeSchedule(dState.K, dState.M, dState.mode);
    if (disp.length === 0) return;
    dState.step = ((dState.step + delta) % disp.length + disp.length) % disp.length;
    render();
  }

  function isPlaying() { return playInterval !== null; }

  function stopPlay() {
    if (playInterval !== null) {
      clearInterval(playInterval);
      playInterval = null;
    }
    dPlay.innerHTML = '▶︎ Play';
    dPlay.setAttribute('aria-pressed', 'false');
  }

  function startPlay() {
    if (playInterval !== null) return;
    dPlay.innerHTML = '❙❙ Pause';
    dPlay.setAttribute('aria-pressed', 'true');
    playInterval = setInterval(function () {
      var disp = makeSchedule(dState.K, dState.M, dState.mode);
      if (disp.length === 0) { stopPlay(); return; }
      dState.step = (dState.step + 1) % disp.length;
      render();
    }, PLAY_MS);
  }

  // Wire up controls
  dKSlider.addEventListener('input', function () {
    var v = parseInt(dKSlider.value, 10);
    if (v !== dState.K) {
      dState.K = v;
      dState.step = 0;
      stopPlay();
      render();
    }
  });
  dMSlider.addEventListener('input', function () {
    var v = parseInt(dMSlider.value, 10);
    if (v !== dState.M) {
      dState.M = v;
      dState.step = 0;
      stopPlay();
      render();
    }
  });
  dModeBtns.forEach(function (b) {
    b.addEventListener('click', function () { setMode(b.getAttribute('data-mode')); });
  });
  dPrev.addEventListener('click', function () { stopPlay(); stepDelta(-1); });
  dNext.addEventListener('click', function () { stopPlay(); stepDelta(+1); });
  dReset.addEventListener('click', function () { stopPlay(); dState.step = 0; render(); });
  dPlay.addEventListener('click', function (e) {
    e.preventDefault();
    if (isPlaying()) {
      stopPlay();
    } else {
      startPlay();
    }
  });

  // Initial render
  stopPlay();
  render();
}


/* ────────────────────────────────────────────────────────────────
 *  Gradient training flow (SVG)
 *
 *  Shows how each solver target S^j(û_k) pairs with student
 *  prediction û_{k+j+1} in the loss, plus gradient flow in
 *  BPTT vs DAgger modes.
 *
 *  Key code correspondence (trainer.py _compute_multistep_loss):
 *    state_idx = k + j + 1   ← the DIAGONAL connection
 *    loss += w_j * ℓ(states[state_idx], solver_targets[k][j])
 *    where w_j = γ^k · λ^j
 * ──────────────────────────────────────────────────────────────── */
function initGradientDemo() {
  var gRoot = document.getElementById('sat-gradient-demo');
  if (!gRoot) return;

  var gCanvas   = document.getElementById('grad-canvas');
  var gKSlider  = document.getElementById('grad-K');
  var gMSlider  = document.getElementById('grad-M');
  var gKOut     = document.getElementById('grad-K-val');
  var gMOut     = document.getElementById('grad-M-val');
  var gPrev     = document.getElementById('grad-prev');
  var gNext     = document.getElementById('grad-next');
  var gPlay     = document.getElementById('grad-play');
  var gReset    = document.getElementById('grad-reset');
  var gStepLbl  = document.getElementById('grad-step-label');
  var gModeBtns = gRoot.querySelectorAll('.sat-grad-btn');
  var gTerms       = document.getElementById('grad-terms');
  var gDepth       = document.getElementById('grad-depth');
  var gWeights     = document.getElementById('grad-weights');
  var gSolverTotal = document.getElementById('grad-solver-total');

  var SUB = '₀₁₂₃₄₅₆₇₈₉';
  var SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹';
  function sub(n) { return String(n).split('').map(function (c) { return SUB[+c] || c; }).join(''); }
  function sup(n) { return String(n).split('').map(function (c) { return SUP[+c] || c; }).join(''); }

  // Visual constants (match dispatch demo)
  var CELL = 64;
  var GAP_X = 36;
  var GAP_Y = 34;
  var PAD_X = 18;
  var PAD_TOP = 34;
  var PAD_BOTTOM = 24;

  // Palette
  var STU_FILL   = '#cfe1f3';
  var STU_STROKE = '#4f86b9';
  var STU_TEXT   = '#15324a';
  var SOL_FILL   = '#fbe3cf';
  var SOL_STROKE = '#c97744';
  var SOL_TEXT   = '#6a2b0c';
  var STU_ARROW  = '#4f86b9';
  var SOL_ARROW  = '#c97744';

  // Loss/gradient colors (green for loss, distinct from solver orange)
  var LOSS_COLOR     = '#2e9e5a';
  var LOSS_GLOW      = 'rgba(46,158,90,0.12)';
  var GRAD_COLOR     = '#3a7bd5';
  var GRAD_COLOR_DIM = 'rgba(58,123,213,0.35)';
  var DETACH_COLOR   = '#999';
  var ACTIVE_BG      = 'rgba(46,158,90,0.07)';
  var ACTIVE_STROKE  = '#2e9e5a';

  // State
  var gState = {
    K: parseInt(gKSlider.value, 10) || 6,
    M: parseInt(gMSlider.value, 10) || 3,
    mode: 'bptt',  // 'bptt' or 'dagger'
    step: -1,      // -1 = show all, 0..K-1 = highlight branch k
  };
  var playInterval = null;
  var PLAY_MS = 1100;

  function mk(k, K, M) { return Math.min(M, K - k); }

  // All loss pairings: returns [{k, j, stateIdx, weight_label}]
  function allPairings(K, M) {
    var pairs = [];
    for (var k = 0; k < K; k++) {
      var m = mk(k, K, M);
      for (var j = 1; j <= m; j++) {
        var idx = k + j;
        if (idx > K) break;
        pairs.push({ k: k, j: j, stateIdx: idx, weight: 'γ' + sup(k) + '·λ' + sup(j - 1) });
      }
    }
    return pairs;
  }

  // SVG coordinate helpers
  function colX(c) { return PAD_X + c * (CELL + GAP_X) + CELL / 2; }
  function rowY(r) { return PAD_TOP + r * (CELL + GAP_Y) + CELL / 2; }

  function renderGradSvg(K, M, mode, step) {
    var W = (K + 1) * CELL + K * GAP_X + 2 * PAD_X;
    var H = (M + 1) * CELL + M * GAP_Y + PAD_TOP + PAD_BOTTOM;
    var pairs = allPairings(K, M);

    var svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="xMidYMin meet" xmlns="http://www.w3.org/2000/svg" role="img">';

    // Defs
    svg += '<defs>';
    // Student chain arrow (blue)
    svg += '<marker id="arr-grad-stu" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        +  '<path d="M0,0 L10,5 L0,10 Z" fill="' + STU_ARROW + '"/></marker>';
    // Solver chain arrow (orange)
    svg += '<marker id="arr-grad-sol" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        +  '<path d="M0,0 L10,5 L0,10 Z" fill="' + SOL_ARROW + '"/></marker>';
    // Loss arrow (red-orange, diagonal)
    svg += '<marker id="arr-loss" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
        +  '<path d="M0,0 L10,5 L0,10 Z" fill="' + LOSS_COLOR + '"/></marker>';
    // Gradient arrow (blue)
    svg += '<marker id="arr-grad" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">'
        +  '<path d="M0,0 L10,5 L0,10 Z" fill="' + GRAD_COLOR + '"/></marker>';
    svg += '<filter id="glow-g" x="-50%" y="-50%" width="200%" height="200%">'
        +  '<feGaussianBlur stdDeviation="3" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>'
        +  '</filter>';
    svg += '</defs>';

    // ── Highlight bracket for active branch k ──
    if (step >= 0 && step < K) {
      var m_step = mk(step, K, M);
      if (m_step > 0) {
        // Bracket covers: column step rows 0..m_step, plus target columns step+1..step+m_step row 0
        var minCol = step;
        var maxCol = Math.min(step + m_step, K);
        var bx = colX(minCol) - CELL / 2 - 10;
        var by = rowY(0) - CELL / 2 - 10;
        var bw = colX(maxCol) - colX(minCol) + CELL + 20;
        var bh = rowY(m_step) - rowY(0) + CELL + 20;
        svg += '<rect x="' + bx + '" y="' + by + '" width="' + bw + '" height="' + bh + '" rx="14" ry="14" '
            +  'fill="' + ACTIVE_BG + '" stroke="' + ACTIVE_STROKE + '" stroke-width="2.5" stroke-dasharray="7 5"/>';

        // Branch label
        var lx = bx + bw / 2;
        var ly = by - 10;
        svg += '<text x="' + lx + '" y="' + ly + '" text-anchor="middle" '
            +  'font-size="13" font-weight="800" fill="#1e7a42" font-family="Google Sans, Noto Sans, sans-serif">'
            +  'Branch k = ' + step + '  ·  ' + m_step + ' loss terms'
            +  '</text>';
      }
    }

    // ── Gradient chain along student row ──
    if (mode === 'bptt') {
      // BPTT: solid gradient arrows with depth labels
      for (var g = 0; g < K; g++) {
        var gx1 = colX(g) + CELL / 2 + 2;
        var gx2 = colX(g + 1) - CELL / 2 - 6;
        var gy  = rowY(0) + CELL / 2 + 12;
        var isInactive = (step >= 0 && (g < step || g >= step + mk(step, K, M)));
        var gcolor = isInactive ? GRAD_COLOR_DIM : GRAD_COLOR;
        svg += '<line x1="' + gx2 + '" y1="' + gy + '" x2="' + gx1 + '" y2="' + gy + '" '
            +  'stroke="' + gcolor + '" stroke-width="2" marker-end="url(#arr-grad)"/>';
        // Depth label
        var gmid = (gx1 + gx2) / 2;
        svg += '<text x="' + gmid + '" y="' + (gy + 13) + '" text-anchor="middle" '
            +  'font-size="10" font-weight="700" fill="' + gcolor + '" font-family="Google Sans, Noto Sans, sans-serif">'
            +  '∇' + '</text>';
      }
    } else {
      // DAgger: dashed lines with detach markers
      for (var dg = 0; dg < K; dg++) {
        var dx1 = colX(dg) + CELL / 2 + 2;
        var dx2 = colX(dg + 1) - CELL / 2 - 6;
        var dy  = rowY(0) + CELL / 2 + 12;
        svg += '<line x1="' + dx1 + '" y1="' + dy + '" x2="' + dx2 + '" y2="' + dy + '" '
            +  'stroke="' + DETACH_COLOR + '" stroke-width="1.8" stroke-dasharray="4 4"/>';
        // Detach symbol (scissors ✂)
        var dmid = (dx1 + dx2) / 2;
        svg += '<text x="' + dmid + '" y="' + (dy + 13) + '" text-anchor="middle" '
            +  'font-size="10" font-weight="700" fill="' + DETACH_COLOR + '" font-family="Google Sans, Noto Sans, sans-serif">'
            +  '✂' + '</text>';
      }
    }

    // ── Student rollout arrows (horizontal) ──
    for (var c1 = 0; c1 < K; c1++) {
      var x1 = colX(c1) + CELL / 2 + 2;
      var x2 = colX(c1 + 1) - CELL / 2 - 6;
      var yh = rowY(0);
      svg += '<line x1="' + x1 + '" y1="' + yh + '" x2="' + x2 + '" y2="' + yh + '" '
          +  'stroke="' + STU_ARROW + '" stroke-width="2.4" marker-end="url(#arr-grad-stu)"/>';
    }

    // ── Solver chain arrows (vertical) ──
    for (var c2 = 0; c2 < K; c2++) {
      var m_c = mk(c2, K, M);
      for (var r = 0; r < m_c; r++) {
        var vx = colX(c2);
        var y1v = rowY(r) + CELL / 2 + 2;
        var y2v = rowY(r + 1) - CELL / 2 - 6;
        var dim = (step >= 0 && c2 !== step);
        svg += '<line x1="' + vx + '" y1="' + y1v + '" x2="' + vx + '" y2="' + y2v + '" '
            +  'stroke="' + SOL_ARROW + '" stroke-width="2.2" '
            +  'opacity="' + (dim ? '0.25' : '1') + '" '
            +  (r === 0 ? '' : 'stroke-dasharray="5 3" ')
            +  'marker-end="url(#arr-grad-sol)"/>';
      }
    }

    // ── Diagonal loss arrows (THE KEY VISUAL) ──
    for (var pi = 0; pi < pairs.length; pi++) {
      var p = pairs[pi];
      var isActive = (step < 0) || (p.k === step);
      if (!isActive) continue;

      // Arrow from S^j(û_k) at (col=k, row=j) → û_{k+j} at (col=k+j, row=0)
      var srcX = colX(p.k);
      var srcY = rowY(p.j);
      var dstX = colX(p.stateIdx);
      var dstY = rowY(0);

      // Compute direction for offset from circle/square edge
      var dx = dstX - srcX;
      var dy = dstY - srcY;
      var dist = Math.sqrt(dx * dx + dy * dy);
      var nx = dx / dist;
      var ny = dy / dist;

      // Start from circle edge, end at square edge
      var r = CELL / 2 + 3;
      var ax1 = srcX + nx * r;
      var ay1 = srcY + ny * r;
      var ax2 = dstX - nx * (CELL / 2 + 6);
      var ay2 = dstY - ny * (CELL / 2 + 6);

      // Loss arrow (curved for visual clarity)
      var midLX = (ax1 + ax2) / 2;
      var midLY = (ay1 + ay2) / 2 - 6;
      svg += '<path d="M' + ax1 + ',' + ay1 + ' Q' + midLX + ',' + midLY + ' ' + ax2 + ',' + ay2 + '" '
          +  'fill="none" stroke="' + LOSS_COLOR + '" stroke-width="2.2" '
          +  'stroke-dasharray="6 3" opacity="0.85" marker-end="url(#arr-loss)"/>';

      // Weight label along the arrow
      var labelX = midLX + 10;
      var labelY = midLY + 2;
      svg += '<text x="' + labelX + '" y="' + labelY + '" text-anchor="middle" '
          +  'font-size="9.5" font-weight="700" fill="' + LOSS_COLOR + '" opacity="0.9" '
          +  'font-family="Google Sans, Noto Sans, sans-serif">'
          +  p.weight + '</text>';
    }

    // ── Student cells (squares) ──
    for (var sc = 0; sc <= K; sc++) {
      var sx = colX(sc) - CELL / 2;
      var sy = rowY(0) - CELL / 2;
      // Highlight targets of current branch
      var isTarget = false;
      if (step >= 0) {
        var m_s = mk(step, K, M);
        isTarget = (sc > step && sc <= step + m_s);
      }
      svg += '<g>';
      if (isTarget) {
        svg += '<rect x="' + (sx - 4) + '" y="' + (sy - 4) + '" width="' + (CELL + 8) + '" height="' + (CELL + 8) + '" '
            +  'rx="12" ry="12" fill="' + LOSS_GLOW + '" stroke="' + LOSS_COLOR + '" stroke-width="1.5" stroke-dasharray="4 2"/>';
      }
      svg += '<rect x="' + sx + '" y="' + sy + '" width="' + CELL + '" height="' + CELL + '" '
          +  'rx="9" ry="9" fill="' + STU_FILL + '" stroke="' + STU_STROKE + '" stroke-width="2"/>';
      // Label
      var label = (sc === 0) ? 'u' + sub(0) : 'û' + sub(sc);
      svg += '<text x="' + colX(sc) + '" y="' + rowY(0) + '" text-anchor="middle" dominant-baseline="central" '
          +  'font-size="20" font-weight="700" fill="' + STU_TEXT + '" font-family="Google Sans, Noto Sans, sans-serif">'
          +  label + '</text>';
      // Gradient depth badge (BPTT only)
      if (mode === 'bptt' && sc > 0) {
        var bdgX = colX(sc) + CELL / 2 - 4;
        var bdgY = rowY(0) - CELL / 2 - 2;
        svg += '<rect x="' + (bdgX - 12) + '" y="' + (bdgY - 9) + '" width="24" height="16" rx="4" '
            +  'fill="' + GRAD_COLOR + '" opacity="0.85"/>';
        svg += '<text x="' + bdgX + '" y="' + (bdgY + 1) + '" text-anchor="middle" dominant-baseline="central" '
            +  'font-size="9" font-weight="800" fill="#fff" font-family="Google Sans, Noto Sans, sans-serif">'
            +  'd=' + sc + '</text>';
      }
      if (mode === 'dagger' && sc > 0) {
        var bdgX2 = colX(sc) + CELL / 2 - 4;
        var bdgY2 = rowY(0) - CELL / 2 - 2;
        svg += '<rect x="' + (bdgX2 - 12) + '" y="' + (bdgY2 - 9) + '" width="24" height="16" rx="4" '
            +  'fill="' + DETACH_COLOR + '" opacity="0.7"/>';
        svg += '<text x="' + bdgX2 + '" y="' + (bdgY2 + 1) + '" text-anchor="middle" dominant-baseline="central" '
            +  'font-size="9" font-weight="800" fill="#fff" font-family="Google Sans, Noto Sans, sans-serif">'
            +  'd=1</text>';
      }
      svg += '</g>';
    }

    // ── Solver cells (circles) ──
    for (var ck = 0; ck < K; ck++) {
      var mk_val = mk(ck, K, M);
      for (var jj = 1; jj <= mk_val; jj++) {
        var ccx = colX(ck);
        var ccy = rowY(jj);
        var dim2 = (step >= 0 && ck !== step);
        var isHighlit = (step >= 0 && ck === step);

        svg += '<g opacity="' + (dim2 ? '0.25' : '1') + '">';
        if (isHighlit) {
          svg += '<circle cx="' + ccx + '" cy="' + ccy + '" r="' + (CELL / 2 + 6) + '" '
              +  'fill="' + LOSS_COLOR + '" opacity="0.14"/>';
        }
        svg += '<circle cx="' + ccx + '" cy="' + ccy + '" r="' + (CELL / 2) + '" '
            +  'fill="' + SOL_FILL + '" stroke="' + (isHighlit ? LOSS_COLOR : SOL_STROKE) + '" '
            +  'stroke-width="' + (isHighlit ? '3' : '2') + '"'
            +  (isHighlit ? ' filter="url(#glow-g)"' : '')
            +  '/>';
        svg += '<text x="' + ccx + '" y="' + ccy + '" text-anchor="middle" dominant-baseline="central" '
            +  'font-size="15" font-weight="700" fill="' + SOL_TEXT + '" font-family="Google Sans, Noto Sans, sans-serif">'
            +  '<tspan font-style="italic" font-weight="800">S</tspan>'
            +  '<tspan font-size="11" baseline-shift="super">' + jj + '</tspan>'
            +  '(û<tspan font-size="11" baseline-shift="sub">' + ck + '</tspan>)'
            +  '</text>';
        svg += '</g>';
      }
    }

    // ── "ℓ" annotation on active arrows ──
    if (step >= 0 && step < K) {
      var activePairs = pairs.filter(function (pp) { return pp.k === step; });
      for (var ai = 0; ai < activePairs.length; ai++) {
        var ap = activePairs[ai];
        var asrcX = colX(ap.k);
        var asrcY = rowY(ap.j);
        var adstX = colX(ap.stateIdx);
        var adstY = rowY(0);
        // Place ℓ symbol near the destination end
        var lbX = adstX - 16;
        var lbY = (asrcY + adstY) / 2 + 4;
        svg += '<text x="' + lbX + '" y="' + lbY + '" text-anchor="middle" '
            +  'font-size="14" font-weight="800" font-style="italic" fill="' + LOSS_COLOR + '" '
            +  'font-family="Google Sans, Noto Sans, sans-serif">ℓ</text>';
      }
    }

    svg += '</svg>';
    return svg;
  }

  function updateGradStats(K, M, mode, step) {
    var pairs = allPairings(K, M);
    var activePairs = (step < 0) ? pairs : pairs.filter(function (p) { return p.k === step; });

    // Solver targets total (sum of m_k)
    var mks = [], total = 0;
    for (var k = 0; k < K; k++) { var v = mk(k, K, M); mks.push(v); total += v; }
    gSolverTotal.textContent = total + '  (= ' + mks.join(' + ') + ')';

    // Loss terms (active / total)
    gTerms.textContent = activePairs.length + ' / ' + pairs.length + ' active';

    // Gradient depth
    if (mode === 'bptt') {
      if (activePairs.length > 0) {
        var depths = activePairs.map(function (p) { return p.stateIdx; });
        var dmin = Math.min.apply(null, depths);
        var dmax = Math.max.apply(null, depths);
        gDepth.textContent = 'BPTT depth ' + dmin + '–' + dmax + ' Jacobians';
      } else {
        gDepth.textContent = '—';
      }
    } else {
      gDepth.textContent = 'DAgger: depth = 1 (all detached)';
    }

    // Weight badges (combined into the loss terms box)
    var whtml = activePairs.map(function (p) {
      return '<span class="sat-grad-weight-tag">ℓ(û' + sub(p.stateIdx) + ', S' + sup(p.j) + '(û' + sub(p.k) + '))  ' + p.weight + '</span>';
    }).join(' ');
    gWeights.innerHTML = whtml || '<span style="color:#999">—</span>';
  }

  function renderGrad() {
    var K = gState.K, M = gState.M, mode = gState.mode, step = gState.step;

    gKOut.textContent = K;
    gMOut.textContent = M;

    gPrev.disabled = (step <= -1);
    gNext.disabled = (step >= K - 1);

    if (step < 0) {
      gStepLbl.textContent = 'All branches  ·  ' + allPairings(K, M).length + ' loss terms';
    } else {
      var m_step = mk(step, K, M);
      gStepLbl.textContent = 'Branch k = ' + step + '  ·  ' + m_step + ' loss terms  ·  targets û' + sub(step + 1) + '…û' + sub(step + m_step);
    }

    updateGradStats(K, M, mode, step);
    gCanvas.innerHTML = renderGradSvg(K, M, mode, step);
  }

  function setGradMode(mode) {
    if (gState.mode === mode) return;
    gState.mode = mode;
    gModeBtns.forEach(function (b) {
      b.classList.toggle('is-active', b.getAttribute('data-mode') === mode);
    });
    stopGradPlay();
    renderGrad();
  }

  function gradStepDelta(delta) {
    var newStep = gState.step + delta;
    if (newStep < -1) newStep = -1;
    if (newStep >= gState.K) newStep = gState.K - 1;
    gState.step = newStep;
    renderGrad();
  }

  function isGradPlaying() { return playInterval !== null; }

  function stopGradPlay() {
    if (playInterval !== null) {
      clearInterval(playInterval);
      playInterval = null;
    }
    gPlay.innerHTML = '▶︎ Play';
    gPlay.setAttribute('aria-pressed', 'false');
  }

  function startGradPlay() {
    if (playInterval !== null) return;
    gPlay.innerHTML = '❙❙ Pause';
    gPlay.setAttribute('aria-pressed', 'true');
    playInterval = setInterval(function () {
      gState.step++;
      if (gState.step >= gState.K) gState.step = -1;
      renderGrad();
    }, PLAY_MS);
  }

  // Wire controls
  gKSlider.addEventListener('input', function () {
    var v = parseInt(gKSlider.value, 10);
    if (v !== gState.K) {
      gState.K = v;
      gState.step = -1;
      stopGradPlay();
      renderGrad();
    }
  });
  gMSlider.addEventListener('input', function () {
    var v = parseInt(gMSlider.value, 10);
    if (v !== gState.M) {
      gState.M = v;
      gState.step = -1;
      stopGradPlay();
      renderGrad();
    }
  });
  gModeBtns.forEach(function (b) {
    b.addEventListener('click', function () { setGradMode(b.getAttribute('data-mode')); });
  });
  gPrev.addEventListener('click', function () { stopGradPlay(); gradStepDelta(-1); });
  gNext.addEventListener('click', function () { stopGradPlay(); gradStepDelta(1); });
  gReset.addEventListener('click', function () { stopGradPlay(); gState.step = -1; renderGrad(); });
  gPlay.addEventListener('click', function (e) {
    e.preventDefault();
    if (isGradPlaying()) { stopGradPlay(); } else { startGradPlay(); }
  });

  // Initial render
  stopGradPlay();
  renderGrad();
}



/* ────────────────────────────────────────────────────────────────
 *  Alpha-slider (SaT loss spectrum)
 * ──────────────────────────────────────────────────────────────── */
function initAlphaDemo() {
  var slider   = document.getElementById('alpha-slider');
  if (!slider) return;
  var output   = document.getElementById('alpha-output');
  var dynSeg   = document.getElementById('alpha-dyn-seg');
  var anchSeg  = document.getElementById('alpha-anchor-seg');
  var dynVal   = document.getElementById('alpha-dyn-val');
  var anchVal  = document.getElementById('alpha-anchor-val');
  var explain  = document.getElementById('alpha-explainer');
  var presets  = document.querySelectorAll('#alpha-demo .rebase-angle');

  function describe(alpha) {
    if (alpha <= 0.001) {
      return '<strong>SaT-0 &mdash; pure on-policy solver correction.</strong> The student learns exclusively from the teacher\'s evaluation of its own visited states. Best on 6 of 7 in-distribution tasks and on all 7 OOD tasks.';
    }
    if (alpha >= 0.999) {
      return '<strong>SaT-1 &mdash; uniformly weighted unrolled SFT.</strong> No on-policy correction signal; the targets come from the pre-computed reference trajectory.';
    }
    if (Math.abs(alpha - 0.5) < 0.02) {
      return '<strong>SaT-.5 &mdash; balanced.</strong> The dynamics loss teaches the model to recover from its own errors; the anchor loss guides it back toward the reference trajectory. Best on KS3D and on several 2D model&ndash;task pairs.';
    }
    if (alpha < 0.5) {
      return 'Mostly on-policy dynamics loss with a small reference anchor. Closer to SaT-0; the student is corrected primarily on its own visited states, with a light off-policy nudge toward the reference trajectory.';
    }
    return 'Mostly off-policy anchor loss with a small dynamics correction. Closer to SaT-1; the student is mainly aligned to the reference trajectory, with a light on-policy correction signal.';
  }

  function update(alpha) {
    var dyn    = 1 - alpha;
    var dynPct = Math.round(dyn * 100);
    var ancPct = 100 - dynPct;
    output.textContent  = alpha.toFixed(2);
    dynSeg.style.flex   = dyn + ' 0 0';
    anchSeg.style.flex  = alpha + ' 0 0';
    dynVal.textContent  = dynPct + '%';
    anchVal.textContent = ancPct + '%';
    explain.innerHTML   = describe(alpha);
    presets.forEach(function (b) {
      var a = parseFloat(b.getAttribute('data-alpha'));
      b.classList.toggle('is-active', Math.abs(a - alpha) < 0.005);
    });
  }

  slider.addEventListener('input', function () {
    update(parseInt(slider.value, 10) / 100);
  });
  presets.forEach(function (b) {
    b.addEventListener('click', function () {
      var a = parseFloat(b.getAttribute('data-alpha'));
      slider.value = Math.round(a * 100);
      update(a);
    });
  });
  update(0);
}


/* ────────────────────────────────────────────────────────────────
 *  Multi-step branching + dispatch (SVG)
 * ──────────────────────────────────────────────────────────────── */
function initDispatchDemo() {
  var dRoot = document.getElementById('sat-dispatch-demo');
  if (!dRoot) return;

  var dCanvas   = document.getElementById('dsp-canvas');
  var dKSlider  = document.getElementById('dsp-K');
  var dMSlider  = document.getElementById('dsp-M');
  var dKOut     = document.getElementById('dsp-K-val');
  var dMOut     = document.getElementById('dsp-M-val');
  var dPrev     = document.getElementById('dsp-prev');
  var dNext     = document.getElementById('dsp-next');
  var dPlay     = document.getElementById('dsp-play');
  var dReset    = document.getElementById('dsp-reset');
  var dStepLbl  = document.getElementById('dsp-step-label');
  var dModeBtns = dRoot.querySelectorAll('.sat-mode-btn');
  var dMks      = document.getElementById('dsp-mks');
  var dTotal    = document.getElementById('dsp-total');
  var dCount    = document.getElementById('dsp-count');
  var dBatches  = document.getElementById('dsp-batches');

  var SUB = '₀₁₂₃₄₅₆₇₈₉';
  var SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹';
  function sub(n) { return String(n).split('').map(function (c) { return SUB[+c] || c; }).join(''); }
  function sup(n) { return String(n).split('').map(function (c) { return SUP[+c] || c; }).join(''); }

  // Visual constants
  var CELL = 64;
  var GAP_X = 36;
  var GAP_Y = 34;
  var PAD_X = 18;
  var PAD_TOP = 34;       // room for dispatch label above grid
  var PAD_BOTTOM = 18;

  // Palette
  var STU_FILL = '#cfe1f3';
  var STU_STROKE = '#4f86b9';
  var STU_TEXT = '#15324a';
  var SOL_FILL = '#fbe3cf';
  var SOL_STROKE = '#c97744';
  var SOL_TEXT = '#6a2b0c';
  var ACT_STROKE = '#d95d39';
  var ACT_GLOW = '#d95d39';
  var STU_ARROW = '#4f86b9';
  var SOL_ARROW = '#c97744';

  // State
  var dState = {
    K: parseInt(dKSlider.value, 10) || 6,
    M: parseInt(dMSlider.value, 10) || 3,
    mode: 'state',
    step: 0,
  };
  var playInterval = null;
  var PLAY_MS = 850;

  function mk(k, K, M) { return Math.min(M, K - k); }

  function makeSchedule(K, M, mode) {
    var dispatches = [];
    if (mode === 'state') {
      for (var j = 1; j <= M; j++) {
        var cells = [];
        for (var k = 0; k < K; k++) if (mk(k, K, M) >= j) cells.push([k, j]);
        if (cells.length > 0) {
          dispatches.push({
            label: 'depth j = ' + j,
            cells: cells,
            kind: 'state',
            shape: 'row',
          });
        }
      }
    } else {
      for (var kk = 0; kk < K; kk++) {
        var m = mk(kk, K, M);
        var ccells = [];
        for (var jj = 1; jj <= m; jj++) ccells.push([kk, jj]);
        if (ccells.length > 0) {
          dispatches.push({
            label: 'worker k = ' + kk,
            cells: ccells,
            kind: 'solver',
            shape: 'col',
          });
        }
      }
    }
    return dispatches;
  }

  // SVG coordinate helpers
  function colX(c) { return PAD_X + c * (CELL + GAP_X) + CELL / 2; }
  function rowY(r) { return PAD_TOP + r * (CELL + GAP_Y) + CELL / 2; }

  function escTxt(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  function renderSvg(K, M, mode, step, disp) {
    var W = (K + 1) * CELL + K * GAP_X + 2 * PAD_X;
    var H = (M + 1) * CELL + M * GAP_Y + PAD_TOP + PAD_BOTTOM;

    var svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="xMidYMin meet" xmlns="http://www.w3.org/2000/svg" role="img">';

    // Definitions: arrow markers and glow filter
    svg += '<defs>';
    svg += '<marker id="arr-stu" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        +  '<path d="M0,0 L10,5 L0,10 Z" fill="' + STU_ARROW + '"/></marker>';
    svg += '<marker id="arr-sol" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        +  '<path d="M0,0 L10,5 L0,10 Z" fill="' + SOL_ARROW + '"/></marker>';
    svg += '<filter id="glow" x="-50%" y="-50%" width="200%" height="200%">'
        +  '<feGaussianBlur stdDeviation="3" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>'
        +  '</filter>';
    svg += '</defs>';

    // Active / done sets
    var activeSet = {}, doneSet = {};
    for (var s = 0; s < disp.length; s++) {
      var bag = (s === step) ? activeSet : (s < step ? doneSet : null);
      if (!bag) continue;
      for (var i = 0; i < disp[s].cells.length; i++) {
        var c = disp[s].cells[i];
        bag[c[0] + ':' + c[1]] = true;
      }
    }

    // Dispatch highlight bracket (drawn first, behind cells)
    if (disp.length > 0 && step < disp.length) {
      var dcur = disp[step];
      var minC = Infinity, maxC = -Infinity, minR = Infinity, maxR = -Infinity;
      for (var di = 0; di < dcur.cells.length; di++) {
        var dc = dcur.cells[di];
        minC = Math.min(minC, dc[0]); maxC = Math.max(maxC, dc[0]);
        minR = Math.min(minR, dc[1]); maxR = Math.max(maxR, dc[1]);
      }
      var bx = colX(minC) - CELL / 2 - 10;
      var by = rowY(minR) - CELL / 2 - 10;
      var bw = colX(maxC) - colX(minC) + CELL + 20;
      var bh = rowY(maxR) - rowY(minR) + CELL + 20;
      svg += '<rect x="' + bx + '" y="' + by + '" width="' + bw + '" height="' + bh + '" rx="14" ry="14" '
          +  'fill="rgba(217,93,57,0.07)" stroke="' + ACT_STROKE + '" stroke-width="2.5" stroke-dasharray="7 5"/>';

      // Dispatch label above bracket
      var lx = bx + bw / 2;
      var ly = by - 10;
      var batchTxt = (mode === 'state') ? (dcur.cells.length + '× B') : '1× B';
      svg += '<text x="' + lx + '" y="' + ly + '" text-anchor="middle" '
          +  'font-size="13" font-weight="800" fill="#b04020" font-family="Google Sans, Noto Sans, sans-serif">'
          +  'Dispatch ' + (step + 1) + ' / ' + disp.length + '  ·  ' + escTxt(dcur.label) + '  ·  batch ' + batchTxt
          +  '</text>';
    }

    // Student rollout arrows (horizontal)
    for (var c1 = 0; c1 < K; c1++) {
      var x1 = colX(c1) + CELL / 2 + 2;
      var x2 = colX(c1 + 1) - CELL / 2 - 6;
      var yh = rowY(0);
      svg += '<line x1="' + x1 + '" y1="' + yh + '" x2="' + x2 + '" y2="' + yh + '" '
          +  'stroke="' + STU_ARROW + '" stroke-width="2.4" marker-end="url(#arr-stu)"/>';
    }

    // Solver chain arrows (vertical): from row r down to row r+1 (r = 0..m_c-1)
    for (var c2 = 0; c2 < K; c2++) {
      var m_c = mk(c2, K, M);
      for (var r = 0; r < m_c; r++) {
        var vx = colX(c2);
        var y1v = rowY(r) + CELL / 2 + 2;
        var y2v = rowY(r + 1) - CELL / 2 - 6;
        svg += '<line x1="' + vx + '" y1="' + y1v + '" x2="' + vx + '" y2="' + y2v + '" '
            +  'stroke="' + SOL_ARROW + '" stroke-width="2.2" '
            +  (r === 0 ? '' : 'stroke-dasharray="5 3" ')
            +  'marker-end="url(#arr-sol)"/>';
      }
    }

    // Student cells (squares)
    for (var sc = 0; sc <= K; sc++) {
      var sx = colX(sc) - CELL / 2;
      var sy = rowY(0) - CELL / 2;
      svg += '<g>';
      svg += '<rect x="' + sx + '" y="' + sy + '" width="' + CELL + '" height="' + CELL + '" '
          +  'rx="9" ry="9" fill="' + STU_FILL + '" stroke="' + STU_STROKE + '" stroke-width="2"/>';
      svg += '<text x="' + colX(sc) + '" y="' + rowY(0) + '" text-anchor="middle" dominant-baseline="central" '
          +  'font-size="20" font-weight="700" fill="' + STU_TEXT + '" font-family="Google Sans, Noto Sans, sans-serif">'
          +  'û' + sub(sc) + '</text>';
      svg += '</g>';
    }

    // Solver cells (circles)
    for (var ck = 0; ck < K; ck++) {
      var mk_val = mk(ck, K, M);
      for (var jj = 1; jj <= mk_val; jj++) {
        var ccx = colX(ck);
        var ccy = rowY(jj);
        var key = ck + ':' + jj;
        var isActive = !!activeSet[key];
        var isDone = !!doneSet[key];

        var opacity = isDone ? 0.45 : 1;
        var strokeW = isActive ? 3.2 : 2;
        var stroke  = isActive ? ACT_STROKE : SOL_STROKE;

        svg += '<g opacity="' + opacity + '">';
        if (isActive) {
          svg += '<circle cx="' + ccx + '" cy="' + ccy + '" r="' + (CELL / 2 + 6) + '" '
              +  'fill="' + ACT_GLOW + '" opacity="0.16"/>';
        }
        svg += '<circle cx="' + ccx + '" cy="' + ccy + '" r="' + (CELL / 2) + '" '
            +  'fill="' + SOL_FILL + '" stroke="' + stroke + '" stroke-width="' + strokeW + '"'
            +  (isActive ? ' filter="url(#glow)"' : '')
            +  '/>';
        // Label: italic S + Unicode superscript + (û + subscript + )
        svg += '<text x="' + ccx + '" y="' + ccy + '" text-anchor="middle" dominant-baseline="central" '
            +  'font-size="15" font-weight="700" fill="' + SOL_TEXT + '" font-family="Google Sans, Noto Sans, sans-serif">'
            +  '<tspan font-style="italic" font-weight="800">S</tspan>'
            +  '<tspan font-size="11" baseline-shift="super">' + jj + '</tspan>'
            +  '(û<tspan font-size="11" baseline-shift="sub">' + ck + '</tspan>)'
            +  '</text>';
        svg += '</g>';
      }
    }

    svg += '</svg>';
    return svg;
  }

  function updateStats(K, M, mode, disp) {
    var mks = [], total = 0;
    for (var k = 0; k < K; k++) { var v = mk(k, K, M); mks.push(v); total += v; }
    dKOut.textContent = K;
    dMOut.textContent = M;
    dMks.textContent = mks.join(', ');
    dTotal.textContent = total + '  (= ' + mks.join(' + ') + ')';
    dCount.textContent = disp.length + '   (' + (mode === 'state' ? 'one per depth j' : 'one per branch k') + ')';
    if (mode === 'state') {
      dBatches.textContent = disp.map(function (d) { return d.cells.length + 'B'; }).join('   ·   ');
    } else {
      dBatches.textContent = K + ' workers × 1B  (parallel)';
    }
  }

  function render() {
    var K = dState.K, M = dState.M, mode = dState.mode;
    var disp = makeSchedule(K, M, mode);

    if (dState.step >= disp.length) dState.step = Math.max(0, disp.length - 1);
    if (dState.step < 0) dState.step = 0;

    dPrev.disabled = (dState.step === 0);
    dNext.disabled = (dState.step >= disp.length - 1);

    if (disp.length === 0) {
      dStepLbl.textContent = '—';
    } else {
      var d = disp[dState.step];
      var batchTxt = (mode === 'state') ? (d.cells.length + 'B') : '1B';
      dStepLbl.textContent = 'Dispatch ' + (dState.step + 1) + ' / ' + disp.length +
                             '  ·  ' + d.label + '  ·  batch ' + batchTxt;
    }

    updateStats(K, M, mode, disp);
    dCanvas.innerHTML = renderSvg(K, M, mode, dState.step, disp);
  }

  function setMode(mode) {
    if (dState.mode === mode) return;
    dState.mode = mode;
    dState.step = 0;
    dModeBtns.forEach(function (b) {
      b.classList.toggle('is-active', b.getAttribute('data-mode') === mode);
    });
    stopPlay();
    render();
  }

  function stepDelta(delta) {
    var disp = makeSchedule(dState.K, dState.M, dState.mode);
    if (disp.length === 0) return;
    dState.step = ((dState.step + delta) % disp.length + disp.length) % disp.length;
    render();
  }

  function isPlaying() { return playInterval !== null; }

  function stopPlay() {
    if (playInterval !== null) {
      clearInterval(playInterval);
      playInterval = null;
    }
    dPlay.innerHTML = '▶︎ Play';
    dPlay.setAttribute('aria-pressed', 'false');
  }

  function startPlay() {
    if (playInterval !== null) return;
    dPlay.innerHTML = '❙❙ Pause';
    dPlay.setAttribute('aria-pressed', 'true');
    playInterval = setInterval(function () {
      var disp = makeSchedule(dState.K, dState.M, dState.mode);
      if (disp.length === 0) { stopPlay(); return; }
      dState.step = (dState.step + 1) % disp.length;
      render();
    }, PLAY_MS);
  }

  // Wire up controls
  dKSlider.addEventListener('input', function () {
    var v = parseInt(dKSlider.value, 10);
    if (v !== dState.K) {
      dState.K = v;
      dState.step = 0;
      stopPlay();
      render();
    }
  });
  dMSlider.addEventListener('input', function () {
    var v = parseInt(dMSlider.value, 10);
    if (v !== dState.M) {
      dState.M = v;
      dState.step = 0;
      stopPlay();
      render();
    }
  });
  dModeBtns.forEach(function (b) {
    b.addEventListener('click', function () { setMode(b.getAttribute('data-mode')); });
  });
  dPrev.addEventListener('click', function () { stopPlay(); stepDelta(-1); });
  dNext.addEventListener('click', function () { stopPlay(); stepDelta(+1); });
  dReset.addEventListener('click', function () { stopPlay(); dState.step = 0; render(); });
  dPlay.addEventListener('click', function (e) {
    e.preventDefault();
    if (isPlaying()) {
      stopPlay();
    } else {
      startPlay();
    }
  });

  // Initial render
  stopPlay();
  render();
}
