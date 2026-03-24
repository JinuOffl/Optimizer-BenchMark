/* ══════════════════════════════════════════════════════════════
   OptiViz — app.js
   ══════════════════════════════════════════════════════════════ */

// ── Config ────────────────────────────────────────────────────
const OPT_COLORS = {
  'SGD':          '#e74c3c',
  'SGD+Momentum': '#f39c12',
  'RMSProp':      '#f1c40f',
  'Adam':         '#2ecc71',
  'L-BFGS':       '#3498db',
  'Newton-CG':    '#a855f7',
};

const OPT_ORDER = ['SGD','SGD+Momentum','RMSProp','Adam','L-BFGS','Newton-CG'];

const OPT_ORDER_LABEL = {
  'SGD':          'first-order',
  'SGD+Momentum': 'first-order',
  'RMSProp':      'first-order',
  'Adam':         'first-order',
  'L-BFGS':       'second-order',
  'Newton-CG':    'second-order',
};

const ALGO_INFO = {
  'SGD': {
    desc: 'Vanilla Stochastic Gradient Descent. The simplest optimizer — subtracts a fixed fraction of the gradient at every step. Sensitive to learning-rate choice; can oscillate or diverge.',
    formula: 'θ_{t+1}  ←  θ_t  −  η · ∇f(θ_t)',
    tags: ['1st-order','no memory','O(d) per step','LR-sensitive'],
  },
  'SGD+Momentum': {
    desc: "Polyak's heavy-ball method. Accumulates a velocity vector that dampens oscillations and builds up speed along consistent gradient directions.",
    formula: 'v_{t+1}  ←  β·v_t  −  η·∇f(θ_t)\nθ_{t+1}  ←  θ_t + v_{t+1}',
    tags: ['1st-order','momentum','O(d) memory','Nesterov variant available'],
  },
  'RMSProp': {
    desc: 'Scales the learning rate per parameter using a running average of squared gradients. Adapts step sizes automatically, making it useful for non-stationary objectives.',
    formula: 'v_{t+1}  ←  ρ·v_t  +  (1−ρ)·(∇f)²\nθ_{t+1}  ←  θ_t  −  η·∇f / √(v_{t+1} + ε)',
    tags: ['1st-order','adaptive LR','O(d) memory','good for RNNs'],
  },
  'Adam': {
    desc: 'Adaptive Moment Estimation — combines bias-corrected momentum (1st moment) with RMSProp (2nd moment). The de-facto standard for deep learning due to robust hyperparameter defaults.',
    formula: 'm ← β₁m + (1−β₁)∇f\nv ← β₂v + (1−β₂)(∇f)²\nθ ← θ − η·m̂/√(v̂+ε)',
    tags: ['1st-order','adaptive','bias-corrected','default β₁=0.9 β₂=0.999'],
  },
  'L-BFGS': {
    desc: 'Limited-memory BFGS. Implicitly approximates the inverse Hessian using the last m (s,y) curvature pairs via the two-loop recursion. Combined with a strong Wolfe line-search. Requires far fewer iterations on smooth convex problems.',
    formula: 'p_t  =  −H_t · ∇f(θ_t)     (two-loop recursion)\nθ_{t+1}  ←  θ_t + α_t · p_t  (Wolfe line-search)',
    tags: ['2nd-order','quasi-Newton','O(md) memory','Wolfe line-search'],
  },
  'Newton-CG': {
    desc: 'Inexact Newton method. The Newton system H·p = −g is solved approximately with Conjugate Gradient, using finite-difference Hessian-vector products to avoid explicitly forming H. Truncated when the CG residual is small enough.',
    formula: 'Hv  ≈  [∇f(θ+εv) − ∇f(θ−εv)] / 2ε\nSolve H·p = −g  via CG  (early stop)\nθ_{t+1}  ←  θ_t + α_t · p_t',
    tags: ['2nd-order','matrix-free','CG inner loop','finite-diff Hv'],
  },
};

const TASKS = Object.keys(CHART_DATA);

// ── Helpers ───────────────────────────────────────────────────
function fmt(v, digits=6) {
  if (v == null) return 'NaN';
  if (Math.abs(v) < 1e-4 && v !== 0) return v.toExponential(3);
  return Number(v).toFixed(digits).replace(/\.?0+$/, '');
}

function avg(arr) {
  const vals = arr.filter(v => v != null && isFinite(v));
  return vals.length ? vals.reduce((a,b) => a+b, 0) / vals.length : null;
}

function chipClass(name) {
  const map = {
    'SGD': 'chip-SGD', 'SGD+Momentum': 'chip-SGDM',
    'RMSProp': 'chip-RMSProp', 'Adam': 'chip-Adam',
    'L-BFGS': 'chip-LBFGS', 'Newton-CG': 'chip-NewtonCG'
  };
  return map[name] || '';
}

// ── Summary Cards ─────────────────────────────────────────────
function buildSummaryCards() {
  const container = document.getElementById('summaryCards');
  OPT_ORDER.forEach(opt => {
    const taskResults = TASKS.map(t => CHART_DATA[t][opt]).filter(Boolean);
    const avgLoss = avg(taskResults.map(r => r.final_loss));
    const avgIter = avg(taskResults.map(r => r.n_iterations));
    const avgTime = avg(taskResults.map(r => r.wall_time_ms));
    const convCount = taskResults.filter(r => r.converged).length;

    const isSecond = OPT_ORDER_LABEL[opt] === 'second-order';
    const card = document.createElement('div');
    card.className = 'opt-card';
    card.dataset.opt = opt;
    card.innerHTML = `
      <span class="opt-order-badge ${isSecond ? 'order-second' : 'order-first'}">
        ${isSecond ? '2nd-order' : '1st-order'}
      </span>
      <h3>${opt}</h3>
      <div class="opt-metrics">
        <div class="opt-metric">
          <div class="opt-metric-label">Avg Loss</div>
          <div class="opt-metric-value" style="color:${OPT_COLORS[opt]}">${avgLoss != null ? fmt(avgLoss, 5) : 'N/A'}</div>
        </div>
        <div class="opt-metric">
          <div class="opt-metric-label">Avg Iters</div>
          <div class="opt-metric-value">${avgIter != null ? Math.round(avgIter) : 'N/A'}</div>
        </div>
        <div class="opt-metric">
          <div class="opt-metric-label">Avg Time</div>
          <div class="opt-metric-value">${avgTime != null ? avgTime.toFixed(1)+'ms' : 'N/A'}</div>
        </div>
        <div class="opt-metric">
          <div class="opt-metric-label">Converged</div>
          <div class="opt-metric-value">${convCount}/${TASKS.length}</div>
        </div>
      </div>
      <span class="conv-badge ${convCount === TASKS.length ? 'conv-yes' : convCount > 0 ? 'conv-yes' : 'conv-no'}">
        ${convCount === TASKS.length ? '✓ All tasks converged' : convCount > 0 ? `✓ ${convCount} task${convCount > 1 ? 's' : ''} converged` : '✗ Did not converge'}
      </span>`;
    container.appendChild(card);
  });
}

// ── Task Pills ────────────────────────────────────────────────
let activeTask = TASKS[0];
let convergenceChart = null;

function buildTaskPills() {
  const container = document.getElementById('taskPills');
  const legendWrap = document.getElementById('convergenceLegend');

  TASKS.forEach((task, i) => {
    const btn = document.createElement('button');
    btn.className = 'pill' + (i === 0 ? ' active' : '');
    btn.textContent = task;
    btn.addEventListener('click', () => {
      document.querySelectorAll('.pill').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      activeTask = task;
      updateConvergenceChart(task);
    });
    container.appendChild(btn);
  });

  // Legend
  OPT_ORDER.forEach(opt => {
    const item = document.createElement('div');
    item.className = 'legend-item';
    item.innerHTML = `<div class="legend-dot" style="background:${OPT_COLORS[opt]}"></div><span>${opt}</span>`;
    legendWrap.appendChild(item);
  });
}

function updateConvergenceChart(task) {
  const ctx = document.getElementById('convergenceChart').getContext('2d');
  if (convergenceChart) convergenceChart.destroy();

  const datasets = OPT_ORDER.map(opt => {
    const data = CHART_DATA[task]?.[opt];
    if (!data) return null;
    const pts = data.loss
      .map((v, i) => ({ x: i+1, y: v }))
      .filter(p => p.y != null && p.y > 0 && isFinite(p.y));
    return {
      label: opt,
      data: pts,
      borderColor: OPT_COLORS[opt],
      backgroundColor: OPT_COLORS[opt] + '18',
      borderWidth: 2,
      pointRadius: 0,
      tension: 0.3,
      fill: false,
    };
  }).filter(Boolean);

  convergenceChart = new Chart(ctx, {
    type: 'line',
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 400 },
      interaction: { mode: 'index', intersect: false },
      scales: {
        x: {
          type: 'linear',
          title: { display: true, text: 'Iteration', color: '#7a8099', font: { family: 'DM Mono', size: 11 }},
          grid: { color: '#1e2330' },
          ticks: { color: '#7a8099', font: { family: 'DM Mono', size: 10 }}
        },
        y: {
          type: 'logarithmic',
          title: { display: true, text: 'Loss (log scale)', color: '#7a8099', font: { family: 'DM Mono', size: 11 }},
          grid: { color: '#1e2330' },
          ticks: {
            color: '#7a8099',
            font: { family: 'DM Mono', size: 10 },
            callback: v => v === 0 ? '0' : v.toExponential(0)
          }
        }
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: '#181c26',
          borderColor: '#232836',
          borderWidth: 1,
          titleColor: '#e8eaf0',
          bodyColor: '#7a8099',
          titleFont: { family: 'Syne', size: 12 },
          bodyFont: { family: 'DM Mono', size: 11 },
          callbacks: {
            label: ctx => ` ${ctx.dataset.label}: ${ctx.parsed.y.toExponential(4)}`
          }
        }
      }
    }
  });
}

// ── Bar Chart ─────────────────────────────────────────────────
let barChart = null;
let activeMetric = 'final_loss';

function buildTabs() {
  document.querySelectorAll('.tab').forEach(tab => {
    tab.addEventListener('click', () => {
      document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
      tab.classList.add('active');
      activeMetric = tab.dataset.metric;
      updateBarChart(activeMetric);
    });
  });
}

const METRIC_LABELS = {
  final_loss:   'Final Loss',
  n_iterations: 'Iterations',
  wall_time_ms: 'Wall Time (ms)',
  loss_calls:   'Function Calls',
};

function updateBarChart(metric) {
  const ctx = document.getElementById('barChart').getContext('2d');
  if (barChart) barChart.destroy();

  // Group by optimizer → average across tasks
  const labels = OPT_ORDER;
  const values = OPT_ORDER.map(opt => {
    const vals = TASKS.map(t => CHART_DATA[t]?.[opt]?.[metric]).filter(v => v != null && isFinite(v));
    return vals.length ? vals.reduce((a,b)=>a+b,0)/vals.length : 0;
  });

  barChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        data: values,
        backgroundColor: OPT_ORDER.map(o => OPT_COLORS[o] + 'bb'),
        borderColor:     OPT_ORDER.map(o => OPT_COLORS[o]),
        borderWidth: 1.5,
        borderRadius: 6,
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 350 },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: '#181c26',
          borderColor: '#232836',
          borderWidth: 1,
          titleColor: '#e8eaf0',
          bodyColor: '#7a8099',
          titleFont: { family: 'Syne', size: 12 },
          bodyFont: { family: 'DM Mono', size: 11 },
          callbacks: {
            label: ctx => ` Avg ${METRIC_LABELS[metric]}: ${fmt(ctx.parsed.y, 4)}`
          }
        }
      },
      scales: {
        x: {
          grid: { display: false },
          ticks: { color: '#7a8099', font: { family: 'DM Mono', size: 11 }}
        },
        y: {
          grid: { color: '#1e2330' },
          ticks: { color: '#7a8099', font: { family: 'DM Mono', size: 10 }},
          title: { display: true, text: `Avg. ${METRIC_LABELS[metric]}`, color: '#7a8099', font: { family: 'DM Mono', size: 11 }}
        }
      }
    }
  });
}

// ── Results Table ─────────────────────────────────────────────
let allRows = [];

function buildTable() {
  const filterTask = document.getElementById('filterTask');
  const filterOpt  = document.getElementById('filterOpt');
  const tbody      = document.getElementById('tableBody');

  // Populate filter selects
  TASKS.forEach(t => {
    const opt = document.createElement('option');
    opt.value = t; opt.textContent = t;
    filterTask.appendChild(opt);
  });
  OPT_ORDER.forEach(o => {
    const opt = document.createElement('option');
    opt.value = o; opt.textContent = o;
    filterOpt.appendChild(opt);
  });

  // Build flat row data
  allRows = [];
  TASKS.forEach(task => {
    OPT_ORDER.forEach(opt => {
      const d = CHART_DATA[task]?.[opt];
      if (!d) return;
      allRows.push({ task, opt, ...d });
    });
  });

  function render() {
    const selTask = filterTask.value;
    const selOpt  = filterOpt.value;
    const filtered = allRows.filter(r =>
      (!selTask || r.task === selTask) &&
      (!selOpt  || r.opt  === selOpt)
    );
    tbody.innerHTML = '';
    filtered.forEach(r => {
      const tr = document.createElement('tr');
      const shortTask = r.task.length > 30 ? r.task.slice(0,30)+'…' : r.task;
      tr.innerHTML = `
        <td><span class="opt-chip ${chipClass(r.opt)}">${r.opt}</span></td>
        <td style="color:var(--muted)">${shortTask}</td>
        <td style="color:var(--text)">${r.final_loss != null ? fmt(r.final_loss, 6) : '<span style="color:var(--bad)">NaN</span>'}</td>
        <td>${r.n_iterations}</td>
        <td>${r.wall_time_ms?.toFixed(1)}ms</td>
        <td>${r.loss_calls}</td>
        <td><span class="conv-icon">${r.converged ? '✅' : '❌'}</span></td>`;
      tbody.appendChild(tr);
    });
  }

  filterTask.addEventListener('change', render);
  filterOpt.addEventListener('change', render);
  render();
}

// ── Algorithm Cards ───────────────────────────────────────────
function buildAlgoCards() {
  const container = document.getElementById('algoGrid');
  OPT_ORDER.forEach(opt => {
    const info = ALGO_INFO[opt];
    const isSecond = OPT_ORDER_LABEL[opt] === 'second-order';
    const card = document.createElement('div');
    card.className = 'algo-card';
    card.innerHTML = `
      <div class="algo-header" style="border-left: 3px solid ${OPT_COLORS[opt]}">
        <div>
          <div class="algo-name">${opt}</div>
          <span class="algo-order ${isSecond ? 'order-second' : 'order-first'}">${isSecond ? '2nd-order' : '1st-order'}</span>
        </div>
        <div class="algo-toggle">▾</div>
      </div>
      <div class="algo-body">
        <p class="algo-desc">${info.desc}</p>
        <div class="algo-formula">${info.formula}</div>
        <div class="algo-tags">${info.tags.map(t=>`<span class="algo-tag">${t}</span>`).join('')}</div>
      </div>`;
    card.querySelector('.algo-header').addEventListener('click', () => {
      card.classList.toggle('open');
    });
    container.appendChild(card);
  });
}

// ── Radar Chart ───────────────────────────────────────────────
function buildRadarChart() {
  const ctx = document.getElementById('radarChart').getContext('2d');

  // Compute normalised scores per optimizer
  const scores = {};
  OPT_ORDER.forEach(opt => { scores[opt] = { accuracy: [], speed: [], convergence: [] }; });

  TASKS.forEach(task => {
    const taskData = OPT_ORDER.map(opt => ({ opt, d: CHART_DATA[task]?.[opt] })).filter(x => x.d);
    const bestLoss = Math.min(...taskData.map(x => x.d.final_loss ?? Infinity).filter(isFinite));
    const bestTime = Math.min(...taskData.map(x => x.d.wall_time_ms ?? Infinity).filter(isFinite));
    const bestIter = Math.min(...taskData.map(x => x.d.n_iterations ?? Infinity).filter(isFinite));

    taskData.forEach(({ opt, d }) => {
      scores[opt].accuracy.push(d.final_loss != null && isFinite(d.final_loss) ? bestLoss / (d.final_loss + 1e-12) : 0);
      scores[opt].speed.push(bestTime / (d.wall_time_ms + 1e-12));
      scores[opt].convergence.push(bestIter / (d.n_iterations + 1e-12));
    });
  });

  const labels = ['Final Accuracy', 'Speed', 'Convergence Rate'];
  const datasets = OPT_ORDER.map(opt => {
    const s = scores[opt];
    return {
      label: opt,
      data: [
        avg(s.accuracy)  || 0,
        avg(s.speed)     || 0,
        avg(s.convergence) || 0,
      ],
      borderColor: OPT_COLORS[opt],
      backgroundColor: OPT_COLORS[opt] + '22',
      borderWidth: 2,
      pointBackgroundColor: OPT_COLORS[opt],
      pointRadius: 4,
    };
  });

  new Chart(ctx, {
    type: 'radar',
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        r: {
          min: 0, max: 1,
          grid:       { color: '#1e2330' },
          angleLines: { color: '#232836' },
          ticks: {
            backdropColor: 'transparent',
            color: '#4a5068',
            font: { family: 'DM Mono', size: 10 },
            stepSize: 0.25,
          },
          pointLabels: {
            color: '#7a8099',
            font: { family: 'Syne', size: 12, weight: '600' }
          }
        }
      },
      plugins: {
        legend: {
          position: 'bottom',
          labels: {
            color: '#7a8099',
            font: { family: 'DM Mono', size: 11 },
            boxWidth: 10,
            padding: 18,
          }
        },
        tooltip: {
          backgroundColor: '#181c26',
          borderColor: '#232836',
          borderWidth: 1,
          titleColor: '#e8eaf0',
          bodyColor: '#7a8099',
          bodyFont: { family: 'DM Mono', size: 11 },
        }
      }
    }
  });
}

// ── Sticky nav highlight ──────────────────────────────────────
function initScrollSpy() {
  const sections = document.querySelectorAll('section[id], header');
  const links    = document.querySelectorAll('.nav-links a');
  const observer = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (e.isIntersecting) {
        links.forEach(l => l.classList.remove('active-link'));
        const link = document.querySelector(`.nav-links a[href="#${e.target.id}"]`);
        if (link) link.classList.add('active-link');
      }
    });
  }, { threshold: 0.4 });
  sections.forEach(s => observer.observe(s));
}

// ── Init ──────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  buildSummaryCards();
  buildTaskPills();
  updateConvergenceChart(TASKS[0]);
  buildTabs();
  updateBarChart('final_loss');
  buildTable();
  buildAlgoCards();
  buildRadarChart();
  initScrollSpy();
});

// ── Live Results (plots embedded by main.py) ──────────────────
function buildLivePlots() {
  const section = document.getElementById('live-results');
  if (!section) return;

  // If PLOTS_DATA isn't populated yet, show a placeholder
  if (typeof PLOTS_DATA === 'undefined' ||
      !PLOTS_DATA || !PLOTS_DATA.convergence) {
    section.innerHTML = `
      <div class="section-label">08 — Live Results</div>
      <h2>Generated Plot Images</h2>
      <div class="plots-placeholder">
        <div class="placeholder-icon">⚙</div>
        <div class="placeholder-title">Run <code>python main.py</code> first</div>
        <div class="placeholder-sub">
          The benchmark will generate 6 charts and embed them here automatically.
          Then refresh this page.
        </div>
      </div>`;
    return;
  }

  const plotDefs = [
    { key: 'convergence',  title: 'Convergence Curves',           desc: 'Loss & gradient norm vs iteration for all optimizers on all tasks.' },
    { key: 'final_loss',   title: 'Final Loss Comparison',        desc: 'Side-by-side final loss per optimizer per task.' },
    { key: 'time_heatmap', title: 'Wall-Clock Time Heatmap',      desc: 'Time (ms) per run — shows cost of second-order methods.' },
    { key: 'iterations',   title: 'Iterations to Convergence',    desc: 'How many steps each optimizer needed to converge (or reach max).' },
    { key: 'radar',        title: 'Normalised Performance Radar', desc: 'Overall score across accuracy, speed, and convergence rate.' },
    { key: 'efficiency',   title: 'Function-Evaluation Efficiency', desc: 'Function calls vs final loss — measures efficiency per evaluation.' },
  ];

  let html = `
    <div class="section-label">08 — Live Results</div>
    <h2>Generated Plot Images</h2>
    <p class="section-desc">These plots were generated live by <code>python main.py</code> from your actual run data and embedded directly into this page.</p>
    <div class="plots-grid">`;

  plotDefs.forEach(p => {
    const src = PLOTS_DATA[p.key];
    if (!src) return;
    html += `
      <div class="plot-card">
        <div class="plot-card-title">${p.title}</div>
        <div class="plot-card-desc">${p.desc}</div>
        <img src="${src}" alt="${p.title}" class="plot-img" loading="lazy"
             onclick="this.classList.toggle('plot-img-zoom')">
        <div class="plot-hint">Click image to zoom</div>
      </div>`;
  });

  html += `</div>`;
  section.innerHTML = html;
}

// ── Live summary table from SUMMARY_ROWS ─────────────────────
function buildLiveSummaryTable() {
  const el = document.getElementById('liveSummaryTable');
  if (!el) return;
  if (typeof SUMMARY_ROWS === 'undefined' || !SUMMARY_ROWS || !SUMMARY_ROWS.length) {
    el.innerHTML = '<p style="color:var(--muted);font-family:var(--font-mono);font-size:0.8rem">Run python main.py to populate this table.</p>';
    return;
  }

  let html = `<table><thead><tr>
    <th>Optimizer</th><th>Task</th><th>Final Loss</th>
    <th>Iterations</th><th>Time (ms)</th><th>Converged</th>
  </tr></thead><tbody>`;

  SUMMARY_ROWS.forEach(r => {
    const fl = r.final_loss != null ? (r.final_loss < 0.001 ? r.final_loss.toExponential(3) : r.final_loss.toFixed(6)) : '<span style="color:var(--bad)">NaN</span>';
    const shortTask = r.task.length > 28 ? r.task.slice(0,28)+'…' : r.task;
    html += `<tr>
      <td><span class="opt-chip ${chipClass(r.optimizer)}">${r.optimizer}</span></td>
      <td style="color:var(--muted)">${shortTask}</td>
      <td>${fl}</td>
      <td>${r.n_iterations}</td>
      <td>${r.wall_time_ms.toFixed(1)}ms</td>
      <td>${r.converged ? '✅' : '❌'}</td>
    </tr>`;
  });

  html += '</tbody></table>';
  el.innerHTML = html;
}

// Re-initialise with live data
document.addEventListener('DOMContentLoaded', () => {
  buildLivePlots();
  buildLiveSummaryTable();
});

// ── Plot zoom backdrop ────────────────────────────────────────
document.addEventListener('click', e => {
  if (e.target.classList.contains('plot-img')) {
    document.body.classList.toggle('plot-zoomed', e.target.classList.contains('plot-img-zoom'));
  }
});
