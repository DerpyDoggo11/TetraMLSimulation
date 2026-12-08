// Tetra DRL dashboard — live multi-run telemetry + web control (start/stop/restart), served from
// the box via Tailscale Funnel. Polls /progress.json; POSTs /control for the buttons.
const C = { nord3:'#4c566a', frost:'#88c0d0', green:'#a3be8c', grid:'rgba(216,222,233,.08)', txt:'#d8dee9' };
Chart.defaults.color = C.txt; Chart.defaults.borderColor = C.grid;
const COLORS = ['#88c0d0', '#a3be8c', '#b48ead', '#ebcb8b'];

// de-dupe by step + sort ascending so the line always draws left-to-right (the raw CSV can contain
// backward/overlapping steps from past restarts, which otherwise slash across the chart)
function series(history, key) {
  const m = new Map();
  (history || []).forEach(r => { if (r.steps != null && r[key] != null) m.set(r.steps, r[key]); });
  return [...m.keys()].sort((a, b) => a - b).map(x => ({ x, y: m.get(x) }));
}
const stat = (k, v) => `<div><span class="k">${k}</span><b>${v}</b></div>`;
const fmt = n => n == null ? '—' : n >= 1e6 ? (n/1e6).toFixed(2)+'M' : n >= 1e3 ? (n/1e3).toFixed(0)+'k' : n;
const bar = (cls, pct, label) =>
  `<div class="meter"><div class="lab"><span>${cls.toUpperCase()}</span><span>${label}</span></div>
   <div class="bar"><span class="${cls}" style="width:${Math.max(0,Math.min(100,pct))}%"></span></div></div>`;

async function postControl(action, target) {
  try { await fetch(`control?action=${action}&target=${target}`, { method: 'POST' }); } catch (e) {}
  setTimeout(refresh, 400);
}
document.addEventListener('click', e => {
  const b = e.target.closest('button[data-a]');
  if (b) { b.disabled = true; postControl(b.dataset.a, b.dataset.t).finally(() => b.disabled = false); return; }
  const sr = e.target.closest('.srow');
  if (sr) showSession(sr.dataset.run, sr.dataset.ts);
});

const histCharts = {};
async function showSession(run, ts) {
  const canvas = document.getElementById('rhist_' + run), vid = document.getElementById('rsvid_' + run);
  canvas.style.display = 'block';
  if (!histCharts[run]) histCharts[run] = new Chart(canvas, {
    type: 'line', data: { datasets: [{ label: 'reward (session)', data: [], borderColor: '#ebcb8b',
      borderWidth: 2, pointRadius: 0, tension: .25 }] },
    options: { animation: false, maintainAspectRatio: false,
      scales: { x: { type: 'linear', ticks: { maxTicksLimit: 6, callback: v => v>=1e6?(v/1e6)+'M':v>=1e3?(v/1e3)+'k':v } },
                y: { grid: { color: C.grid } } }, plugins: { legend: { labels: { boxWidth: 10, font: { size: 10 } } } } } });
  try {
    const d = await (await fetch(`sess/${run}/${ts}/progress.json?` + Date.now())).json();
    histCharts[run].data.datasets[0].data = series(d.history, 'reward');
    histCharts[run].update();
  } catch (e) {}
  vid.src = `sess/${run}/${ts}/final.mp4?` + Date.now(); vid.style.display = 'block'; vid.play().catch(() => {});
}

function renderMachine(m) {
  const host = document.getElementById('host'), box = document.getElementById('machine');
  if (!m) { box.textContent = 'no machine data yet'; return; }
  host.textContent = m.host ? '· ' + m.host : '';
  let html = '';
  (m.gpus || []).forEach(g => {
    const memPct = g.mem_total ? 100 * g.mem_used / g.mem_total : 0;
    const powPct = g.power_max ? 100 * g.power / g.power_max : 0;
    html += `<div class="gpu"><div class="top"><b>GPU${g.i} ${g.name || ''}</b>
        <span>${g.temp ?? '—'}°C · ${g.power ?? '—'}/${g.power_max ?? '—'} W</span></div>
      <div class="meters">${bar('util', g.util ?? 0, (g.util ?? '—') + '%')}
        ${bar('mem', memPct, `${g.mem_used ?? '—'}/${g.mem_total ?? '—'} MiB`)}
        ${bar('temp', (g.temp ?? 0)/95*100, (g.temp ?? '—') + '°C')}
        ${bar('pow', powPct, (powPct ? powPct.toFixed(0) : '—') + '%')}</div></div>`;
  });
  const cpu = m.cpu || {}, ram = m.ram || {};
  html += `<div class="sysrow">
    ${stat('CPU', (cpu.pct != null ? cpu.pct + '%' : '—') + (cpu.cores ? ' /' + cpu.cores + 'c' : ''))}
    ${stat('load', cpu.load1 ?? '—')} ${stat('RAM', ram.total_gb ? `${ram.used_gb}/${ram.total_gb} GB` : '—')}
    ${stat('uptime', m.uptime_h != null ? m.uptime_h + ' h' : '—')} ${stat('CPU model', cpu.model || '—')}</div>`;
  box.innerHTML = html;
}

const charts = {}, vsrc = {};
function runCard(r, i) {
  const box = document.getElementById('runs');
  let el = document.getElementById('run_' + r.dir);
  if (!el) {
    el = document.createElement('section'); el.className = 'card'; el.id = 'run_' + r.dir;
    el.innerHTML = `<div class="rhead"><h2>${r.name} <span class="dot" id="rdot_${r.dir}"></span></h2>
        <div class="controls">
          <button class="go" data-a="start" data-t="${r.job}">▶</button>
          <button class="warn" data-a="restart" data-t="${r.job}">⟳</button>
          <button class="stop" data-a="stop" data-t="${r.job}">■</button></div></div>
      <div class="stats" id="rtrain_${r.dir}"></div>
      <div class="stats cur" id="rcur_${r.dir}"></div>
      <div class="robot" id="rrobot_${r.dir}"></div>
      <video id="rvid_${r.dir}" autoplay loop muted playsinline></video>
      <div class="thumbs" id="rthumbs_${r.dir}"></div>
      <div class="chart"><canvas id="rchart_${r.dir}"></canvas></div>
      <details class="ppo"><summary>PPO config</summary><div class="stats" id="rppo_${r.dir}"></div></details>
      <details class="sessions"><summary>Past sessions</summary>
        <div class="slist" id="rsess_${r.dir}"></div>
        <div class="chart" id="rhist_${r.dir}" style="display:none"></div>
        <video id="rsvid_${r.dir}" loop muted playsinline style="display:none"></video></details>`;
    box.appendChild(el);
    charts[r.dir] = new Chart(document.getElementById('rchart_' + r.dir), {
      type: 'line', data: { datasets: [
        { label: 'reward', yAxisID: 'y', data: [], borderColor: COLORS[i % 4], borderWidth: 2, pointRadius: 0, tension: .25 },
        { label: 'closed (m)', yAxisID: 'y1', data: [], borderColor: C.green, borderWidth: 1.5, pointRadius: 0, tension: .25, borderDash: [4,3] }] },
      options: { animation: false, maintainAspectRatio: false,
        scales: { x: { type: 'linear', ticks: { maxTicksLimit: 6, callback: v => v>=1e6?(v/1e6)+'M':v>=1e3?(v/1e3)+'k':v } },
                  y: { position: 'left', grid: { color: C.grid } }, y1: { position: 'right', grid: { display: false } } },
        plugins: { legend: { labels: { boxWidth: 10, font: { size: 10 } } } } } });
  }
  document.getElementById('rdot_' + r.dir).className = 'dot' + (r.active ? ' on' : '');
  const t = r.training || {}, L = r.latest || {};
  document.getElementById('rtrain_' + r.dir).innerHTML =
    stat('status', r.active ? 'TRAINING' : 'stopped') +
    stat('steps', `${fmt(t.steps)} / ${fmt(t.target_steps)}${t.pct != null ? ' ('+t.pct+'%)' : ''}`) +
    stat('steps/min', fmt(t.steps_per_min)) + stat('ETA', t.eta_min != null ? t.eta_min+' min' : '—') +
    stat('elapsed', t.minutes != null ? t.minutes.toFixed(0)+' min' : '—') +
    stat('reward', t.reward != null ? t.reward.toFixed(1) : '—') +
    stat('best', t.best_reward ?? '—') +
    stat('closed (m)', t.progress_m != null ? t.progress_m.toFixed(3) : '—') +
    stat('collision', t.collision != null ? t.collision.toFixed(4) : '—') +
    stat('speed m/s', t.speed != null ? t.speed.toFixed(4) : '—');
  const cu = r.curriculum || {};
  document.getElementById('rcur_' + r.dir).innerHTML = (cu.reach_max == null) ? '' :
    stat('curriculum stage', cu.stage ?? '—') +
    stat('target range', `${(cu.reach_min ?? 0).toFixed(2)}–${(cu.reach_max ?? 0).toFixed(2)} m`) +
    stat('CPU eval reached', cu.success_frac != null ? (cu.success_frac * 100).toFixed(0) + '%' : '—') +
    stat('eval dist', cu.mean_dist_m != null ? cu.mean_dist_m.toFixed(3) + ' m' : '—') +
    stat('fidelity', cu.fidelity || '—');
  const rb = r.robot;
  document.getElementById('rrobot_' + r.dir).innerHTML = !rb ? '' :
    stat('nodes', rb.nodes) + stat('actuators', rb.actuators) + stat('sections', rb.sections) +
    stat('stroke', rb.stroke_mm + ' mm') + stat('node gap', rb.node_spacing_cm.join('–') + ' cm') +
    stat('screw spd', rb.screw_speed_mm_s + ' mm/s') + stat('DOF', rb.dof) + stat('force', rb.actuator_force_N + ' N');
  const ppo = t.ppo || {};
  document.getElementById('rppo_' + r.dir).innerHTML = Object.entries(ppo)
    .map(([k, v]) => stat(k, v)).join('');
  document.getElementById('rsess_' + r.dir).innerHTML = (r.sessions || []).length
    ? (r.sessions).map(s => `<div class="srow" data-run="${r.dir}" data-ts="${s.dir}">
        <span>${s.ts}</span> · ${fmt(s.final_steps)} steps · R ${s.final_reward}` +
        (s.reach_max != null ? ` · reach ${(+s.reach_max).toFixed(2)} m` : '') +
        (s.video ? ' · 🎞' : '') + `</div>`).join('')
    : '<div class="dim">none yet — a session is archived each time a run is (re)started</div>';
  charts[r.dir].data.datasets[0].data = series(r.history, 'reward');
  charts[r.dir].data.datasets[1].data = series(r.history, 'progress_m');
  charts[r.dir].update();
  const vids = r.videos || [], main = document.getElementById('rvid_' + r.dir);
  if (vids.length && vsrc[r.dir] !== vids[0]) {
    vsrc[r.dir] = vids[0]; main.src = vids[0] + '?' + Date.now();
    const strip = document.getElementById('rthumbs_' + r.dir); strip.innerHTML = '';
    vids.forEach((v, k) => {
      const tv = document.createElement('video');
      tv.src = v; tv.muted = true; tv.loop = true; tv.autoplay = true; tv.playsInline = true;
      if (k === 0) tv.classList.add('sel');
      tv.onclick = () => { main.src = v + '?' + Date.now();
        strip.querySelectorAll('video').forEach(x => x.classList.remove('sel')); tv.classList.add('sel'); };
      strip.appendChild(tv);
    });
  }
}

async function refresh() {
  try {
    const p = await (await fetch('progress.json?' + Date.now())).json();
    document.getElementById('live').classList.add('on');
    renderMachine(p.machine);
    const runs = p.runs || [];
    const tot = runs.reduce((s, r) => s + ((r.latest && r.latest.steps) || 0), 0);
    const act = Object.values(p.jobs || {}).filter(Boolean).length;
    document.getElementById('stats').innerHTML =
      stat('jobs running', `${act}/${Object.keys(p.jobs || {}).length}`) +
      stat('total steps', fmt(tot)) +
      stat('steps/min', fmt(p.machine && p.machine.train && p.machine.train.steps_per_min)) +
      stat('autostart', p.autostart ? 'on' : 'off');
    runs.forEach(runCard);
    document.getElementById('updated').textContent = 'updated ' + (p.updated || '');
  } catch (e) { document.getElementById('live').classList.remove('on'); }
}
refresh();
setInterval(refresh, 10000);
