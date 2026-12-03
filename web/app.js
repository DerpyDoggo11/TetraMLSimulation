// Tetra DRL dashboard — polls /progress.json (multi-run + machine telemetry), draws per-run charts,
// machine panel, and videos. Everything is served live from the box via the Cloudflare tunnel.
const C = { nord3:'#4c566a', frost:'#88c0d0', green:'#a3be8c', grid:'rgba(216,222,233,.08)', txt:'#d8dee9' };
Chart.defaults.color = C.txt;
Chart.defaults.borderColor = C.grid;
const COLORS = ['#88c0d0', '#a3be8c', '#b48ead', '#ebcb8b'];

const stat = (k, v) => `<div><span class="k">${k}</span><b>${v}</b></div>`;
const fmt = n => n == null ? '—' : n >= 1e6 ? (n/1e6).toFixed(2)+'M' : n >= 1e3 ? (n/1e3).toFixed(0)+'k' : n;
const bar = (cls, pct, label) =>
  `<div class="meter"><div class="lab"><span>${cls.toUpperCase()}</span><span>${label}</span></div>
   <div class="bar"><span class="${cls}" style="width:${Math.max(0,Math.min(100,pct))}%"></span></div></div>`;

function renderMachine(m) {
  const host = document.getElementById('host'), box = document.getElementById('machine');
  if (!m) { box.textContent = 'no machine data yet'; return; }
  host.textContent = m.host ? '· ' + m.host : '';
  let html = '';
  (m.gpus || []).forEach(g => {
    const memPct = g.mem_total ? 100 * g.mem_used / g.mem_total : 0;
    const powPct = g.power_max ? 100 * g.power / g.power_max : 0;
    html += `<div class="gpu">
      <div class="top"><b>GPU${g.i} ${g.name || ''}</b><span>${g.temp ?? '—'}°C · ${g.power ?? '—'}/${g.power_max ?? '—'} W</span></div>
      <div class="meters">${bar('util', g.util ?? 0, (g.util ?? '—') + '%')}
        ${bar('mem', memPct, `${g.mem_used ?? '—'}/${g.mem_total ?? '—'} MiB`)}
        ${bar('temp', (g.temp ?? 0) / 95 * 100, (g.temp ?? '—') + '°C')}
        ${bar('pow', powPct, (powPct ? powPct.toFixed(0) : '—') + '%')}</div></div>`;
  });
  const cpu = m.cpu || {}, ram = m.ram || {};
  html += `<div class="sysrow">
    ${stat('CPU', (cpu.pct != null ? cpu.pct + '%' : '—') + (cpu.cores ? ' /' + cpu.cores + 'c' : ''))}
    ${stat('load', cpu.load1 ?? '—')} ${stat('RAM', ram.total_gb ? `${ram.used_gb}/${ram.total_gb} GB` : '—')}
    ${stat('uptime', m.uptime_h != null ? m.uptime_h + ' h' : '—')}
    ${stat('CPU model', cpu.model || '—')}</div>`;
  box.innerHTML = html;
}

const charts = {};   // run dir -> Chart
const vsrc = {};     // run dir -> current video src
function runCard(r, i) {
  const box = document.getElementById('runs');
  let el = document.getElementById('run_' + r.dir);
  if (!el) {
    el = document.createElement('section'); el.className = 'card'; el.id = 'run_' + r.dir;
    el.innerHTML = `<h2>${r.name} <span class="sub">${r.nodes ? r.nodes + ' nodes' : ''}</span>
        <span class="sub" id="rstat_${r.dir}"></span></h2>
      <video id="rvid_${r.dir}" autoplay loop muted playsinline></video>
      <div class="thumbs" id="rthumbs_${r.dir}"></div>
      <div class="chart"><canvas id="rchart_${r.dir}"></canvas></div>`;
    box.appendChild(el);
    charts[r.dir] = new Chart(document.getElementById('rchart_' + r.dir), {
      type: 'line',
      data: { datasets: [
        { label: 'reward', yAxisID: 'y', data: [], borderColor: COLORS[i % 4], borderWidth: 2, pointRadius: 0, tension: .25 },
        { label: 'closed (m)', yAxisID: 'y1', data: [], borderColor: C.green, borderWidth: 1.5, pointRadius: 0, tension: .25, borderDash: [4,3] }] },
      options: { animation: false, maintainAspectRatio: false,
        scales: { x: { type: 'linear', ticks: { maxTicksLimit: 6, callback: v => v>=1e6?(v/1e6)+'M':v>=1e3?(v/1e3)+'k':v } },
                  y: { position: 'left', grid: { color: C.grid } },
                  y1: { position: 'right', grid: { display: false } } },
        plugins: { legend: { labels: { boxWidth: 10, font: { size: 10 } } } } } });
  }
  const L = r.latest || {};
  document.getElementById('rstat_' + r.dir).textContent =
    `step ${fmt(L.steps)} · reward ${L.reward != null ? L.reward.toFixed(1) : '—'} · closed ${L.progress_m != null ? L.progress_m.toFixed(3) : '—'} m`;
  const H = r.history || [];
  charts[r.dir].data.datasets[0].data = H.map(x => ({ x: x.steps, y: x.reward }));
  charts[r.dir].data.datasets[1].data = H.map(x => ({ x: x.steps, y: x.progress_m }));
  charts[r.dir].update();
  const vids = r.videos || [], main = document.getElementById('rvid_' + r.dir);
  if (vids.length && vsrc[r.dir] !== vids[0]) {
    vsrc[r.dir] = vids[0]; main.src = vids[0] + '?' + Date.now();
    const strip = document.getElementById('rthumbs_' + r.dir); strip.innerHTML = '';
    vids.forEach((v, k) => {
      const t = document.createElement('video');
      t.src = v; t.muted = true; t.loop = true; t.autoplay = true; t.playsInline = true;
      if (k === 0) t.classList.add('sel');
      t.onclick = () => { main.src = v + '?' + Date.now();
        strip.querySelectorAll('video').forEach(x => x.classList.remove('sel')); t.classList.add('sel'); };
      strip.appendChild(t);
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
    document.getElementById('stats').innerHTML =
      stat('runs', runs.length) + stat('total steps', fmt(tot)) +
      stat('steps/min', fmt(p.machine && p.machine.train && p.machine.train.steps_per_min));
    runs.forEach(runCard);
    document.getElementById('updated').textContent = 'updated ' + (p.updated || '');
  } catch (e) { document.getElementById('live').classList.remove('on'); }
}
refresh();
setInterval(refresh, 15000);
