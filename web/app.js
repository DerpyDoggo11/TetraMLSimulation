// Tetra DRL dashboard — polls progress.json + videos.json, draws charts, swaps videos.
const C = { nord3:'#4c566a', frost:'#88c0d0', green:'#a3be8c', grid:'rgba(216,222,233,.08)', txt:'#d8dee9' };
Chart.defaults.color = C.txt;
Chart.defaults.borderColor = C.grid;

function mkChart(id, color, label) {
  return new Chart(document.getElementById(id), {
    type: 'line',
    data: { datasets: [{ label, data: [], borderColor: color, backgroundColor: color + '22',
                         borderWidth: 2, pointRadius: 0, tension: .25, fill: true }] },
    options: { animation: false, maintainAspectRatio: false,
      scales: { x: { type: 'linear', title: { display: true, text: 'env steps' },
                     ticks: { callback: v => v >= 1e6 ? (v/1e6)+'M' : v >= 1e3 ? (v/1e3)+'k' : v } },
                y: { grid: { color: C.grid } } },
      plugins: { legend: { display: false } } } });
}
const rewardChart = mkChart('rewardChart', C.frost, 'reward');
const progressChart = mkChart('progressChart', C.green, 'distance closed (m)');

let currentVids = '';
async function refresh() {
  try {
    const p = await (await fetch('progress.json?' + Date.now())).json();
    document.getElementById('live').classList.add('on');
    const L = p.latest || {};
    const tgt = p.target ? '[' + p.target.map(x => (+x).toFixed(2)).join(', ') + ']' : '—';
    document.getElementById('stats').innerHTML =
      stat('step', L.steps != null ? fmt(L.steps) : '—') +
      stat('reward', L.reward != null ? L.reward.toFixed(1) : '—') +
      stat('closed (m)', L.progress_m != null ? L.progress_m.toFixed(3) : '—') +
      stat('minutes', L.minutes != null ? L.minutes.toFixed(0) : '—') +
      stat('nodes', p.nodes ?? '—') + stat('target', tgt);
    const H = p.history || [];
    rewardChart.data.datasets[0].data = H.map(r => ({ x: r.steps, y: r.reward }));
    progressChart.data.datasets[0].data = H.map(r => ({ x: r.steps, y: r.progress_m }));
    rewardChart.update(); progressChart.update();
    document.getElementById('updated').textContent = 'updated ' + (p.updated || '');
  } catch (e) { document.getElementById('live').classList.remove('on'); }

  try {
    const vids = await (await fetch('videos.json?' + Date.now())).json();
    const key = vids.join('|');
    if (key !== currentVids && vids.length) {
      currentVids = key;
      const main = document.getElementById('video');
      if (main.getAttribute('data-src') !== vids[0]) { main.src = vids[0] + '?' + Date.now(); main.setAttribute('data-src', vids[0]); }
      const strip = document.getElementById('thumbs'); strip.innerHTML = '';
      vids.forEach((v, i) => {
        const t = document.createElement('video');
        t.src = v; t.muted = true; t.loop = true; t.autoplay = true; t.playsInline = true;
        if (i === 0) t.classList.add('sel');
        t.onclick = () => { main.src = v + '?' + Date.now(); main.setAttribute('data-src', v);
          strip.querySelectorAll('video').forEach(x => x.classList.remove('sel')); t.classList.add('sel'); };
        strip.appendChild(t);
      });
    }
  } catch (e) {}
}
const stat = (k, v) => `<div><span class="k">${k}</span><b>${v}</b></div>`;
const fmt = n => n >= 1e6 ? (n/1e6).toFixed(1)+'M' : n >= 1e3 ? (n/1e3).toFixed(0)+'k' : n;
refresh();
setInterval(refresh, 30000);
