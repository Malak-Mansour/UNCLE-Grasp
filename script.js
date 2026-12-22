(() => {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs = {}, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  };
  const fmt = v => (v == null ? '–' : v.toFixed(3));

  /* ---------- scroll progress + active nav ---------- */
  const progress = document.getElementById('progress');
  const navLinks = [...document.querySelectorAll('.topnav a')];
  const sections = navLinks.map(a => document.querySelector(a.getAttribute('href')));
  const onScroll = () => {
    const h = document.documentElement;
    progress.style.width = `${(h.scrollTop / (h.scrollHeight - h.clientHeight)) * 100}%`;
    let idx = -1;
    sections.forEach((s, i) => { if (s && s.getBoundingClientRect().top < 140) idx = i; });
    navLinks.forEach((a, i) => a.classList.toggle('active', i === idx));
  };
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  /* ---------- reveal on scroll ---------- */
  const revealables = document.querySelectorAll('.section-heading, .chapter, .wide-figure, .stage, .explorer, .chart-card, .takeaways article, .abstract, .talk-frame, .code-box');
  if ('IntersectionObserver' in window && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
    const io = new IntersectionObserver(entries => {
      entries.forEach(e => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } });
    }, { rootMargin: '0px 0px -8% 0px' });
    revealables.forEach(n => { n.classList.add('reveal'); io.observe(n); });
  }

  /* ---------- copy BibTeX ---------- */
  const copyBtn = document.getElementById('copy-bib');
  copyBtn.addEventListener('click', async () => {
    const text = document.getElementById('bib-text').innerText;
    try {
      await navigator.clipboard.writeText(text);
      copyBtn.textContent = 'Copied ✓';
    } catch {
      const r = document.createRange();
      r.selectNodeContents(document.getElementById('bib-text'));
      const sel = getSelection(); sel.removeAllRanges(); sel.addRange(r);
      copyBtn.textContent = 'Press Ctrl+C';
    }
    setTimeout(() => (copyBtn.textContent = 'Copy'), 1600);
  });

  /* ---------- LCB explorer (illustrative) ---------- */
  const scenarios = [
    { name: 'Strawberry A · consistent completions', eps: [0.12, 0.11, 0.13, 0.11, 0.11] },
    { name: 'Strawberry B · inconsistent completions', eps: [0.22, 0.01, 0.15, 0.00, 0.18] }
  ].map(s => {
    const n = s.eps.length;
    const mean = s.eps.reduce((a, b) => a + b, 0) / n;
    const sd = Math.sqrt(s.eps.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1));
    return { ...s, mean, sd };
  });
  const grid = document.getElementById('scenario-grid');
  const zSlider = document.getElementById('z-slider');
  const zOut = document.getElementById('z-out');
  const X0 = -0.12, X1 = 0.26, W = 520, H = 120, PADL = 10, PADR = 10;
  const sx = v => PADL + ((v - X0) / (X1 - X0)) * (W - PADL - PADR);

  const cards = scenarios.map(s => {
    const card = document.createElement('div');
    card.className = 'scenario';
    card.innerHTML = `
      <div class="scenario-top"><h4>${s.name}</h4><span class="verdict"></span></div>
      <p class="eps-vals">ε<sub>k</sub> = [${s.eps.map(v => v.toFixed(2)).join(', ')}]</p>`;
    const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, 'aria-hidden': 'true' }, card);
    // axis
    el('line', { x1: PADL, x2: W - PADR, y1: 92, y2: 92, stroke: 'rgba(255,255,255,0.18)' }, svg);
    [-0.1, 0, 0.1, 0.2].forEach(t => {
      el('line', { x1: sx(t), x2: sx(t), y1: 88, y2: 96, stroke: 'rgba(255,255,255,0.3)' }, svg);
      const tx = el('text', { x: sx(t), y: 112, 'text-anchor': 'middle', fill: '#a8a09c', 'font-size': 11, 'font-family': 'JetBrains Mono, monospace' }, svg);
      tx.textContent = t.toFixed(1);
    });
    // zero line
    el('line', { x1: sx(0), x2: sx(0), y1: 8, y2: 92, stroke: 'rgba(255,255,255,0.35)', 'stroke-dasharray': '3 4' }, svg);
    const zl = el('text', { x: sx(0) - 6, y: 16, 'text-anchor': 'end', fill: '#a8a09c', 'font-size': 10, 'font-family': 'JetBrains Mono, monospace' }, svg);
    zl.textContent = 'LCB = 0';
    // band from LCB to mean
    const band = el('rect', { y: 50, height: 14, rx: 3 }, svg);
    // mean marker
    el('line', { x1: sx(s.mean), x2: sx(s.mean), y1: 30, y2: 84, stroke: '#f6f2ee', 'stroke-width': 2 }, svg);
    const ml = el('text', { x: sx(s.mean) + 6, y: 38, fill: '#f6f2ee', 'font-size': 11, 'font-family': 'JetBrains Mono, monospace' }, svg);
    ml.textContent = `mean ${s.mean.toFixed(3)}`;
    // samples
    s.eps.forEach((v, i) => el('circle', { cx: sx(v), cy: 76 - (i % 2) * 6, r: 5, fill: '#cfc9c0', stroke: '#141112', 'stroke-width': 2 }, svg));
    // LCB marker
    const lcbLine = el('line', { y1: 44, y2: 70, 'stroke-width': 3 }, svg);
    const lcbTxt = el('text', { y: 61, 'font-size': 11, 'font-weight': 700, 'font-family': 'JetBrains Mono, monospace' }, svg);
    const stats = document.createElement('div');
    stats.className = 'stats';
    card.appendChild(stats);
    grid.appendChild(card);
    return { s, card, band, lcbLine, lcbTxt, stats, verdict: card.querySelector('.verdict') };
  });

  const updateLCB = () => {
    const z = parseFloat(zSlider.value);
    zOut.textContent = z.toFixed(2);
    cards.forEach(c => {
      const lcb = c.s.mean - z * c.s.sd;
      const ok = lcb > 0;
      const col = ok ? '#7ed69a' : '#ff4d5e';
      const xl = sx(Math.max(X0, lcb));
      c.band.setAttribute('x', Math.min(xl, sx(c.s.mean)));
      c.band.setAttribute('width', Math.abs(sx(c.s.mean) - xl));
      c.band.setAttribute('fill', ok ? 'rgba(126,214,154,0.22)' : 'rgba(255,77,94,0.25)');
      c.lcbLine.setAttribute('x1', xl); c.lcbLine.setAttribute('x2', xl); c.lcbLine.setAttribute('stroke', col);
      const roomLeft = xl - 8 > 84;
      c.lcbTxt.setAttribute('x', roomLeft ? xl - 8 : xl + 8); c.lcbTxt.setAttribute('fill', col);
      c.lcbTxt.setAttribute('text-anchor', roomLeft ? 'end' : 'start');
      c.lcbTxt.textContent = `LCB ${lcb.toFixed(3)}`;
      c.card.classList.toggle('attempt', ok); c.card.classList.toggle('abstain', !ok);
      c.verdict.className = `verdict ${ok ? 'attempt' : 'abstain'}`;
      c.verdict.textContent = ok ? '✓ Attempt' : '✕ Abstain';
      c.stats.innerHTML = `<span><span class="ovl">ε</span> = <b>${c.s.mean.toFixed(3)}</b></span><span>σ<sub>ε</sub> = <b>${c.s.sd.toFixed(3)}</b></span><span>LCB = <span class="ovl">ε</span> − ${z.toFixed(2)}·σ<sub>ε</sub> = <b>${lcb.toFixed(3)}</b></span>`;
    });
  };
  zSlider.addEventListener('input', updateLCB);
  updateLCB();

  /* ---------- results data (paper Tables 3–5, means) ---------- */
  const LEVELS = {
    sim: ['0%', '6.94%', '28.83%', '63.12%', '87.45%'],
    real: ['0%', '6.94%', '28.83%', '63.12%', '87.45%', 'Real leaf ~70%']
  };
  const DATA = {
    sim: {
      overall: {
        'CGNet (Partial)': [0.240, 0.280, 0.280, 0.300, 0.240],
        'CGNet+Geom (Partial)': [0.440, 0.440, 0.440, 0.460, 0.440],
        'Centroid (Completed)': [0.440, 0.400, 0.560, 0.600, 0.540],
        'CGNet (Completed)': [0.560, 0.500, 0.540, 0.600, 0.680],
        'CGNet+Geom (Completed)': [0.600, 0.660, 0.620, 0.660, 0.680],
        'UNCLE-Grasp (Ours)': [0.360, 0.280, 0.200, 0.500, 0.740]
      },
      attempt: {
        'CGNet (Partial)': [0.700, 0.800, 0.700, 0.780, 0.720],
        'CGNet+Geom (Partial)': [0.640, 0.680, 0.620, 0.640, 0.640],
        'Centroid (Completed)': [0.900, 0.900, 0.900, 0.920, 0.900],
        'CGNet (Completed)': [0.980, 0.880, 0.840, 0.900, 0.900],
        'CGNet+Geom (Completed)': [0.900, 0.860, 0.880, 0.920, 0.880],
        'UNCLE-Grasp (Ours)': [0.520, 0.280, 0.300, 0.600, 0.860]
      },
      cond: {
        'CGNet (Partial)': [0.342, 0.348, 0.417, 0.380, 0.337],
        'CGNet+Geom (Partial)': [0.683, 0.652, 0.708, 0.708, 0.683],
        'Centroid (Completed)': [0.495, 0.443, 0.625, 0.655, 0.600],
        'CGNet (Completed)': [0.580, 0.585, 0.647, 0.690, 0.760],
        'CGNet+Geom (Completed)': [0.675, 0.777, 0.710, 0.730, 0.780],
        'UNCLE-Grasp (Ours)': [0.742, 1.000, 0.750, 0.850, 0.870]
      }
    },
    real: {
      overall: {
        'CGNet (Completed)': [0.450, 0.400, 0.550, 0.500, 0.550, 0.100],
        'CGNet+Geom (Completed)': [0.450, 0.550, 0.400, 0.250, 0.400, 0.200],
        'UNCLE-Grasp (Ours)': [0.250, 0.350, 0.450, 0.500, 0.200, 0.200]
      },
      attempt: {
        'CGNet (Completed)': [0.900, 0.650, 0.750, 0.750, 0.950, 0.300],
        'CGNet+Geom (Completed)': [0.950, 0.650, 0.550, 0.500, 0.850, 0.450],
        'UNCLE-Grasp (Ours)': [0.300, 0.350, 0.450, 0.550, 0.250, 0.600]
      },
      cond: {
        'CGNet (Completed)': [0.500, 0.683, 0.617, 0.683, 0.600, 0.300],
        'CGNet+Geom (Completed)': [0.500, 0.733, 0.600, 0.467, 0.483, 0.367],
        'UNCLE-Grasp (Ours)': [0.800, 1.000, 1.000, 0.950, 0.800, 0.517]
      }
    }
  };
  const METRIC = {
    cond: { label: 'Conditional grasp success', short: 'Success / attempted', desc: 'successful grasps ÷ attempted strawberries' },
    overall: { label: 'Overall grasp success', short: 'Overall success', desc: 'successful grasps ÷ all strawberries' },
    attempt: { label: 'Attempt rate', short: 'Attempt rate', desc: 'attempted ÷ all strawberries' }
  };
  const SETTING = { sim: 'Simulation', real: 'Physical robot' };
  const OURS = 'UNCLE-Grasp (Ours)', BASE = 'CGNet+Geom (Completed)';
  const state = { setting: 'sim', metric: 'cond' };

  const chart = document.getElementById('chart');
  const tooltip = document.getElementById('tooltip');
  const title = document.getElementById('chart-title');
  const note = document.getElementById('chart-note');
  const table = document.getElementById('results-table');

  const showTip = (evt, html) => {
    tooltip.innerHTML = html;
    tooltip.classList.add('show');
    const pad = 16, r = tooltip.getBoundingClientRect();
    let x = evt.clientX + pad, y = evt.clientY + pad;
    if (x + r.width > innerWidth - 8) x = evt.clientX - r.width - pad;
    if (y + r.height > innerHeight - 8) y = evt.clientY - r.height - pad;
    tooltip.style.left = `${x}px`; tooltip.style.top = `${y}px`;
  };
  const hideTip = () => tooltip.classList.remove('show');

  // bar path with 4px rounded top, flat baseline
  const barPath = (x, y, w, h) => {
    const r = Math.min(4, w / 2, h);
    return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
  };

  function render() {
    const { setting, metric } = state;
    const levels = LEVELS[setting];
    const rows = DATA[setting][metric];
    const ours = rows[OURS], base = rows[BASE];
    title.textContent = `${SETTING[setting]} · ${METRIC[metric].label}`;
    chart.setAttribute('aria-label', `${title.textContent}. Grouped bar chart of UNCLE-Grasp versus CGNet+Geom (Completed) across occlusion levels. See the table view for values.`);

    const W = 1000, H = 360, ML = 46, MR = 8, MT = 28, MB = 44;
    const iw = W - ML - MR, ih = H - MT - MB;
    const y = v => MT + ih - v * ih;
    chart.innerHTML = '';
    const svg = el('svg', { viewBox: `0 0 ${W} ${H}` }, chart);
    const g = el('g', { class: 'grid' }, svg);
    const ax = el('g', { class: 'axis' }, svg);
    [0, 0.25, 0.5, 0.75, 1].forEach(t => {
      el('line', { x1: ML, x2: W - MR, y1: y(t), y2: y(t) }, g);
      const tx = el('text', { x: ML - 10, y: y(t) + 4, 'text-anchor': 'end' }, ax);
      tx.textContent = t.toFixed(2);
    });
    el('line', { x1: ML, x2: W - MR, y1: y(0), y2: y(0), stroke: 'rgba(255,255,255,0.35)' }, svg);

    const n = levels.length, gw = iw / n;
    const bw = Math.min(58, gw * 0.3), gap = 2;
    levels.forEach((lv, i) => {
      const cx = ML + gw * i + gw / 2;
      const col = el('g', { class: 'col', tabindex: 0, role: 'listitem' }, svg);
      el('rect', { class: 'hitbg', x: ML + gw * i + 4, y: MT - 20, width: gw - 8, height: ih + 20, fill: 'transparent' }, col);
      const pairs = [[base[i], '#cfc9c0', cx - bw - gap / 2], [ours[i], '#ff4d5e', cx + gap / 2]];
      pairs.forEach(([v, c, x]) => {
        const h = Math.max(0, v * ih);
        el('path', { class: 'bar', d: barPath(x, y(v), bw, h), fill: c }, col);
      });
      const vl = el('text', { class: 'vlab', x: cx + gap / 2 + bw / 2, y: y(ours[i]) - 8, 'text-anchor': 'middle' }, col);
      vl.textContent = ours[i].toFixed(2);
      const xl = el('text', { class: `xlab${lv.startsWith('Real') ? ' real' : ''}`, x: cx, y: H - MB + 24, 'text-anchor': 'middle' }, col);
      xl.textContent = lv;

      const d = ours[i] - base[i];
      const tip = `<div class="tt-title">${lv} occlusion · ${METRIC[metric].short}</div>
        <div class="tt-row"><span><i class="sw ours"></i>UNCLE-Grasp</span><b>${fmt(ours[i])}</b></div>
        <div class="tt-row"><span><i class="sw base"></i>CGNet+Geom (C)</span><b>${fmt(base[i])}</b></div>
        <div class="tt-delta">Δ = ${d >= 0 ? '+' : ''}${d.toFixed(3)}</div>`;
      col.addEventListener('mousemove', e => showTip(e, tip));
      col.addEventListener('mouseleave', hideTip);
      col.addEventListener('focus', () => { const r = col.getBoundingClientRect(); showTip({ clientX: r.left + r.width / 2, clientY: r.top + 20 }, tip); });
      col.addEventListener('blur', hideTip);
    });

    const wins = ours.filter((v, i) => v > base[i]).length;
    const notes = {
      cond: `UNCLE-Grasp is higher on ${wins} of ${n} conditions. When it decides to grasp, it succeeds more often.`,
      overall: `UNCLE-Grasp is higher on ${wins} of ${n} conditions. Because it abstains on uncertain fruit, overall yield can be lower, except at the heaviest simulated occlusion.`,
      attempt: `UNCLE-Grasp attempts more strawberries on ${wins} of ${n} conditions. Lower attempt rates are deliberate abstentions on targets whose grasp feasibility varies across completions.`
    };
    note.textContent = `${METRIC[metric].label} = ${METRIC[metric].desc}. ${notes[metric]}`;

    // full table
    const names = Object.keys(rows);
    const best = levels.map((_, i) => Math.max(...names.map(nm => rows[nm][i])));
    table.innerHTML = `<thead><tr><th>Method</th>${levels.map(l => `<th>${l}</th>`).join('')}</tr></thead>
      <tbody>${names.map(nm => `<tr class="${nm === OURS ? 'ours' : ''}"><td>${nm}</td>${rows[nm].map((v, i) => `<td class="${v === best[i] ? 'best' : ''}">${fmt(v)}</td>`).join('')}</tr>`).join('')}</tbody>`;
  }

  document.querySelectorAll('.seg').forEach(seg => {
    seg.addEventListener('click', e => {
      const b = e.target.closest('button');
      if (!b) return;
      seg.querySelectorAll('button').forEach(x => { x.classList.toggle('active', x === b); x.setAttribute('aria-pressed', x === b); });
      state[seg.dataset.group] = b.dataset.value;
      render();
    });
    seg.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', x.classList.contains('active')));
  });
  render();

  /* pause hero loops when offscreen */
  if ('IntersectionObserver' in window) {
    const vio = new IntersectionObserver(es => es.forEach(e => {
      const v = e.target;
      if (e.isIntersecting) { const p = v.play(); if (p) p.catch(() => {}); } else v.pause();
    }));
    document.querySelectorAll('.demo-card video').forEach(v => vio.observe(v));
  }
})();
