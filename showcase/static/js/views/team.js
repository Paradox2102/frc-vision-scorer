import { h, num, pct, isNum, fmtUnit, fmtClock, stationTag, matchHref, eventHref, prefersReducedMotion, archHeight, archTag } from '../ui.js';
import { getEvent, getTeam } from '../data.js';
import { loadField, FieldView, drawCells, drawHub, allianceExtent, season, COLORS, DEFAULT_FIELD_M } from '../field.js';

const STATS = [
  ['points_per_match', 'HUB points per match', 'pts'],
  ['shots_per_match', 'Shots per match', 'balls', null],
  ['peak_fire_rate_bps', 'Peak fire rate', 'balls/s'],
  ['intake_balls_per_match', 'Fuel collected per match', 'balls'],
  ['avg_speed_mps', 'Average speed', 'm/s'],
  ['max_sustained_mps', 'Top sustained speed', 'm/s'],
  ['moving_frac', 'Time moving', '%'],
  ['cycles_per_min', 'Cycles per minute', null],
  ['opp_side_frac', 'Time on the opponent’s side', '%'],
  ['coverage', 'Share of match time tracked', '%'],
];

// Routine colours: kept clear of alliance red and blue.
const CLUSTER_COLORS = ['#f5b83d', '#5fd4e0', '#c79bff', '#9be36d', '#ff9bd2', '#ffd9a0', '#7fe0b8', '#d0d4e0'];
const BUCKETS = [['auto', 'Auto'], ['transition', 'Transition'], ['active', 'Hub active'], ['inactive', 'Hub inactive'], ['endgame', 'Endgame']];

const ordinal = (n) => {
  const s = ['th', 'st', 'nd', 'rd'], v = n % 100;
  return `${n}${s[(v - 20) % 10] || s[v] || s[0]}`;
};
const letter = (i) => String.fromCharCode(65 + (i % 26));

export async function render({ ev, team }) {
  const [event, data] = await Promise.all([getEvent(ev), getTeam(ev, team)]);
  const field = await loadField(event.field);
  const views = [];
  const cleanups = [];
  const s = data.summary || {};
  const ranks = data.ranks || {};
  const nRanked = data.n_ranked;
  const L = (event.field && event.field.field_m && event.field.field_m[0]) || DEFAULT_FIELD_M[0];
  const evName = `${event.name || event.event_key}${event.year ? ` ${event.year}` : ''}`;

  // ---- summary
  const statItems = STATS.filter(([k]) => isNum(s[k])).map(([k, label, unit]) => h('div.stat',
    h('dt', label),
    h('dd', h('span.stat-val.tnum', fmtUnit(s[k], unit)),
      isNum(ranks[k]) && isNum(nRanked) ? h('span.stat-rank', `${ordinal(ranks[k])} of ${nRanked}`) : null)));
  const profile = s.role_profile ? h('p.page-meta', `Role from its shooting and passing: ${s.role_profile}.`) : null;

  // ---- archetype: trench or bump bot, drum or turret (tracking only)
  const arch = s.archetype;
  let archRow = null;
  if (arch) {
    const crossed = isNum(arch.crossings) && arch.crossings > 0;
    const ht = archHeight(arch);
    archRow = h('dl.arch-row',
      h('div.arch-item', h('dt', 'Build'), h('dd', archTag('build', arch.height_class),
        h('span.arch-why', [
          crossed ? `${num(arch.trench_crossings)} of ${num(arch.crossings)} barrier crossings went under the trench` : 'too few barrier crossings to tell from its paths',
          ht ? `measured about ${ht} tall` : null,
        ].filter(Boolean).join('; ')))),
      h('div.arch-item', h('dt', 'Shooter'), h('dd', archTag('shooter', arch.shooter),
        h('span.arch-why', isNum(arch.side_by_side_rel)
          ? `its balls fly side by side ${num(arch.side_by_side_rel, 2)}× as often as the typical robot here${arch.shooter ? '' : ', which is not clear either way'}`
          : 'too few tracked balls to tell'))),
      h('p.arch-more', h('a', { href: '/how-it-works#archetypes' }, 'How these are worked out')));
  }

  const header = h('header.page-head',
    h('p.crumbs', h('a', { href: '/events' }, 'Events'), ' / ', h('a', { href: eventHref(ev) }, evName)),
    h('h1.page-title', `Team ${data.team_number ?? team}`, h('span.title-year', ` at ${evName}`)),
    isNum(s.n_matches) ? h('p.page-meta', `${num(s.n_matches)} matches at this event.`) : null,
    profile,
    s.low_data ? h('p.notice', 'We tracked this team for too little of its matches to rank it. Treat these numbers as rough.') : null,
    archRow,
    statItems.length ? h('dl.stat-grid', statItems) : null,
    statItems.length && isNum(nRanked) ? h('p.section-note', `Ranks are out of the ${nRanked} teams with enough tracked time. Rates, not totals, because tracked time varies.`) : null);

  // ---- auto paths
  let autoSec = null;
  const auto = data.auto;
  if (auto && Array.isArray(auto.paths) && auto.paths.length) {
    const clusters = Array.isArray(auto.clusters) ? auto.clusters : [];
    const cIndex = new Map(clusters.map((c, i) => [c.id, i]));
    const paths = auto.paths.filter((p) => Array.isArray(p.points) && p.points.length >= 2);
    const maxX = Math.max(...paths.flatMap((p) => p.points.map((q) => q[1])));
    const maxT = Math.max(...paths.flatMap((p) => p.points.map((q) => q[0])));
    let tNow = null, raf = 0;
    const colourOf = (p) => (p.cluster != null && cIndex.has(p.cluster) ? CLUSTER_COLORS[cIndex.get(p.cluster) % CLUSTER_COLORS.length] : COLORS.muted);
    const fv = new FieldView({
      field, year: event.year, perspective: 'alliance', tone: 'grey', xRange: allianceExtent(L, maxX), margin: 0.2,
      label: `Auto paths for team ${team}, alliance perspective: ${clusters.length} repeated routine${clusters.length === 1 ? '' : 's'} and ${paths.filter((p) => p.cluster == null).length} one-off paths.`,
      draw: (ctx, mp) => drawAutoPaths(ctx, mp, paths, colourOf, tNow),
    });
    views.push(fv);
    const replayBtn = h('button.btn', { type: 'button' }, 'Replay the autos');
    const tOut = h('span.replay-time.tnum', { 'aria-live': 'off' });
    const stop = () => { cancelAnimationFrame(raf); tNow = null; tOut.textContent = ''; replayBtn.textContent = 'Replay the autos'; fv.draw(); };
    replayBtn.addEventListener('click', () => {
      if (tNow != null) { stop(); return; }
      replayBtn.textContent = 'Stop';
      const speed = prefersReducedMotion() ? 4 : 1.5;
      let start = null;
      const step = (now) => {
        if (start == null) start = now;
        tNow = (now - start) / 1000 * speed;
        tOut.textContent = `${num(Math.min(tNow, maxT), 1)} s into auto`;
        fv.draw();
        if (tNow >= maxT + 0.5) { stop(); return; }
        raf = requestAnimationFrame(step);
      };
      raf = requestAnimationFrame(step);
    });
    cleanups.push(() => cancelAnimationFrame(raf));
    const legend = h('ul.legend.cluster-legend',
      clusters.map((c, i) => {
        const members = paths.filter((p) => p.cluster === c.id).map((p) => p.label || p.match_key);
        return h('li', h('span.key-line', { style: { background: CLUSTER_COLORS[i % CLUSTER_COLORS.length] }, 'aria-hidden': 'true' }),
          h('span', h('b', `Routine ${letter(i)}`), `: ${c.n ?? members.length} ${(c.n ?? members.length) === 1 ? 'match' : 'matches'}`, members.length ? h('span.legend-sub', ` (${members.join(', ')})`) : null));
      }),
      paths.some((p) => p.cluster == null) ? h('li', h('span.key-line.key-dashed', { 'aria-hidden': 'true' }),
        h('span', h('b', 'One-offs'), `: ${paths.filter((p) => p.cluster == null).map((p) => p.label || p.match_key).join(', ')}`)) : null);
    autoSec = h('section.section', { 'aria-labelledby': 'auto-title' },
      h('h2#auto-title', 'Auto paths'),
      h('p.section-note', 'Every auto we tracked, folded onto one side so red and blue matches line up (own alliance wall on the left). Paths that repeat are grouped into routines. A dot marks where each path starts.'),
      h('div.map-with-legend', h('div.map-main', fv.el, h('div.map-tools', replayBtn, tOut)), legend));
  }

  // ---- heatmap
  let heatSec = null;
  const heat = data.heat;
  if (heat && heat.buckets) {
    const g = heat.grid || { cell_m: 0.5 };
    const avail = BUCKETS.filter(([k]) => Array.isArray(heat.buckets[k]) && heat.buckets[k].length);
    if (avail.length) {
      let cur = avail.some(([k]) => k === 'active') ? 'active' : avail[0][0];
      const all = avail.flatMap(([k]) => heat.buckets[k]);
      const maxX = Math.max(...all.map((c) => (c[0] + 1) * (g.cell_m || 0.5)));
      const fv = new FieldView({
        field, year: event.year, perspective: 'alliance', tone: 'grey', xRange: allianceExtent(L, maxX), margin: 0.15,
        label: '', draw: (ctx, mp) => drawCells(ctx, mp, g, heat.buckets[cur], { rgb: [245, 184, 61] }),
      });
      views.push(fv);
      const summary = h('p.zone-summary', { 'aria-live': 'polite' });
      const update = () => {
        const z = zoneShares(heat.buckets[cur], g, event.year, L);
        const name = avail.find(([k]) => k === cur)[1];
        const txt = z ? `${name}: ${pct(z.own)} of this time in its own alliance zone, ${pct(z.neutral)} in the neutral zone, ${pct(z.opp)} in the opponent’s alliance zone.` : `${name}.`;
        summary.textContent = txt;
        fv.setLabel(`Heatmap of where team ${team} spent time, ${txt}`);
        fv.draw();
      };
      const seg = h('div.seg', { role: 'group', 'aria-label': 'Part of the match' }, avail.map(([k, l]) => {
        const b = h('button.seg-btn', { type: 'button', 'aria-pressed': String(k === cur) }, l);
        b.addEventListener('click', () => { cur = k; seg.querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); update(); });
        return b;
      }));
      update();
      heatSec = h('section.section', { 'aria-labelledby': 'heat-title' },
        h('h2#heat-title', 'Where it spends its time'),
        h('p.section-note', 'Seconds spent in each half-metre cell across all its matches, own alliance wall on the left. Brighter is more time. Dashed lines mark the alliance zones.'),
        seg, h('div.map-solo', fv.el), summary);
    }
  }

  // ---- shooting
  let shootSec = null;
  const sh = data.shooting;
  if (sh && (sh.shoot_cells?.length || sh.pass_cells?.length || sh.shoot_dist_hist?.length)) {
    const g = sh.grid || { cell_m: 0.5 };
    const all = [...(sh.shoot_cells || []), ...(sh.pass_cells || [])];
    const xr = allianceExtent(L, Math.max(...all.map((c) => (c[0] + 1) * (g.cell_m || 0.5))));
    const hub = sh.hub_pos || season(event.year)?.hub;
    const mk = (cells, rgb, label) => {
      const fv = new FieldView({ field, year: event.year, perspective: 'alliance', tone: 'grey', xRange: xr, margin: 0.15, label,
        draw: (ctx, mp) => { drawCells(ctx, mp, g, cells, { rgb }); drawHub(ctx, mp, hub); } });
      views.push(fv);
      return fv.el;
    };
    shootSec = h('section.section', { 'aria-labelledby': 'shoot-title' },
      h('h2#shoot-title', 'Shooting and passing'),
      h('p.section-note', 'Where its volleys started, own alliance wall on the left. The cross is its HUB, with rings at 2 m and 4 m.'),
      h('div.map-pair',
        sh.shoot_cells?.length ? h('figure.map-fig', mk(sh.shoot_cells, [245, 184, 61], `Where team ${team} shot from.`), h('figcaption', h('span.key-swatch.key-shot', { 'aria-hidden': 'true' }), 'Shooting')) : null,
        sh.pass_cells?.length ? h('figure.map-fig', mk(sh.pass_cells, [95, 212, 224], `Where team ${team} passed from.`), h('figcaption', h('span.key-swatch.key-pass', { 'aria-hidden': 'true' }), 'Passing')) : null),
      histogram(sh.dist_bins_m, sh.shoot_dist_hist));
  }

  // ---- matches
  const ms = Array.isArray(data.matches) ? data.matches : [];
  const has = (k) => ms.some((m) => isNum(m[k]));
  const matchSec = h('section.section', { 'aria-labelledby': 'tm-title' },
    h('h2#tm-title', 'Matches'),
    ms.length ? h('div.table-scroll', { tabindex: 0, role: 'region', 'aria-label': 'Match table, scrolls sideways' },
      h('table.data-table',
        h('thead', h('tr', h('th', { scope: 'col' }, 'Match'), h('th', { scope: 'col' }, 'Station'),
          has('tracked_s') ? h('th', { scope: 'col' }, 'Tracked') : null,
          has('avg_speed_mps') ? h('th', { scope: 'col' }, 'Avg speed') : null,
          has('cycles') ? h('th', { scope: 'col' }, 'Cycles') : null,
          has('opp_side_s') ? h('th', { scope: 'col' }, 'Opp. side') : null,
          has('points') ? h('th', { scope: 'col' }, 'HUB pts') : null,
          has('shots') ? h('th', { scope: 'col' }, 'Shots') : null,
          h('th', { scope: 'col' }, h('span.sr-only', 'Replay video')))),
        h('tbody', ms.map((m) => h('tr',
          h('th', { scope: 'row' }, h('a', { href: matchHref(ev, m.match_key) }, m.label || m.match_key)),
          h('td', m.alliance ? stationTag(m.alliance, m.station) : '–'),
          has('tracked_s') ? h('td.tnum', isNum(m.tracked_s) ? fmtClock(m.tracked_s) : '–') : null,
          has('avg_speed_mps') ? h('td.tnum', fmtUnit(m.avg_speed_mps, 'm/s')) : null,
          has('cycles') ? h('td.tnum', num(m.cycles)) : null,
          has('opp_side_s') ? h('td.tnum', isNum(m.opp_side_s) ? `${num(m.opp_side_s)} s` : '–') : null,
          has('points') ? h('td.tnum', num(m.points)) : null,
          has('shots') ? h('td.tnum', num(m.shots)) : null,
          h('td', m.has_video ? h('span.flag-video', 'Replay') : '')))))) : h('p.empty', 'No matches for this team.'));

  const node = h('div.wrap.page-pad.team-page', header, autoSec, heatSec, shootSec, matchSec);
  return {
    title: `Team ${team}, ${evName}`,
    node,
    destroy() { cleanups.forEach((f) => f()); views.forEach((v) => v.destroy()); },
  };
}

function drawAutoPaths(ctx, mp, paths, colourOf, tNow) {
  ctx.lineJoin = 'round'; ctx.lineCap = 'round';
  const order = [...paths].sort((a, b) => (a.cluster == null ? 0 : 1) - (b.cluster == null ? 0 : 1));
  for (const p of order) {
    const col = colourOf(p);
    const pts = tNow == null ? p.points : p.points.filter((q) => q[0] <= tNow);
    if (!pts.length) continue;
    const cp = pts.map((q) => mp.to(q[1], q[2]));
    if (tNow != null && pts.length < p.points.length) {     // interpolate the head
      const a = p.points[pts.length - 1], b = p.points[pts.length];
      const u = (tNow - a[0]) / Math.max(1e-6, b[0] - a[0]);
      cp.push(mp.to(a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u));
    }
    const stroke = (w, style, alpha) => {
      ctx.globalAlpha = alpha; ctx.lineWidth = w; ctx.strokeStyle = style;
      ctx.beginPath(); ctx.moveTo(...cp[0]); for (let i = 1; i < cp.length; i++) ctx.lineTo(...cp[i]); ctx.stroke();
    };
    ctx.setLineDash(p.cluster == null ? [4, 5] : []);
    stroke(4.5, 'rgba(14,18,35,0.8)', 0.7);
    stroke(2.2, col, p.cluster == null ? 0.7 : 0.9);
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
    const [sx, sy] = cp[0];
    ctx.beginPath(); ctx.arc(sx, sy, 3.5, 0, Math.PI * 2); ctx.fillStyle = col; ctx.fill();
    ctx.lineWidth = 1.2; ctx.strokeStyle = 'rgba(14,18,35,0.9)'; ctx.stroke();
    if (tNow != null) {
      const [hx, hy] = cp[cp.length - 1];
      ctx.beginPath(); ctx.arc(hx, hy, 5, 0, Math.PI * 2); ctx.fillStyle = col; ctx.fill();
      ctx.lineWidth = 1.5; ctx.strokeStyle = '#fff'; ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
}

/** Shares of heat-cell seconds in own / neutral / opponent alliance zone (alliance perspective). */
function zoneShares(cells, g, year, L) {
  const s = season(year);
  if (!s || !cells || !cells.length) return null;
  const cell = g.cell_m || 0.5;
  let own = 0, neu = 0, opp = 0;
  for (const [ix, , v] of cells) {
    const xc = (ix + 0.5) * cell;
    if (xc < s.ownMaxX) own += v; else if (xc > s.oppMinX) opp += v; else neu += v;
  }
  const t = own + neu + opp;
  return t > 0 ? { own: own / t, neutral: neu / t, opp: opp / t } : null;
}

function histogram(bins, counts) {
  if (!Array.isArray(bins) || !Array.isArray(counts) || !counts.length) return null;
  const total = counts.reduce((a, b) => a + (b || 0), 0);
  if (!total) return null;
  const max = Math.max(...counts);
  const label = (i) => (isNum(bins[i]) && isNum(bins[i + 1]) ? `${bins[i]}–${bins[i + 1]} m` : isNum(bins[i]) ? `${bins[i]} m+` : String(bins[i] ?? ''));
  return h('figure.histo',
    h('figcaption', h('h3.sub-head', 'How far from the HUB it shoots'),
      h('span.section-note', `Shots counted at each distance, ${num(total)} in all.`)),
    h('table.histo-table',
      h('thead.sr-only', h('tr', h('th', { scope: 'col' }, 'Distance'), h('th', { scope: 'col' }, 'Shots'))),
      h('tbody', counts.map((c, i) => h('tr',
        h('th', { scope: 'row' }, label(i)),
        h('td', h('span.histo-bar', { style: { width: `${c ? Math.max(1.5, c / max * 100) : 0}%` }, 'aria-hidden': 'true' }), h('span.histo-n.tnum', num(c))))))));
}
