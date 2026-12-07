import { h, num, pct, isNum, fmtUnit, fmtDateRange, matchHref, teamHref, eventDownloadHref, downloadRow } from '../ui.js';
import { getEvent, mediaUrl } from '../data.js';
import { loadField, FieldView, drawCells, drawHub, allianceExtent, season, DEFAULT_FIELD_M } from '../field.js';

// Team table columns: [key, header, unit, short header for narrow screens]
const COLS = [
  ['n_matches', 'Matches', 'int'],
  ['coverage', 'Tracked', '%'],
  ['points_per_match', 'HUB pts / match', 'pts'],
  ['shots_per_match', 'Shots / match', 'balls'],
  ['peak_fire_rate_bps', 'Peak fire rate', 'balls/s'],
  ['intake_balls_per_match', 'Fuel collected / match', 'balls'],
  ['avg_speed_mps', 'Avg speed', 'm/s'],
  ['cycles_per_min', 'Cycles / min', null],
  ['opp_side_frac', 'Opp. side', '%'],
];

export async function render({ ev }) {
  const event = await getEvent(ev);
  const views = [];
  const field = await loadField(event.field);
  const st = event.stats || {};
  const matches = Array.isArray(event.matches) ? event.matches : [];
  const teams = Array.isArray(event.teams) ? event.teams : [];
  const leaders = Array.isArray(event.leaders) ? event.leaders : [];

  const where = [fmtDateRange(event.start_date, event.end_date), event.city].filter(Boolean).join(', ');
  const statBits = [
    isNum(st.n_matches) && `${num(st.n_matches)} matches`,
    isNum(st.n_teams) && `${num(st.n_teams)} teams`,
    isNum(st.robot_hours_tracked) && `${num(st.robot_hours_tracked, 1)} robot-hours tracked`,
    isNum(st.labelled_frac) && `${pct(st.labelled_frac)} of on-field robot time has a team number on it`,
    isNum(st.shots_counted) && `${num(st.shots_counted)} shots counted`,
    isNum(st.n_videos) && st.n_videos > 0 && `${num(st.n_videos)} ${st.n_videos === 1 ? 'match has' : 'matches have'} a replay video`,
  ].filter(Boolean);

  const header = h('header.page-head',
    h('p.crumbs', h('a', { href: '/events' }, 'Events')),
    h('h1.page-title', event.name || event.event_key, event.year ? h('span.title-year.tnum', ` ${event.year}`) : null),
    where ? h('p.page-meta', where) : null,
    statBits.length ? h('ul.stat-list', statBits.map((b) => h('li', b))) : null,
    downloadRow(eventDownloadHref(ev), 'Download event data (JSON)',
      'One file with every match and team at this event.'));

  // ---- leader boards
  const boards = leaders.length ? h('section.section', { 'aria-labelledby': 'leaders-title' },
    h('h2#leaders-title', 'Leaders'),
    h('p.section-note', 'Teams with too little tracked time are left off these boards. Rankings sort teams into tiers well; a team 12th versus 15th is inside the noise.'),
    h('div.board-grid', leaders.map((b) => board(ev, b)))) : null;

  // ---- event-wide maps
  let mapsSec = null;
  const maps = event.maps;
  if (maps && (maps.shoot_cells?.length || maps.pass_cells?.length)) {
    const L = (event.field && event.field.field_m && event.field.field_m[0]) || DEFAULT_FIELD_M[0];
    const g = maps.grid || { cell_m: 0.5 };
    const allCells = [...(maps.shoot_cells || []), ...(maps.pass_cells || [])];
    const maxX = Math.max(...allCells.map((c) => (c[0] + 1) * (g.cell_m || 0.5)));
    const xr = allianceExtent(L, maxX);
    const hub = season(event.year)?.hub;
    const mk = (cells, rgb, label) => {
      const fv = new FieldView({
        field, year: event.year, perspective: 'alliance', tone: 'grey', xRange: xr, margin: 0.15, label,
        draw: (ctx, mp) => { drawCells(ctx, mp, g, cells, { rgb, max: 1 }); drawHub(ctx, mp, hub); },
      });
      views.push(fv);
      return fv.el;
    };
    mapsSec = h('section.section', { 'aria-labelledby': 'maps-title' },
      h('h2#maps-title', 'Where the event shot and passed from'),
      h('p.section-note', 'Every team folded onto one side of the field: own alliance wall on the left, so red and blue matches stack up. Brighter cells had more volleys. The cross is the HUB, with rings at 2 m and 4 m.'),
      h('div.map-pair',
        maps.shoot_cells?.length ? h('figure.map-fig', mk(maps.shoot_cells, [245, 184, 61], 'Heatmap of where shooting volleys started, all teams, alliance perspective. Most shots come from inside the own alliance zone near the HUB.'), h('figcaption', h('span.key-swatch.key-shot', { 'aria-hidden': 'true' }), 'Shooting')) : null,
        maps.pass_cells?.length ? h('figure.map-fig', mk(maps.pass_cells, [95, 212, 224], 'Heatmap of where passing volleys started, all teams, alliance perspective. Passes come from the neutral zone and beyond.'), h('figcaption', h('span.key-swatch.key-pass', { 'aria-hidden': 'true' }), 'Passing')) : null));
  }

  // ---- matches
  const withVideo = matches.filter((m) => m.video);
  const listEl = h('ol.match-list');
  const countEl = h('p.match-count', { 'aria-live': 'polite' });
  let filter = 'all', q = '';
  const renderList = () => {
    const tn = q.trim().replace(/\D/g, '');
    const rows = matches.filter((m) => (filter === 'all' || m.video)
      && (!tn || [...(m.red || []), ...(m.blue || [])].some((t) => String(t) === tn)));
    listEl.replaceChildren(...rows.map((m) => matchRow(ev, m, tn)));
    countEl.textContent = rows.length === matches.length ? `${matches.length} matches`
      : `${rows.length} of ${matches.length} matches${tn ? ` with team ${tn}` : ''}${filter === 'video' ? ', replay video only' : ''}`;
    if (!rows.length) listEl.replaceChildren(h('li.empty', tn ? `No match with team ${tn}${filter === 'video' ? ' has a replay video' : ''}.` : 'No matches match this filter.'));
  };
  const seg = h('div.seg', { role: 'group', 'aria-label': 'Which matches to show' },
    ...[['all', 'All matches'], ['video', `With replay video (${withVideo.length})`]].map(([v, l]) => {
      const b = h('button.seg-btn', { type: 'button', 'aria-pressed': String(v === filter) }, l);
      b.addEventListener('click', () => { filter = v; seg.querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); renderList(); });
      return b;
    }));
  const search = h('input.search', { type: 'search', inputmode: 'numeric', placeholder: 'Team number', 'aria-label': 'Show only matches with this team number', autocomplete: 'off' });
  search.addEventListener('input', () => { q = search.value; renderList(); });
  renderList();

  const thumbs = withVideo.length ? h('ul.thumb-row', withVideo.map((m) => h('li',
    h('a.thumb-card', { href: matchHref(ev, m.match_key) },
      m.thumb ? h('img', { src: mediaUrl(m.thumb), alt: '', loading: 'lazy', width: 320, height: 180 }) : h('span.thumb-blank', { 'aria-hidden': 'true' }),
      h('span.thumb-label', m.label || m.match_key),
      h('span.thumb-teams', h('span.cap-red', (m.red || []).join(' ')), h('span.cap-blue', (m.blue || []).join(' '))))))) : null;

  const matchSec = h('section.section', { 'aria-labelledby': 'matches-title' },
    h('h2#matches-title', 'Matches'),
    thumbs ? h('h3.sub-head', 'With a replay video') : null,
    thumbs,
    h('div.list-tools', seg, h('label.search-wrap', h('span.sr-only', 'Team number'), search), countEl),
    listEl);

  // ---- team table
  const teamSec = teams.length ? teamTable(ev, teams) : null;

  const node = h('div.wrap.page-pad.event-page', header, boards, mapsSec, matchSec, teamSec);
  return {
    title: `${event.name || event.event_key}${event.year ? ` ${event.year}` : ''}`,
    node,
    destroy() { views.forEach((v) => v.destroy()); },
  };
}

function board(ev, b) {
  const top = Array.isArray(b.top) ? b.top.filter((r) => isNum(r.value)) : [];
  const max = Math.max(...top.map((r) => r.value), 0) || 1;
  return h('article.board',
    h('h3.board-title', b.title || b.key, b.unit && b.unit !== '%' ? h('span.board-unit', ` (${b.unit})`) : null),
    b.blurb ? h('p.board-blurb', b.blurb) : null,
    top.length ? h('ol.bars', top.map((r, i) => h('li.bar-row',
      h('span.bar-rank.tnum', String(i + 1)),
      h('a.bar-team.tnum', { href: teamHref(ev, r.team_number) }, String(r.team_number)),
      h('span.bar-track', { 'aria-hidden': 'true' }, h('span.bar-fill', { style: { width: `${Math.max(2, r.value / max * 100)}%` } })),
      h('span.bar-val.tnum', fmtUnit(r.value, b.unit))))) : h('p.empty', 'No ranked teams yet.'));
}

function matchRow(ev, m, hl) {
  const team = (t) => h(`span.mt${String(t) === hl ? '.hl' : ''}`, String(t));
  return h('li.match-row',
    h('a.match-link', { href: matchHref(ev, m.match_key) },
      h('span.match-label', m.label || m.match_key),
      h('span.match-al.al-red', h('span.sr-only', 'Red: '), (m.red || []).map(team)),
      h('span.match-al.al-blue', h('span.sr-only', 'Blue: '), (m.blue || []).map(team)),
      h('span.match-flag', m.video ? h('span.flag-video', 'Replay') : '')));
}

function teamTable(ev, teams) {
  const cols = COLS.filter(([k]) => teams.some((t) => isNum(t[k])));
  let sortKey = 'team_number', dir = 1;
  const tbody = h('tbody');
  const ths = [];
  const fill = () => {
    const rows = [...teams].sort((a, b) => {
      const va = a[sortKey], vb = b[sortKey];
      if (!isNum(va) && !isNum(vb)) return a.team_number - b.team_number;
      if (!isNum(va)) return 1;
      if (!isNum(vb)) return -1;
      return (va - vb) * dir || a.team_number - b.team_number;
    });
    tbody.replaceChildren(...rows.map((t) => h(`tr${t.low_data ? '.low-data' : ''}`,
      h('th', { scope: 'row' }, h('a', { href: teamHref(ev, t.team_number) }, String(t.team_number)),
        t.low_data ? h('span.low-flag', { title: 'Too little tracked time to rank' }, 'few data') : null),
      cols.map(([k, , unit]) => h('td.tnum', unit === 'int' ? num(t[k]) : fmtUnit(t[k], unit))))));
    ths.forEach(({ th, key }) => th.setAttribute('aria-sort', key === sortKey ? (dir > 0 ? 'ascending' : 'descending') : 'none'));
  };
  const headCell = (key, label) => {
    const btn = h('button.sort-btn', { type: 'button' }, label, h('span.sort-ind', { 'aria-hidden': 'true' }));
    const th = h('th', { scope: 'col' }, btn);
    btn.addEventListener('click', () => {
      if (sortKey === key) dir = -dir; else { sortKey = key; dir = key === 'team_number' ? 1 : -1; }
      fill();
    });
    ths.push({ th, key });
    return th;
  };
  const table = h('table.data-table',
    h('caption.sr-only', 'All teams at this event. Select a column header to sort.'),
    h('thead', h('tr', headCell('team_number', 'Team'), cols.map(([k, l]) => headCell(k, l)))),
    tbody);
  fill();
  return h('section.section', { 'aria-labelledby': 'teams-title' },
    h('h2#teams-title', 'Teams'),
    h('p.section-note', 'Rates per match or per minute, not totals, because tracked time varies from robot to robot. Rows marked “few data” had too little tracked time to rank.'),
    h('div.table-scroll', { tabindex: 0, role: 'region', 'aria-label': 'Team table, scrolls sideways' }, table));
}
