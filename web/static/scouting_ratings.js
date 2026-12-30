// Per-replay scout edits live only in this browser. Never change the tracking record.
const MatchRatings = (() => {
  const panel = () => document.getElementById('ratingsPanel');
  const text = value => String(value ?? '').replace(/[&<>"']/g, c =>
    ({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'}[c]));
  const time = seconds => Math.floor(seconds / 60) + ':' + String(Math.floor(seconds % 60)).padStart(2, '0');
  const labels = {performance:'Performance', drive:'Drive team', stability:'Stability', defense:'Defense'};
  let generation = 0;
  function clear() {
    generation++;
    panel().querySelector('video')?.pause();
    panel().replaceChildren();
    panel().hidden = true;
  }
  async function show(event, team) {
    clear();
    const mine = generation, box = panel();
    const base = '/api/scouting/' + encodeURIComponent(event);
    try {
      const response = await fetch(base + '/ratings/' + encodeURIComponent(team));
      if (!response.ok) throw Error('Ratings unavailable');
      const matches = await response.json();
      if (mine !== generation || !matches.length) return;
      box.hidden = false;
      box.innerHTML = '<div class="rt-head"><h2>Match ratings · ' + text(team) + '</h2>' +
        '<select class="sc-select" aria-label="Rated match"></select><span class="rt-score"></span></div><div class="rt-layout"></div>';
      const select = box.querySelector('select');
      for (const row of matches) select.add(new Option(row.match, row.match));
      select.onchange = () => draw(box, base, team, matches[select.selectedIndex]);
      select.onchange();
    } catch {
      if (mine === generation) {
        box.hidden = false;
        box.textContent = 'Match ratings unavailable. Refresh to retry.';
      }
    }
  }

  function draw(box, base, team, row) {
    const root = box.querySelector('.rt-layout');
    root.querySelector('video')?.pause();
    const stages = row.ratings;
    const storage = 'parallax.ratings.v1.' + row.replay + '.' + team;
    const overrides = {};
    try { Object.assign(overrides, JSON.parse(localStorage.getItem(storage))); } catch {}
    const [red, blue] = row.scores || [];
    box.querySelector('.rt-score').innerHTML = 'Official score &nbsp; <b class="rt-red">Red ' +
      text(red ?? '—') + '</b> &nbsp; <b class="rt-blue">Blue ' + text(blue ?? '—') + '</b>';
    root.innerHTML = '<div><div class="rt-grid" id="rtMain"></div>' +
      '<p class="rt-quiet">1 ineffective · 3 neutral · 5 exceptional &nbsp; <span class="rt-review">? needs review</span> · — not rated</p>' +
      '<details id="rtShifts"><summary>Teleop breakdown</summary><div id="rtParts"></div></details>' +
      '<div class="rt-detail" aria-live="polite"></div>' +
      '<details><summary>How ratings work</summary><p class="rt-quiet">These are provisional estimates. Phase performance uses the robot’s share of estimated alliance fuel points. Thresholds are 10%, 25%, 40% and 60%. Teleop excludes the final 30 seconds. Under 50% observed speed leaves the phase unrated. With at least 80% observed, under half a second of movement and no detected contribution, performance and stability score 1 unless repeated measurements show a shift of at least 1 m within a second. Defense-only play scores 3. Unclear outcomes default to 3 with a question mark.</p>' +
      '<p class="rt-quiet">Drive uses crossing completion after autonomous. Stability uses tracked stalls, movement and broadcast reports. Defense uses seconds applying pressure, with thresholds of 1, 3, 7 and 15 seconds. These measures cannot distinguish every strategy or mechanical issue. Select a score to review the evidence or correct it. Edits remain in this browser.</p></details></div>' +
      '<div class="rt-media"><video controls playsinline preload="metadata"></video><p class="rt-quiet" id="rtCaption"></p><div class="rt-notes"></div></div>';
    const video = root.querySelector('video');
    const caption = root.querySelector('#rtCaption');
    const detail = root.querySelector('.rt-detail');
    const notes = root.querySelector('.rt-notes');
    video.src = row.broadcast ? base + '/broadcast/' + encodeURIComponent(row.replay) :
      '/api/replays/' + encodeURIComponent(row.replay) + '/video';
    caption.textContent = row.broadcast ? 'Original broadcast · select a phase or commentary cue' : 'Annotated replay · source broadcast unavailable';
    video.onerror = () => {caption.textContent = 'Video unavailable in this browser.';};
    const intervals = new Map(row.phases.map(p => [p.phase,p]));
    function play(at) {
      if (!row.broadcast || !Number.isFinite(at)) return;
      video.currentTime = Math.max(0,at);
      video.play().catch(() => { caption.textContent = 'Press play to review this moment.'; });
    }
    const cueButtons = row.notes.map(n => {
      const b = document.createElement('button');
      b.type = 'button';
      b.innerHTML = '<b>' + time(n.t_video) + ' · ' + text(n.type.replaceAll('_',' ')) + '</b>' + text(n.quote);
      b.onclick = () => {
        if (row.broadcast) play(n.t_video - 5);
        else if (n.youtube_url?.startsWith('https://www.youtube.com/watch?')) window.open(n.youtube_url,'_blank','noopener');
      };
      b.disabled = !row.broadcast && !n.youtube_url;
      notes.append(b);
      return b;
    });
    if (!cueButtons.length) notes.textContent = 'No matched announcer notes for this team.';
    let selected = 'teleop.stability';
    function sync() {
      if (!row.broadcast) return;
      const now = video.currentTime;
      const phase = row.phases.find(p => p.phase !== 'teleop' && p.start_s <= now && now < p.end_s);
      for (const b of root.querySelectorAll('[data-phase]')) {
        const key = b.dataset.phase;
        const active = key === phase?.phase || (key === 'teleop' && phase?.within === 'teleop' && phase.phase !== 'endgame');
        b.classList.toggle('rt-live',active);
      }
      cueButtons.forEach((b,i) => {
        const offset = now - row.notes[i].t_video;
        const live = offset >= -1 && offset < 6;
        if (live && b.getAttribute('aria-pressed') !== 'true') notes.scrollTop = b.offsetTop - notes.offsetTop;
        b.setAttribute('aria-pressed',String(live));
      });
      caption.textContent = 'Broadcast · ' + time(now) + (phase ? ' · ' + (stages.find(s=>s.key===phase.phase)?.label || phase.phase) : '');
    }
    video.ontimeupdate = sync;
    function render() {
      const [stage,metric] = selected.split('.');
      const estimate = stages.find(s=>s.key===stage)[metric];
      const changed = Object.hasOwn(overrides,selected);
      const value = changed ? overrides[selected] : estimate.value;
      function grid(part, keys) {
        const header = part.map(s => '<button type="button" class="rt-stage" data-phase="' + s.key + '" ' +
          (row.broadcast && intervals.has(s.key) ? '' : 'disabled') + '>' + text(s.label) + '</button>').join('');
        let html = '<small>Out of 5</small>' + header;
        if (part.some(s => s.points != null)) {
          html += '<small>Est. fuel pts</small>' + part.map(s => '<small style="text-align:center">' +
            (s.points == null ? '—' : s.points.toFixed(1)) + '</small>').join('');
        }
        for (const k of keys) {
          html += '<span>' + labels[k] + '</span>';
          for (const s of part) {
            const id = s.key + '.' + k;
            const edited = Object.hasOwn(overrides,id);
            const v = edited ? overrides[id] : s[k].value;
            const review = !edited && s[k].confidence === 'Needs review';
            html += '<button type="button" class="rt-value" data-id="' + id + '" data-v="' + text(v) +
              '" aria-pressed="' + (id === selected) + '" aria-label="' + text(s.label + ' ' + labels[k] + ' ' + (v ?? 'not rated')) +
              '" title="' + text(s[k].reason) + '" ' + (s.key==='auto' && k==='drive' ? 'disabled' : '') + '>' +
              text(v ?? '—') + (edited ? '<small> ✎</small>' : review ? '<sup class="rt-review">?</sup>' : '') + '</button>';
          }
        }
        return html;
      }
      root.querySelector('#rtMain').innerHTML = grid(stages.slice(0,3),Object.keys(labels));
      root.querySelector('#rtShifts').hidden = stages.length <= 3;
      root.querySelector('#rtParts').innerHTML = stages.length <= 3 ? '' :
        '<div class="rt-grid rt-breakdown">' + grid(stages.slice(3),Object.keys(labels)) + '</div>';
      for (const b of root.querySelectorAll('[data-id]')) b.onclick = () => {selected=b.dataset.id; render();};
      for (const b of root.querySelectorAll('[data-phase]')) b.onclick = () => play(intervals.get(b.dataset.phase).start_s);
      const phase = stages.find(s=>s.key===stage);
      detail.innerHTML = '<b>' + text(phase.label + ' · ' + labels[metric]) + '</b> &nbsp; ' +
        '<small>' + text(changed ? 'Scout edit' : estimate.confidence === 'Needs review' ? 'Needs review' :
          estimate.confidence ? estimate.confidence + ' confidence' : 'Not rated') + '</small><div>' +
        (changed ? 'Original estimate ' + text(estimate.value ?? '—') + ' · ' : '') + text(estimate.reason) +
        '</div><div class="rt-edit"><small>Scout rating</small></div>';
      if (phase.evidence) {
        const e = phase.evidence;
        const line = document.createElement('div');
        line.className = 'rt-quiet';
        line.textContent = e.observed_s + ' of ' + (phase.end - phase.start) +
          ' s with usable speed · ' + e.measured_s + ' s measured · ' +
          e.tentative_s + ' s tentative ID · ' + e.estimated_s + ' s estimated · ' +
          e.coasting_s + ' s coasting · ' + e.unknown_s + ' s unknown';
        detail.querySelector('.rt-edit').before(line);
      }
      const edit = detail.querySelector('.rt-edit');
      const options = [1,2,3,4,5];
      if (metric==='defense' || metric==='drive') options.push(null);
      options.push('Reset');
      for (const n of options) {
        const b = document.createElement('button');
        b.type='button';
        b.textContent = n ?? 'N/A';
        b.setAttribute('aria-pressed',String(value===n));
        b.onclick = () => {
          if (n==='Reset') delete overrides[selected]; else overrides[selected] = n;
          let saved = true;
          try { localStorage.setItem(storage,JSON.stringify(overrides)); } catch { saved=false; }
          render();
          const msg = document.createElement('small');
          msg.textContent = saved ? 'Saved in this browser' : 'Temporary edit · browser storage unavailable';
          detail.append(msg);
        };
        edit.append(b);
      }
      sync();
    }
    render();
  }
  return {clear,show};
})();
