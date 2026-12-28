// "Comets you can see right now" card. The list and the chart code come from live.ournightsky.us
// (repo ONSLIVE: data/comets-now.json is rebuilt every day; comets/skychart.js draws the finder chart).
// These are known comets that are up tonight, not leads from this workbench.
const SITE = 'https://live.ournightsky.us/comets/';
const card = document.getElementById('visCard');
const add = src => new Promise((ok, no) => { const s = document.createElement('script'); s.src = src; s.onload = ok; s.onerror = no; document.head.appendChild(s); });
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const NEED = { eye: 'naked eye', bino: 'binoculars', scope: 'telescope', smart: 'smart telescope' };

async function start() {
  if (!card) return;
  try {
    await add(SITE + 'stars.js'); await add(SITE + 'skychart.js');
    const d = await window.ONS_CHART.load(4);
    if (!d || !d.comets.length) return;
    const L = d.comets, list = card.querySelector('#visList'), cv = card.querySelector('canvas'), cap = card.querySelector('#visCap');
    const pick = i => {
      const c = L[i], l = c.north || c.south;
      list.querySelectorAll('button').forEach((b, k) => b.setAttribute('aria-pressed', k === i));
      window.ONS_CHART.draw(cv, c, { fov: 50 });
      cap.textContent = `${c.name}: in ${c.con}` + (l ? `, ${l.part === 'night' ? 'late at night' : l.part + ' sky'}, ${l.dir}, ${l.alt}° up ${c.north ? 'from mid-northern latitudes' : 'from 33° south'}` : '') + `. ${Math.round(c.earth_mi)} million miles from Earth.`;
    };
    list.innerHTML = L.map((c, i) => `<button class="chip" data-i="${i}" aria-pressed="false">${esc(c.nick || c.name)} · mag ${window.ONS_CHART.today(c)[3].toFixed(1)} · ${NEED[c.how] || ''}</button>`).join('');
    list.addEventListener('click', e => { const b = e.target.closest('button'); if (b) pick(+b.dataset.i); });
    card.hidden = false;
    pick(0);
    const again = () => { const b = list.querySelector('[aria-pressed="true"]'); if (b) pick(+b.dataset.i); };
    addEventListener('resize', again);
    document.getElementById('moreSky')?.addEventListener('toggle', again);      // the chart has no size while the box is closed
  } catch (e) { /* the card stays hidden when the list cannot be reached */ }
}
start();
