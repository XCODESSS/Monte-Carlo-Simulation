(() => {
'use strict';
const $ = id => document.getElementById(id), D = window.DATA, E = window.Engine, CARDS = window.CARDS;
const calm = matchMedia('(prefers-reduced-motion:reduce)');
const num = v => Math.round(v).toLocaleString('en-US');
const seed = () => (Math.random() * 4294967296) >>> 0;
const signed = (v, d = 0) => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(d);
const pc = x => (Math.exp(x) - 1) * 100;
const CHIPS = [[10, 0], [50, 0], [100, 0], [250, 1], [500, 2]];          // [value, rank needed]
const RANKS = [[0, 'Tourist'], [6, 'Regular'], [16, 'High roller'], [32, 'Whale']];
const FELTS = ['green', 'wine', 'night', 'night'];
const NAMES = { up: 'Up', down: 'Down', calm: 'Calm', wild: 'Wild' }, HINT = { up: 'above today\'s price', down: 'below today\'s price', calm: 'middle four', wild: 'top or bottom' };

/* ---------- saved between visits ---------- */
const fresh = () => ({ chips: 1000, bets: [], cards: [], board: [], bet: 0, back: 0, gifts: 0, falseWins: 0, near: 0, ms: 0, sound: true, pick: '' });
const KEY = 'stock-table-1';
let P; try { P = { ...fresh(), ...JSON.parse(localStorage.getItem(KEY)) }; } catch { P = fresh(); }
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(P)); } catch { /* private window: play on without saving */ } };
const rank = () => RANKS.findLastIndex(r => P.bets.length >= r[0]);
let seen = performance.now();
const clock = () => { const n = performance.now(); P.ms += Math.min(n - seen, 60000); seen = n; };   // long idle gaps don't count

/* ---------- sound ---------- */
let ac;
function tone(f, t = 0, len = .09, vol = .06, type = 'triangle') {
  if (!P.sound) return; ac ||= new AudioContext(); const o = ac.createOscillator(), g = ac.createGain(), s = ac.currentTime + t;
  o.type = type; o.frequency.value = f; g.gain.setValueAtTime(vol, s); g.gain.exponentialRampToValueAtTime(.0001, s + len); o.connect(g).connect(ac.destination); o.start(s); o.stop(s + len);
}
const fanfare = big => [523, 659, 784, 1047, ...(big ? [1319, 1568, 2093] : [])].forEach((f, i) => tone(f, i * .085, .28, .07));

/* ---------- a round ---------- */
let R = null, stakes = {}, last = {}, size = 50, mode = 'bet', day = 0, frac = 0, fan = 0, raf = 0, cashed = null, offer = 0;
const staked = (s = stakes) => Object.values(s).reduce((a, b) => a + b, 0);
function next() {
  const syms = Object.keys(D.stocks), sym = D.stocks[P.pick] ? P.pick : syms[Math.floor(Math.random() * syms.length)], c = D.stocks[sym].c;
  const i = E.LOOKBACK + Math.floor(Math.random() * (c.length - E.LOOKBACK - E.DAYS));
  R = { ...E.deal(c, i, seed(), 260), sym, i, start: c[i] }; R.sorted = Float64Array.from(R.ends).sort();
  stakes = {}; cashed = null; day = frac = fan = 0; mode = 'bet'; document.body.classList.remove('busy');
  const m = $('mood'); m.className = ''; void m.offsetWidth; m.className = R.mood > 1.25 ? 'shaky' : '';
  m.textContent = R.mood > 1.25 ? 'Jumpy lately' : R.mood < .75 ? 'Quiet lately' : 'Moving as usual';
  $('stock').textContent = D.stocks[R.sym].name; picker();
  $('card').innerHTML = ''; if (innerWidth <= 960 && scrollY > 80) scrollTo({ top: 0, behavior: calm.matches ? 'auto' : 'smooth' });
  cells(); talk(); buttons(); draw();
}
// Real prices in the stock's own currency. The Nifty is an index, so it gets no currency sign.
function money(v, dp = v < 1000 ? 2 : 0) {
  const s = D.stocks[R.sym], o = { minimumFractionDigits: dp, maximumFractionDigits: dp };
  return new Intl.NumberFormat(s.cur === 'INR' ? 'en-IN' : 'en-US', R.sym[0] === '^' ? o : { ...o, style: 'currency', currency: s.cur, currencyDisplay: 'narrowSymbol' }).format(v);
}
const priceAt = x => R.start * Math.exp(x);
function zonePrice(z) {
  const dp = R.start < 20 ? 2 : R.start < 200 ? 1 : 0, lim = [null, ...R.edges.slice(0, 3), 0, ...R.edges.slice(4), null], at = k => money(priceAt(lim[k]), dp);
  return z === 0 ? `Below ${at(1)}` : z === 7 ? `Above ${at(7)}` : `${at(z)}–${at(z + 1).replace(/^[^\d]+/, '')}`;
}
const edgeText = e => signed(pc(e), Math.abs(pc(e)) < 9.95 ? 1 : 0);
function zoneName(z) { const e = R.edges; return z === 0 ? `below ${edgeText(e[0])}%` : z === 7 ? `above ${edgeText(e[6])}%` : z === 3 ? `${edgeText(e[2])} to 0%` : z === 4 ? `0 to ${edgeText(e[4])}%` : `${edgeText(e[z - 1])} to ${edgeText(e[z])}%`; }
const Rmax = 2.45, yOf = (x, h) => h / 2 - Math.max(-1, Math.min(1, x / (R.sd * Rmax))) * h / 2;
function cells() {
  const h = $('wall').clientHeight;
  const html = (id, name, cls, style, move = '') => { const b = R.bets[id], n = Math.round(b.p * 100); return `<button type="button" class="cell ${cls}" data-id="${id}" style="${style}" aria-label="${name}${move && `, ${move}`}. ${n} in 100 futures. Pays ${b.pays} times."><span>${name}<small>${n < 1 ? 'under 1' : n} in 100${move && `<em>${move}</em>`}</small></span><strong>${b.pays}×</strong></button>`; };
  $('wall').innerHTML = [7, 6, 5, 4, 3, 2, 1, 0].map(z => { const t = z === 7 ? 0 : yOf(R.edges[z], h), b = z === 0 ? h : yOf(R.edges[z - 1], h); return html('z' + z, zonePrice(z), z < 4 ? 'down' : '', `top:${t}px;height:${b - t + 1.5}px`, zoneName(z)); }).join('');
  $('outside').innerHTML = ['down', 'calm', 'wild', 'up'].map(id => html(id, NAMES[id], '', '')).join('');
  $('outside').querySelectorAll('.cell').forEach(c => { c.title = `${NAMES[c.dataset.id]}: ${HINT[c.dataset.id]}`; });
  for (const id in stakes) stack(id);
}
const cell = id => document.querySelector(`.cell[data-id=${id}]`);
function stack(id) {
  const c = cell(id); c.querySelector('.stack')?.remove(); if (!stakes[id]) return c.classList.remove('live');
  const v = stakes[id], k = CHIPS.findLast(x => v >= x[0])[0], s = document.createElement('i'); s.className = `chip stack c${k}`; s.style.fontStyle = 'normal'; s.textContent = v; c.append(s); c.classList.add('live');
}
function place(id, v = size) {
  if (mode !== 'bet') return; if (v > P.chips) { say('Not enough chips for that', 'Pick a smaller chip, or press Clear.'); return; }
  P.chips -= v; stakes[id] = (stakes[id] || 0) + v; tone(1800, 0, .04, .05, 'square'); tone(1200, .03, .05, .04, 'square'); stack(id); talk(); buttons();
}
function clearBets() { if (mode !== 'bet') return; P.chips += staked(); for (const id of Object.keys(stakes)) { delete stakes[id]; stack(id); } talk(); buttons(); }
for (const w of ['wall', 'outside']) $(w).addEventListener('click', e => { const c = e.target.closest('.cell'); if (c) place(c.dataset.id); });

/* ---------- words ---------- */
function say(a, b = '') { $('say').textContent = a; $('sub').textContent = b; }
function talk() {
  const n = P.bets.length, s = staked();
  if (s) return say(`${num(s)} chips down`, n < 2 ? 'The odds come from 10,000 simulated months. Press Deal to see them, then watch what really happened.' : 'Add more, or deal.');
  if (!n) return say(`Where will ${D.stocks[R.sym].name} be in a month?`, 'These are its real prices from a secret date in the past. Pick a chip, then tap the price you expect.');
  say('Where does it land?', n < 3 ? 'Calm pays if it ends in the four middle zones. Wild pays if it ends in the top or bottom one.' : '');
}
function buttons() {
  const s = staked(), m = $('main'), run = mode === 'run'; m.className = run && !cashed ? 'cash' : '';
  $('mainlabel').textContent = mode === 'bet' ? 'Deal' : run ? (cashed ? 'Cashed out' : 'Cash out') : 'Next round';
  $('mainsub').textContent = mode === 'bet' ? (s ? '' : 'place a bet first') : run ? (cashed ? `for ${num(cashed.got)}` : day ? `for ${num(offer)} chips` : 'starting') : '';
  $('pick').disabled = run; m.disabled = mode === 'bet' ? !s : run ? !!cashed || !day : false;
  $('clear').disabled = mode !== 'bet' || !s; const l = staked(last); $('again').disabled = mode === 'run' || !l || !!s && mode === 'bet' || l > P.chips;
  $('balance').textContent = num(P.chips); $('handcount').textContent = `${P.cards.length}/13`;
  const r = rank(); document.body.dataset.felt = FELTS[r];
  $('chips').innerHTML = CHIPS.filter(c => c[1] <= r).map(([v]) => `<button type="button" class="chip c${v}" data-v="${v}" aria-pressed="${v === size}" aria-label="${v} chip">${v}</button>`).join('');
}
$('chips').addEventListener('click', e => { const c = e.target.closest('.chip'); if (!c) return; size = +c.dataset.v; tone(1500, 0, .04, .04, 'square'); buttons(); $('chips').querySelector(`[data-v="${size}"]`).focus({ preventScroll: true }); });
const picker = () => { $('pick').value = D.stocks[P.pick] ? P.pick : ''; $('how').textContent = $('pick').value ? 'your pick' : 'random'; };
$('pick').innerHTML = '<option value="">Random stock</option>' + Object.entries(D.stocks).map(([k, s]) => `<option value="${k}">${s.name}</option>`).join('');
$('pick').onchange = () => {
  P.pick = $('pick').value; picker(); save();
  // Keep the round if the chosen stock is already on the table. Otherwise hand the chips back and deal a new one.
  if (mode === 'done' || P.pick && P.pick !== R.sym) { clearBets(); next(); }
};
$('clear').onclick = clearBets;
$('again').onclick = () => { const l = { ...last }; if (mode === 'done') next(); for (const id in l) place(id, l[id]); start(); };
$('main').onclick = () => mode === 'bet' ? start() : mode === 'run' ? cashOut() : next();

/* ---------- the reveal ---------- */
let t0 = 0, dayStart = 0;
function start() {
  if (!staked()) return; mode = 'run'; last = { ...stakes }; document.body.classList.add('busy'); $('card').innerHTML = ''; t0 = 0; day = 0; dayStart = 0;
  say('10,000 futures', 'Each gold line is one simulated month (260 of them are drawn). The white line is what the stock really did.'); buttons(); cancelAnimationFrame(raf); raf = requestAnimationFrame(tick);
}
// Slow the last days down when the price is close to an edge that matters
function pace(d) { if (calm.matches) return 120; if (d < 15) return 230; const x = R.real[d], close = R.edges.some(e => Math.abs(e - x) < R.sd * .3); return close ? 330 + (d - 15) * 90 : 260; }
function tick(now) {
  if (!t0) t0 = now; const FAN = calm.matches ? 1 : 1300;
  if (now - t0 < FAN) { fan = (now - t0) / FAN; draw(); raf = requestAnimationFrame(tick); return; }
  fan = 1; if (!dayStart) dayStart = now;
  while (now - dayStart >= pace(day)) {
    dayStart += pace(day); day++; tone(420 * Math.exp(Math.max(-1.2, Math.min(1.2, R.real[day] / R.sd * .45))), 0, .07, .05);
    if (day >= E.DAYS) { frac = 0; draw(); finish(); return; }
    if (!cashed) offer = E.offer(R, stakes, day, seed()); buttons();
  }
  frac = calm.matches ? 0 : (now - dayStart) / pace(day); draw(); raf = requestAnimationFrame(tick);
}
function cashOut() { cashed = { got: offer, day }; P.chips += offer; tone(988, 0, .1); tone(1319, .09, .22); say(`You took ${num(offer)} chips`, 'Watch what would have happened.'); buttons(); }

function finish() {
  clock(); mode = 'done'; document.body.classList.remove('busy');
  const bet = staked(), x = R.real[E.DAYS], end = priceAt(x), full = Math.round(E.returned(stakes, R.bets, R.zone)), back = cashed ? cashed.got : full;
  if (!cashed) P.chips += back; P.bet += bet; P.back += back;
  P.bets.push({ zones: R.zones.map(z => +z.toFixed(4)), nets: R.zones.map((_, z) => Math.round(E.returned(stakes, R.bets, z)) - bet) });
  P.board.unshift(+pc(x).toFixed(1)); P.board.length = Math.min(P.board.length, 16);
  // how far the price was from the nearest zone that would have paid
  let gap = Infinity; const lim = [-Infinity, ...R.edges, Infinity];
  if (!back) for (const id in stakes) for (const z of E.BETS[id]) { const e = x < lim[z] ? lim[z] : lim[z + 1]; gap = Math.min(gap, Math.abs(end - priceAt(e))); }
  const near = gap < R.start * R.sd * .2, n = P.bets.length, side = P.board.map(v => v >= 0), streak = side.findIndex(s => s !== side[0]);
  if (near) P.near++; const disguised = !cashed && back > 0 && back < bet; if (disguised) P.falseWins++;
  let bonus = 0; if (n >= 3 && (Math.random() < .2 || n === 5 && !P.gifts)) { bonus = 25 * (2 + Math.floor(Math.random() * 7)); P.chips += bonus; P.gifts += bonus; }
  let refilled = false; if (P.chips < 10) { refilled = true; P.chips += 500; P.gifts += 500; }
  const rare = R.zones[7] < R.zones[0] ? 7 : 0;
  const info = { n, bet, back, near, miss: near ? money(gap, gap < 100 ? 2 : 0) : '', cashed: !!cashed, bonus, refilled, mood: R.mood, streak: streak < 0 ? side.length : streak, minutes: Math.max(1, Math.round(P.ms / 60000)),
    outside: x < R.sorted[500] || x > R.sorted[9499], tail: { count: Math.round(R.zones[rare] * 10000), name: rare ? 'highest' : 'lowest', pays: R.bets['z' + rare].pays } };

  // words and noise
  const t = day_ => { let d = Date.UTC(2016, 0, 1); const c = D.cal[D.stocks[R.sym].cal]; for (let k = 0; k <= day_; k++) d += c[k] * 864e5; return new Date(d).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' }); };
  const who = `The secret dates were ${t(R.i)} to ${t(R.i + E.DAYS)}. ${D.stocks[R.sym].name} went from ${money(R.start)} to ${money(end)}.`, knows = P.cards.includes('ldw');
  if (cashed) say(full > back ? `You left ${num(full - back)} behind` : full < back ? 'Good time to leave' : 'Same either way', `You took ${num(back)}. Waiting would have paid ${num(full)}. ${who}`);
  else if (back > bet) say(`You win ${num(back - bet)}!`, `${num(bet)} bet, ${num(back)} back. ${who}`);
  else if (back === bet) say('Even', `You got your ${num(bet)} back. ${who}`);
  else if (disguised) say(knows ? `You lost ${num(bet - back)}` : `${num(back)} chips back!`, knows ? `${num(bet)} bet, ${num(back)} back. ${who}` : who);
  else say(near ? `Missed by ${info.miss}!` : `${num(bet)} chips gone`, who);
  if (back > bet || disguised && !knows) { fanfare(back > bet * 4); coins(back > bet * 4 ? 120 : 45); } else if (back < bet) { tone(196, 0, .25, .07); tone(147, .14, .4, .07); }
  const extra = [bonus && `Mystery bonus: ${bonus} chips!`, refilled && 'Out of chips? Here are 500, on the house.'].filter(Boolean).join(' ');
  if (extra) { $('sub').textContent = `${extra} ${$('sub').textContent}`; $('sub').style.color = ''; }
  cell('z' + R.zone).classList.add('hit'); for (const id in NAMES) if (E.BETS[id].includes(R.zone)) cell(id).classList.add('hit');

  const c = CARDS.find(k => !P.cards.some(q => q === k.id) && k.when(info));
  if (c) { P.cards.push(c.id); (P.text ||= {})[c.id] = typeof c.text === 'function' ? c.text(info) : c.text; $('card').innerHTML = card(c); $('hand').classList.add('new'); setTimeout(() => $('hand').classList.remove('new'), 2500); setTimeout(() => tone(880, 0, .2, .04, 'sine'), 500);
    if (innerWidth <= 960) setTimeout(() => { if (mode === 'done') $('card').scrollIntoView({ block: 'end', behavior: calm.matches ? 'auto' : 'smooth' }); }, 1800); }
  save(); board(); buttons(); draw();
}
const card = c => `<article class="pcard ${c.suit === '♥' ? 'heart' : ''}"><div class="pip" aria-hidden="true">${c.face}<i>${c.suit}</i></div><h3>${c.title}</h3><p>${P.text[c.id]}</p><details><summary>${c.suit === '♥' ? 'More about this trick' : 'Show me the maths'}</summary><p>${c.maths}</p></details></article>`;
function board() { $('board').innerHTML = P.board.map(v => `<li class="${v < 0 ? 'down' : ''}">${signed(v, 1)}%</li>`).join(''); }

/* ---------- chart ---------- */
const cv = $('chart'), g = cv.getContext('2d');
function draw() {
  const w = cv.clientWidth, h = cv.clientHeight, k = Math.min(2, devicePixelRatio || 1); if (!w || !R) return;
  if (cv.width !== Math.round(w * k) || cv.height !== Math.round(h * k)) { cv.width = Math.round(w * k); cv.height = Math.round(h * k); }
  g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, w, h);
  const small = w < 420, x0 = w * (small ? .3 : .4), nPast = small ? 20 : 40, X = d => d <= 0 ? x0 + d * x0 / nPast : x0 + d * (w - x0) / E.DAYS, Y = v => h / 2 - v / (R.sd * Rmax) * h / 2, YC = v => Math.max(5, Math.min(h - 5, Y(v)));
  // printed layout
  g.strokeStyle = '#f4e9cf30'; g.lineWidth = 1; g.beginPath(); for (const e of R.edges) { g.moveTo(x0, Y(e)); g.lineTo(w, Y(e)); } g.stroke();
  g.strokeStyle = '#f4e9cfaa'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(x0, 0); g.lineTo(x0, h); g.moveTo(x0, h / 2); g.lineTo(w, h / 2); g.stroke();
  g.fillStyle = '#f4e9cf'; g.font = `600 ${small ? 15 : 17}px "Barlow Condensed",sans-serif`; g.textBaseline = 'top'; g.textAlign = 'right'; g.fillText('Today', x0 - 8, 4); g.fillText(small ? '1 month' : 'One month later', w - 8, 4);
  // simulated futures
  if (fan) { const lim = fan * E.DAYS; g.strokeStyle = mode === 'run' && fan < 1 ? '#ffcf5c8c' : '#ffcf5c4d'; g.lineWidth = 1; g.beginPath();
    for (let p = 0; p < R.paths.length / R.w; p++) { g.moveTo(x0, h / 2); const o = p * R.w; for (let d = 1; d <= E.DAYS; d++) { if (d > lim) { const f = lim - d + 1; if (f > 0) g.lineTo(X(d - 1 + f), Y(R.paths[o + d - 1] + (R.paths[o + d] - R.paths[o + d - 1]) * f)); break; } g.lineTo(X(d), Y(R.paths[o + d])); } }
    g.stroke(); }
  // the past, then what really happened
  const line = (pts, c, lw) => { g.lineJoin = g.lineCap = 'round'; for (const [s, l] of [['#0008', lw + 3], [c, lw]]) { g.strokeStyle = s; g.lineWidth = l; g.beginPath(); pts.forEach((p, i) => i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])); g.stroke(); } };
  line(R.past.slice(-nPast - 1).map((v, i) => [X(i - nPast), YC(v)]), '#f4e9cf', 2.2);
  let hx = x0, hv = 0;
  if (fan === 1) { const pts = []; for (let d = 0; d <= day; d++) pts.push([X(d), YC(R.real[d])]); hv = R.real[day]; hx = X(day); if (day < E.DAYS && frac) { hv += (R.real[day + 1] - hv) * frac; hx = X(day + frac); pts.push([hx, YC(hv)]); } line(pts, '#fff', 4); }
  if (cashed) { const a = X(cashed.day), b = YC(R.real[cashed.day]); g.fillStyle = '#fff'; g.strokeStyle = '#16120f'; g.lineWidth = 2; g.beginPath(); g.rect(a - 6, b - 6, 12, 12); g.fill(); g.stroke(); }
  hx = Math.min(hx, w - 9); const hy = YC(hv); g.fillStyle = '#b4232d'; g.strokeStyle = '#fff'; g.lineWidth = 4; g.setLineDash([5, 4]); g.beginPath(); g.arc(hx, hy, 8, 0, 7); g.fill(); g.stroke(); g.setLineDash([]);
  const txt = money(priceAt(hv)); g.font = `700 ${small ? 20 : 26}px "Barlow Condensed",sans-serif`; const tw = g.measureText(txt).width, right = hx + tw + 28 > w, tx = right ? hx - tw - 18 : hx + 16, ty = hy < 44 ? hy + 12 : hy - 38;
  g.fillStyle = '#16120fdd'; g.beginPath(); g.roundRect(tx - 7, ty - 2, tw + 14, small ? 25 : 31, 6); g.fill(); g.fillStyle = '#fff'; g.textAlign = 'left'; g.fillText(txt, tx, ty + 2);
  if (mode === 'done') cv.setAttribute('aria-label', `The real price went from ${money(R.start)} to ${txt}.`); else if (mode === 'bet') cv.setAttribute('aria-label', `The last two months of ${D.stocks[R.sym].name}, ending today at ${money(R.start)}.`);
}

/* ---------- falling coins ---------- */
function coins(n) {
  if (calm.matches) return; const c = $('coins'), x = c.getContext('2d'); c.width = innerWidth; c.height = innerHeight;
  const from = cell('z' + R.zone).getBoundingClientRect(), a = Array.from({ length: n }, () => ({ x: from.left + from.width / 2, y: from.top + from.height / 2, vx: (Math.random() - .7) * 13, vy: -5 - Math.random() * 12, s: Math.random() * 6, r: 7 + Math.random() * 7 }));
  let prev = performance.now(), age = 0; const go = now => { const f = Math.min(3, (now - prev) / 16.7); prev = now; age += f; x.clearRect(0, 0, c.width, c.height);
    for (const p of a) { p.x += p.vx * f; p.y += p.vy * f; p.vy += .55 * f; p.s += .22 * f; const q = Math.abs(Math.cos(p.s)); x.fillStyle = q > .5 ? '#f0bd4a' : '#b07b16'; x.beginPath(); x.ellipse(p.x, p.y, p.r * Math.max(.15, q), p.r, 0, 0, 7); x.fill(); }
    if (age < 130) requestAnimationFrame(go); else x.clearRect(0, 0, c.width, c.height); }; requestAnimationFrame(go);
}

/* ---------- cards and receipt ---------- */
$('hand').onclick = () => { $('deck').innerHTML = CARDS.map(c => P.cards.includes(c.id) ? card(c) : `<div class="pcard back">${c.suit === '♥' ? 'A trick you haven\'t caught' : 'Not dealt yet'}</div>`).join(''); $('handbox').showModal(); };
$('sound').onclick = () => { P.sound = !P.sound; sound(); save(); tone(880); };
const sound = () => { $('sound').textContent = P.sound ? 'Sound on' : 'Sound off'; $('sound').setAttribute('aria-pressed', P.sound); };
$('leave').onclick = () => {
  clock(); const n = P.bets.length, net = P.back - P.bet, mins = Math.max(1, Math.round(P.ms / 60000));
  $('stats').innerHTML = [['Time here', `${mins} min`], ['Rounds', n], ['Chips bet', num(P.bet)], ['Won or lost', (net > 0 ? '+' : net < 0 ? '−' : '') + num(Math.abs(net))], ['Free chips', num(P.gifts)], ['Losses that looked like wins', P.falseWins], ['Near misses', P.near]].map(([a, b]) => `<div><dt>${a}</dt><dd>${b}</dd></div>`).join('');
  $('receipt').showModal(); const few = n < 3; $('hist').hidden = few; $('ctitle').textContent = few ? 'Play three rounds to meet your copies' : 'Now meet 1,000 copies of you';
  if (few) { $('ctext').textContent = 'Then Monte Carlo runs on you: 1,000 copies place your exact bets, and you see how lucky you were.'; return; }
  const o = E.copies(P.bets, 1000, 42), mean = o.reduce((a, b) => a + b, 0) / 1000, worse = o.filter(v => v < net).length, ahead = o.filter(v => v > 0).length; hist(o, net);
  $('ctext').textContent = `They all placed your exact bets and let every one ride to the end. ${ahead} of them finished ahead. The average copy ${mean < 0 ? 'lost' : 'won'} ${num(Math.abs(mean))} chips. You did better than ${worse}. Your bets were the same as theirs, so ${n > 0 && P.cards.includes('price') ? 'apart from when you cashed out, ' : ''}the difference is luck.`;
};
function hist(o, me) {
  const c = $('hist'), w = c.clientWidth, h = 210, k = Math.min(2, devicePixelRatio || 1), x = c.getContext('2d'); c.width = w * k; c.height = h * k; x.scale(k, k);
  const lo = Math.min(o[4], me, 0), hi = Math.max(o[995], me, 0), pad = (hi - lo || 1) * .04, B = w < 500 ? 24 : 44, X = v => (v - lo + pad) / (hi - lo + 2 * pad) * w, n = new Array(B).fill(0); for (const v of o) { const b = Math.floor(X(v) / w * B); if (b >= 0 && b < B) n[b]++; }
  const top = Math.max(...n); n.forEach((v, b) => { x.fillStyle = (b + .5) * w / B < X(0) ? '#b4232d' : '#f0bd4a'; const t = v / top * (h - 66); x.fillRect(b * w / B + 1, h - 26 - t, w / B - 2, t); });
  x.font = '600 17px "Barlow Condensed",sans-serif'; const put = (v, t, y) => { const q = x.measureText(t).width / 2 + 4; x.textAlign = 'center'; x.fillText(t, Math.max(q, Math.min(w - q, X(v))), y); };
  x.fillStyle = '#fff'; x.fillRect(X(me) - 1.5, 24, 3, h - 50); put(me, 'You', 17); x.fillStyle = '#f4e9cf'; put(lo, num(lo), h - 6); if (X(0) > 60 && X(0) < w - 60) put(0, 'Broke even', h - 6); put(hi, '+' + num(hi), h - 6);
  c.setAttribute('aria-label', `Results of 1,000 copies, from ${num(lo)} to ${num(hi)} chips. You are at ${num(me)}.`);
}
$('reset').onclick = () => { if (mode === 'run') return; P = { ...fresh(), sound: P.sound }; last = {}; size = 50; seen = performance.now(); save(); $('receipt').close(); $('card').innerHTML = ''; board(); next(); };

// Measured by tests/history.js: [zones, house said, really happened]
$('bars').innerHTML = [['Up', 58.5, 59.3], ['Down', 41.5, 40.7], ['Calm', 71.0, 71.3], ['Wild', 10.5, 9.6], ['Highest', 7.1, 5.5], ['Lowest', 3.3, 4.0]].map(([n, p, r]) => `<div class="bar"><span>${n}</span><div style="--c:${n === 'Down' || n === 'Lowest' ? '#b4232d' : '#8f7f78'}"><i style="width:${r}%"></i><u style="left:${p}%"></u><em style="left:${Math.max(p, r)}%">${r.toFixed(1)}</em></div></div>`).join('') + '<p class="key"><span>Really happened, per 100</span><span>House said</span></p>';

new ResizeObserver(() => { if (R) { const hit = mode === 'done'; cells(); if (hit) cell('z' + R.zone).classList.add('hit'); draw(); } }).observe($('wall'));
new ResizeObserver(draw).observe(cv);
document.fonts?.ready.then(draw);
addEventListener('pagehide', () => { clock(); clearBets(); save(); });
if (P.chips < 10) { P.chips += 500; P.gifts += 500; }   // left mid-round with nothing in hand
sound(); board(); next();
window.__table = { get s() { return { R, P, stakes, mode, day, offer }; }, load: r => { R = { ...R, ...r }; cells(); draw(); } };
})();
