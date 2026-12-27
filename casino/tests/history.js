// Do the table's odds match what really happened? Deals every non-overlapping month for every stock.
// Run: node casino/tests/history.js
global.window = {}; require('../data.js');
const E = require('../engine.js'), D = window.DATA;
const tot = {}; for (const id in E.BETS) tot[id] = { n: 0, hit: 0, p: 0, back: 0 };
let rounds = 0, inside = 0; const t0 = Date.now();
for (const sym in D.stocks) {
  const c = D.stocks[sym].c;
  for (let i = E.LOOKBACK; i + E.DAYS < c.length; i += E.DAYS) {
    const r = E.deal(c, i, i * 7919 + sym.length); rounds++;
    const s = Float64Array.from(r.ends).sort(), x = r.real[E.DAYS]; if (x >= s[500] && x <= s[9499]) inside++;
    for (const id in E.BETS) { const t = tot[id], win = E.BETS[id].includes(r.zone); t.n++; t.p += r.bets[id].p; if (win) { t.hit++; t.back += r.bets[id].pays; } }
  }
}
console.log(`${rounds} rounds, ${((Date.now() - t0) / rounds).toFixed(0)} ms each. Real price inside the 90% range: ${(100 * inside / rounds).toFixed(1)}%`);
console.log('bet    house says  really happened  chips back per 100 bet');
for (const id in tot) { const t = tot[id]; console.log(id.padEnd(6), (100 * t.p / t.n).toFixed(1).padStart(8) + '%', (100 * t.hit / t.n).toFixed(1).padStart(14) + '%', (100 * t.back / t.n).toFixed(0).padStart(14)); }
