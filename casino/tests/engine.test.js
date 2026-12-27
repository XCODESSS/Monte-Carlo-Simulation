// Run: node --test casino/tests/engine.test.js
global.window = {}; require('../data.js');
const test = require('node:test'), ok = require('node:assert/strict'), E = require('../engine.js'), D = window.DATA;
const c = D.stocks.KO.c, r = E.deal(c, 1200, 7, 5);

test('every future lands in exactly one zone', () => ok.ok(Math.abs(r.zones.reduce((a, b) => a + b) - 1) < 1e-9));
test('simple bets cover the right zones', () => {
  ok.ok(Math.abs(r.bets.up.p + r.bets.down.p - 1) < 1e-9);
  ok.ok(Math.abs(r.bets.wild.p - r.zones[0] - r.zones[7]) < 1e-9);
});
test('no bet beats the house on its own odds', () => { for (const s in D.stocks) for (const i of [750, 1500, 2300]) { const q = E.deal(D.stocks[s].c, i, i); for (const id in q.bets) ok.ok(q.bets[id].p * q.bets[id].pays <= E.KEEP + 1e-9, `${s} ${i} ${id}`); } });
test('the odds only use prices up to today', () => {
  const later = c.map((v, k) => k > 1200 ? v * 3 : v), q = E.deal(later, 1200, 7, 5);
  ok.deepEqual(q.bets, r.bets); ok.notDeepEqual(q.real, r.real);
});
test('winnings add up across overlapping bets', () => {
  const s = { z4: 10, up: 20, down: 30 };
  ok.ok(Math.abs(E.returned(s, r.bets, 4) - (10 * r.bets.z4.pays + 20 * r.bets.up.pays)) < 1e-9);
  ok.ok(Math.abs(E.returned(s, r.bets, 0) - 30 * r.bets.down.pays) < 1e-9);
});
test('cash-out is close to fair value less the house cut', () => {
  const s = { up: 1000 }, a = E.offer(r, s, 0, 3, 40000), fair = 1000 * r.bets.up.pays * r.bets.up.p * E.KEEP;
  ok.ok(Math.abs(a - fair) < 25, `${a} vs ${fair}`);
});
test('cash-out on the last-but-one day respects a price that is far away', () => {
  const q = { ...r, real: r.real.map((_, d) => d ? r.sd * 2.3 : 0) };
  ok.ok(E.offer(q, { down: 100 }, 19, 1) < 5); ok.ok(E.offer(q, { up: 100 }, 19, 1) > 90 * r.bets.up.pays);
});
test('copies of the player average the expected result', () => {
  const rounds = Array(20).fill({ zones: r.zones, nets: r.zones.map((_, z) => E.returned({ up: 100 }, r.bets, z) - 100) }), o = E.copies(rounds, 20000, 1);
  const want = 20 * (100 * r.bets.up.p * r.bets.up.pays - 100); ok.ok(Math.abs(o.reduce((a, b) => a + b) / o.length - want) < 12);
});
test('GARCH recovers known settings', () => {
  const g = { mu: 0, omega: 2e-6, alpha: .08, beta: .9, next: 1e-4 }, s = E.simulate(g, 20000, 1, 5, 1), x = []; for (let d = 1; d <= 20000; d++) x.push(s.paths[d] - s.paths[d - 1]);
  const f = E.fitGarch(x); ok.ok(Math.abs(f.alpha - .08) < .02 && Math.abs(f.beta - .9) < .03, JSON.stringify(f));
});
