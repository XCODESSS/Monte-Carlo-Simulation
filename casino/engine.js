// The house's maths. No page code in here, so Node can test it.
(function (root) {
  'use strict';
  const LOOKBACK = 750;   // three years of prices set the odds
  const DAYS = 20;        // one trading month
  const SIMS = 10000;
  const KEEP = 0.96;      // the house pays 96% of the fair price
  const MAX_PAYS = 40;
  // Zone edges, in "typical one-month moves" away from today's price
  const EDGES = [-1.65, -1.05, -0.5, 0, 0.5, 1.05, 1.65];
  // Zones run from 0 (lowest) to 7 (highest). Every bet is a set of zones.
  const BETS = {
    z0: [0], z1: [1], z2: [2], z3: [3], z4: [4], z5: [5], z6: [6], z7: [7],
    down: [0, 1, 2, 3], calm: [2, 3, 4, 5], wild: [0, 7], up: [4, 5, 6, 7],
  };

  function rng(seed) {                        // mulberry32: small, fast, repeatable
    let a = seed >>> 0;
    return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function normal(rand) {
    let spare = null;
    return () => { if (spare !== null) { const s = spare; spare = null; return s; }
      const r = Math.sqrt(-2 * Math.log(1 - rand())), a = 2 * Math.PI * rand(); spare = r * Math.sin(a); return r * Math.cos(a); };
  }

  // GARCH(1,1) by maximum likelihood with variance targeting. Same model as fit_garch in Monte_Carlo.py.
  function fitGarch(returns) {
    const n = returns.length; let mu = 0, long = 0;
    for (const r of returns) mu += r / n;
    for (const r of returns) long += (r - mu) ** 2 / n;
    const sq = Float64Array.from(returns, r => (r - mu) ** 2 / long);
    const run = (persist, share) => {
      const a = persist * share, b = persist - a, c = 1 - persist; let v = 1, nll = 0;
      for (let i = 0; i < n; i++) { nll += Math.log(v) + sq[i] / v; v = c + a * sq[i] + b * v; }
      return [nll / n / 2, v];
    };
    let best = null;
    for (const start of [[0.97, 0.08], [0.85, 0.2], [0.3, 0.5]]) {
      let [p, s] = start, f = run(p, s)[0], dp = 0.05, ds = 0.05;
      while (dp > 1e-5 || ds > 1e-5) {       // pattern search: step in each direction, halve when stuck
        let moved = false;
        for (const [x, y] of [[dp, 0], [-dp, 0], [0, ds], [0, -ds], [dp, -ds], [-dp, ds]]) {
          const p2 = Math.min(0.999, Math.max(0, p + x)), s2 = Math.min(1, Math.max(0, s + y)), f2 = run(p2, s2)[0];
          if (f2 < f - 1e-12) { p = p2; s = s2; f = f2; moved = true; break; }
        }
        if (!moved) { dp /= 2; ds /= 2; }
      }
      if (!best || f < best.f) best = { p, s, f };
    }
    const alpha = best.p * best.s, beta = best.p - alpha;
    return { mu, omega: (1 - best.p) * long, alpha, beta, next: run(best.p, best.s)[1] * long, long };
  }

  // Log price of each path at each day, starting from 0. `keep` paths are stored in full.
  function simulate(g, days, sims, seed, keep = 0) {
    const z = normal(rng(seed)), ends = new Float64Array(sims), w = days + 1, paths = new Float64Array(keep * w);
    for (let i = 0; i < sims; i++) {
      let x = 0, v = g.next;
      for (let d = 1; d <= days; d++) {
        const e = Math.sqrt(v) * z(); x += g.mu + e; v = g.omega + g.alpha * e * e + g.beta * v;
        if (i < keep) paths[i * w + d] = x;
      }
      ends[i] = x;
    }
    return { ends, paths, w };
  }

  const zoneOf = (x, edges) => { let k = 0; while (k < edges.length && x >= edges[k]) k++; return k; };
  // Round down, so rounding never beats the house: 1.93, 8.4, 23
  const roundPays = p => p < 3 ? Math.floor(p * 100) / 100 : p < 10 ? Math.floor(p * 10) / 10 : Math.floor(p);

  // Everything the table needs for one round. `closes[i]` is "today".
  function deal(closes, i, seed, keep = 0) {
    const r = []; for (let k = i - LOOKBACK + 1; k <= i; k++) r.push(Math.log(closes[k] / closes[k - 1]));
    const g = fitGarch(r), sim = simulate(g, DAYS, SIMS, seed, keep);
    let q = 0, m = 0; for (const x of sim.ends) m += x / SIMS; for (const x of sim.ends) q += (x - m) ** 2 / SIMS;
    const sd = Math.sqrt(q), edges = EDGES.map(e => e * sd), zones = new Array(8).fill(0);
    for (const x of sim.ends) zones[zoneOf(x, edges)] += 1 / SIMS;
    const bets = {};
    for (const id in BETS) { const p = BETS[id].reduce((a, z) => a + zones[z], 0); bets[id] = { p, pays: roundPays(Math.min(MAX_PAYS, KEEP / Math.max(p, 1e-6))) }; }
    const real = []; for (let d = 0; d <= DAYS; d++) real.push(Math.log(closes[i + d] / closes[i]));
    const past = []; for (let k = i - 40; k <= i; k++) past.push(Math.log(closes[k] / closes[i]));
    return { g, sd, edges, zones, bets, real, past, paths: sim.paths, w: sim.w, ends: sim.ends, zone: zoneOf(real[DAYS], edges), mood: Math.sqrt(g.next / g.long) };
  }
  // Total handed back if the price ends in `zone`
  const returned = (stakes, bets, zone) => Object.keys(stakes).reduce((a, id) => a + (BETS[id].includes(zone) ? stakes[id] * bets[id].pays : 0), 0);

  // What the open bets are worth on `day`: replay the remaining days from the current price, many times.
  function offer(round, stakes, day, seed, sims = 2000) {
    let v = round.g.next; const { mu, omega, alpha, beta } = round.g;
    for (let d = 1; d <= day; d++) { const e = round.real[d] - round.real[d - 1] - mu; v = omega + alpha * e * e + beta * v; }
    const { ends } = simulate({ ...round.g, next: v }, DAYS - day, sims, seed), byZone = round.zones.map((_, z) => returned(stakes, round.bets, z));
    let sum = 0; for (const x of ends) sum += byZone[zoneOf(round.real[day] + x, round.edges)];
    return Math.floor(sum / sims * KEEP);
  }

  // 1,000 copies of the player place the same bets. rounds: [{zones, nets}] with nets[zone] = profit if it ends there.
  function copies(rounds, n, seed) {
    const rand = rng(seed), out = new Float64Array(n);
    for (let i = 0; i < n; i++) for (const r of rounds) { let u = rand(), z = 0; while (z < 7 && (u -= r.zones[z]) > 0) z++; out[i] += r.nets[z]; }
    return out.sort();
  }

  const api = { LOOKBACK, DAYS, SIMS, KEEP, BETS, rng, fitGarch, simulate, zoneOf, roundPays, deal, returned, offer, copies };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Engine = api;
})(typeof window === 'undefined' ? globalThis : window);
