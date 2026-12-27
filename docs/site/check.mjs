// "Check your own backtest": the statistics of quant/stats.py and quant/metrics.py, in the browser.
// quant/tests/test_site_check.py runs this file under Node and holds it to the Python versions.

export const MIN_TRADES = 30, MAX_TRADES = 20000;

/** Trade results from pasted text: "1.5R", "-$1,250.50", "(75)" and "−1" all count. */
export function parse(text) {
  const values = [], skipped = [];
  const one = (raw) => {
    let s = raw.replace(/[−–]/g, "-").replace(/[$€£]/g, "").replace(/r$/i, "");
    if (/^\(.+\)$/.test(s)) s = "-" + s.slice(1, -1);
    if (/^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$/.test(s)) s = s.replace(/,/g, "");
    return /^[+-]?(\d+\.?\d*|\.\d+)$/.test(s) ? Number(s) : null;
  };
  for (const tok of text.split(/[\s;]+/).map((t) => t.replace(/^,+|,+$/g, "")).filter(Boolean)) {
    const v = one(tok);
    if (v !== null) { values.push(v); continue; }
    for (const part of tok.split(",").filter(Boolean)) { const p = one(part); p === null ? skipped.push(part) : values.push(p); }
  }
  return { values, skipped };
}

export function cdf(x) {
  // Complementary error function, Numerical Recipes' Chebyshev fit (error below 1.2e-7).
  const z = Math.abs(x) / Math.SQRT2, t = 1 / (1 + z / 2);
  const c = [-1.26551223, 1.00002368, 0.37409196, 0.09678418, -0.18628806, 0.27886807, -1.13520398, 1.48851587, -0.82215223, 0.17087277];
  const erfc = t * Math.exp(-z * z + c.reduceRight((s, k) => s * t + k, 0));
  return x > 0 ? 1 - erfc / 2 : erfc / 2;
}

export function inv(p) {
  let lo = -40, hi = 40;
  for (let i = 0; i < 80; i++) { const m = (lo + hi) / 2; if (cdf(m) < p) lo = m; else hi = m; }
  return (lo + hi) / 2;
}

const mean = (r) => r.reduce((a, b) => a + b, 0) / r.length;

/** Expected best Sharpe among n unskilled versions (stats.expected_max_sharpe). */
export function expectedMaxSharpe(n, variance) {
  if (n < 2 || variance <= 0) return 0;
  const g = 0.5772156649015329;
  return Math.sqrt(variance) * ((1 - g) * inv(1 - 1 / n) + g * inv(1 - 1 / (n * Math.E)));
}

/** P(true per-trade Sharpe > star), allowing for skew and fat tails (stats.psr). */
export function psr(r, star = 0) {
  const n = r.length, m = mean(r), ss = r.reduce((a, x) => a + (x - m) ** 2, 0);
  if (n < 2 || ss === 0) return NaN;
  const sr = m / Math.sqrt(ss / (n - 1)), sd = Math.sqrt(ss / n);
  let skew = 0, kurt = 0;
  for (const x of r) { const z = (x - m) / sd; skew += z ** 3 / n; kurt += z ** 4 / n; }
  const d = 1 - skew * sr + (kurt - 1) / 4 * sr * sr;
  return d > 0 ? cdf((sr - star) * Math.sqrt(n - 1) / Math.sqrt(d)) : NaN;
}

/** Bootstrap 95% interval of the mean. Seeded, so the same trades always give the same answer. */
export function interval(r, boot = 2000, seed = 11) {
  let a = seed;
  const rand = () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const n = r.length, m = new Float64Array(boot);
  for (let b = 0; b < boot; b++) { let s = 0; for (let i = 0; i < n; i++) s += r[(rand() * n) | 0]; m[b] = s / n; }
  m.sort();
  const q = (p) => { const k = p * (boot - 1), i = Math.floor(k); return m[i] + (k - i) * ((m[i + 1] ?? m[i]) - m[i]); };
  return [q(0.025), q(0.975)];
}

/** The whole check. `tries` is how many versions were tested before this one was chosen. */
export function check(r, tries = 1) {
  const n = r.length, out = { n, tries, mean: n ? mean(r) : NaN };
  if (n < MIN_TRADES) return { ...out, verdict: "few" };
  if (r.every((x) => x === r[0])) return { ...out, verdict: "flat" };
  const [lo, hi] = interval(r), best = r.reduce((a, b) => Math.max(a, b));
  // With only the chosen version's trades, the spread of unskilled Sharpes is its null value, 1/(n-1).
  const p = psr(r, expectedMaxSharpe(tries, 1 / (n - 1))), withoutBest = (out.mean * n - best) / (n - 1);
  const verdict = hi < 0 ? "loses" : !(lo > 0) ? "luck" : !(p >= 0.95) ? "tries" : withoutBest <= 0 ? "one" : "passes";
  return { ...out, lo, hi, p, withoutBest, verdict };
}
