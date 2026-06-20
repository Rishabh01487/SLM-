export class Metrics {
  static accuracy(t: number[], p: number[]): number {
    let c = 0;
    for (let i = 0; i < t.length; i++) if (t[i] === p[i]) c++;
    return c / t.length;
  }
  static precision(t: number[], p: number[]): number {
    const cls = [...new Set(t)];
    const sc = cls.map((c) => {
      let tp = 0, fp = 0;
      for (let i = 0; i < t.length; i++) { if (p[i] === c && t[i] === c) tp++; if (p[i] === c && t[i] !== c) fp++; }
      return tp / Math.max(tp + fp, 1);
    });
    return sc.reduce((a, b) => a + b) / sc.length;
  }
  static recall(t: number[], p: number[]): number {
    const cls = [...new Set(t)];
    const sc = cls.map((c) => {
      let tp = 0, fn = 0;
      for (let i = 0; i < t.length; i++) { if (p[i] === c && t[i] === c) tp++; if (p[i] !== c && t[i] === c) fn++; }
      return tp / Math.max(tp + fn, 1);
    });
    return sc.reduce((a, b) => a + b) / sc.length;
  }
  static f1(t: number[], p: number[]): number {
    const pr = Metrics.precision(t, p);
    const re = Metrics.recall(t, p);
    return 2 * pr * re / Math.max(pr + re, 1e-10);
  }
  static kappa(t: number[], p: number[]): number {
    const cls = [...new Set([...t, ...p])];
    const n = t.length;
    const cm = cls.map(() => cls.map(() => 0));
    for (let i = 0; i < n; i++) cm[t[i]][p[i]]++;
    const po = cm.reduce((s, r, i) => s + r[i], 0) / n;
    const rs = cm.map((r) => r.reduce((a, b) => a + b));
    const cs = cls.map((_, j) => cm.reduce((s, r) => s + r[j], 0));
    const pe = rs.reduce((s, r, i) => s + r * cs[i], 0) / (n * n);
    return (po - pe) / Math.max(1 - pe, 1e-10);
  }
  static all(t: number[], p: number[]): Record<string, number> {
    return { accuracy: this.accuracy(t, p), precision: this.precision(t, p), recall: this.recall(t, p), f1: this.f1(t, p), kappa: this.kappa(t, p) };
  }
}
