export abstract class StreamGenerator {
  nFeatures: number;
  nClasses: number;
  protected t = 0;
  abstract next(): [number[], number];
  generate(n: number): [number[][], number[]] {
    const X: number[][] = [];
    const y: number[] = [];
    for (let i = 0; i < n; i++) {
      const [xi, yi] = this.next();
      X.push(xi);
      y.push(yi);
    }
    return [X, y];
  }
  get position(): number { return this.t; }
  reset(): void { this.t = 0; }
}

export class SEAGenerator extends StreamGenerator {
  private thresh: number;
  private noise: number;
  private rng: () => number;
  constructor(func = 0, noisePct = 0, seed = 42) {
    super();
    this.nFeatures = 3; this.nClasses = 2;
    this.thresh = [8, 9, 7, 9.5][func % 4];
    this.noise = noisePct;
    this.rng = mulberry32(seed);
  }
  next(): [number[], number] {
    const x = [this.rng() * 10, this.rng() * 10, this.rng() * 10];
    let y = x[0] + x[1] <= this.thresh ? 1 : 0;
    if (this.rng() < this.noise) y = 1 - y;
    this.t++;
    return [x, y];
  }
}

export class HyperplaneGenerator extends StreamGenerator {
  private mag: number;
  private noise: number;
  private sigma: number;
  private w: number[];
  private rng: () => number;
  private nrand: () => number;
  constructor(nFeat = 10, magChange = 0.001, noisePct = 0.05, sigma = 0.1, seed = 42) {
    super();
    this.nFeatures = nFeat; this.nClasses = 2;
    this.mag = magChange; this.noise = noisePct; this.sigma = sigma;
    const s = mulberry32(seed);
    this.rng = s;
    this.nrand = boxMuller(s);
    this.w = Array.from({ length: nFeat }, () => s() * 2 - 1);
    const norm = Math.sqrt(this.w.reduce((a, b) => a + b * b, 0));
    this.w = this.w.map((v) => v / norm);
  }
  next(): [number[], number] {
    const x = Array.from({ length: this.nFeatures }, () => this.rng() * 2 - 1);
    let y = dot(x, this.w) + this.nrand() * this.sigma > 0 ? 1 : 0;
    if (this.rng() < this.noise) y = 1 - y;
    const dir = this.w.map(() => (this.rng() > 0.5 ? 1 : -1) * this.rng());
    this.w = this.w.map((v, i) => v + this.mag * dir[i]);
    const norm = Math.sqrt(this.w.reduce((a, b) => a + b * b, 0));
    this.w = this.w.map((v) => v / norm);
    this.t++;
    return [x, y];
  }
}

export class RandomRBFGenerator extends StreamGenerator {
  private centroids: number[][];
  private cls: number[];
  private cw: number[];
  private speeds: number[][];
  private rng: () => number;
  private nrand: () => number;
  constructor(nFeat = 10, nClasses = 2, nCent = 50, speed = 0.001, seed = 42) {
    super();
    this.nFeatures = nFeat; this.nClasses = nClasses;
    const s = mulberry32(seed);
    this.rng = s;
    this.nrand = boxMuller(s);
    this.centroids = Array.from({ length: nCent }, () => Array.from({ length: nFeat }, () => s() * 2 - 1));
    this.cls = Array.from({ length: nCent }, () => Math.floor(s() * nClasses));
    const raw = Array.from({ length: nCent }, () => s());
    const sum = raw.reduce((a, b) => a + b);
    this.cw = raw.map((v) => v / sum);
    this.speeds = Array.from({ length: nCent }, () => Array.from({ length: nFeat }, () => (s() - 0.5) * 2 * speed));
  }
  next(): [number[], number] {
    let r = this.rng(), cum = 0, idx = 0;
    for (let i = 0; i < this.cw.length; i++) { cum += this.cw[i]; if (r <= cum) { idx = i; break; } }
    const x = this.centroids[idx].map((c) => c + this.nrand() * 0.05);
    const y = this.cls[idx];
    for (let i = 0; i < this.centroids.length; i++)
      for (let j = 0; j < this.nFeatures; j++)
        this.centroids[i][j] = Math.max(-1, Math.min(1, this.centroids[i][j] + this.speeds[i][j]));
    this.t++;
    return [x, y];
  }
}

export class ConcatStream extends StreamGenerator {
  private gens: StreamGenerator[];
  private driftPts: number[];
  private cur = 0;
  private start = 0;
  constructor(gens: StreamGenerator[], driftPts: number[] = []) {
    super();
    this.gens = gens;
    this.driftPts = driftPts;
    this.nFeatures = gens[0]?.nFeatures ?? 1;
    this.nClasses = gens[0]?.nClasses ?? 2;
  }
  next(): [number[], number] {
    const [x, y] = this.gens[this.cur].next();
    if (this.cur < this.driftPts.length && this.t - this.start >= this.driftPts[this.cur]) {
      this.cur = Math.min(this.cur + 1, this.gens.length - 1);
      this.start = this.t;
    }
    this.t++;
    return [x, y];
  }
  reset(): void { super.reset(); this.gens.forEach((g) => g.reset()); this.cur = 0; this.start = 0; }
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function mulberry32(seed: number): () => number {
  let s = seed | 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function boxMuller(rng: () => number): () => number {
  let spare = 0;
  let hasSpare = false;
  return () => {
    if (hasSpare) { hasSpare = false; return spare; }
    let u = 0, v = 0, s = 0;
    do { u = rng() * 2 - 1; v = rng() * 2 - 1; s = u * u + v * v; } while (s >= 1 || s === 0);
    const mul = Math.sqrt(-2 * Math.log(s) / s);
    spare = v * mul;
    hasSpare = true;
    return u * mul;
  };
}
