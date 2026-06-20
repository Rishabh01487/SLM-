export interface DriftDetector {
  readonly driftDetected: boolean;
  readonly warningDetected: boolean;
  update(value: number): boolean;
  reset(): void;
}

export class ADWIN implements DriftDetector {
  private delta: number;
  private buckets: { total: number; size: number }[] = [];
  private _total = 0;
  private _width = 0;
  private _drift = false;
  private _warning = false;

  constructor(delta = 0.05) {
    this.delta = delta;
  }

  get driftDetected(): boolean { return this._drift; }
  get warningDetected(): boolean { return this._warning; }

  update(value: number): boolean {
    const wasDrift = this._drift;
    this._drift = false;
    this.buckets.unshift({ total: value, size: 1 });
    this._total += value;
    this._width++;
    this.compress();
    if (this._width < 20) { this._drift = wasDrift; return false; }
    const det = this.detect();
    if (!det) this._drift = wasDrift;
    return det;
  }

  private compress(): void {
    let i = 0;
    while (i < this.buckets.length - 1) {
      const a = this.buckets[i];
      const b = this.buckets[i + 1];
      if (a.size === b.size) {
        this.buckets[i + 1] = { total: a.total + b.total, size: a.size + b.size };
        this.buckets.splice(i, 1);
      }
      i++;
    }
  }

  private detect(): boolean {
    for (let i = 0; i < this.buckets.length; i++) {
      let n0 = 0, t0 = 0;
      for (let j = 0; j <= i; j++) { n0 += this.buckets[j].size; t0 += this.buckets[j].total; }
      const n1 = this._width - n0;
      if (n0 < 5 || n1 < 5) continue;
      const mu0 = t0 / n0;
      const mu1 = (this._total - t0) / n1;
      const eps = Math.sqrt((1 / (2 * n0) + 1 / (2 * n1)) * Math.log(4 / this.delta));
      if (Math.abs(mu0 - mu1) > eps) {
        this._drift = true;
        this.buckets = this.buckets.slice(0, i);
        this._total = t0;
        this._width = n0;
        return true;
      }
    }
    return false;
  }

  reset(): void {
    this.buckets = [];
    this._total = 0;
    this._width = 0;
    this._drift = false;
    this._warning = false;
  }
}

export class DDM implements DriftDetector {
  private warnThresh: number;
  private driftThresh: number;
  private minN: number;
  private n = 0;
  private errSum = 0;
  private errMean = 0;
  private errStd = 0;
  private minMean = Infinity;
  private minStd = Infinity;
  private _drift = false;
  private _warning = false;

  constructor(warningThreshold = 2.0, driftThreshold = 3.0, minInstances = 30) {
    this.warnThresh = warningThreshold;
    this.driftThresh = driftThreshold;
    this.minN = minInstances;
  }

  get driftDetected(): boolean { return this._drift; }
  get warningDetected(): boolean { return this._warning; }

  update(value: number): boolean {
    const wasDrift = this._drift;
    const wasWarn = this._warning;
    this._drift = false;
    this._warning = false;
    this.n++;
    const err = value <= 0.5 ? 1 : 0;
    this.errSum += err;
    this.errMean = this.errSum / this.n;
    this.errStd = Math.sqrt(Math.max(this.errMean * (1 - this.errMean) / this.n, 0));
    if (this.n < this.minN) { this._drift = wasDrift; this._warning = wasWarn; return false; }
    if (this.errMean + this.errStd < this.minMean + this.minStd) {
      this.minMean = this.errMean;
      this.minStd = this.errStd;
    }
    if (this.errMean + this.errStd > this.minMean + this.driftThresh * this.minStd) {
      this._drift = true;
      this.n = 0;
      this.errSum = 0;
      this.errMean = 0;
      this.errStd = 0;
      this.minMean = Infinity;
      this.minStd = Infinity;
      return true;
    }
    if (this.errMean + this.errStd > this.minMean + this.warnThresh * this.minStd) {
      this._warning = true;
    }
    if (!this._drift) this._drift = wasDrift;
    if (!this._warning) this._warning = wasWarn;
    return false;
  }

  reset(): void {
    this.n = 0;
    this.errSum = 0;
    this.errMean = 0;
    this.errStd = 0;
    this.minMean = Infinity;
    this.minStd = Infinity;
    this._drift = false;
    this._warning = false;
  }
}
