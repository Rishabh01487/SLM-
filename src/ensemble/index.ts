import { BaseClassifier } from "../base";
import { NaiveBayes } from "../classifiers/naive_bayes";
import { Perceptron } from "../classifiers/perceptron";
import { HoeffdingTree } from "../classifiers/hoeffding_tree";
import { DriftDetector } from "../drift";

export class AdaptiveWeightedEnsemble extends BaseClassifier {
  private clfs: BaseClassifier[] = [];
  private weights: number[] = [];
  private clfAcc: number[][] = []; // sliding window per classifier
  private ensembleSize: number;
  private windowSize: number;
  private decay: number;
  private detector: DriftDetector | null;
  private minW: number;

  constructor(
    baseClassifiers: BaseClassifier[],
    ensembleSize = 10,
    windowSize = 200,
    decay = 0.95,
    detector: DriftDetector | null = null,
    minWeight = 0.01
  ) {
    super();
    this.ensembleSize = ensembleSize;
    this.windowSize = windowSize;
    this.decay = decay;
    this.detector = detector;
    this.minW = minWeight;

    for (const c of baseClassifiers) this.clfs.push(this.fresh(c));
    this.normalizeSize();
    this.weights = new Array(this.clfs.length).fill(1 / this.clfs.length);
    this.clfAcc = this.clfs.map(() => []);
  }

  private fresh(c: BaseClassifier): BaseClassifier {
    if (c instanceof NaiveBayes) return new NaiveBayes((c as any).alpha);
    if (c instanceof Perceptron) return new Perceptron((c as any).lr, (c as any).epochs);
    if (c instanceof HoeffdingTree) return new HoeffdingTree((c as any).grace, (c as any).conf, (c as any).tie, (c as any).maxD);
    return new NaiveBayes();
  }

  private normalizeSize(): void {
    while (this.clfs.length < this.ensembleSize) {
      const nb = new NaiveBayes();
      if (this._classes) { nb["_classes"] = this._classes; nb["nClasses"] = this.nClasses; }
      this.clfs.push(nb);
    }
    while (this.clfs.length > this.ensembleSize) this.clfs.pop();
  }

  partialFit(X: number[][], y: number[], classes?: number[]): this {
    if (classes) { this._classes = classes; this.nClasses = classes.length; }
    const cls = classes || this._classes || undefined;

    // Fit all classifiers
    for (const c of this.clfs) c.partialFit(X, y, cls);

    // Track per-classifier accuracy on this batch
    const batchAcc: number[] = [];
    for (const c of this.clfs) {
      const pred = c.predict(X);
      let ok = 0;
      for (let i = 0; i < y.length; i++) if (pred[i] === y[i]) ok++;
      batchAcc.push(ok / y.length);
    }

    // Update sliding windows
    for (let i = 0; i < this.clfs.length; i++) {
      this.clfAcc[i].push(batchAcc[i]);
      if (this.clfAcc[i].length > this.windowSize) this.clfAcc[i].shift();
    }

    // Overall accuracy for drift detection
    const ensemblePred = this.predict(X);
    let ok = 0;
    for (let i = 0; i < y.length; i++) if (ensemblePred[i] === y[i]) ok++;
    const overallAcc = ok / y.length;

    // Drift detection
    if (this.detector && this.detector.update(overallAcc)) {
      this.handleDrift();
    }

    // Update weights based on recent performance
    this.updateWeights();

    return this;
  }

  private updateWeights(): void {
    const raw: number[] = [];
    for (let i = 0; i < this.clfAcc.length; i++) {
      const w = this.clfAcc[i];
      if (w.length === 0) { raw.push(0); continue; }
      raw.push(w.reduce((a, b) => a + b) / w.length);
    }
    const maxR = Math.max(...raw, 1e-10);
    const temp = 5;
    const exp = raw.map((v) => Math.exp((v - maxR) * temp));
    const sum = exp.reduce((a, b) => a + b, 0);
    this.weights = exp.map((e) => e / sum);
  }

  private handleDrift(): void {
    // Remove bottom 30% classifiers (lowest weight)
    const idx = this.weights.map((w, i) => i).sort((a, b) => this.weights[b] - this.weights[a]);
    const keep = Math.ceil(this.clfs.length * 0.7);
    const kept = idx.slice(0, keep);

    this.clfs = kept.map((i) => this.clfs[i]);
    this.weights = kept.map((i) => this.weights[i]);
    this.clfAcc = kept.map((i) => []); // reset perf tracking after drift

    // Normalize weights
    const total = this.weights.reduce((a, b) => a + b, 0);
    for (let i = 0; i < this.weights.length; i++) this.weights[i] /= total;

    // Pad back up to ensemble size with fresh classifiers
    while (this.clfs.length < this.ensembleSize) {
      const nb = new NaiveBayes();
      if (this._classes) { nb["_classes"] = this._classes; nb["nClasses"] = this.nClasses; }
      this.clfs.push(nb);
      this.weights.push(this.minW);
      this.clfAcc.push([]);
    }
    const t = this.weights.reduce((a, b) => a + b, 0);
    for (let i = 0; i < this.weights.length; i++) this.weights[i] /= t;
  }

  private weightedVote(X: number[][]): number[][] {
    const votes = Array.from({ length: X.length }, () => new Array(this.nClasses).fill(0));
    let wSum = 0;
    for (let i = 0; i < this.clfs.length; i++) {
      if (this.weights[i] < this.minW) continue;
      const p = this.clfs[i].predictProba(X);
      for (let r = 0; r < X.length; r++)
        for (let c = 0; c < this.nClasses; c++)
          votes[r][c] += this.weights[i] * p[r][c];
      wSum += this.weights[i];
    }
    if (wSum > 0)
      for (let r = 0; r < X.length; r++)
        for (let c = 0; c < this.nClasses; c++)
          votes[r][c] /= wSum;
    return votes;
  }

  predict(X: number[][]): number[] {
    return this.weightedVote(X).map((v) => this._classes![argmax(v)]);
  }

  predictProba(X: number[][]): number[][] {
    return this.weightedVote(X);
  }

  getEnsembleWeights(): number[] {
    return [...this.weights];
  }

  reset(): void {
    super.reset();
    for (const c of this.clfs) c.reset();
    this.weights = new Array(this.clfs.length).fill(1 / this.clfs.length);
    this.clfAcc = this.clfs.map(() => []);
  }
}

function argmax(arr: number[]): number {
  let idx = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[idx]) idx = i;
  return idx;
}
