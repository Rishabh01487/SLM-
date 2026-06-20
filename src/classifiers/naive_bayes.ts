import { BaseClassifier } from "../base";

export class NaiveBayes extends BaseClassifier {
  private alpha: number;
  private classCounts: number[] | null = null;
  private means: number[][] | null = null;
  private vars: number[][] | null = null;

  constructor(alpha = 1.0) {
    super();
    this.alpha = alpha;
  }

  partialFit(X: number[][], y: number[], classes?: number[]): this {
    if (classes) {
      this._classes = classes;
      this.nClasses = classes.length;
    }
    const nFeat = X[0].length;
    if (!this.classCounts) {
      this.classCounts = new Array(this.nClasses).fill(0);
      this.means = Array.from({ length: this.nClasses }, () => new Array(nFeat).fill(0));
      this.vars = Array.from({ length: this.nClasses }, () => new Array(nFeat).fill(0));
    }
    for (let i = 0; i < X.length; i++) {
      const c = y[i];
      this.classCounts[c]++;
      const n = this.classCounts[c];
      for (let j = 0; j < nFeat; j++) {
        const delta = X[i][j] - this.means![c][j];
        this.means![c][j] += delta / n;
        const delta2 = X[i][j] - this.means![c][j];
        this.vars![c][j] += delta * delta2;
      }
    }
    return this;
  }

  predict(X: number[][]): number[] {
    return this.predictProba(X).map((p) => this._classes![argmax(p)]);
  }

  predictProba(X: number[][]): number[][] {
    if (!this.means) {
      return X.map(() => new Array(this.nClasses).fill(1 / this.nClasses));
    }
    const nFeat = X[0].length;
    return X.map((x) => {
      const logP = new Array(this.nClasses).fill(0);
      for (let c = 0; c < this.nClasses; c++) {
        const prior = Math.log(
          (this.classCounts![c] + this.alpha) /
            (this.classCounts!.reduce((a, b) => a + b) + this.alpha * this.nClasses)
        );
        logP[c] = prior;
        for (let j = 0; j < nFeat; j++) {
          const mu = this.means![c][j];
          const var_ = Math.max(this.vars![c][j] / Math.max(this.classCounts![c], 1), 1e-9);
          logP[c] += -0.5 * Math.log(2 * Math.PI * var_) - (x[j] - mu) ** 2 / (2 * var_);
        }
      }
      const maxL = Math.max(...logP);
      const exp = logP.map((v) => Math.exp(v - maxL));
      const sum = exp.reduce((a, b) => a + b);
      return exp.map((e) => e / sum);
    });
  }

  reset(): void {
    super.reset();
    this.classCounts = null;
    this.means = null;
    this.vars = null;
  }
}

function argmax(arr: number[]): number {
  let idx = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[idx]) idx = i;
  return idx;
}
