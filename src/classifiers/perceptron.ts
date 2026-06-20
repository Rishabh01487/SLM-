import { BaseClassifier } from "../base";

export class Perceptron extends BaseClassifier {
  private lr: number;
  private epochs: number;
  private weights: number[][] | null = null;
  private bias: number[] | null = null;

  constructor(learningRate = 0.01, epochs = 1) {
    super();
    this.lr = learningRate;
    this.epochs = epochs;
  }

  partialFit(X: number[][], y: number[], classes?: number[]): this {
    if (classes) {
      this._classes = classes;
      this.nClasses = classes.length;
    }
    const nFeat = X[0].length;
    if (!this.weights) {
      this.weights = Array.from({ length: this.nClasses }, () => new Array(nFeat).fill(0));
      this.bias = new Array(this.nClasses).fill(0);
    }
    for (let ep = 0; ep < this.epochs; ep++) {
      for (let i = 0; i < X.length; i++) {
        const scores = this.weights.map((w, c) => dot(w, X[i]) + this.bias![c]);
        const pred = argmax(scores);
        const target = y[i];
        if (pred !== target) {
          for (let j = 0; j < nFeat; j++) {
            this.weights![target][j] += this.lr * X[i][j];
            this.weights![pred][j] -= this.lr * X[i][j];
          }
          this.bias![target] += this.lr;
          this.bias![pred] -= this.lr;
        }
      }
    }
    return this;
  }

  predict(X: number[][]): number[] {
    if (!this._classes) return new Array(X.length).fill(0);
    return this.predictProba(X).map((p) => this._classes![argmax(p)]);
  }

  predictProba(X: number[][]): number[][] {
    if (!this.weights) return X.map(() => new Array(this.nClasses).fill(1 / this.nClasses));
    return X.map((x) => {
      const scores = this.weights!.map((w, c) => dot(w, x) + this.bias![c]);
      const maxS = Math.max(...scores);
      const exp = scores.map((s) => Math.exp(s - maxS));
      const sum = exp.reduce((a, b) => a + b);
      return exp.map((e) => e / sum);
    });
  }

  reset(): void {
    super.reset();
    this.weights = null;
    this.bias = null;
  }
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function argmax(arr: number[]): number {
  let idx = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[idx]) idx = i;
  return idx;
}
