import { BaseClassifier } from "../base";

interface CountMap {
  [cls: number]: number;
}

class HTNode {
  depth: number;
  splitFeat: number | null = null;
  splitVal: number | null = null;
  children: { [key: string]: HTNode } = {};
  stats: CountMap = {};
  isLeaf = true;
  nObs = 0;

  constructor(depth = 0) {
    this.depth = depth;
  }
}

export class HoeffdingTree extends BaseClassifier {
  private grace: number;
  private conf: number;
  private tie: number;
  private maxD: number;
  private root: HTNode | null = null;

  constructor(gracePeriod = 200, splitConfidence = 0.05, tieThreshold = 0.05, maxDepth = 10) {
    super();
    this.grace = gracePeriod;
    this.conf = splitConfidence;
    this.tie = tieThreshold;
    this.maxD = maxDepth;
  }

  partialFit(X: number[][], y: number[], classes?: number[]): this {
    if (classes) {
      this._classes = classes;
      this.nClasses = classes.length;
    }
    if (!this.root) this.root = new HTNode();
    for (let i = 0; i < X.length; i++) {
      let node = this.root;
      while (!node.isLeaf) {
        const k = X[i][node.splitFeat!] <= node.splitVal! ? "L" : "R";
        if (!node.children[k]) node.children[k] = new HTNode(node.depth + 1);
        node = node.children[k];
      }
      node.stats[y[i]] = (node.stats[y[i]] || 0) + 1;
      node.nObs++;
      if (node.depth >= this.maxD || node.nObs < this.grace) continue;
      const [bf, bv] = this.bestSplit(X, y);
      if (bf === null) continue;
      node.splitFeat = bf;
      node.splitVal = bv;
      node.isLeaf = false;
    }
    return this;
  }

  private gini(y: number[]): number {
    if (y.length === 0) return 0;
    const cnt: CountMap = {};
    for (const v of y) cnt[v] = (cnt[v] || 0) + 1;
    let g = 1;
    for (const c of Object.values(cnt)) g -= (c / y.length) ** 2;
    return g;
  }

  private bestSplit(X: number[][], y: number[]): [number | null, number | null] {
    const nFeat = X[0].length;
    let bestG = -Infinity;
    let bestF: number | null = null;
    let bestV: number | null = null;
    const parentG = this.gini(y);
    for (let f = 0; f < nFeat; f++) {
      const vals = X.map((r) => r[f]);
      const uniq = [...new Set(vals)];
      if (uniq.length <= 1) continue;
      const thresh = uniq.sort((a, b) => a - b)[Math.floor(uniq.length / 2)];
      const left: number[] = [];
      const right: number[] = [];
      for (let i = 0; i < X.length; i++) {
        if (X[i][f] <= thresh) left.push(y[i]);
        else right.push(y[i]);
      }
      if (left.length === 0 || right.length === 0) continue;
      const gain = parentG - (left.length / y.length) * this.gini(left) - (right.length / y.length) * this.gini(right);
      if (gain > bestG) {
        bestG = gain;
        bestF = f;
        bestV = thresh;
      }
    }
    return [bestF, bestV];
  }

  predict(X: number[][]): number[] {
    return X.map((x) => {
      if (!this.root) return 0;
      let node = this.root;
      while (!node.isLeaf) {
        const k = x[node.splitFeat!] <= node.splitVal! ? "L" : "R";
        if (node.children[k]) node = node.children[k];
        else break;
      }
      const entries = Object.entries(node.stats);
      if (entries.length === 0) return 0;
      return parseInt(entries.reduce((a, b) => (a[1] > b[1] ? a : b))[0]);
    });
  }

  predictProba(X: number[][]): number[][] {
    return X.map((x) => {
      const prob = new Array(this.nClasses).fill(0);
      if (!this.root) { prob[0] = 1; return prob; }
      let node = this.root;
      while (!node.isLeaf) {
        const k = x[node.splitFeat!] <= node.splitVal! ? "L" : "R";
        if (node.children[k]) node = node.children[k];
        else break;
      }
      const total = Math.max(Object.values(node.stats).reduce((a, b) => a + b, 0), 1);
      for (let c = 0; c < this.nClasses; c++) prob[c] = (node.stats[c] || 0) / total;
      return prob;
    });
  }

  reset(): void {
    super.reset();
    this.root = null;
  }
}
