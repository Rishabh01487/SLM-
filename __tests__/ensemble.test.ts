import { NaiveBayes } from "../src/classifiers/naive_bayes";
import { Perceptron } from "../src/classifiers/perceptron";
import { HoeffdingTree } from "../src/classifiers/hoeffding_tree";
import { AdaptiveWeightedEnsemble } from "../src/ensemble";

function genData(n = 500, f = 5): [number[][], number[]] {
  const X: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < n; i++) {
    const r: number[] = [];
    for (let j = 0; j < f; j++) r.push(Math.random() * 2 - 1);
    X.push(r);
    y.push(r[0] + r[1] > 0 ? 1 : 0);
  }
  return [X, y];
}

test("Ensemble initializes with correct size", () => {
  const e = new AdaptiveWeightedEnsemble([new NaiveBayes(), new Perceptron()], 5, 100, 0.95, null);
  expect((e as any).clfs.length).toBe(5);
  expect(e.getEnsembleWeights().length).toBe(5);
  const sum = e.getEnsembleWeights().reduce((a, b) => a + b, 0);
  expect(Math.abs(sum - 1)).toBeLessThan(0.01);
});

test("Ensemble partialFit and predict", () => {
  const [X, y] = genData(300);
  const e = new AdaptiveWeightedEnsemble([new NaiveBayes(), new Perceptron(0.01)], 5, 100);
  e.partialFit(X.slice(0, 50), y.slice(0, 50), [0, 1]);
  e.partialFit(X.slice(50, 100), y.slice(50, 100));
  const p = e.predict(X.slice(0, 50));
  expect(p.length).toBe(50);
  expect([...new Set(p)].every((v) => [0, 1].includes(v))).toBe(true);
});

test("Ensemble weights change after training", () => {
  const [X, y] = genData(300);
  const e = new AdaptiveWeightedEnsemble([new NaiveBayes(), new Perceptron(0.01), new HoeffdingTree()], 3, 200, 0.9);
  e.partialFit(X.slice(0, 50), y.slice(0, 50), [0, 1]);
  const initial = e.getEnsembleWeights();
  e.partialFit(X.slice(50), y.slice(50));
  const final = e.getEnsembleWeights();
  expect(initial).not.toEqual(final);
});

test("Ensemble with ADWIN detector", () => {
  const [X, y] = genData(500);
  const { ADWIN } = require("../src/drift");
  const e = new AdaptiveWeightedEnsemble([new NaiveBayes(), new Perceptron(0.01)], 5, 100, 0.95, new ADWIN(0.1));
  e.partialFit(X.slice(0, 100), y.slice(0, 100), [0, 1]);
  for (let i = 0; i < 400; i += 10) e.partialFit(X.slice(100 + i, 110 + i), y.slice(100 + i, 110 + i));
  expect((e as any).clfs.length).toBeLessThanOrEqual(5);
  expect((e as any).clfs.length).toBeGreaterThan(0);
});

test("Ensemble predictProba sums to 1", () => {
  const [X, y] = genData(100);
  const e = new AdaptiveWeightedEnsemble([new NaiveBayes(), new Perceptron()], 3);
  e.partialFit(X.slice(0, 50), y.slice(0, 50), [0, 1]);
  const p = e.predictProba(X.slice(0, 5));
  p.forEach((r) => expect(r.reduce((a, b) => a + b)).toBeCloseTo(1));
});

test("Ensemble reset clears state", () => {
  const [X, y] = genData(100);
  const e = new AdaptiveWeightedEnsemble([new NaiveBayes(), new Perceptron()], 3);
  e.partialFit(X.slice(0, 50), y.slice(0, 50), [0, 1]);
  e.reset();
  for (const c of (e as any).clfs) expect(c.classes).toBeNull();
});
