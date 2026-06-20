import { NaiveBayes } from "../src/classifiers/naive_bayes";
import { Perceptron } from "../src/classifiers/perceptron";
import { HoeffdingTree } from "../src/classifiers/hoeffding_tree";

function genBin(n = 200, f = 5): [number[][], number[]] {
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

test("NaiveBayes partialFit and predict", () => {
  const [X, y] = genBin(200);
  const c = new NaiveBayes(1.0);
  c.partialFit(X.slice(0, 50), y.slice(0, 50), [0, 1]);
  c.partialFit(X.slice(50), y.slice(50));
  const p = c.predict(X);
  const acc = p.filter((v, i) => v === y[i]).length / y.length;
  expect(acc).toBeGreaterThan(0.5);
  expect(c.classes).toEqual([0, 1]);
  expect(c.nClasses).toBe(2);
});

test("NaiveBayes predictProba shape", () => {
  const [X, y] = genBin(100);
  const c = new NaiveBayes();
  c.partialFit(X, y, [0, 1]);
  const p = c.predictProba(X.slice(0, 5));
  expect(p.length).toBe(5);
  expect(p[0].length).toBe(2);
  p.forEach((r) => expect(r.reduce((a, b) => a + b)).toBeCloseTo(1));
});

test("NaiveBayes reset", () => {
  const [X, y] = genBin(50);
  const c = new NaiveBayes();
  c.partialFit(X, y, [0, 1]);
  c.reset();
  expect(c.classes).toBeNull();
});

test("Perceptron partialFit and predict", () => {
  const [X, y] = genBin(200);
  const c = new Perceptron(0.01, 5);
  c.partialFit(X.slice(0, 50), y.slice(0, 50), [0, 1]);
  c.partialFit(X.slice(50), y.slice(50));
  const p = c.predict(X);
  const acc = p.filter((v, i) => v === y[i]).length / y.length;
  expect(acc).toBeGreaterThan(0.5);
});

test("Perceptron reset", () => {
  const [X, y] = genBin(50);
  const c = new Perceptron();
  c.partialFit(X, y, [0, 1]);
  c.reset();
  expect(c.classes).toBeNull();
});

test("HoeffdingTree partialFit and predict", () => {
  const [X, y] = genBin(500);
  const c = new HoeffdingTree(50, 0.05, 0.05, 5);
  c.partialFit(X.slice(0, 100), y.slice(0, 100), [0, 1]);
  c.partialFit(X.slice(100), y.slice(100));
  const p = c.predict(X);
  const acc = p.filter((v, i) => v === y[i]).length / y.length;
  expect(acc).toBeGreaterThan(0.4);
});

test("HoeffdingTree reset", () => {
  const [X, y] = genBin(100);
  const c = new HoeffdingTree();
  c.partialFit(X, y, [0, 1]);
  c.reset();
  expect(c.classes).toBeNull();
});

test("Multi-class classification", () => {
  const n = 300;
  const X: number[][] = [];
  const y: number[] = [];
  for (let i = 0; i < n; i++) {
    X.push([Math.random() * 2 - 1, Math.random() * 2 - 1]);
    y.push(Math.floor(Math.random() * 3));
  }
  for (const Cls of [NaiveBayes, Perceptron]) {
    const c = new Cls();
    c.partialFit(X.slice(0, 100), y.slice(0, 100), [0, 1, 2]);
    c.partialFit(X.slice(100), y.slice(100));
    const p = c.predict(X);
    expect([...new Set(p)].every((v) => [0, 1, 2].includes(v))).toBe(true);
    expect(c.nClasses).toBe(3);
  }
});
