import { NaiveBayes } from "./classifiers/naive_bayes";
import { Perceptron } from "./classifiers/perceptron";
import { HoeffdingTree } from "./classifiers/hoeffding_tree";
import { AdaptiveWeightedEnsemble } from "./ensemble";
import { ADWIN, DDM } from "./drift";
import { SEAGenerator, HyperplaneGenerator, RandomRBFGenerator, ConcatStream } from "./stream";
import { Metrics } from "./evaluation";

function sep(t: string): void {
  console.log("\n" + "=".repeat(60) + "\n" + t + "\n" + "=".repeat(60));
}

function evalModel(
  model: any,
  gen: any,
  n: number,
  label: string,
  window = 200
): void {
  console.log(`\n--- ${label} ---`);
  const preds: number[] = [];
  const targets: number[] = [];
  const accs: number[] = [];
  const times: number[] = [];

  gen.reset();

  for (let i = 0; i < n; i++) {
    const [x, y] = gen.next();
    const p = model.predict([x])[0];
    model.partialFit([x], [y], [0, 1]);

    preds.push(p);
    targets.push(y);

    if ((i + 1) % Math.floor(window / 2) === 0 && preds.length >= 10) {
      const acc = Metrics.accuracy(targets, preds);
      accs.push(acc);
      times.push(i + 1);
      if ((i + 1) % 1000 === 0) console.log(`  [${(i + 1).toString().padStart(6)}/${n}] acc: ${acc.toFixed(4)}`);
    }
  }
  const avg = accs.reduce((a, b) => a + b, 0) / accs.length;
  console.log(`  Avg acc: ${avg.toFixed(4)} | Final: ${accs[accs.length - 1].toFixed(4)}`);
}

// Demo 1: Gradual drift
sep("DEMO 1: Gradual Drift (Hyperplane)");
const hg = new HyperplaneGenerator(10, 0.002, 0.05, 0.1, 42);
const nb = new NaiveBayes();
nb.partialFit([new Array(10).fill(0)], [0], [0, 1]);
const ens1 = new AdaptiveWeightedEnsemble(
  [new NaiveBayes(), new Perceptron(0.01), new HoeffdingTree(100)],
  10, 200, 0.95, new ADWIN(0.05)
);
ens1.partialFit([new Array(10).fill(0)], [0], [0, 1]);
evalModel(nb, hg, 5000, "NaiveBayes");
evalModel(ens1, new HyperplaneGenerator(10, 0.002, 0.05, 0.1, 42), 5000, "AdaptiveWeightedEnsemble");

// Demo 2: Abrupt drift
sep("DEMO 2: Abrupt Drift (SEA Concepts)");
const concat = new ConcatStream(
  [new SEAGenerator(0, 0, 42), new SEAGenerator(1, 0, 42), new SEAGenerator(2, 0, 42)],
  [2000, 4000]
);
const ens2 = new AdaptiveWeightedEnsemble(
  [new NaiveBayes(), new Perceptron(0.01), new HoeffdingTree(50)],
  15, 150, 0.9, new DDM()
);
ens2.partialFit([[0, 0, 0]], [0], [0, 1]);
evalModel(ens2, concat, 6000, "AdaptiveWeightedEnsemble");

// Demo 3: Weight evolution
sep("DEMO 3: Weight Evolution");
const hg3 = new HyperplaneGenerator(5, 0.003, 0.05, 0.1, 42);
const ens3 = new AdaptiveWeightedEnsemble(
  [new NaiveBayes(), new Perceptron(0.01), new HoeffdingTree(80)],
  5, 100, 0.9, new ADWIN(0.1)
);
ens3.partialFit([new Array(5).fill(0)], [0], [0, 1]);

let corr = 0;
const wh: [number, number[]][] = [];
for (let i = 0; i < 3000; i++) {
  const [x, y] = hg3.next();
  const p = ens3.predict([x])[0];
  ens3.partialFit([x], [y]);
  if (p === y) corr++;
  if ((i + 1) % 500 === 0) wh.push([i + 1, ens3.getEnsembleWeights()]);
}
console.log(`Overall acc: ${(corr / 3000).toFixed(4)}`);
console.log("Weight evolution:");
for (const [s, w] of wh) console.log(`  Step ${s.toString().padStart(4)}: ${w.map((v) => v.toFixed(3)).join(", ")}`);

// Demo 4: Comparison
sep("DEMO 4: Model Comparison");
const rbf = new RandomRBFGenerator(10, 2, 30, 0.005, 42);
const models: Record<string, any> = {
  NaiveBayes: new NaiveBayes(),
  Perceptron: new Perceptron(0.01),
  HoeffdingTree: new HoeffdingTree(100),
  "AdaptiveWeightedEnsemble": new AdaptiveWeightedEnsemble(
    [new NaiveBayes(), new Perceptron(0.01), new HoeffdingTree(100)],
    10, 200, 0.95, new ADWIN(0.05)
  ),
};
for (const [, m] of Object.entries(models)) m.partialFit([new Array(10).fill(0)], [0], [0, 1]);

console.log("\n" + "-".repeat(50));
console.log(`${"Model".padEnd(30)} ${"Avg Acc".padStart(8)} ${"Final".padStart(8)}`);
console.log("-".repeat(50));
for (const [name, model] of Object.entries(models)) {
  const g = new RandomRBFGenerator(10, 2, 30, 0.005, 42);
  const preds: number[] = [];
  const targets: number[] = [];
  const accs: number[] = [];
  for (let i = 0; i < 5000; i++) {
    const [x, y] = g.next();
    const p = model.predict([x])[0];
    model.partialFit([x], [y], [0, 1]);
    preds.push(p);
    targets.push(y);
    if ((i + 1) % 100 === 0 && preds.length >= 10) accs.push(Metrics.accuracy(targets, preds));
  }
  const avg = accs.reduce((a, b) => a + b, 0) / accs.length;
  console.log(`${name.padEnd(30)} ${avg.toFixed(4).padStart(8)} ${accs[accs.length - 1].toFixed(4).padStart(8)}`);
}
console.log("-".repeat(50));
