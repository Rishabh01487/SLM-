import { SEAGenerator, HyperplaneGenerator, RandomRBFGenerator, ConcatStream } from "../src/stream";

test("SEAGenerator shape", () => {
  const g = new SEAGenerator(0, 0, 42);
  const [X, y] = g.generate(500);
  expect(X.length).toBe(500);
  expect(X[0].length).toBe(3);
  expect([...new Set(y)].every((v) => [0, 1].includes(v))).toBe(true);
});

test("SEAGenerator reset", () => {
  const g = new SEAGenerator(0, 0, 42);
  g.generate(100);
  expect(g.position).toBe(100);
  g.reset();
  expect(g.position).toBe(0);
});

test("HyperplaneGenerator shape", () => {
  const g = new HyperplaneGenerator(10, 0, 0, 0.1, 42);
  const [X] = g.generate(500);
  expect(X[0].length).toBe(10);
});

test("RandomRBFGenerator multi-class", () => {
  const g = new RandomRBFGenerator(8, 3, 20, 0, 42);
  const [, y] = g.generate(500);
  expect([...new Set(y)].every((v) => [0, 1, 2].includes(v))).toBe(true);
});

test("ConcatStream length", () => {
  const c = new ConcatStream([new SEAGenerator(0, 0, 42), new SEAGenerator(1, 0, 42)], [500]);
  const [X] = c.generate(1000);
  expect(X.length).toBe(1000);
});

test("ConcatStream reset", () => {
  const c = new ConcatStream([new SEAGenerator(0, 0, 42), new SEAGenerator(1, 0, 42)], [500]);
  c.generate(1000);
  c.reset();
  expect(c.position).toBe(0);
});
