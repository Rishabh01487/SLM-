import { ADWIN, DDM } from "../src/drift";

test("ADWIN no drift on stable stream", () => {
  const d = new ADWIN(0.05);
  for (let i = 0; i < 500; i++) d.update(0.5 + Math.random() * 0.01);
  expect(d.driftDetected).toBe(false);
});

test("ADWIN detects drift on mean shift", () => {
  const d = new ADWIN(0.01);
  for (let i = 0; i < 300; i++) d.update(0.1);
  for (let i = 0; i < 300; i++) d.update(0.9);
  expect(d.driftDetected).toBe(true);
});

test("ADWIN reset", () => {
  const d = new ADWIN(0.05);
  for (let i = 0; i < 100; i++) d.update(0.5);
  d.reset();
  expect(d.driftDetected).toBe(false);
  expect((d as any)._width).toBe(0);
});

test("DDM no drift on low error", () => {
  const d = new DDM(2, 3, 30);
  for (let i = 0; i < 500; i++) d.update(1);
  expect(d.driftDetected).toBe(false);
});

test("DDM detects error rate increase", () => {
  const d = new DDM(2, 3, 30);
  for (let i = 0; i < 200; i++) d.update(1);
  for (let i = 0; i < 200; i++) d.update(0);
  expect(d.driftDetected).toBe(true);
});

test("DDM reset", () => {
  const d = new DDM(2, 3, 10);
  for (let i = 0; i < 50; i++) d.update(0);
  d.reset();
  expect(d.driftDetected).toBe(false);
});
