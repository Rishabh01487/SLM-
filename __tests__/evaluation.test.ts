import { Metrics } from "../src/evaluation";

test("accuracy", () => expect(Metrics.accuracy([0, 1, 0, 1, 0], [0, 1, 0, 1, 1])).toBe(0.8));
test("precision", () => { const v = Metrics.precision([0, 1, 0, 1, 0], [0, 1, 0, 1, 1]); expect(v).toBeGreaterThanOrEqual(0); expect(v).toBeLessThanOrEqual(1); });
test("recall", () => { const v = Metrics.recall([0, 1, 0, 1, 0], [0, 1, 0, 1, 1]); expect(v).toBeGreaterThanOrEqual(0); expect(v).toBeLessThanOrEqual(1); });
test("f1 perfect", () => expect(Metrics.f1([0, 1, 0, 1], [0, 1, 0, 1])).toBe(1));
test("kappa perfect", () => { const k = Metrics.kappa([0, 1, 0, 1], [0, 1, 0, 1]); expect(Math.abs(k - 1)).toBeLessThan(1e-10); });
test("all returns all keys", () => {
  const r = Metrics.all([0, 1, 0, 1], [0, 1, 1, 1]);
  for (const k of ["accuracy", "precision", "recall", "f1", "kappa"]) expect(r).toHaveProperty(k);
});
