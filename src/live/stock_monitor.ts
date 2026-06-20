import { BaseClassifier } from "../base";
import { AdaptiveWeightedEnsemble } from "../ensemble";
import { ADWIN } from "../drift";
import { NaiveBayes } from "../classifiers/naive_bayes";
import { Perceptron } from "../classifiers/perceptron";

interface PricePoint {
  timestamp: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export class StockMonitor {
  private symbol: string;
  private ensemble: AdaptiveWeightedEnsemble;
  private priceHistory: PricePoint[] = [];
  private predictions: { direction: number; confidence: number; timestamp: number }[] = [];
  private driftEvents: number[] = [];

  constructor(symbol = "AAPL") {
    this.symbol = symbol;
    this.ensemble = new AdaptiveWeightedEnsemble(
      [new NaiveBayes(), new Perceptron(0.01)],
      8, 100, 0.95, new ADWIN(0.05)
    );
    this.ensemble.partialFit([[0, 0, 0, 0, 0, 0]], [0], [0, 1]);
  }

  ingest(pp: PricePoint): void {
    this.priceHistory.push(pp);
    if (this.priceHistory.length < 10) return;

    const features = this._extractFeatures();
    if (!features) return;

    const direction = pp.close > this.priceHistory[this.priceHistory.length - 2].close ? 1 : 0;
    this.ensemble.partialFit([features], [direction], [0, 1]);

    const proba = this.ensemble.predictProba([features])[0];
    const pred = this.ensemble.predict([features])[0];
    this.predictions.push({
      direction: pred,
      confidence: proba[pred],
      timestamp: pp.timestamp,
    });

    if ((this.ensemble as any).detector?.driftDetected) {
      this.driftEvents.push(pp.timestamp);
    }
  }

  private _extractFeatures(): number[] | null {
    if (this.priceHistory.length < 10) return null;
    const p = this.priceHistory;
    const last = p[p.length - 1];
    const prev = p[p.length - 2];
    const recent = p.slice(-10);

    const returns = recent.map((r, i) => i > 0 ? (r.close - recent[i - 1].close) / recent[i - 1].close : 0);
    const volatility = Math.sqrt(returns.reduce((s, v) => s + v * v, 0) / returns.length);
    const volumeAvg = recent.reduce((s, r) => s + r.volume, 0) / recent.length;
    const volumeRatio = last.volume / (volumeAvg || 1);
    const priceChange = (last.close - prev.close) / prev.close;
    const highLowRange = (last.high - last.low) / last.close;
    const ma5 = recent.slice(-5).reduce((s, r) => s + r.close, 0) / 5;
    const ma10 = recent.reduce((s, r) => s + r.close, 0) / 10;
    const maRatio = ma5 / (ma10 || 1);

    return [
      priceChange,
      volatility,
      volumeRatio,
      highLowRange,
      maRatio,
      last.close / (recent[0].close || 1) - 1,
    ];
  }

  getLatestPrediction(): { direction: number; confidence: number } | null {
    return this.predictions.length > 0 ? this.predictions[this.predictions.length - 1] : null;
  }

  getStatistics(): Record<string, any> {
    return {
      symbol: this.symbol,
      samplesSeen: this.priceHistory.length,
      predictionsMade: this.predictions.length,
      driftEvents: this.driftEvents.length,
      currentPrice: this.priceHistory[this.priceHistory.length - 1]?.close ?? 0,
      ensembleWeights: this.ensemble.getEnsembleWeights(),
      predictionAccuracy: this._calcAccuracy(),
    };
  }

  private _calcAccuracy(): number {
    if (this.predictions.length < 2) return 0;
    let correct = 0;
    for (let i = 1; i < this.predictions.length; i++) {
      const actual = this.priceHistory[i + 9]?.close ?? 0;
      const prev = this.priceHistory[i + 8]?.close ?? 0;
      const dir = actual > prev ? 1 : 0;
      if (dir === this.predictions[i].direction) correct++;
    }
    return correct / (this.predictions.length - 1);
  }

  reset(): void {
    this.priceHistory = [];
    this.predictions = [];
    this.driftEvents = [];
    this.ensemble.reset();
  }
}

export function simulatePriceStream(
  symbol: string,
  nPoints: number,
  volatility = 0.015,
  trend = 0.0002,
  startPrice?: number
): PricePoint[] {
  const stream: PricePoint[] = [];
  let price = startPrice ?? (150 + Math.random() * 50);
  let t = Date.now() - nPoints * 60000;

  for (let i = 0; i < nPoints; i++) {
    const drift = i > nPoints / 2 ? 0.001 : -0.0005;
    const change = price * (trend + drift + (Math.random() - 0.5) * volatility);
    const open = price;
    const close = price + change;
    const hiLo = Math.abs(change) * (0.5 + Math.random());
    const high = Math.max(open, close) + hiLo;
    const low = Math.min(open, close) - hiLo * 0.5;
    const volume = 1000000 + Math.random() * 5000000;

    stream.push({ timestamp: t, open, high, low, close, volume });
    price = close;
    t += 60000;
  }
  return stream;
}

export async function fetchRealStockData(symbol: string): Promise<PricePoint[]> {
  try {
    const url = `https://query1.finance.yahoo.com/v8/finance/chart/${symbol}?range=1d&interval=1m`;
    const res = await fetch(url, { headers: { "User-Agent": "Mozilla/5.0" } });
    const data = await res.json() as any;
    const result = data.chart?.result?.[0];
    if (!result) throw new Error("No data");

    const timestamps = result.timestamp as number[];
    const quotes = result.indicators?.quote?.[0];
    const opens = quotes?.open as number[];

    return timestamps.map((t, i) => ({
      timestamp: t * 1000,
      open: opens?.[i] ?? 0,
      high: quotes?.high?.[i] ?? 0,
      low: quotes?.low?.[i] ?? 0,
      close: quotes?.close?.[i] ?? 0,
      volume: quotes?.volume?.[i] ?? 0,
    })).filter((p) => p.close > 0);
  } catch {
    console.log("[stock] API unavailable, using simulated data");
    return simulatePriceStream(symbol, 200);
  }
}
