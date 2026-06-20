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
    // TODO: feature extraction + prediction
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
    };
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
    const change = price * (trend + (Math.random() - 0.5) * volatility);
    stream.push({ timestamp: t, open: price, high: price + Math.abs(change), low: price - Math.abs(change), close: price + change, volume: 1000000 + Math.random() * 5000000 });
    price += change;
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
    return timestamps.map((t, i) => ({
      timestamp: t * 1000,
      open: quotes?.open?.[i] ?? 0,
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
