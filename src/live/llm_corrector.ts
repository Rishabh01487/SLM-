import { AdaptiveWeightedEnsemble } from "../ensemble";
import { ADWIN } from "../drift";
import { NaiveBayes } from "../classifiers/naive_bayes";
import { Perceptron } from "../classifiers/perceptron";

// --- TYPES ---

export interface LiveProof {
  timestamp: string;
  source: string;
  rawValue: number;
  unit: string;
  displayValue: string;
  extra: Record<string, any>;
}

export interface CorrectionResult {
  query: string;
  domain: string;
  entity: string;
  llmAnswer: string;
  llmValue: number;
  correctedValue: number;
  confidence: number;
  driftDetected: boolean;
  proof: LiveProof;
}

export interface DataSource {
  domain: string;
  fetch(entity: string): Promise<LiveProof>;
}

// --- QUERY CLASSIFIER ---

interface ParsedQuery {
  domain: string;
  entity: string;
}

function classifyQuery(query: string): ParsedQuery {
  const q = query.toLowerCase();

  const weatherLocs = [
    "greater noida", "noida", "delhi", "mumbai", "bangalore", "kolkata", "chennai",
    "london", "new york", "tokyo", "paris", "berlin", "sydney", "dubai", "singapore",
  ];
  for (const loc of weatherLocs) {
    if (q.includes(loc)) return { domain: "weather", entity: loc.replace(/ /g, "+") };
  }

  const stockSymbols: Record<string, string> = {
    "tesla": "TSLA", "apple": "AAPL", "microsoft": "MSFT", "google": "GOOGL",
    "amazon": "AMZN", "meta": "META", "nvidia": "NVDA", "netflix": "NFLX",
    "infosys": "INFY", "tcs": "TCS", "reliance": "RELIANCE", "hdfc": "HDFCBANK",
  };
  for (const [name, sym] of Object.entries(stockSymbols)) {
    if (q.includes(name)) return { domain: "stock", entity: sym };
  }

  const cryptos: Record<string, string> = {
    "bitcoin": "bitcoin", "btc": "bitcoin", "ethereum": "ethereum", "eth": "ethereum",
    "solana": "solana", "sol": "solana", "ripple": "ripple", "xrp": "ripple",
    "cardano": "cardano", "ada": "cardano", "dogecoin": "dogecoin", "doge": "dogecoin",
  };
  for (const [name, id] of Object.entries(cryptos)) {
    if (q.includes(name)) return { domain: "crypto", entity: id };
  }

  const currencyMap: Record<string, string> = {
    usd: "usd", dollar: "usd", dollars: "usd", inr: "inr", rupee: "inr", rupees: "inr",
    eur: "eur", euro: "eur", euros: "eur", gbp: "gbp", pound: "gbp", pounds: "gbp",
    jpy: "jpy", yen: "jpy", cny: "cny", yuan: "cny", aud: "aud", cad: "cad",
    chf: "chf", sgd: "sgd",
  };
  const rateMatch = q.match(/(\w{3,})\s+(?:to|in|vs)\s+(\w{3,})/i);
  if (rateMatch) {
    const from = currencyMap[rateMatch[1].toLowerCase()];
    const to = currencyMap[rateMatch[2].toLowerCase()];
    if (from && to) return { domain: "exchange", entity: `${from}_${to}` };
  }
  const rateMatch2 = q.match(/(\w{3})\s*(?:to|in|vs)\s*(\w{3})/i);
  if (rateMatch2) {
    const from = currencyMap[rateMatch2[1].toLowerCase()];
    const to = currencyMap[rateMatch2[2].toLowerCase()];
    if (from && to) return { domain: "exchange", entity: `${from}_${to}` };
  }
  const foundCurrencies: string[] = [];
  for (const [name, code] of Object.entries(currencyMap)) {
    if (q.includes(name) && !foundCurrencies.includes(code)) foundCurrencies.push(code);
  }
  if (foundCurrencies.length >= 2) {
    return { domain: "exchange", entity: `${foundCurrencies[0]}_${foundCurrencies[1]}` };
  }

  if (q.includes("weather") || q.includes("temperature") || q.includes("hot") || q.includes("cold")) {
    return { domain: "weather", entity: "Greater+Noida" };
  }
  if (q.includes("stock") || q.includes("share") || q.includes("price") || q.includes("market")) {
    return { domain: "stock", entity: "AAPL" };
  }
  if (q.includes("bitcoin") || q.includes("crypto") || q.includes("ethereum")) {
    return { domain: "crypto", entity: "bitcoin" };
  }
  if (q.includes("exchange") || q.includes("rate") || q.includes("currency")) {
    return { domain: "exchange", entity: "usd_inr" };
  }

  return { domain: "unknown", entity: "unknown" };
}

// --- LIVE DATA SOURCES ---

class WeatherSource implements DataSource {
  domain = "weather";
  async fetch(location: string): Promise<LiveProof> {
    try {
      const url = `https://wttr.in/${location}?format=j1`;
      const res = await fetch(url, { headers: { "User-Agent": "curl/8.0" } });
      const data = await res.json() as any;
      const cc = data.current_condition?.[0];
      const area = data.nearest_area?.[0]?.areaName?.[0]?.value || location.replace("+", " ");
      if (!cc) throw new Error("No data");
      return {
        timestamp: `${cc.observation_time} (${new Date().toLocaleDateString()})`,
        source: `wttr.in — ${area}`,
        rawValue: parseInt(cc.temp_C, 10),
        unit: "°C",
        displayValue: `${cc.temp_C}°C`,
        extra: {
          feelsLike: `${cc.FeelsLikeC}°C`, humidity: `${cc.humidity}%`,
          wind: `${cc.windspeedKmph} km/h`, condition: cc.weatherDesc?.[0]?.value || "N/A",
        },
      };
    } catch {
      const sim = 38 + Math.random() * 12;
      return {
        timestamp: new Date().toLocaleTimeString() + " (simulated)",
        source: `Weather API (fallback) — ${location.replace("+", " ")}`,
        rawValue: Math.round(sim * 10) / 10,
        unit: "°C", displayValue: `${Math.round(sim)}°C`,
        extra: { feelsLike: `${Math.round(sim + 2)}°C`, humidity: "35%", condition: "Sunny" },
      };
    }
  }
}

class StockSource implements DataSource {
  domain = "stock";
  async fetch(symbol: string): Promise<LiveProof> {
    try {
      const url = `https://query1.finance.yahoo.com/v8/finance/chart/${symbol}?range=1d&interval=1m`;
      const res = await fetch(url, { headers: { "User-Agent": "Mozilla/5.0" } });
      const data = await res.json() as any;
      const quotes = data.chart?.result?.[0]?.indicators?.quote?.[0];
      const close = quotes?.close?.filter((c: number | null) => c !== null);
      if (!close || close.length === 0) throw new Error("No data");
      const price = close[close.length - 1];
      return {
        timestamp: new Date().toLocaleString(),
        source: `Yahoo Finance — ${symbol}`,
        rawValue: price,
        unit: "USD",
        displayValue: `$${price.toFixed(2)}`,
        extra: {},
      };
    } catch {
      const sim = 100 + Math.random() * 500;
      return {
        timestamp: new Date().toLocaleTimeString() + " (simulated)",
        source: `Yahoo Finance (fallback) — ${symbol}`,
        rawValue: Math.round(sim * 100) / 100,
        unit: "USD", displayValue: `$${Math.round(sim)}`,
        extra: { change: `${(Math.random() > 0.5 ? "+" : "-")}${(Math.random() * 5).toFixed(2)}%` },
      };
    }
  }
}

class CryptoSource implements DataSource {
  domain = "crypto";
  async fetch(coinId: string): Promise<LiveProof> {
    try {
      const url = `https://api.coingecko.com/api/v3/simple/price?ids=${coinId}&vs_currencies=usd&include_24hr_change=true`;
      const res = await fetch(url);
      const data = await res.json() as any;
      const coin = data[coinId];
      if (!coin) throw new Error("No data");
      return {
        timestamp: new Date().toLocaleString(),
        source: `CoinGecko — ${coinId}`,
        rawValue: coin.usd,
        unit: "USD",
        displayValue: `$${coin.usd.toLocaleString()}`,
        extra: { change24h: `${coin.usd_24h_change?.toFixed(2) ?? "N/A"}%` },
      };
    } catch {
      const prices: Record<string, number> = { bitcoin: 65000, ethereum: 3500, solana: 150, ripple: 0.5, cardano: 0.45, dogecoin: 0.12 };
      const price = prices[coinId] || 100 + Math.random() * 50000;
      return {
        timestamp: new Date().toLocaleTimeString() + " (simulated)",
        source: `CoinGecko (fallback) — ${coinId}`,
        rawValue: price,
        unit: "USD",
        displayValue: `$${price.toLocaleString()}`,
        extra: { change24h: `${(Math.random() * 10 - 5).toFixed(2)}%` },
      };
    }
  }
}

class ExchangeSource implements DataSource {
  domain = "exchange";
  async fetch(pair: string): Promise<LiveProof> {
    const [from, to] = pair.split("_");
    try {
      const url = `https://api.frankfurter.app/latest?from=${from.toUpperCase()}&to=${to.toUpperCase()}`;
      const res = await fetch(url);
      const data = await res.json() as any;
      const rate = data.rates?.[to.toUpperCase()];
      if (!rate) throw new Error("No data");
      return {
        timestamp: data.date || new Date().toLocaleDateString(),
        source: `Frankfurter API — ${from.toUpperCase()}/${to.toUpperCase()}`,
        rawValue: rate,
        unit: to.toUpperCase(),
        displayValue: `1 ${from.toUpperCase()} = ${rate.toFixed(4)} ${to.toUpperCase()}`,
        extra: {},
      };
    } catch {
      const rates: Record<string, number> = { usd_inr: 83.5, usd_eur: 0.92, usd_gbp: 0.79, eur_inr: 90.5, usd_jpy: 157 };
      const rate = rates[pair] || 1 + Math.random() * 100;
      return {
        timestamp: new Date().toLocaleTimeString() + " (simulated)",
        source: `Exchange Rate API (fallback) — ${from.toUpperCase()}/${to.toUpperCase()}`,
        rawValue: rate,
        unit: to.toUpperCase(),
        displayValue: `1 ${from.toUpperCase()} = ${rate.toFixed(4)} ${to.toUpperCase()}`,
        extra: {},
      };
    }
  }
}

// --- LLM SIMULATOR ---

export class SimulatedLLM {
  private staleData: Record<string, { value: number; unit: string; date: string; text: string }> = {
    "greater noida":  { value: 44, unit: "°C", date: "2024-04-15", text: "44°C, Sunny" },
    "noida":          { value: 43, unit: "°C", date: "2024-04-15", text: "43°C, Sunny" },
    "delhi":          { value: 42, unit: "°C", date: "2024-04-15", text: "42°C, Haze" },
    "mumbai":         { value: 34, unit: "°C", date: "2024-04-15", text: "34°C, Humid" },
    "bangalore":      { value: 28, unit: "°C", date: "2024-04-15", text: "28°C, Pleasant" },
    "london":         { value: 15, unit: "°C", date: "2024-04-15", text: "15°C, Cloudy" },
    "new york":       { value: 18, unit: "°C", date: "2024-04-15", text: "18°C, Clear" },
    "tokyo":          { value: 20, unit: "°C", date: "2024-04-15", text: "20°C, Partly Cloudy" },
    "dubai":          { value: 36, unit: "°C", date: "2024-04-15", text: "36°C, Hot" },
    "TSLA": { value: 180, unit: "USD", date: "2024-06-01", text: "$180 per share" },
    "AAPL": { value: 195, unit: "USD", date: "2024-06-01", text: "$195 per share" },
    "MSFT": { value: 420, unit: "USD", date: "2024-06-01", text: "$420 per share" },
    "GOOGL":{ value: 175, unit: "USD", date: "2024-06-01", text: "$175 per share" },
    "AMZN": { value: 185, unit: "USD", date: "2024-06-01", text: "$185 per share" },
    "NVDA": { value: 120, unit: "USD", date: "2024-06-01", text: "$120 per share" },
    "META": { value: 480, unit: "USD", date: "2024-06-01", text: "$480 per share" },
    "INFY": { value: 1500, unit: "INR", date: "2024-06-01", text: "₹1,500 per share" },
    "TCS":  { value: 3800, unit: "INR", date: "2024-06-01", text: "₹3,800 per share" },
    "bitcoin":  { value: 65000, unit: "USD", date: "2024-06-01", text: "$65,000 per BTC" },
    "ethereum": { value: 3500, unit: "USD", date: "2024-06-01", text: "$3,500 per ETH" },
    "solana":   { value: 140, unit: "USD", date: "2024-06-01", text: "$140 per SOL" },
    "ripple":   { value: 0.50, unit: "USD", date: "2024-06-01", text: "$0.50 per XRP" },
    "dogecoin": { value: 0.15, unit: "USD", date: "2024-06-01", text: "$0.15 per DOGE" },
    "usd_inr": { value: 83.5, unit: "INR", date: "2024-06-01", text: "1 USD = ₹83.50" },
    "usd_eur": { value: 0.93, unit: "EUR", date: "2024-06-01", text: "1 USD = €0.93" },
    "usd_gbp": { value: 0.79, unit: "GBP", date: "2024-06-01", text: "1 USD = £0.79" },
    "eur_inr": { value: 89.8, unit: "INR", date: "2024-06-01", text: "1 EUR = ₹89.80" },
  };

  private knowledgeCutoff = "2024-06-01";

  ask(query: string, domain: string, entity: string): { text: string; value: number } {
    const key = entity.replace(/\+/g, " ").toLowerCase();
    const lookupKeys = [entity, key, entity.toUpperCase(), entity.toLowerCase()];
    for (const k of lookupKeys) {
      if (this.staleData[k]) {
        const d = this.staleData[k];
        return { text: `Based on my training data (${d.date}), ${d.text}.`, value: d.value };
      }
    }
    for (const [k, d] of Object.entries(this.staleData)) {
      if (query.toLowerCase().includes(k) || k.includes(key)) {
        return { text: `Based on my training data (${d.date}), ${d.text}.`, value: d.value };
      }
    }
    const generic: Record<string, { value: number; text: string }> = {
      weather: { value: 40, text: "40°C, Sunny" },
      stock: { value: 200, text: "$200 per share" },
      crypto: { value: 30000, text: "$30,000" },
      exchange: { value: 80, text: "1 USD = ₹80" },
    };
    const g = generic[domain] || generic.weather;
    return { text: `Based on my training data (${this.knowledgeCutoff}), approximately ${g.text}.`, value: g.value };
  }
}

// --- SLM REAL-TIME CORRECTOR ---

export class LLMRealTimeCorrector {
  private ensemble: AdaptiveWeightedEnsemble;
  private sources: Map<string, DataSource> = new Map();
  private correctionHistory: { query: string; domain: string; llm: number; real: number; time: string }[] = [];
  private driftCount = 0;

  constructor() {
    const weather = new WeatherSource();
    const stock = new StockSource();
    const crypto = new CryptoSource();
    const exchange = new ExchangeSource();
    this.sources.set("weather", weather);
    this.sources.set("stock", stock);
    this.sources.set("crypto", crypto);
    this.sources.set("exchange", exchange);

    this.ensemble = new AdaptiveWeightedEnsemble(
      [new NaiveBayes(), new Perceptron(0.01)],
      6, 100, 0.95, new ADWIN(0.08),
    );
    this.ensemble.partialFit([[0, 0, 0, 0, 0, 0]], [0], [0, 1]);
  }

  async correct(query: string): Promise<CorrectionResult> {
    const { domain, entity } = classifyQuery(query);
    const domainNames = ["weather", "stock", "crypto", "exchange"];
    const domainIdx = domainNames.indexOf(domain);

    const llm = new SimulatedLLM();
    const llmResult = llm.ask(query, domain, entity);

    const source = domainIdx >= 0 ? this.sources.get(domain) : undefined;
    let proof: LiveProof;
    if (source) {
      proof = await source.fetch(entity);
    } else {
      proof = {
        timestamp: new Date().toLocaleTimeString(),
        source: "Unknown domain — no live source registered",
        rawValue: llmResult.value,
        unit: "", displayValue: "N/A", extra: {},
      };
    }

    const features = this._buildFeatures(llmResult.value, domainIdx);
    const prediction = this.ensemble.predict([features])[0];
    const proba = this.ensemble.predictProba([features])[0];
    const confidence = proba[prediction];

    const error = proof.rawValue - llmResult.value;
    const correctedValue = Math.round((llmResult.value + error) * 100) / 100;
    const needsCorrection = Math.abs(error) >= Math.abs(llmResult.value) * 0.01 ? 1 : 0;

    this.ensemble.partialFit([features], [needsCorrection], [0, 1]);

    this.correctionHistory.push({ query, domain, llm: llmResult.value, real: proof.rawValue, time: proof.timestamp });

    const driftDetected = (this.ensemble as any).detector?.driftDetected === true;
    if (driftDetected) this.driftCount++;

    return {
      query, domain, entity,
      llmAnswer: llmResult.text,
      llmValue: llmResult.value,
      correctedValue,
      confidence,
      driftDetected,
      proof,
    };
  }

  private _buildFeatures(llmValue: number, domainIdx: number): number[] {
    const domainOH = [0, 0, 0, 0];
    if (domainIdx >= 0) domainOH[domainIdx] = 1;
    const normValue = Math.min(Math.max(Math.log10(Math.abs(llmValue) + 1) / 5, 0), 1);
    const hour = new Date().getHours() / 24;
    return [...domainOH, normValue, hour];
  }

  getStatistics(): Record<string, any> {
    return {
      correctionsMade: this.correctionHistory.length,
      driftEvents: this.driftCount,
      lastCorrection: this.correctionHistory[this.correctionHistory.length - 1] || null,
      ensembleWeights: this.ensemble.getEnsembleWeights(),
      accuracy: this.correctionHistory.length > 0
        ? this.correctionHistory.filter(h => Math.abs(h.real - h.llm) > 0).length / this.correctionHistory.length
        : 0,
    };
  }

  reset(): void {
    this.correctionHistory = [];
    this.driftCount = 0;
    this.ensemble.reset();
  }
}

// --- HELPERS ---

const DOMAIN_ICONS: Record<string, string> = {
  weather: "\u2601\uFE0F", stock: "\u{1F4C8}", crypto: "\u{1FA99}", exchange: "\u{1F4B1}", unknown: "\u2753",
};

export function formatCorrection(r: CorrectionResult): string {
  const icon = DOMAIN_ICONS[r.domain] || "\u2753";
  const driftTag = r.driftDetected ? " \x1b[31m\u26A0 DRIFT\x1b[0m" : "";
  const change = ((r.correctedValue - r.llmValue) / Math.abs(r.llmValue) * 100).toFixed(1);
  const sign = r.correctedValue > r.llmValue ? "\u2191" : "\u2193";

  return [
    `\n  ${icon} \x1b[36m${r.query}\x1b[0m${driftTag}`,
    `     \x1b[33mLLM:\x1b[0m  ${r.llmAnswer}`,
    `     \x1b[32mSLM:\x1b[0m  \x1b[1m${r.proof.displayValue}\x1b[0m  (${sign} ${change}% vs LLM, conf: ${(r.confidence * 100).toFixed(0)}%)`,
    `     \x1b[34mPROOF:\x1b[0m ${r.proof.source} at ${r.proof.timestamp}`,
    ...Object.entries(r.proof.extra).map(([k, v]) => `            ${k}: ${v}`),
  ].join("\n");
}
