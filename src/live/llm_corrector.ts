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

  return { domain: "unknown", entity: "unknown" };
}
