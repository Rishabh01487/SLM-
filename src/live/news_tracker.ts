import { AdaptiveWeightedEnsemble } from "../ensemble";
import { ADWIN } from "../drift";
import { NaiveBayes } from "../classifiers/naive_bayes";
import { Perceptron } from "../classifiers/perceptron";

interface NewsArticle {
  timestamp: number;
  title: string;
  source: string;
  category: string;
  keywords: string[];
  sentiment: number;
  url?: string;
}

interface TopicWindow {
  timestamp: number;
  tech: number;
  business: number;
  politics: number;
  health: number;
  science: number;
  sports: number;
  entertainment: number;
  total: number;
}

export class NewsTracker {
  private apiKey?: string;
  private channel?: string;
  private ensemble: AdaptiveWeightedEnsemble;
  private articles: NewsArticle[] = [];
  private windows: TopicWindow[] = [];
  private predictions: { predicted: number; actual: number; confidence: number; timestamp: number }[] = [];
  private driftTimestamps: number[] = [];
  private windowInterval: number;

  constructor(apiKey?: string, channel?: string, windowIntervalMinutes = 30) {
    this.apiKey = apiKey;
    this.channel = channel;
    this.windowInterval = windowIntervalMinutes * 60 * 1000;
    this.ensemble = new AdaptiveWeightedEnsemble(
      [new NaiveBayes(), new Perceptron(0.01)],
      6, 40, 0.9, new ADWIN(0.1)
    );
    this.ensemble.partialFit([[0, 0, 0, 0, 0, 0, 0]], [0], [0, 1]);
  }

  ingestArticle(article: NewsArticle): void {
    this.articles.push(article);
    this._aggregateWindows();
  }

  private _aggregateWindows(): void {
    if (this.articles.length < 1) return;

    const lastTs = this.articles[this.articles.length - 1].timestamp;
    const cutoff = lastTs - this.windowInterval;

    const recent = this.articles.filter(a => a.timestamp >= cutoff);
    const cats: Record<string, number> = {};
    for (const a of recent) cats[a.category] = (cats[a.category] || 0) + 1;

    const w: TopicWindow = {
      timestamp: lastTs,
      tech: cats["technology"] || 0,
      business: cats["business"] || 0,
      politics: cats["politics"] || 0,
      health: cats["health"] || 0,
      science: cats["science"] || 0,
      sports: cats["sports"] || 0,
      entertainment: cats["entertainment"] || 0,
      total: recent.length,
    };

    if (this.windows.length > 0 && lastTs - this.windows[this.windows.length - 1].timestamp < this.windowInterval / 2) {
      this.windows[this.windows.length - 1] = w;
    } else {
      this.windows.push(w);
    }

    if (this.windows.length < 3) return;

    const features = this._extractFeatures();
    if (!features) return;

    const prevTotal = this.windows.length > 1 ? this.windows[this.windows.length - 2].total : 0;
    const actualLevel = w.total > prevTotal * 1.1 ? 1 : 0;

    this.ensemble.partialFit([features], [actualLevel], [0, 1]);

    const proba = this.ensemble.predictProba([features])[0];
    const pred = this.ensemble.predict([features])[0];
    this.predictions.push({ predicted: pred, actual: actualLevel, confidence: proba[pred], timestamp: lastTs });

    if ((this.ensemble as any).detector?.driftDetected) {
      this.driftTimestamps.push(lastTs);
    }
  }

  private _extractFeatures(): number[] | null {
    if (this.windows.length < 3) return null;
    const w = this.windows;
    const cur = w[w.length - 1];
    const prev = w[w.length - 2];

    const totalArticles = cur.total;
    const techRatio = cur.tech / Math.max(totalArticles, 1);
    const businessRatio = cur.business / Math.max(totalArticles, 1);
    const healthRatio = cur.health / Math.max(totalArticles, 1);
    const scienceRatio = cur.science / Math.max(totalArticles, 1);
    const articleVelocity = cur.total / Math.max(prev.total, 1);
    const topicDiversity = [cur.tech > 0 ? 1 : 0, cur.business > 0 ? 1 : 0, cur.politics > 0 ? 1 : 0, cur.health > 0 ? 1 : 0, cur.science > 0 ? 1 : 0].reduce((s, v) => s + v, 0) / 5;

    return [
      Math.min(articleVelocity, 5),
      techRatio * 5,
      businessRatio * 5,
      healthRatio * 5,
      scienceRatio * 5,
      topicDiversity * 5,
      cur.total / 10,
    ];
  }

  getLatestArticle(): NewsArticle | null {
    return this.articles.length > 0 ? this.articles[this.articles.length - 1] : null;
  }

  getTopCategory(): string {
    if (this.windows.length === 0) return "none";
    const w = this.windows[this.windows.length - 1];
    const entries: [string, number][] = [
      ["technology", w.tech], ["business", w.business], ["politics", w.politics],
      ["health", w.health], ["science", w.science], ["sports", w.sports], ["entertainment", w.entertainment],
    ];
    return entries.reduce((a, b) => a[1] > b[1] ? a : b)[0];
  }

  getStatistics(): Record<string, any> {
    return {
      totalArticles: this.articles.length,
      windowsProcessed: this.windows.length,
      predictionsMade: this.predictions.length,
      driftEvents: this.driftTimestamps.length,
      topCategory: this.getTopCategory(),
      lastWindow: this.windows[this.windows.length - 1] || null,
      ensembleWeights: this.ensemble.getEnsembleWeights(),
      predictionAccuracy: this._calcAccuracy(),
    };
  }

  private _calcAccuracy(): number {
    if (this.predictions.length < 2) return 0;
    const correct = this.predictions.filter(p => p.predicted === p.actual).length;
    return correct / this.predictions.length;
  }

  reset(): void {
    this.articles = [];
    this.windows = [];
    this.predictions = [];
    this.driftTimestamps = [];
    this.ensemble.reset();
  }
}

export function generateMockArticles(nArticles: number, timeSpanMinutes: number, channel?: string): NewsArticle[] {
  const articles: NewsArticle[] = [];
  const categories = ["technology", "technology", "business", "politics", "health", "science", "sports", "entertainment"];
  const sources = ["TechCrunch", "Reuters", "BBC", "CNN", "Nature", "ESPN", "Bloomberg", "The Guardian"];
  const topicKeywords: Record<string, string[]> = {
    technology: ["AI", "cloud", "startup", "cyber", "blockchain", "quantum"],
    business: ["market", "IPO", "merger", "earnings", "trade", "inflation"],
    politics: ["election", "policy", "senate", "vote", "budget", "treaty"],
    health: ["vaccine", "study", "drug", "clinical", "mental health", "pandemic"],
    science: ["space", "climate", "particle", "genome", "telescope", "evolution"],
    sports: ["championship", "playoffs", "transfer", "Olympics", "record", "draft"],
    entertainment: ["box office", "streaming", "album", "awards", "cast", "premiere"],
  };

  const baseTime = Date.now() - timeSpanMinutes * 60 * 1000;

  for (let i = 0; i < nArticles; i++) {
    const progress = i / nArticles;
    let category: string;
    if (progress > 0.65) {
      const shifted = ["politics", "politics", "politics", "health", "business", "technology"];
      category = shifted[Math.floor(Math.random() * shifted.length)];
    } else {
      category = categories[Math.floor(Math.random() * categories.length)];
    }

    const keywords = topicKeywords[category] || ["general"];
    const kw = [keywords[Math.floor(Math.random() * keywords.length)]];
    if (Math.random() > 0.5) kw.push(keywords[Math.floor(Math.random() * keywords.length)]);

    const timestamp = baseTime + (i / nArticles) * timeSpanMinutes * 60 * 1000;
    const source = channel || sources[Math.floor(Math.random() * sources.length)];

    articles.push({
      timestamp: Math.floor(timestamp),
      title: `${category.charAt(0).toUpperCase() + category.slice(1)} update: ${kw[0]} ${Math.random() > 0.5 ? "news" : "report"} #${i}`,
      source,
      category,
      keywords: kw,
      sentiment: -1 + Math.random() * 2,
    });
  }

  if (channel) return articles.filter(a => a.source.toLowerCase() === channel.toLowerCase()).slice(0, nArticles);
  return articles;
}

export async function fetchRealNews(channel?: string, apiKey?: string): Promise<NewsArticle[]> {
  const key = apiKey || process.env.NEWS_API_KEY;
  try {
    const cat = channel && ["technology", "business", "politics", "health", "science", "sports", "entertainment"].includes(channel.toLowerCase())
      ? channel.toLowerCase()
      : "technology";
    const sourceParam = channel && !["technology", "business", "politics", "health", "science", "sports", "entertainment"].includes(channel.toLowerCase())
      ? channel.toLowerCase()
      : undefined;

    let url: string;
    if (key) {
      if (sourceParam) {
        url = `https://newsapi.org/v2/top-headlines?sources=${sourceParam}&pageSize=100&apiKey=${key}`;
      } else {
        url = `https://newsapi.org/v2/top-headlines?category=${cat}&pageSize=100&apiKey=${key}`;
      }
    } else {
      url = `https://gnews.io/api/v4/top-headlines?category=general&lang=en&max=100${key ? `&token=${key}` : ""}`;
    }
    const res = await fetch(url);
    if (!res.ok) throw new Error("News API unavailable");
    const data = await res.json() as any;
    const items = data.articles || data.data || [];

    let articles = items.map((item: any) => ({
      timestamp: new Date(item.publishedAt || item.published_at || Date.now()).getTime(),
      title: item.title || "Untitled",
      source: item.source?.name || item.source?.title || "Unknown",
      category: item.category || cat || "general",
      keywords: (item.keywords || item.title?.split(" ")?.slice(0, 3) || []).map((k: string) => k.toLowerCase()),
      sentiment: 0,
      url: item.url,
    }));

    if (channel && !sourceParam) {
      const ch = channel.toLowerCase();
      articles = articles.filter(a => a.source.toLowerCase().includes(ch));
    }

    return articles;
  } catch {
    console.log(`[news] API unavailable, using simulated data for${channel ? " " + channel : " general"}`);
    return generateMockArticles(80, 120, channel);
  }
}
