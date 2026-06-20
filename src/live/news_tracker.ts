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

export class NewsTracker {
  private apiKey?: string;
  private channel?: string;
  private ensemble: AdaptiveWeightedEnsemble;
  private articles: NewsArticle[] = [];
  private driftTimestamps: number[] = [];

  constructor(apiKey?: string, channel?: string) {
    this.apiKey = apiKey;
    this.channel = channel;
    this.ensemble = new AdaptiveWeightedEnsemble(
      [new NaiveBayes(), new Perceptron(0.01)], 6, 40, 0.9, new ADWIN(0.1)
    );
    this.ensemble.partialFit([[0, 0, 0, 0, 0, 0, 0]], [0], [0, 1]);
  }

  ingestArticle(article: NewsArticle): void {
    this.articles.push(article);
  }

  getStatistics(): Record<string, any> {
    return { totalArticles: this.articles.length, driftEvents: this.driftTimestamps.length };
  }

  reset(): void {
    this.articles = [];
    this.driftTimestamps = [];
    this.ensemble.reset();
  }
}

export function generateMockArticles(nArticles: number, timeSpanMinutes: number, channel?: string): NewsArticle[] {
  const articles: NewsArticle[] = [];
  const categories = ["technology", "technology", "business", "politics", "health", "science", "sports", "entertainment"];
  const sources = ["TechCrunch", "Reuters", "BBC", "CNN", "Nature", "ESPN", "Bloomberg", "The Guardian"];
  const baseTime = Date.now() - timeSpanMinutes * 60 * 1000;
  for (let i = 0; i < nArticles; i++) {
    const category = categories[Math.floor(Math.random() * categories.length)];
    articles.push({
      timestamp: Math.floor(baseTime + (i / nArticles) * timeSpanMinutes * 60 * 1000),
      title: `${category} update #${i}`,
      source: channel || sources[Math.floor(Math.random() * sources.length)],
      category,
      keywords: [],
      sentiment: -1 + Math.random() * 2,
    });
  }
  if (channel) return articles.filter(a => a.source.toLowerCase() === channel.toLowerCase()).slice(0, nArticles);
  return articles;
}

export async function fetchRealNews(channel?: string, apiKey?: string): Promise<NewsArticle[]> {
  const key = apiKey || process.env.NEWS_API_KEY;
  try {
    const cat = channel || "technology";
    const url = key
      ? `https://newsapi.org/v2/top-headlines?category=${cat}&pageSize=100&apiKey=${key}`
      : `https://gnews.io/api/v4/top-headlines?category=general&lang=en&max=100${key ? `&token=${key}` : ""}`;
    const res = await fetch(url);
    if (!res.ok) throw new Error("News API unavailable");
    const data = await res.json() as any;
    const items = data.articles || data.data || [];
    return items.map((item: any) => ({
      timestamp: new Date(item.publishedAt || item.published_at || Date.now()).getTime(),
      title: item.title || "Untitled",
      source: item.source?.name || item.source?.title || "Unknown",
      category: item.category || cat || "general",
      keywords: [],
      sentiment: 0,
      url: item.url,
    }));
  } catch {
    console.log(`[news] API unavailable, using simulated data`);
    return generateMockArticles(80, 120, channel);
  }
}
