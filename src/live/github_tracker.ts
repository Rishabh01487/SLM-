import { BaseClassifier } from "../base";
import { AdaptiveWeightedEnsemble } from "../ensemble";
import { ADWIN } from "../drift";
import { NaiveBayes } from "../classifiers/naive_bayes";
import { Perceptron } from "../classifiers/perceptron";

export interface Commit {
  sha: string;
  message: string;
  author: string;
  date: Date;
  additions: number;
  deletions: number;
  files: number;
  repo: string;
}

export class GitHubTracker {
  private username: string;
  private ensemble: AdaptiveWeightedEnsemble;
  commits: Commit[] = [];
  driftTimestamps: number[] = [];
  predictions: { predicted: number; actual: number; confidence: number; date: string }[] = [];

  constructor(username = "octocat") {
    this.username = username;
    this.ensemble = new AdaptiveWeightedEnsemble(
      [new NaiveBayes(), new Perceptron(0.01)],
      6, 50, 0.9, new ADWIN(0.1),
    );
    this.ensemble.partialFit([[0, 0, 0, 0, 0, 0, 0]], [0], [0, 1]);
  }

  ingestCommit(c: Commit): void {
    this.commits.push(c);
    // TODO: full prediction logic
  }

  getStatistics(): Record<string, any> {
    return {
      username: this.username,
      totalCommits: this.commits.length,
      driftDetected: this.driftTimestamps.length,
      predictionsMade: this.predictions.length,
    };
  }

  reset(): void {
    this.commits = [];
    this.driftTimestamps = [];
    this.predictions = [];
    this.ensemble.reset();
  }
}

export async function fetchRealCommits(username: string): Promise<Commit[]> {
  try {
    const url = `https://api.github.com/users/${username}/events?per_page=100`;
    const res = await fetch(url, { headers: { "User-Agent": "SLM-Tracker/1.0" } });
    const events = await res.json() as any[];
    if (!Array.isArray(events)) throw new Error("Invalid response");
    const commits: Commit[] = [];
    for (const ev of events) {
      if (ev.type !== "PushEvent") continue;
      for (const payload of ev.payload?.commits ?? []) {
        commits.push({
          sha: payload.sha ?? "",
          message: payload.message ?? "",
          author: ev.actor?.login ?? username,
          date: new Date(ev.created_at),
          additions: 0,
          deletions: 0,
          files: 0,
          repo: ev.repo?.name ?? "",
        });
      }
    }
    return commits;
  } catch {
    return [];
  }
}

export async function streamLiveCommits(
  username: string,
  onCommit: (commit: Commit) => void,
  intervalMs = 5000,
  maxPolls = 50,
): Promise<void> {
  const seen = new Set<string>();
  let pollCount = 0;
  while (pollCount < maxPolls) {
    pollCount++;
    const commits = await fetchRealCommits(username);
    for (const c of commits.sort((a, b) => a.date.getTime() - b.date.getTime())) {
      if (!seen.has(c.sha)) { seen.add(c.sha); onCommit(c); }
    }
    if (pollCount < maxPolls) await new Promise(r => setTimeout(r, intervalMs));
  }
}
