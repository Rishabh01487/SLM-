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

export interface CommitCounters {
  total: number;
  large: number;
  small: number;
  totalAdditions: number;
  totalDeletions: number;
  totalFiles: number;
}

export class GitHubTracker {
  private username: string;
  private ensemble: AdaptiveWeightedEnsemble;
  commits: Commit[] = [];
  counters: CommitCounters = { total: 0, large: 0, small: 0, totalAdditions: 0, totalDeletions: 0, totalFiles: 0 };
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
    this.counters.total++;
    const totalChanges = c.additions + c.deletions;
    this.counters.totalAdditions += c.additions;
    this.counters.totalDeletions += c.deletions;
    this.counters.totalFiles += c.files;
    if (totalChanges > 50) this.counters.large++; else this.counters.small++;

    if (this.commits.length < 5) return;

    const features = this._extractFeatures();
    if (!features) return;

    const predicted = this.ensemble.predict([features])[0];
    const proba = this.ensemble.predictProba([features])[0];
    const actualLevel = totalChanges > 50 ? 1 : 0;

    this.ensemble.partialFit([features], [actualLevel], [0, 1]);
    this.predictions.push({ predicted, actual: actualLevel, confidence: proba[predicted], date: c.date.toISOString() });

    if ((this.ensemble as any).detector?.driftDetected) {
      this.driftTimestamps.push(c.date.getTime());
    }
  }

  private _extractFeatures(): number[] | null {
    const recent = this.commits.slice(-20);
    if (recent.length < 5) return null;

    const gap = recent.length > 1
      ? (recent[recent.length - 1].date.getTime() - recent[recent.length - 2].date.getTime()) / 1000
      : 0;
    const avgAdd = recent.reduce((s, c) => s + c.additions, 0) / recent.length;
    const avgDel = recent.reduce((s, c) => s + c.deletions, 0) / recent.length;
    const avgFiles = recent.reduce((s, c) => s + c.files, 0) / recent.length;
    const velocity = recent.length / Math.max(
      (recent[recent.length - 1].date.getTime() - recent[0].date.getTime()) / 3600000, 1,
    );
    const last = recent[recent.length - 1];
    const lastTotal = last.additions + last.deletions;
    const fileRatio = last.files / Math.max(avgFiles, 1);
    const addRatio = last.additions / Math.max(lastTotal, 1);

    return [
      Math.min(gap / 3600, 24) / 24,
      Math.min(avgAdd / 100, 5) / 5,
      Math.min(avgDel / 100, 5) / 5,
      Math.min(avgFiles, 10) / 10,
      Math.min(velocity, 10) / 10,
      Math.min(lastTotal / 100, 5) / 5,
      addRatio,
    ];
  }

  getCounters(): CommitCounters {
    return { ...this.counters };
  }

  getStatistics(): Record<string, any> {
    return {
      username: this.username,
      totalCommits: this.counters.total,
      counters: this.getCounters(),
      driftDetected: this.driftTimestamps.length,
      predictionsMade: this.predictions.length,
      ensembleWeights: this.ensemble.getEnsembleWeights(),
      predictionAccuracy: this.predictions.length > 0
        ? this.predictions.filter(p => p.predicted === p.actual).length / this.predictions.length
        : 0,
    };
  }

  reset(): void {
    this.commits = [];
    this.counters = { total: 0, large: 0, small: 0, totalAdditions: 0, totalDeletions: 0, totalFiles: 0 };
    this.driftTimestamps = [];
    this.predictions = [];
    this.ensemble.reset();
  }
}

export function formatCommitLine(c: Commit): string {
  const ts = c.date.toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
  const total = c.additions + c.deletions;
  const tag = total > 50 ? "\x1b[31mLARGE\x1b[0m" : "\x1b[32msmall\x1b[0m";
  return `  \x1b[36m[${ts}]\x1b[0m ${c.repo.padEnd(22)} +${String(c.additions).padStart(3)}/${String(c.deletions).padStart(3)}  ${tag}  ${c.message.slice(0, 25)}`;
}

export function renderGitHubDashboard(
  counters: CommitCounters,
  line: string,
  stats: Record<string, any>,
): void {
  process.stdout.write("\x1b[8A");
  const drift = stats.driftDetected > 0 ? `  DRIFT! x${stats.driftDetected}` : "";
  console.log(`\x1b[1m\x1b[33m  GITHUB LIVE STREAM\x1b[0m${drift}`);
  console.log(`  ${"=".repeat(56)}`);
  console.log(`${line}`);
  console.log(`  ${"=".repeat(56)}`);
  console.log(
    `  \x1b[36mCommits:\x1b[0m ${counters.total}  ` +
    `\x1b[31mL:${counters.large}\x1b[0m  \x1b[32mS:${counters.small}\x1b[0m  ` +
    `\x1b[33m+${counters.totalAdditions}\x1b[0m/\x1b[31m-${counters.totalDeletions}\x1b[0m  ` +
    `\x1b[35m${counters.totalFiles} files\x1b[0m`,
  );
  const acc = stats.predictionAccuracy;
  console.log(`  Ensemble acc: \x1b[${acc > 0.7 ? 32 : acc > 0.4 ? 33 : 31}m${(acc * 100).toFixed(1)}%\x1b[0m` +
    `  |  Weights: ${stats.ensembleWeights.map((w: number) => w.toFixed(2)).join(" ")}`);
}

export function generateMockCommits(
  username: string,
  nCommits: number,
  repos: string[],
): Commit[] {
  const commits: Commit[] = [];
  let now = Date.now();
  const msgPrefixes = ["fix", "feat", "refactor", "docs", "test", "chore", "perf"];
  const msgSuffixes = [
    "login flow", "api endpoint", "db schema", "ui component",
    "error handling", "cache layer", "auth middleware", "tests",
  ];

  for (let i = 0; i < nCommits; i++) {
    const date = new Date(now - (nCommits - i) * 3600000 * (0.5 + Math.random() * 2));
    const isLarge = i > nCommits * 0.7 ? 0.6 : 0.2;
    const additions = Math.floor(Math.random() < isLarge ? 50 + Math.random() * 200 : 1 + Math.random() * 30);
    const deletions = Math.floor(Math.random() * additions * 0.6);
    const files = Math.max(1, Math.floor(Math.random() * 8));

    commits.push({
      sha: Math.random().toString(16).slice(2, 10),
      message: `${msgPrefixes[i % msgPrefixes.length]}: ${msgSuffixes[i % msgSuffixes.length]}`,
      author: username,
      date,
      additions,
      deletions,
      files,
      repo: repos[i % repos.length],
    });
  }
  return commits;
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
    console.log("[github] API unavailable, using mock data");
    return generateMockCommits(username, 80, [`${username}/repo1`, `${username}/repo2`, `${username}/repo3`]);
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
  let mockMode = false;

  const initial = generateMockCommits(username, 10, [`${username}/app`, `${username}/api`, `${username}/ui`]);
  const sortedInitial = initial.sort((a, b) => a.date.getTime() - b.date.getTime());
  for (const c of sortedInitial) {
    await new Promise(r => setTimeout(r, 100));
    seen.add(c.sha);
    onCommit(c);
  }

  while (pollCount < maxPolls) {
    pollCount++;
    try {
      if (!mockMode) {
        const commits = await fetchRealCommits(username);
        const sorted = commits.sort((a, b) => a.date.getTime() - b.date.getTime());
        for (const c of sorted) {
          if (!seen.has(c.sha)) {
            seen.add(c.sha);
            onCommit(c);
            await new Promise(r => setTimeout(r, 50));
          }
        }
        if (commits.length === 0 && pollCount > 3) {
          console.log("\x1b[33m[github] No real commits — switching to mock stream\x1b[0m");
          mockMode = true;
        }
      }
      if (mockMode) {
        const batch = generateMockCommits(username, 1 + Math.floor(Math.random() * 3), [`${username}/mock-repo`]);
        for (const c of batch) {
          if (!seen.has(c.sha)) {
            seen.add(c.sha);
            onCommit(c);
          }
        }
      }
    } catch {
      if (!mockMode) {
        console.log("\x1b[33m[github] API error — switching to mock stream\x1b[0m");
        mockMode = true;
      } else {
        const mock = generateMockCommits(username, 1, [`${username}/fallback`]);
        for (const c of mock) {
          if (!seen.has(c.sha)) { seen.add(c.sha); onCommit(c); }
        }
      }
    }

    if (pollCount < maxPolls) {
      await new Promise(r => setTimeout(r, intervalMs));
    }
  }
}
