import { AdaptiveWeightedEnsemble } from "../ensemble";
import { ADWIN } from "../drift";
import { NaiveBayes } from "../classifiers/naive_bayes";
import { Perceptron } from "../classifiers/perceptron";

interface InterviewSession {
  timestamp: number;
  candidateId: string;
  candidateName: string;
  role: string;
  skills: string[];
  avgScore: number;
  communicationScore: number;
  technicalScore: number;
  problemSolvingScore: number;
  duration: number;
  passed: boolean;
  notes?: string;
}

interface PlatformConfig {
  baseUrl: string;
  apiKey?: string;
}

export class MockMateTracker {
  private config: PlatformConfig;
  private ensemble: AdaptiveWeightedEnsemble;
  private sessions: InterviewSession[] = [];
  private predictions: {
    predicted: number; actual: number; confidence: number; candidateId: string; timestamp: number;
  }[] = [];
  private driftTimestamps: number[] = [];

  constructor(config: Partial<PlatformConfig> = {}) {
    this.config = {
      baseUrl: config.baseUrl || "https://api.mockmate.ai/v1",
      apiKey: config.apiKey,
    };
    this.ensemble = new AdaptiveWeightedEnsemble(
      [new NaiveBayes(), new Perceptron(0.01)],
      6, 40, 0.9, new ADWIN(0.08)
    );
    this.ensemble.partialFit([[0, 0, 0, 0, 0]], [0], [0, 1]);
  }

  ingestSession(session: InterviewSession): void {
    this.sessions.push(session);
    if (this.sessions.length < 5) return;

    const features = this._extractFeatures();
    if (!features) return;

    const pred = this.ensemble.predict([features])[0];
    const proba = this.ensemble.predictProba([features])[0];
    const actual = session.passed ? 1 : 0;

    this.ensemble.partialFit([features], [actual], [0, 1]);

    this.predictions.push({
      predicted: pred,
      actual,
      confidence: proba[pred],
      candidateId: session.candidateId,
      timestamp: session.timestamp,
    });

    if ((this.ensemble as any).detector?.driftDetected) {
      this.driftTimestamps.push(session.timestamp);
    }
  }

  private _extractFeatures(): number[] | null {
    if (this.sessions.length < 5) return null;
    const recent = this.sessions.slice(-15);

    const scoreAvg = recent.reduce((s, ss) => s + ss.avgScore, 0) / recent.length;
    const commAvg = recent.reduce((s, ss) => s + ss.communicationScore, 0) / recent.length;
    const techAvg = recent.reduce((s, ss) => s + ss.technicalScore, 0) / recent.length;
    const probAvg = recent.reduce((s, ss) => s + ss.problemSolvingScore, 0) / recent.length;
    const durAvg = recent.reduce((s, ss) => s + ss.duration, 0) / recent.length;

    const last = recent[recent.length - 1];
    const passRate = recent.filter(s => s.passed).length / recent.length;
    const scoreTrend = (last.avgScore - recent[0].avgScore) / Math.max(recent[0].avgScore, 1);
    const durRatio = last.duration / Math.max(durAvg, 1);
    const techVsComm = last.technicalScore - last.communicationScore;
    const sessionGap = recent.length > 1
      ? (last.timestamp - recent[recent.length - 2].timestamp) / 3600000
      : 0;

    return [
      (last.avgScore - scoreAvg) / 10,
      passRate,
      Math.min(scoreTrend, 3),
      Math.min(durRatio, 3),
      techVsComm / 10,
    ];
  }

  getLatestSession(): InterviewSession | null {
    return this.sessions.length > 0 ? this.sessions[this.sessions.length - 1] : null;
  }

  getStatistics(): Record<string, any> {
    return {
      platform: this.config.baseUrl,
      totalSessions: this.sessions.length,
      predictionsMade: this.predictions.length,
      driftEvents: this.driftTimestamps.length,
      passRate: this.sessions.length > 0
        ? this.sessions.filter(s => s.passed).length / this.sessions.length
        : 0,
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
    this.sessions = [];
    this.predictions = [];
    this.driftTimestamps = [];
    this.ensemble.reset();
  }
}

export function generateMockSessions(nSessions: number): InterviewSession[] {
  const sessions: InterviewSession[] = [];
  const roles = ["Software Engineer", "Frontend Developer", "Backend Engineer", "Data Scientist", "DevOps"];
  const skillSets: Record<string, string[]> = {
    "Software Engineer": ["JavaScript", "Python", "System Design", "Algorithms"],
    "Frontend Developer": ["React", "CSS", "TypeScript", "Accessibility"],
    "Backend Engineer": ["Node.js", "PostgreSQL", "API Design", "Docker"],
    "Data Scientist": ["Python", "ML", "Statistics", "SQL"],
    "DevOps": ["Kubernetes", "CI/CD", "Terraform", "AWS"],
  };
  const names = ["Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace", "Hank"];

  let baseTime = Date.now() - nSessions * 3600000 * 12;

  for (let i = 0; i < nSessions; i++) {
    const role = roles[i % roles.length];
    const progress = i / nSessions;
    const difficultyShift = progress > 0.6;

    const baseScore = difficultyShift
      ? 50 + Math.random() * 25
      : 60 + Math.random() * 35;
    const technical = Math.max(0, Math.min(100, baseScore + (Math.random() - 0.5) * 20));
    const communication = Math.max(0, Math.min(100, 65 + (Math.random() - 0.5) * 30));
    const problemSolving = Math.max(0, Math.min(100, baseScore - 5 + (Math.random() - 0.5) * 20));
    const avgScore = (technical + communication + problemSolving) / 3;
    const passed = avgScore >= 65;

    sessions.push({
      timestamp: baseTime,
      candidateId: `cand_${(i % names.length) + 1}`,
      candidateName: names[i % names.length],
      role,
      skills: skillSets[role] || ["General"],
      avgScore: Math.round(avgScore * 10) / 10,
      communicationScore: Math.round(communication * 10) / 10,
      technicalScore: Math.round(technical * 10) / 10,
      problemSolvingScore: Math.round(problemSolving * 10) / 10,
      duration: Math.round(30 + Math.random() * 60),
      passed,
    });

    baseTime += 3600000 * (4 + Math.random() * 16);
  }

  return sessions;
}

export async function fetchRealSessions(config: PlatformConfig): Promise<InterviewSession[]> {
  try {
    const url = `${config.baseUrl}/interviews?limit=50`;
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (config.apiKey) headers["Authorization"] = `Bearer ${config.apiKey}`;
    const res = await fetch(url, { headers });
    if (!res.ok) throw new Error("MockMate API unavailable");
    const data = await res.json() as any[];
    return data.map((item: any) => ({
      timestamp: new Date(item.created_at || item.date).getTime(),
      candidateId: item.candidate_id || "",
      candidateName: item.candidate_name || "Unknown",
      role: item.role || "General",
      skills: item.skills || [],
      avgScore: item.avg_score ?? item.score ?? 0,
      communicationScore: item.communication_score ?? 0,
      technicalScore: item.technical_score ?? 0,
      problemSolvingScore: item.problem_solving_score ?? 0,
      duration: item.duration_minutes ?? 0,
      passed: item.passed ?? false,
    }));
  } catch {
    console.log("[mockmate] API unavailable, using simulated data");
    return generateMockSessions(40);
  }
}
