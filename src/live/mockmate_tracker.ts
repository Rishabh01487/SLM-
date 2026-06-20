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
  private driftTimestamps: number[] = [];

  constructor(config: Partial<PlatformConfig> = {}) {
    this.config = { baseUrl: config.baseUrl || "https://api.mockmate.ai/v1", apiKey: config.apiKey };
    this.ensemble = new AdaptiveWeightedEnsemble(
      [new NaiveBayes(), new Perceptron(0.01)], 6, 40, 0.9, new ADWIN(0.08)
    );
    this.ensemble.partialFit([[0, 0, 0, 0, 0]], [0], [0, 1]);
  }

  ingestSession(session: InterviewSession): void {
    this.sessions.push(session);
    // TODO: full prediction
  }

  getStatistics(): Record<string, any> {
    return { totalSessions: this.sessions.length, driftEvents: this.driftTimestamps.length };
  }

  reset(): void {
    this.sessions = [];
    this.driftTimestamps = [];
    this.ensemble.reset();
  }
}

export function generateMockSessions(nSessions: number): InterviewSession[] {
  const sessions: InterviewSession[] = [];
  const roles = ["Software Engineer", "Frontend Developer", "Backend Engineer", "Data Scientist", "DevOps"];
  const names = ["Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace", "Hank"];
  let baseTime = Date.now() - nSessions * 3600000 * 12;
  for (let i = 0; i < nSessions; i++) {
    const baseScore = 60 + Math.random() * 35;
    sessions.push({
      timestamp: baseTime,
      candidateId: `cand_${(i % names.length) + 1}`,
      candidateName: names[i % names.length],
      role: roles[i % roles.length],
      skills: [],
      avgScore: Math.round(baseScore * 10) / 10,
      communicationScore: 0,
      technicalScore: 0,
      problemSolvingScore: 0,
      duration: Math.round(30 + Math.random() * 60),
      passed: baseScore >= 65,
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
