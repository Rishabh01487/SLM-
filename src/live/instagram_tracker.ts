import { AdaptiveWeightedEnsemble } from "../ensemble";
import { ADWIN } from "../drift";
import { NaiveBayes } from "../classifiers/naive_bayes";
import { Perceptron } from "../classifiers/perceptron";

export type ActionType = "save" | "like" | "comment" | "follow" | "unfollow" | "story_view" | "profile_visit" | "dm_sent";

export interface InstagramAction {
  timestamp: number;
  type: ActionType;
  targetId?: string;
  metadata?: Record<string, any>;
}

export class InstagramTracker {
  private userId: string;
  private ensemble: AdaptiveWeightedEnsemble;
  actions: InstagramAction[] = [];
  driftTimestamps: number[] = [];
  predictions: { predicted: number; actual: number; confidence: number; timestamp: number }[] = [];

  constructor(userId = "self") {
    this.userId = userId;
    this.ensemble = new AdaptiveWeightedEnsemble(
      [new NaiveBayes(), new Perceptron(0.01)],
      6, 100, 0.95, new ADWIN(0.08),
    );
    this.ensemble.partialFit([[0, 0, 0, 0, 0, 0]], [0], [0, 1]);
  }

  ingestAction(action: InstagramAction): void {
    this.actions.push(action);
    // TODO: full prediction
  }

  getStatistics(): Record<string, any> {
    return {
      userId: this.userId,
      totalActions: this.actions.length,
      driftEvents: this.driftTimestamps.length,
      predictionsMade: this.predictions.length,
    };
  }

  reset(): void {
    this.actions = [];
    this.predictions = [];
    this.driftTimestamps = [];
    this.ensemble.reset();
  }
}
