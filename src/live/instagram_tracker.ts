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

export interface RunningCounters {
  saves: number;
  likes: number;
  comments: number;
  follows: number;
  unfollows: number;
  storyViews: number;
  profileVisits: number;
  dms: number;
  total: number;
}

const ACTION_ICONS: Record<ActionType, string> = {
  save: "\u{1F4BE}", like: "\u2764\uFE0F", comment: "\u{1F4AC}", follow: "\u2795",
  unfollow: "\u2796", story_view: "\u{1F441}\uFE0F", profile_visit: "\u{1F464}", dm_sent: "\u2709\uFE0F",
};
const ACTION_COLORS: Record<ActionType, string> = {
  save: "\x1b[33m", like: "\x1b[31m", comment: "\x1b[36m", follow: "\x1b[32m",
  unfollow: "\x1b[31m", story_view: "\x1b[35m", profile_visit: "\x1b[34m", dm_sent: "\x1b[37m",
};
const RESET = "\x1b[0m";

export class InstagramTracker {
  private userId: string;
  private ensemble: AdaptiveWeightedEnsemble;
  actions: InstagramAction[] = [];
  private counters: RunningCounters = { saves: 0, likes: 0, comments: 0, follows: 0, unfollows: 0, storyViews: 0, profileVisits: 0, dms: 0, total: 0 };
  predictions: { predicted: number; actual: number; confidence: number; timestamp: number }[] = [];
  driftTimestamps: number[] = [];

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
    this.counters.total++;
    switch (action.type) {
      case "save": this.counters.saves++; break;
      case "like": this.counters.likes++; break;
      case "comment": this.counters.comments++; break;
      case "follow": this.counters.follows++; break;
      case "unfollow": this.counters.unfollows++; break;
      case "story_view": this.counters.storyViews++; break;
      case "profile_visit": this.counters.profileVisits++; break;
      case "dm_sent": this.counters.dms++; break;
    }

    if (this.actions.length < 5) return;

    const features = this._extractFeatures();
    if (!features) return;

    const recent5 = this.actions.slice(-5);
    const likeCount = recent5.filter(a => a.type === "like").length;
    const saveCount = recent5.filter(a => a.type === "save").length;
    const engagementWeight = likeCount * 1 + saveCount * 2 + recent5.filter(a => a.type === "comment").length * 3;
    const prev5 = this.actions.length > 10 ? this.actions.slice(-10, -5) : recent5;
    const prevEng = prev5.filter(a => a.type === "like").length * 1 + prev5.filter(a => a.type === "save").length * 2 + prev5.filter(a => a.type === "comment").length * 3;
    const actualLevel = engagementWeight > prevEng * 1.2 ? 1 : 0;

    this.ensemble.partialFit([features], [actualLevel], [0, 1]);

    const proba = this.ensemble.predictProba([features])[0];
    const pred = this.ensemble.predict([features])[0];
    this.predictions.push({ predicted: pred, actual: actualLevel, confidence: proba[pred], timestamp: action.timestamp });

    if ((this.ensemble as any).detector?.driftDetected) {
      this.driftTimestamps.push(action.timestamp);
    }
  }

  private _extractFeatures(): number[] | null {
    const recent = this.actions.slice(-20);
    if (recent.length < 5) return null;

    const now = recent[recent.length - 1].timestamp;
    const windowStart = now - 300000;

    const windowActions = recent.filter(a => a.timestamp >= windowStart);
    const likes = windowActions.filter(a => a.type === "like").length;
    const saves = windowActions.filter(a => a.type === "save").length;
    const comments = windowActions.filter(a => a.type === "comment").length;
    const follows = windowActions.filter(a => a.type === "follow").length;
    const stories = windowActions.filter(a => a.type === "story_view").length;
    const others = windowActions.filter(a => ["unfollow", "profile_visit", "dm_sent"].includes(a.type)).length;

    const timeGap = recent.length > 1
      ? (recent[recent.length - 1].timestamp - recent[recent.length - 2].timestamp) / 1000
      : 0;
    const totalRecent = windowActions.length;
    const ratePerMin = totalRecent / Math.max((now - windowStart) / 60000, 1);
    const likeRatio = likes / Math.max(totalRecent, 1);
    const saveRatio = saves / Math.max(totalRecent, 1);
    const followRatio = follows / Math.max(totalRecent, 1);
    const engagementDepth = (saves * 2 + likes * 1 + comments * 3) / Math.max(totalRecent, 1);
    const diversity = [likes > 0, saves > 0, comments > 0, follows > 0, stories > 0].filter(Boolean).length / 5;

    return [
      Math.min(ratePerMin, 20) / 20,
      likeRatio,
      saveRatio,
      followRatio,
      Math.min(engagementDepth, 5) / 5,
      diversity,
    ];
  }

  getCounters(): RunningCounters {
    return { ...this.counters };
  }

  getStatistics(): Record<string, any> {
    return {
      userId: this.userId,
      totalActions: this.counters.total,
      counters: this.getCounters(),
      driftEvents: this.driftTimestamps.length,
      predictionsMade: this.predictions.length,
      lastAction: this.actions.length > 0 ? this.actions[this.actions.length - 1] : null,
      ensembleWeights: this.ensemble.getEnsembleWeights(),
      predictionAccuracy: this.predictions.length > 0
        ? this.predictions.filter(p => p.predicted === p.actual).length / this.predictions.length
        : 0,
    };
  }

  reset(): void {
    this.actions = [];
    this.counters = { saves: 0, likes: 0, comments: 0, follows: 0, unfollows: 0, storyViews: 0, profileVisits: 0, dms: 0, total: 0 };
    this.predictions = [];
    this.driftTimestamps = [];
    this.ensemble.reset();
  }
}

function weightedRandomHour(hour: number): number {
  const weights: Record<number, number> = {
    0: 0.02, 1: 0.01, 2: 0.005, 3: 0.005, 4: 0.01, 5: 0.03,
    6: 0.06, 7: 0.10, 8: 0.15, 9: 0.20, 10: 0.25, 11: 0.28,
    12: 0.25, 13: 0.22, 14: 0.20, 15: 0.22, 16: 0.25, 17: 0.20,
    18: 0.18, 19: 0.22, 20: 0.25, 21: 0.25, 22: 0.18, 23: 0.08,
  };
  return weights[hour] || 0.1;
}

const ACTION_POOL: ActionType[] = [
  "like", "like", "like", "like", "like",
  "story_view", "story_view", "story_view",
  "save", "save",
  "comment",
  "follow",
  "profile_visit",
  "dm_sent",
  "unfollow",
];

const HIGH_ENGAGEMENT_POOL: ActionType[] = [
  "like", "like", "like",
  "save", "save", "save",
  "comment", "comment",
  "follow", "follow",
  "dm_sent",
];

export function generateDayActivity(
  userId: string,
  totalActions: number,
  startHour = 7,
  endHour = 23,
): InstagramAction[] {
  const actions: InstagramAction[] = [];
  const now = Date.now();
  const dayStart = new Date(now);
  dayStart.setHours(startHour, 0, 0, 0);
  const patternShift = 0.55;

  const hourWeights: number[] = [];
  for (let h = startHour; h < endHour; h++) hourWeights.push(weightedRandomHour(h));
  const weightSum = hourWeights.reduce((a, b) => a + b, 0);

  const actionsPerHour: number[] = hourWeights.map(w => Math.round((w / weightSum) * totalActions));
  let assigned = actionsPerHour.reduce((a, b) => a + b, 0);
  let idx = 0;
  while (assigned < totalActions) { actionsPerHour[idx % actionsPerHour.length]++; assigned++; idx++; }

  let actionIndex = 0;
  for (let h = 0; h < actionsPerHour.length; h++) {
    const hourActions = actionsPerHour[h];
    if (hourActions === 0) continue;

    const hourStart = dayStart.getTime() + h * 3600000;
    const isPostShift = h / actionsPerHour.length > patternShift;

    for (let i = 0; i < hourActions; i++) {
      const burstOffset = Math.floor(i / Math.max(Math.ceil(hourActions / 4), 1)) * (3600000 / 4);
      const jitter = Math.random() * (3600000 / Math.max(hourActions, 1));
      const timestamp = Math.floor(hourStart + burstOffset + jitter);

      const type = isPostShift
        ? HIGH_ENGAGEMENT_POOL[Math.floor(Math.random() * HIGH_ENGAGEMENT_POOL.length)]
        : ACTION_POOL[Math.floor(Math.random() * ACTION_POOL.length)];

      actions.push({
        timestamp: Math.min(timestamp, Date.now()),
        type,
        metadata: { session: isPostShift ? "active" : "browsing", index: actionIndex++ },
      });
    }
  }

  actions.sort((a, b) => a.timestamp - b.timestamp);
  return actions;
}

export function formatActionLine(action: InstagramAction): string {
  const ts = new Date(action.timestamp);
  const time = ts.toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
  const icon = ACTION_ICONS[action.type] || "\u2022";
  const color = ACTION_COLORS[action.type] || "";
  const label = action.type.replace(/_/g, " ").padEnd(14);
  return `${color}${icon} ${time}  ${label}${RESET}`;
}

export function renderDashboard(
  counters: RunningCounters,
  line: string,
  stats: Record<string, any>,
): void {
  process.stdout.write("\x1b[8A");
  const drift = stats.driftEvents > 0 ? `  DRIFT! x${stats.driftEvents}` : "";
  console.log(`\x1b[1m\x1b[36m  INSTAGRAM LIVE FEED\x1b[0m${drift}`);
  console.log(`  ${"=".repeat(56)}`);
  console.log(`  ${line}`);
  console.log(`  ${"=".repeat(56)}`);
  console.log(
    `  \x1b[33m\u{1F4BE}${counters.saves}\x1b[0m  \x1b[31m\u2764${counters.likes}\x1b[0m  \x1b[36m\u{1F4AC}${counters.comments}\x1b[0m  ` +
    `\x1b[32m\u2795${counters.follows}\x1b[0m  \x1b[31m\u2796${counters.unfollows}\x1b[0m  ` +
    `\x1b[35m\u{1F441}${counters.storyViews}\x1b[0m  \x1b[34m\u{1F464}${counters.profileVisits}\x1b[0m  ` +
    `\x1b[37m\u2709${counters.dms}\x1b[0m`
  );
  console.log(`  Total: ${counters.total} actions today`);
  const acc = stats.predictionAccuracy;
  console.log(`  Ensemble acc: \x1b[${acc > 0.7 ? 32 : acc > 0.4 ? 33 : 31}m${(acc * 100).toFixed(1)}%\x1b[0m` +
    `  |  Weights: ${stats.ensembleWeights.map((w: number) => w.toFixed(2)).join(" ")}`);
  console.log(`  ${"=".repeat(56)}`);
}

export function printInstagramSetupGuide(): void {
  console.log("\n  \x1b[1m\x1b[33mInstagram API — How to Get a Token\x1b[0m");
  console.log("  " + "=".repeat(56));
  console.log("  \x1b[31mNote: Instagram no longer provides activity-level data\x1b[0m");
  console.log("  \x1b[31m(likes, follows, saves, DMs) via any API.\x1b[0m");
  console.log("  \x1b[31mOnly your own posts can be fetched (via Graph API).\x1b[0m");
  console.log("");
  console.log("  To get real posts from your account, you need:");
  console.log("  \u2022 An Instagram \x1b[33mCreator\x1b[0m or \x1b[33mBusiness\x1b[0m account");
  console.log("  \u2022 A \x1b[36mMeta Developer App\x1b[0m (free, takes 5 min):");
  console.log("");
  console.log("  1. Go to \x1b[36mhttps://developers.facebook.com/\x1b[0m");
  console.log("  2. \x1b[33mCreate App\x1b[0m → choose \x1b[33mBusiness\x1b[0m type");
  console.log("  3. Add \x1b[33mInstagram Graph API\x1b[0m product");
  console.log("  4. Use \x1b[33mGraph API Explorer\x1b[0m tool → generate a token");
  console.log("     with permission: \x1b[32minstagram_business_basic\x1b[0m");
  console.log("  5. Set the token:");
  console.log("");
  console.log("     \x1b[36mset IG_TOKEN=your_token\x1b[0m           (Windows cmd)");
  console.log("     \x1b[36mexport IG_TOKEN=your_token\x1b[0m       (Git Bash)");
  console.log("");
  console.log("  Run: \x1b[32mnpm run live instagram your_id\x1b[0m");
  console.log("  " + "=".repeat(56));
}

export async function fetchRealInstagramActivity(userId: string, token?: string): Promise<InstagramAction[]> {
  const igToken = token || process.env.IG_TOKEN;
  if (!igToken) {
    console.log("\x1b[33m[instagram] No IG_TOKEN found — showing simulated activity (demo mode)\x1b[0m");
    console.log("\x1b[33m            Set IG_TOKEN env var to connect your real Instagram account\x1b[0m");
    return generateDayActivity(userId, 200);
  }

  try {
    const url = `https://graph.instagram.com/v21.0/me/media?fields=id,caption,media_type,media_url,permalink,timestamp,like_count,comments_count&access_token=${igToken}&limit=25`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`API error: ${res.status}`);
    const data = await res.json() as any;
    const items = data.data || [];

    if (items.length === 0) {
      console.log("\x1b[33m[instagram] API returned no posts for this account\x1b[0m");
      console.log("\x1b[33m            Make sure you have a Creator/Business account and granted instagram_business_basic permission\x1b[0m");
      return [];
    }

    const actions: InstagramAction[] = [];
    for (const item of items) {
      const ts = new Date(item.timestamp).getTime();
      actions.push({
        timestamp: ts, type: "save", targetId: item.id,
        metadata: { caption: item.caption?.slice(0, 50), media_type: item.media_type, url: item.permalink },
      });
      if ((item.like_count || 0) > 0) {
        actions.push({ timestamp: ts + 1000, type: "like", targetId: item.id, metadata: { count: item.like_count } });
      }
      if ((item.comments_count || 0) > 0) {
        actions.push({ timestamp: ts + 2000, type: "comment", targetId: item.id, metadata: { count: item.comments_count } });
      }
    }

    actions.sort((a, b) => a.timestamp - b.timestamp);
    console.log(`\x1b[32m[instagram] Fetched ${items.length} real posts from your Instagram account\x1b[0m`);
    return actions;
  } catch (err) {
    console.log(`\x1b[31m[instagram] API error: ${err instanceof Error ? err.message : err}\x1b[0m`);
    console.log("\x1b[33m            Falling back to simulated activity\x1b[0m");
    return generateDayActivity(userId, 200);
  }
}
