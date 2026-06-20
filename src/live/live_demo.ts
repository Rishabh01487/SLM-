import { StockMonitor, fetchRealStockData } from "./stock_monitor";
import { GitHubTracker, formatCommitLine, renderGitHubDashboard, streamLiveCommits, Commit } from "./github_tracker";
import { InstagramTracker, formatActionLine, renderDashboard, generateDayActivity, printInstagramSetupGuide, InstagramAction, RunningCounters } from "./instagram_tracker";
import { MockMateTracker, fetchRealSessions } from "./mockmate_tracker";
import { NewsTracker, fetchRealNews } from "./news_tracker";
import { LLMRealTimeCorrector, formatCorrection } from "./llm_corrector";

async function demoStockLive(symbol: string): Promise<void> {
  console.log("\n" + "=".repeat(60));
  console.log("  STOCK PRICE MONITOR");
  console.log("=".repeat(60));

  const monitor = new StockMonitor(symbol);
  console.log(`\n  Fetching ${symbol} price data...`);
  const prices = await fetchRealStockData(symbol);
  console.log(`  Loaded ${prices.length} price points\n`);

  for (const p of prices) monitor.ingest(p);

  const stats = monitor.getStatistics();
  const pred = monitor.getLatestPrediction();
  console.log(`  Current Price: $${stats.currentPrice.toFixed(2)}`);
  console.log(`  Accuracy: ${(stats.predictionAccuracy * 100).toFixed(1)}%  |  Drifts: ${stats.driftEvents}`);
  console.log(`  Weights: ${stats.ensembleWeights.map((w: number) => w.toFixed(3)).join(", ")}`);
  if (pred) {
    const dir = pred.direction === 1 ? "\u2191 UP" : "\u2193 DOWN";
    console.log(`  Next: ${dir}  (conf: ${(pred.confidence * 100).toFixed(1)}%)`);
  }
}

async function demoGitHubLive(username: string): Promise<void> {
  const tracker = new GitHubTracker(username);
  console.log("\n" + "=".repeat(60));
  console.log("  GITHUB LIVE STREAM  (Ctrl+C to stop early)");
  console.log("=".repeat(60));

  for (let i = 0; i < 8; i++) console.log("");

  return new Promise<void>((resolve) => {
    streamLiveCommits(username, (commit: Commit) => {
      tracker.ingestCommit(commit);
      const line = formatCommitLine(commit);
      const stats = tracker.getStatistics();
      renderGitHubDashboard(tracker.counters, line, stats);
    }, 4000, 25).then(() => {
      process.stdout.write("\x1b[8B");
      const s = tracker.getStatistics();
      console.log(`\n  Final: ${s.totalCommits} commits, ${(s.predictionAccuracy * 100).toFixed(1)}% acc, ${s.driftDetected} drifts`);
      resolve();
    });
  });
}

async function demoInstagramLive(userId: string): Promise<void> {
  const tracker = new InstagramTracker(userId);
  const hasToken = !!process.env.IG_TOKEN;

  console.log("\n" + "=".repeat(60));
  console.log("  INSTAGRAM ACTIVITY" + (hasToken ? " \x1b[32m(LIVE MODE)\x1b[0m" : " \x1b[33m(DEMO MODE)\x1b[0m"));
  console.log("=".repeat(60));

  const totalActions = 200;
  console.log(`\n  \x1b[33mSimulating ${totalActions} actions across a full day...\x1b[0m\n`);
  const actions = generateDayActivity(userId, totalActions, 7, 23);
  printInstagramSetupGuide();

  for (let i = 0; i < 8; i++) console.log("");

  for (let i = 0; i < actions.length; i++) {
    const action = actions[i];
    tracker.ingestAction(action);
    const line = formatActionLine(action);
    const stats = tracker.getStatistics();
    renderDashboard(tracker.getCounters(), line, stats);
    await new Promise(r => setTimeout(r, 150 + Math.random() * 250));
  }

  process.stdout.write("\x1b[8B");
  const stats = tracker.getStatistics();
  console.log(`\n  Final: ${stats.totalActions} actions, ${(stats.predictionAccuracy * 100).toFixed(1)}% acc, ${stats.driftEvents} drifts`);
}

async function demoMockMateLive(): Promise<void> {
  console.log("\n" + "=".repeat(60));
  console.log("  MOCKMATE INTERVIEW TRACKER");
  console.log("=".repeat(60));

  const tracker = new MockMateTracker({ baseUrl: "https://api.mockmate.ai/v1" });
  console.log(`\n  Processing interview sessions...\n`);

  const sessions = await fetchRealSessions(tracker["config"]);
  for (const s of sessions) {
    tracker.ingestSession(s);
    const icon = s.passed ? "\u2705" : "\u274C";
    console.log(`  ${icon} ${s.candidateName.padEnd(10)}  score: ${Math.round(s.avgScore)}  role: ${s.role}`);
  }

  const stats = tracker.getStatistics();
  console.log(`\n  Final: ${stats.totalSessions} sessions, ${(stats.passRate * 100).toFixed(0)}% pass rate`);
  console.log(`  Accuracy: ${(stats.predictionAccuracy * 100).toFixed(1)}%  |  Drifts: ${stats.driftEvents}`);
}

async function demoLLMCorrector(): Promise<void> {
  console.log("\n" + "=".repeat(60));
  console.log("  LLM REAL-TIME CORRECTOR");
  console.log("=".repeat(60));

  const corrector = new LLMRealTimeCorrector();
  const queries = [
    "What's the weather in Greater Noida?",
    "What is Tesla stock price right now?",
    "What's the current Bitcoin price?",
    "Exchange rate USD to INR?",
    "What's the weather in London?",
    "How much is NVIDIA stock trading at?",
  ];

  let prevDomain = "";
  for (const query of queries) {
    const result = await corrector.correct(query);
    if (result.domain !== prevDomain) {
      const labels: Record<string, string> = { weather: "WEATHER", stock: "STOCKS", crypto: "CRYPTO", exchange: "EXCHANGE RATES" };
      console.log(`\n  \x1b[1m── ${labels[result.domain] || result.domain} ──\x1b[0m`);
      prevDomain = result.domain;
    }
    console.log(formatCorrection(result));
    await sleep(1000);
  }

  const stats = corrector.getStatistics();
  console.log(`\n  Summary: ${stats.correctionsMade} corrections, ${stats.driftEvents} drift events`);
}

async function demoNewsLive(channel?: string): Promise<void> {
  console.log("\n" + "=".repeat(60));
  console.log("  NEWS FEED TRACKER" + (channel ? ` — source: ${channel}` : ""));
  console.log("=".repeat(60));

  const apiKey = process.env.NEWS_API_KEY;
  const tracker = new NewsTracker(apiKey, channel);
  console.log(`\n  Fetching articles${channel ? ` from ${channel}` : ""}...\n`);

  const articles = await fetchRealNews(channel, apiKey);
  for (const a of articles) tracker.ingestArticle(a);

  const stats = tracker.getStatistics();
  console.log(`  Articles: ${stats.totalArticles}`);
  console.log(`  Top Category: ${stats.topCategory}`);
  console.log(`  Accuracy: ${(stats.predictionAccuracy * 100).toFixed(1)}%  |  Drifts: ${stats.driftEvents}`);
}

function sleep(ms: number): Promise<void> {
  return new Promise(r => setTimeout(r, ms));
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);

  console.log("=".repeat(60));
  console.log("  SLM LIVE INTEGRATIONS — ADAPTIVE ENSEMBLE");
  console.log("=".repeat(60));
  console.log("\n  Run with mode:");
  console.log("    npm run live stock [symbol]");
  console.log("    npm run live github [username]");
  console.log("    npm run live instagram [userid]");
  console.log("    npm run live news [channel]");
  console.log("    npm run live mockmate");
  console.log("    npm run live llm\n");

  await demoStockLive("AAPL");
  await sleep(500);
  await demoGitHubLive("octocat");
  await sleep(500);
  await demoInstagramLive("self");
  await sleep(500);
  await demoMockMateLive();
  await sleep(500);
  await demoNewsLive();
  await sleep(500);
  await demoLLMCorrector();
}

main().catch(console.error);
