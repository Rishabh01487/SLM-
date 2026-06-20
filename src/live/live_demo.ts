import { StockMonitor, simulatePriceStream, fetchRealStockData } from "./stock_monitor";
import {
  GitHubTracker, formatCommitLine, renderGitHubDashboard, streamLiveCommits, Commit,
} from "./github_tracker";
import {
  InstagramTracker, formatActionLine, renderDashboard, generateDayActivity,
  fetchRealInstagramActivity, printInstagramSetupGuide,
  InstagramAction, RunningCounters,
} from "./instagram_tracker";
import { MockMateTracker, generateMockSessions, fetchRealSessions } from "./mockmate_tracker";
import { NewsTracker, generateMockArticles, fetchRealNews } from "./news_tracker";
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
    streamLiveCommits(
      username,
      (commit: Commit) => {
        tracker.ingestCommit(commit);
        const line = formatCommitLine(commit);
        const stats = tracker.getStatistics();
        renderGitHubDashboard(tracker.counters, line, stats);
      },
      4000,
      25,
    ).then(() => {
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

  let actions: InstagramAction[];

  if (hasToken) {
    console.log(`\n  IG_TOKEN found — fetching your real Instagram data...`);
    actions = await fetchRealInstagramActivity(userId);
    if (actions.length > 0) {
      console.log(`  \x1b[32mLoaded ${actions.length} real actions from your Instagram account\x1b[0m\n`);
    } else {
      console.log(`  \x1b[33mAPI returned no posts\x1b[0m`);
      return;
    }
  } else {
    console.log(`\n  \x1b[33mNo IG_TOKEN set — showing simulated activity (demo mode)\x1b[0m`);
    const totalActions = 200;
    console.log(`  \x1b[33mSimulating ${totalActions} actions across a full day...\x1b[0m\n`);
    actions = generateDayActivity(userId, totalActions, 7, 23);
    printInstagramSetupGuide();
  }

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
  console.log(`  Counters: \u2764${stats.counters.likes} \u{1F4BE}${stats.counters.saves} \u{1F4AC}${stats.counters.comments} \u2795${stats.counters.follows}`);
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
  console.log(`  Weights: ${stats.ensembleWeights.map((w: number) => w.toFixed(3)).join(", ")}`);
}

async function demoLLMCorrector(): Promise<void> {
  console.log("\n" + "=".repeat(60));
  console.log("  LLM REAL-TIME CORRECTOR");
  console.log("  SLM detects drift between static LLM data and live reality");
  console.log("=".repeat(60));

  const corrector = new LLMRealTimeCorrector();

  const queries = [
    "What's the weather in Greater Noida?",
    "What's the weather in London?",
    "What is Tesla stock price right now?",
    "How much is NVIDIA stock trading at?",
    "What's the current Bitcoin price?",
    "How much is Ethereum worth?",
    "Exchange rate USD to INR?",
    "What is 1 Euro in Indian Rupees?",
    "What's the weather in Tokyo?",
    "What is Apple stock price?",
    "What's Solana trading at?",
    "Exchange rate USD to EUR?",
  ];

  let prevDomain = "";
  for (const query of queries) {
    const result = await corrector.correct(query);

    if (result.domain !== prevDomain) {
      const labels: Record<string, string> = {
        weather: "WEATHER", stock: "STOCKS", crypto: "CRYPTO", exchange: "EXCHANGE RATES",
      };
      console.log(`\n  \x1b[1m── ${labels[result.domain] || result.domain} ──\x1b[0m`);
      prevDomain = result.domain;
    }

    console.log(formatCorrection(result));
    await sleep(1000);
  }

  const stats = corrector.getStatistics();
  console.log(`\n  ${"=".repeat(56)}`);
  console.log(`  \x1b[1mSummary:\x1b[0m ${stats.correctionsMade} corrections, ${stats.driftEvents} drift events`);
  console.log(`  Weights: ${stats.ensembleWeights.map((w: number) => w.toFixed(3)).join(", ")}`);
}

async function demoNewsLive(channel?: string): Promise<void> {
  console.log("\n" + "=".repeat(60));
  console.log("  NEWS FEED TRACKER" + (channel ? ` — source: ${channel}` : ""));
  console.log("=".repeat(60));

  const apiKey = process.env.NEWS_API_KEY;
  const tracker = new NewsTracker(apiKey, channel);

  console.log(`\n  Fetching articles${channel ? ` from ${channel}` : ""}...\n`);

  const articles = await fetchRealNews(channel, apiKey);
  for (const a of articles) {
    tracker.ingestArticle(a);
  }

  const stats = tracker.getStatistics();
  console.log(`  Articles: ${stats.totalArticles}`);
  console.log(`  Top Category: ${stats.topCategory}`);
  console.log(`  Accuracy: ${(stats.predictionAccuracy * 100).toFixed(1)}%  |  Drifts: ${stats.driftEvents}`);
  console.log(`  Weights: ${stats.ensembleWeights.map((w: number) => w.toFixed(3)).join(", ")}`);

  if (stats.lastWindow) {
    const w = stats.lastWindow as any;
    console.log(`\n  Last window topic distribution:`);
    for (const [cat, count] of Object.entries(w)) {
      if (cat === "timestamp" || cat === "total") continue;
      if ((count as number) > 0) console.log(`    ${cat}: ${count}`);
    }
  }
}

function sleep(ms: number): Promise<void> {
  return new Promise(r => setTimeout(r, ms));
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  const mode = args[0]?.toLowerCase();

  switch (mode) {
    case "stock": {
      const symbol = args[1] || "AAPL";
      await demoStockLive(symbol);
      return;
    }
    case "github":
    case "gh": {
      const username = args[1] || "octocat";
      await demoGitHubLive(username);
      return;
    }
    case "instagram":
    case "ig": {
      const userId = args[1] || "self";
      await demoInstagramLive(userId);
      return;
    }
    case "mockmate":
    case "mm": {
      await demoMockMateLive();
      return;
    }
    case "llm":
    case "correct": {
      await demoLLMCorrector();
      return;
    }
    case "news": {
      const channel = args[1];
      await demoNewsLive(channel);
      return;
    }
  }

  const isStockSymbol = (s: string) => /^[A-Z]{1,5}$/.test(s);

  if (args.length === 0) {
    console.log("=".repeat(60));
    console.log("  SLM LIVE INTEGRATIONS — ADAPTIVE ENSEMBLE");
    console.log("=".repeat(60));
    console.log("\n  Usage:");
    console.log("    npm run live my_instagram            — instagram only");
    console.log("    npm run live AAPL                   — stock only");
    console.log("    npm run live AAPL octocat            — stock + github");
    console.log("    npm run live AAPL octocat myinsta    — stock + github + instagram");
    console.log("  Per-mode:");
    console.log("    npm run live stock [symbol]          — stock only");
    console.log("    npm run live github [username]       — github only");
    console.log("    npm run live instagram [userid]      — instagram only");
    console.log("    npm run live news [channel]          — news only (e.g. BBC, CNN)");
    console.log("    npm run live mockmate                — mockmate only");
    console.log("    npm run live llm                    — LLM real-time corrector");
    console.log("  Env:  NEWS_API_KEY=xxx (optional, for real news)\n");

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
    return;
  }

  if (args.length === 1) {
    if (isStockSymbol(args[0])) {
      await demoStockLive(args[0]);
    } else {
      await demoInstagramLive(args[0]);
    }
    return;
  }

  if (args.length === 2) {
    await demoStockLive(args[0]);
    await sleep(500);
    await demoGitHubLive(args[1]);
    return;
  }

  await demoStockLive(args[0]);
  await sleep(500);
  await demoGitHubLive(args[1]);
  await sleep(500);
  await demoInstagramLive(args[2]);

  console.log("\n" + "=".repeat(60));
  console.log("  ALL INTEGRATIONS COMPLETE");
  console.log("=".repeat(60));
  console.log("\n  Trackers built:");
  console.log("  \u2022 Stock       \u2192 predicts UP/DOWN from price + volume");
  console.log("  \u2022 GitHub      \u2192 live streams commits, predicts size (large/small)");
  console.log("  \u2022 Instagram   \u2192 tracks every action live, shows running counters");
  console.log("  \u2022 MockMate    \u2192 predicts pass/fail from interview scores");
  console.log("  \u2022 News        \u2192 detects topic shift in article streams");
  console.log("  \u2022 LLM         \u2192 corrects static LLM answers with live data + proof");
  console.log("\n  All use AdaptiveWeightedEnsemble + ADWIN drift detection.\n");
}

main().catch(console.error);
