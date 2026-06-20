# Online Ensemble Learning for Non-Stationary Data Streams

**Adaptive weighted ensemble with drift detection — corrects static LLM answers with live data**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![TypeScript](https://img.shields.io/badge/TypeScript-6.0-blue)](https://www.typescriptlang.org/)
[![Node](https://img.shields.io/badge/Node-%3E%3D18-brightgreen)](https://nodejs.org/)
[![Tests](https://img.shields.io/badge/Tests-32%20passing-brightgreen)]()

A streaming machine learning system that trains classifiers online (one sample at a time) and dynamically reweights them using softmax-smoothed accuracy. Includes a **real-time LLM Corrector** that patches stale AI answers with live data from 4 free APIs.

## Features

| Component | Description |
|-----------|-------------|
| **3 Online Classifiers** | Naive Bayes, Perceptron, Hoeffding Tree — all train incrementally |
| **AdaptiveWeightedEnsemble** | Softmax weighting (temp=5) over sliding-window accuracy; replaces bottom 30% on drift |
| **Drift Detection** | ADWIN (adaptive windowing) + DDM (Drift Detection Method) |
| **4 Stream Generators** | SEA, Hyperplane, RandomRBF, ConcatStream (with drift injection) |
| **LLM Real-Time Corrector** | Classifies query domain → fetches live data → corrects static LLM output with proof |
| **Live Integrations** | Stock (Yahoo Finance), Crypto (CoinGecko), Weather (wttr.in), Exchange (Frankfurter API), GitHub, Instagram, MockMate, News |

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Data Stream                           │
│  (SEA / Hyperplane / RBF / Concat / Live APIs)          │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│              AdaptiveWeightedEnsemble                    │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐                 │
│  │NaiveBayes│ │Perceptron│ │Hoeffding │  ... (up to N)  │
│  └──────────┘ └──────────┘ └──────────┘                 │
│                                                          │
│  Softmax weighting ← sliding-window accuracy            │
│  Drift detection (ADWIN + DDM) → reset + replace        │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│              Prediction + Metrics                        │
│  Weighted vote → class label + confidence               │
└─────────────────────────────────────────────────────────┘

LLM Corrector Flow:
  User Query → QueryClassifier → SimulatedLLM (stale 2024 data)
                               → Live DataSource (real-time API)
                               → SLM detects drift → corrected answer + proof
```

## Installation

```bash
git clone https://github.com/Rishabh01487/SLM-.git
cd SLM-
npm install
npm test            # Run 32 tests (should all pass)
npm run demo        # Basic ensemble demo
```

## Usage

### Run all integrations
```bash
npm run live
```

### Single integration (mode commands)
```bash
npm run live stock AAPL           # Stock price monitor
npm run live github octocat       # GitHub live commit stream
npm run live instagram my_id      # Instagram activity tracker
npm run live mockmate             # MockMate interview predictor
npm run live news BBC             # News feed with topic windows
npm run live llm                  # LLM real-time corrector
```

### Shortcuts
```bash
npm run live gh octocat           # Same as github
npm run live ig my_id             # Same as instagram
npm run live mm                   # Same as mockmate
npm run live correct              # Same as llm
```

### Smart argument routing
```bash
npm run live AAPL                 # All-caps → stock only
npm run live my_username          # Lowercase → instagram only
npm run live AAPL octocat         # Stock + github
npm run live AAPL octocat my_id   # Stock + github + instagram
```

## LLM Real-Time Corrector

The LLM Corrector demonstrates a general pattern for patching static AI answers with live data:

1. **QueryClassifier** — routes queries to weather / stock / crypto / exchange domains
2. **SimulatedLLM** — returns stale training-data answers (2024 knowledge cutoff)
3. **Live DataSource** — fetches current data from free APIs (no API keys needed)
4. **SLM Ensemble** — learns the correction pattern and detects drift per domain

### Supported queries
```
"What's the weather in Greater Noida?"
"What is Tesla stock price right now?"
"What's the current Bitcoin price?"
"Exchange rate USD to INR?"
"What is 1 Euro in Indian Rupees?"
"What's Solana trading at?"
```

Each query shows: the static LLM answer, the corrected live value, a confidence score, and the live data source with timestamp.

## Live Integrations

| Integration | Data Source | Prediction Target |
|-------------|-------------|-------------------|
| **Stock** | Yahoo Finance (real) + simulated | UP/DOWN direction |
| **GitHub** | GitHub API (real) + mock | Large/small commit size |
| **Instagram** | Instagram Graph API (real) + simulated | Engagement trend shift |
| **MockMate** | MockMate API (real) + simulated | Pass/fail prediction |
| **News** | NewsAPI / GNews (real) + simulated | Volume surge detection |
| **LLM** | wttr.in, Yahoo, CoinGecko, Frankfurter | Correction needed |

All integrations auto-fallback to simulated data when APIs are unavailable.

## Project Structure

```
src/
├── base.ts                          # BaseClassifier abstract class
├── demo.ts                          # Basic ensemble demo
├── classifiers/
│   ├── naive_bayes.ts               # Gaussian Naive Bayes
│   ├── perceptron.ts                # Multi-class Perceptron
│   └── hoeffding_tree.ts            # Hoeffding Tree (VFDT)
├── drift/index.ts                   # ADWIN + DDM detectors
├── ensemble/index.ts                # AdaptiveWeightedEnsemble
├── evaluation/index.ts              # Metrics (accuracy, precision, etc.)
├── stream/index.ts                  # Stream generators (SEA, Hyperplane, RBF)
└── live/
    ├── stock_monitor.ts             # Stock price tracker
    ├── github_tracker.ts            # GitHub commit stream
    ├── instagram_tracker.ts         # Instagram activity tracker
    ├── mockmate_tracker.ts          # MockMate interview tracker
    ├── news_tracker.ts              # News feed topic tracker
    ├── llm_corrector.ts             # LLM corrector + data sources
    └── live_demo.ts                 # Combined demo runner
__tests__/                           # 32 tests across 5 suites
```

## Tests

```bash
npm test                    # Run all 32 tests
npx jest --verbose          # Verbose output
npx jest __tests__/classifiers.test.ts  # Single suite
```

## Environment Variables

| Variable | Purpose | Required |
|----------|---------|----------|
| `IG_TOKEN` | Instagram Graph API token for real posts | Optional (demo mode without) |
| `NEWS_API_KEY` | NewsAPI key for real news articles | Optional (GNews fallback) |

All 32 tests passing — verified on every commit.

## License

MIT

All 32 tests verified passing on commit a71bcca
