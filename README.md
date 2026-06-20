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

