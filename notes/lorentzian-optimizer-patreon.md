# Lorentzian Classification and LC Optimizer: notes from jdehorty's Patreon

Source: four public Patreon posts by Justin Dehorty (jdehorty), plus one YouTube video.
Read on 2026-12-04. These notes come from the written text of each post. The videos
themselves were not transcribed (see "Not yet covered" below).

## Posts

| Date | Post | Video length |
|---|---|---|
| 2025-11-12 | [Important Update: TradingView Paid Spaces, Lorentzian Classification 3.0, and Upcoming Pricing Changes](https://www.patreon.com/jdehorty/posts/important-update-143430324) | 6.4 min |
| 2026-01-23 | [Configuring and Launching Your First Optimizer Study](https://www.patreon.com/jdehorty/posts/configuring-and-148883149) | 7.9 min |
| 2026-01-29 | [Review Study Results: Overview and Patterns](https://www.patreon.com/jdehorty/posts/review-study-and-149455883) | 11.6 min |
| 2026-02-02 | [Review Study Results: AI-Powered Insights and Refined Studies](https://www.patreon.com/jdehorty/posts/review-study-ai-149784566) | 11.1 min |

YouTube: [Lorentzian Classification: PineScript v6 Upgrade & Multi-Language Ports](https://www.youtube.com/watch?v=QK9CFD9Quu8&t=51s) (Justin Dehorty). Title only; content not read.

## 1. Important update (Nov 2025)

- New website: <https://ai-edge.io/>.
- He was invited into TradingView's first small group of Paid Spaces creators: <https://www.tradingview.com/spaces/jdehorty/>.
- Lorentzian Classification 3.0 is listed on TradingView at the new prices.
- Existing subscribers keep their current price for as long as the subscription stays active. New Patreon members pay the updated rate after the tier change.
- Patreon stays supported, but its prices will line up with the other channels.
- The Optimizer and other tools were close to public release.

## 2. Configuring and launching a study (Jan 2026)

The previous video (not in this list) covers picking the dataset. This one covers the setup wizard.

- **Start small:** one study of 100 trials to learn the parameter space before going bigger or running parallel studies (Max plan).
- **Minimum Trades:** makes results statistically meaningful, but set it too high and early valid results get filtered out, leaving a blank output.
- **Fixed vs. optimized:** each setting has a three-way switch: Optimize, Fixed On, or Fixed Off. Fix what you're sure of so the engine spends its effort on the rest.
- **Mapping to TradingView:** shows how Neighbors Count, Dynamic Exits and Regime Filters in the optimizer correspond to the indicator's inputs.
- **Launching:** the Bayesian optimization engine starts from a random seed (leave it blank) and converges as it learns the data.

## 3. Reading results: Overview and Patterns tabs (Jan 2026)

He recommends reading results by hand first, to understand why a configuration wins, before using the AI features.

- **Optimization Progress chart:** shows the engine pruning trials that aren't going anywhere, which saves time and compute.
- **Convergence rate:** a high rate means the study hasn't hit its ceiling and better settings probably exist.
- **Topography map (parameter landscape):** look for broad clusters of blue (high Sortino ratio), "mountain ranges" of stability, not one lucky peak.
- **Spider chart (parameter convergence patterns):** shows which settings matter most. In his example, Max Bars Back and Kernel Regression Level stood out.
- Next video in his series (not in this list) covers the Parameters, Convergence and Insights tabs.

## 4. AI Insights and refined studies (Feb 2026)

- **AI Insights:** plain-English summary of a study: strong drivers, risk profiles and recommendations.
- **Refine Study:** builds a follow-up study from the AI's findings. It narrows ranges (for example, lower Neighbors Counts) and fixes settings already settled, which saves Optimizer credits.
- **Parallel studies (Max plan):** up to 10 explorers at once. A "golden orb" marks an explorer finding a new best Sortino ratio.
- **Library:** filter past studies by symbol and sort by Sortino ratio to find your best ("champion") settings.
- **Convergence tip:** Refine Study plus parallel runs often settle on a robust configuration within a couple of rounds.

## Suggested workflow (my synthesis of the four posts)

1. Pick the dataset (symbol and timeframe).
2. Run one 100-trial study. Keep Minimum Trades modest. Leave the seed blank. Fix any settings you already trust.
3. Read Overview and Patterns: check whether convergence is still rising, look for broad stable regions on the topography map, and note the high-impact settings on the spider chart.
4. Read AI Insights, then use Refine Study to narrow ranges and fix settled settings.
5. Repeat once or twice (in parallel on the Max plan) until the best Sortino ratio stops improving.
6. Save the best configuration in the Library and copy it into the TradingView indicator inputs.

## Not yet covered

- What's said in the five videos. The four Patreon videos have auto-generated English captions on Mux, but downloading them was blocked in the session that wrote these notes. The YouTube video is blocked by Google's bot check from cloud machines.
