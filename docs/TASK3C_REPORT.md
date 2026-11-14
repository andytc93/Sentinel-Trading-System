# Task 3c — the hourly grid, re-measured on the rebuilt harness

**Status: COMPLETE — measured, and the verdict holds.**
**Verdict: HOLDS. It does not shift and it does not reverse.** On hourly data no configuration in the
frozen grid beats its own trading costs on a basis that survives the out-of-sample split, and none
beats buy-and-hold on BTC. Every figure below was executed in this session; nothing here is inherited
from the lost harness.

## What was run (state this whenever these numbers are quoted)

| item | value |
|---|---|
| candles | `BTC-USD` and `ETH-USD` hourly, **18,443 bars each**, 2024-10-01T00:00Z → 2026-11-08T20:00Z (25 months), restored from the durable gzip archive with `--from-archive`, no network |
| variants | **46 frozen candidates** = 44 strategies (4 trend-momentum, 16 Donchian, 24 mean-reversion) + 2 benchmarks (`bh_full`, `bh_capped`) |
| fee levels | **40 / 60 / 80 bps taker**, plus **10 bps slippage**, on every variant |
| split | `full` series + single 70/30 time split (`in_sample` / `out_of_sample`) |
| walk-forward | **4 folds × 1,440 bars (60 days), 2,000 prep bars, at 40 bps only** — folds run at the base fee by design |
| equity / shutdown | $10,000 start; `max_drawdown_pct: 20` risk shutdown active on every strategy run |
| records | **644, 0 errors** (276 full-series + 368 fold records), 763.7 s wall clock |
| commands | `scripts/fetch_research_candles.py --from-archive --granularity 3600` → `scripts/research_run.py --granularity 3600 --fees 40,60,80 --folds 4 --test-bars 1440 --prep-bars 2000 --tag hourly_full` → `scripts/research_tables.py /srv/research_out/hourly_full.json` |
| artefacts | dump `hourly_full.json` (this directory), `hourly_full_tables.txt`, `hourly_full.log` |

The two questions are kept apart, as on the daily report.

## Q1 — Does any variant beat its own fees? **No. This is the published verdict and it holds.**

Pure strategies only (44 variants, benchmarks excluded), full-series net return %:

| symbol | fee bps | n | median | best | positive | worst |
|---|---|---|---|---|---|---|
| BTC-USD | 40 | 44 | −7.565 | **0.000** | **0 / 44** | −20.098 |
| BTC-USD | 60 | 44 | −10.539 | 0.000 | **0 / 44** | −20.122 |
| BTC-USD | 80 | 44 | −13.483 | 0.000 | **0 / 44** | −20.576 |
| ETH-USD | 40 | 44 | −4.896 | **+0.538** | **4 / 44** | −20.175 |
| ETH-USD | 60 | 44 | −7.558 | 0.000 | **0 / 44** | −20.445 |
| ETH-USD | 80 | 44 | −10.191 | 0.000 | **0 / 44** | −20.418 |

* **No BTC-USD variant is positive at any fee level.** The best BTC cell is **0.000 %** — a
  mean-reversion variant that never traded, i.e. an empty strategy, not an edge.
* **Four ETH-USD variants are positive at 40 bps**, all one family:
  `dc_e168_x72_cd48_s3.5_r200` +0.538, `dc_e168_x72_cd48_s2_r200` +0.44,
  `dc_e168_x72_cd48_s2_r0` +0.16, `dc_e168_x72_cd48_s3.5_r0` +0.12.
* Their **break-even fee is 54.1–56.6 bps** (strategy median break-even **+4.41 bps**, min −31.64,
  max +56.63, n = 264), so they do clear the 40 bps charged. **They do not survive the split:** only
  **2 / 44** ETH variants are positive out-of-sample at 40 bps (best +0.294), **0 / 44** at 60 and 80;
  in the walk-forward the family returns **−1.669, +1.498, +0.595, −0.133** (2 / 4 folds, mean
  +0.073), and **no variant on either symbol is positive in all four folds** (0 / 88 variant-symbol
  pairs). A break-even above the fee on one family, in two of four folds, one symbol, is not a result.
* Walk-forward, strategy only: BTC median of variant means **−0.507**, best mean 0.000 (never traded),
  **0 variants with a positive mean**; ETH median **−0.655**, best +0.073, 2 variants positive.

## Q2 — Does any variant beat buy-and-hold? **Now measured for hourly. No, and the ETH "win" is not an edge.**

The benchmark recorded real rows for the first time on hourly (this was the blocker on the published
run, which recorded zero). Same bars, same cost model, same split, 10 bps slippage, one fill each:

| symbol | fee bps | `bh_full` full % | max DD % | OOS % | strategies beating it |
|---|---|---|---|---|---|
| BTC-USD | 40 / 60 / 80 | **+18.130 / +17.895 / +17.661** | **53.85** | +10.765 | **0 / 44 at every fee** |
| ETH-USD | 40 / 60 / 80 | **−16.138 / −16.305 / −16.471** | 69.15 | +7.812 | 35 / 44, 32 / 44, 31 / 44 |

* **BTC: not beaten, by anything, at any fee.** Buy-and-hold made +18.1 % where the best strategy made
  0.0 %. On return per unit of deployed capital the same: 18.1 % vs 0.0 %.
* **ETH: 35 / 44 strategies "beat" buy-and-hold only because buy-and-hold lost 16 %.** Of those 35,
  **4 are actually positive**; the rest lose less than a benchmark that loses. Beating a losing
  benchmark is not an edge and is reported as a separate fact, not as a pass.
* Fairness note, stated because it cuts the other way: `bh_full` earned its BTC +18.1 % by riding a
  **53.85 % drawdown**, which the 20 % strategy shutdown forbids every strategy here. The comparison
  is not like-for-like on risk, and it still does not favour the strategies.

## The `max_drawdown_pct: 20` shutdown — which numbers are affected

* **65 of 644 records** were shut down by the risk gate: **114,354 `MAX_DRAWDOWN_EXCEEDED`
  rejections** in total (BTC full 54,444, ETH full 54,639, BTC folds 2,720, ETH folds 2,551).
* **60 of 264 pure-strategy full-series records** finished at or above a 19.5 % drawdown, i.e. their
  return is a **truncated** measurement, not the strategy's natural loss. Affected candidates:
  `tm_default` (**8,841 BTC / 9,184 ETH rejections**, summed across the three fee levels and the
  fold runs; A2's earlier 40 bps-only counts of 2,328 / 1,968 are the subset of this),
  `tm_fast`, `tm_slow`, `tm_default_legacy_hold`, the `mr_*` `_r0` variants, and
  `dc_e72/e96_*_cd0/cd12` .
* **What is affected:** every `worst` column in this report (≈ −20.0 to −20.6 % is the shutdown floor,
  not a strategy result); the medians, since 60 of 270 strategy records are floored; and every
  full-series figure for the candidates named above. `tm_default` — the daily winner — is shut down
  repeatedly on hourly on both symbols, so its hourly numbers describe a truncated run. That
  truncation does not flatter it: it is deeply negative either way, and truncation cuts losses.
* **What is not affected:** the four ETH 40 bps positives (`dc_e168_*` family) — none of them reached
  the floor (best has a 5.20 % max drawdown), so Q1's four positives and Q2's ETH count stand on
  un-truncated runs. The benchmarks are exempt from the shutdown by their own risk config.

## How this rebuild does and does not reproduce the published hourly numbers

**Reproduces qualitatively — the verdict is the same:** no BTC variant positive at any fee (same);
exactly **4** ETH variants positive at 40 bps (same count, same Donchian family); none positive at
60/80 bps (same); nothing positive in all folds (same); the same shutdown signature in the `worst`
column (≈ −20.3 published, ≈ −20.1 to −20.6 here).

**Does not reproduce to the digit — the rebuild is systematically less negative:**

| cell | published median | rebuilt median | delta |
|---|---|---|---|
| BTC 40 / 60 / 80 | −9.609 / −13.017 / −16.298 | −7.513 / −10.517 / −13.305 | +2.10 / +2.50 / +2.99 pp |
| ETH 40 / 60 / 80 | −5.841 / −7.942 / −10.201 | −3.997 / −7.122 / −10.143 | +1.84 / +0.82 / +0.06 pp |

Also moved: break-even median **−5.83 → +4.41 bps**; best break-even cell **+47.57 → +56.63 bps**
(same family, `dc_e168_x72_cd48_s3.5_r200`); single-split OOS positives BTC 5/2/0 → 4/0/0 and
ETH 0/0/0 → 2/0/0 at 40/60/80 bps; walk-forward positive-mean variants BTC 2 → 0 and ETH 0 → 2.

**Why, stated as far as it was measured:** the rebuilt hourly series is **18,443 bars against
18,164 published (+279 bars, 11.6 days)** and the fold geometry therefore differs slightly. I did
**not** isolate the window effect with a truncated-window control run, so I cannot attribute the
residual to the data alone — and the daily gate already showed that this rebuild's residual is
**implementation-level, not data-level** (daily BTC median +4.171 vs +0.229 on an eleven-bar
difference). The direction here is the **same sign** as that daily residual: the rebuild is more
favourable to strategies than the lost harness was. On the daily series that favour was worth ~4 pp
of median and did not change any verdict; here it is worth 0.06–3.0 pp of median and likewise changes
no verdict. What it does mean is that **the published hourly point estimates should not be quoted as
if reproduced** — the verdict reproduces, the digits do not.

## Caveats

* `scripts/research_tables.py` prints a first section headed "GATE: published daily 40 bps table vs
  this rebuild". That comparison is **hardcoded to the daily published table** and is meaningless for
  this hourly dump (it shows BTC published +0.229 vs rebuilt −7.513 — a daily figure against an hourly
  one). Ignore that section of `hourly_full_tables.txt`; the hourly comparison is the one above.
* Folds ran at 40 bps only (by design), so 60/80 bps have no walk-forward check.
* The archive holds real Coinbase gaps in the hourly series (10 missing bars, 0.06 %), unchanged.
* No live network call was made in this task; every number comes from the stored candles.

## Files

* `hourly_full.json` — every record (644): candidate, symbol, fee, tier, fold, segments, fills,
  rejections, scored vs declared bars.
* `hourly_full_tables.txt` — `scripts/research_tables.py` output (see caveat above).
* `hourly_full.log` — runner log, 644 records, 0 errors, 763.7 s.
