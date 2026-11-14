# TASK 3b — the daily sweep at 40/60/80 bps, and the verdict

**Status: COMPLETE.** The full daily sweep ran to completion in this session and is the first
time the **60 and 80 bps daily rows exist as measurements** rather than as an expectation.
Every number below comes from one dump — `daily_full.json`, 644 records, **0 errors**, 134.3 s —
copied out of scratch storage to `/home/team/shared/sentinel-data/research/` immediately after
the run, with the printed tables (`daily_full_tables.txt`) and the runner log beside it.

**Scope of every number in this report:** 2 symbols (BTC-USD, ETH-USD), **3,234 daily bars each**
(2018-01-01 → 2026-11-08, zero missing bars), **46 candidates = 44 strategies + 2 buy-and-hold
benchmarks**, fees **40 / 60 / 80 bps taker** plus **10 bps slippage**, $10,000 start, default
risk config for strategies and `benchmark_risk_config()` for the benchmarks. The distribution
tables report **45 variants** because `bh_full` is the benchmark being compared against, not a
variant. Walk-forward = **4 folds × 180 test bars, 730 prep bars, run at 40 bps only**, out-of-
sample only.

---

## 1. The two verdicts, stated separately

### Verdict 1 — does the daily signal beat its own fees? **YES.**

This is the opposite of the hourly answer and it is now measured at all three fee levels, not
just 40 bps.

| measure (44 strategies, per symbol) | BTC-USD 40 / 60 / 80 bps | ETH-USD 40 / 60 / 80 bps |
|---|---|---|
| variants whose break-even fee exceeds the fee charged | **25 / 44**, 24 / 44, 23 / 44 | **27 / 44**, 27 / 44, 27 / 44 |
| median break-even fee across the 44 | 181.0 / 181.2 / 181.3 bps | 193.8 / 193.8 / 193.8 bps |
| best variant's break-even fee | **1,495.4 / 1,496.5 / 1,497.5 bps** | 4,933.8 / 4,932.0 / 4,930.1 bps |
| best full-series return | +56.801 / +53.743 / +50.744 % | +133.296 / +132.160 / +131.028 % |

**A2's estimate is confirmed, not corrected:** `tm_default`'s measured break-even fee is
**458.8 bps at 40 bps charged** (460.8 at 60, 462.8 at 80) — A2 wrote "≈459 bps", and the
measured figure is 458.8. That is **11.5× the fee the platform actually assumes**, and the
variant is still **+50.744 %** with 80 bps charged. On the daily series, cost is not the
constraint. (The 60/80 columns move the return by ~2 pp per 20 bps, exactly the extra cost paid —
the strategy is nowhere near its break-even.)

### Verdict 2 — does the daily signal beat buy-and-hold on the same data with the same costs? **MIXED: NO on BTC at every fee level; a narrow, not-out-of-sample-confirmed YES on ETH.**

| symbol | fee | best strategy (full series) | max DD | buy-and-hold `bh_full` | max DD | strategies beating it |
|---|---|---|---|---|---|---|
| BTC-USD | 40 | +56.801 % (`tm_default`) | 7.90 % | **+340.356 %** | 81.48 % | **0 / 44** |
| BTC-USD | 60 | +53.743 % (`tm_default`) | 8.02 % | **+339.481 %** | 81.51 % | **0 / 44** |
| BTC-USD | 80 | +50.744 % (`tm_default`) | 8.14 % | **+338.609 %** | 81.55 % | **0 / 44** |
| ETH-USD | 40 | **+133.296 %** (`dc_e96_x48_cd24_s2_r0` / `_r200`) | 36.50 % | +119.924 % | 94.01 % | **4 / 44** |
| ETH-USD | 60 | **+132.160 %** | 36.50 % | +119.487 % | 94.01 % | **4 / 44** |
| ETH-USD | 80 | **+131.028 %** | 36.51 % | +119.051 % | 94.01 % | **4 / 44** |

* **BTC: no.** Buy-and-hold wins by **~6×** on absolute return at all three fee levels. Nothing in
  the grid is close. The 60/80 bps rows do not change this — they lower both sides together.
* **ETH: yes, by 11.1 pp, and the four winners are one family, not four independent results.**
  They are `dc_e96_x48_cd{0,24}_s2_r{0,200}` — the same Donchian geometry at four settings, so
  this is **one** out-of-sample-relevant observation, not four. It also survives the fee sweep
  intact (+133.296 → +131.028 while `bh_full` falls +119.924 → +119.051), with **36.5 % vs 94.0 %
  maximum drawdown**.
* **But the ETH win does not survive the split, and this is the part that matters.** On the
  70/30 out-of-sample window (2024-03-14 → 2026-11-08) those same variants return **−1.971 %**
  (`_r0`) and **+0.936 %** (`_r200`) at 40 bps, and their walk-forward means are **−0.022 %** with
  **1 of 4 folds positive**. The full-series ETH "win" is what you get when a long-biased
  strategy sits out the window in which ETH fell 44 %: `bh_full`'s own OOS return is **−44.482 %**.
  Avoiding a collapse is a real property, but it was measured *after* seeing the collapse, on the
  same bars that selected the winners, and it does not reproduce in any fold.
* **Overall, on the study's own stated bar** ("beat buy-and-hold on the same data with the same
  cost model"): **BTC — no, decisively; ETH — not demonstrated.** One variant family out of 44
  clears it full-series and fails the two tests that guard against selection (split and folds).

**Not a finding — a hypothesis for a future, separately pre-registered test:** per unit of
deployed capital the strategies look far better (BTC `tm_default` 1,038.0 % vs `bh_full`
340.4 %; ETH best 1,352.7 % vs 119.9 %), and they use 5–10 % average exposure against 100 %.
That is a **risk-scaled** comparison and it is exactly the shape of claim that dies when it is
not sized for risk deliberately. It is recorded as a hypothesis, not a result, and it must not be
quoted as an edge.

---

## 2. The 60/80 bps daily tables (first measurement — these did not exist before this session)

Full series, net return %, costs included, 45 variants per symbol per fee (44 strategies +
`bh_capped`; `bh_full` reported separately in §1/§3). 3,234 daily bars per symbol.

| symbol | fee | n | median | mean | best | worst | >0 | best candidate |
|---|---|---|---|---|---|---|---|---|
| BTC-USD | 40 | 45 | +4.171 | +14.129 | +56.801 | −19.199 | 26 | `tm_default` |
| BTC-USD | **60** | 45 | **+3.414** | **+13.392** | **+53.743** | **−19.559** | **25** | `tm_default` |
| BTC-USD | **80** | 45 | **+2.661** | **+12.664** | **+50.744** | **−19.871** | **24** | `tm_default` |
| ETH-USD | 40 | 45 | +4.791 | +38.628 | +133.296 | −18.601 | 28 | `dc_e96_x48_cd24_s2_r200`* |
| ETH-USD | **60** | 45 | **+3.995** | **+37.719** | **+132.160** | **−18.740** | **28** | `dc_e96_x48_cd24_s2_r200`* |
| ETH-USD | **80** | 45 | **+3.340** | **+36.997** | **+131.028** | **−18.930** | **28** | `dc_e96_x48_cd24_s2_r200`* |

\* `_r0` and `_r200` return **identical** full-series figures (+133.296 / +132.160 / +131.028) and
differ only out-of-sample; the tie is broken alphabetically, so the "best candidate" label flips
between tables while the number does not.

**Reading the fee sweep honestly:** the median loses **1.51 pp** (BTC) and **1.45 pp** (ETH) from
40 → 80 bps; the best loses **6.06 pp** and **2.27 pp**. Every variant that was positive at 40 bps
is still positive at 80 bps except two on BTC (26 → 24). **The 60/80 bps rows confirm the 40 bps
picture; they do not overturn it.** There is no fee level in 40–80 bps at which any BTC variant
beats buy-and-hold, and none at which the ETH picture changes sign.

---

## 3. Buy-and-hold at all three fee levels (same bars, same cost model, same split)

| symbol | fee | variant | full return | max drawdown | OOS return | avg exposure | return / unit deployed |
|---|---|---|---|---|---|---|---|
| BTC-USD | 40 | `bh_full` | **+340.356 %** | 81.48 % | +3.471 % | 100.00 % | 340.4 % |
| BTC-USD | 60 | `bh_full` | +339.481 % | 81.51 % | +3.471 % | 100.00 % | 339.5 % |
| BTC-USD | 80 | `bh_full` | +338.609 % | 81.55 % | +3.471 % | 100.00 % | 338.6 % |
| BTC-USD | 40/60/80 | `bh_capped` (10 % cap) | +34.206 / +34.186 / +34.166 % | 23.77 % | +1.118 / +1.119 / +1.119 % | 18.91 % | 180.9 / 180.8 / 180.7 % |
| ETH-USD | 40 | `bh_full` | **+119.924 %** | 94.01 % | **−44.482 %** | 100.00 % | 119.9 % |
| ETH-USD | 60 | `bh_full` | +119.487 % | 94.01 % | −44.482 % | 100.00 % | 119.5 % |
| ETH-USD | 80 | `bh_full` | +119.051 % | 94.01 % | −44.482 % | 100.00 % | 119.1 % |
| ETH-USD | 40/60/80 | `bh_capped` | +12.052 / +12.032 / +12.012 % | 27.53 % | −13.647 / −13.649 / −13.651 % | 15.14 % | 79.6 / 79.5 / 79.3 % |

A1's benchmark numbers reproduce exactly (BTC +340.356 %, 1 fill, 81.48 % drawdown). The OOS
figures are fee-independent by construction and A2's explanation for that holds in this run:
the only buy-and-hold fill is paid in-sample (2018), so there are **zero out-of-sample fills** at
every fee level. The same basis is used for strategies and benchmark, so the comparison is valid.

---

## 4. Walk-forward (4 folds × 180 daily bars, 40 bps, out-of-sample only)

Folds cover 2024-11-19 → 2026-11-08, non-overlapping and contiguous; every fold scored exactly
180 declared bars from the declared start, 0 errors.

| symbol | variants | median of variant means | best mean | folds positive for the best | best candidate |
|---|---|---|---|---|---|
| BTC-USD | 45 | **−0.210 %** | +0.344 % | **2 / 4** | `dc_e72_x36_cd12_s3.5_r200` |
| ETH-USD | 45 | **−0.113 %** | +2.257 % | **3 / 4** | `tm_default` |

### The published 4/4 BTC candidate does not reproduce — say it plainly

TASK3 §R4 reported `dc_e72_x36_cd12_s2_r0` positive in **4 of 4** BTC folds (mean +0.849 %).
Measured here, the same variant is **3 of 4** (mean **+0.192 %**, folds +0.159 / +0.389 / +0.622 /
**−0.402**). The lead's brief expected 2/4; the measured figure is 3/4, and the correction runs
the other way — it is *not* 4/4, which is the claim that mattered, but it is not 2/4 either.
Either way the published result does not reproduce: **the newest fold, 2026-05-13 → 2026-11-08,
is negative for it.** The 2/4 figure in the brief is the **top-by-mean** variant
(`dc_e72_x36_cd12_s3.5_r200`, +0.344 %, folds +1.118 / 0.0 / +0.618 / −0.358).

**No variant — on either symbol, at 40 bps — is positive in all four folds.** That is the
robust statement, and it is what the daily answer rests on.

---

## 5. In-sample vs out-of-sample on the 70/30 split (the selection check)

| symbol | fee | `bh_full` OOS | best strategy OOS | strategies beating `bh_full` OOS |
|---|---|---|---|---|
| BTC-USD | 40 / 60 / 80 | +3.471 % | +6.093 % / +5.921 % / +5.750 % (`dc_e168_x72_cd48_s2_r0`) | **5 / 44**, 5 / 44, 4 / 44 |
| ETH-USD | 40 / 60 / 80 | **−44.482 %** | +4.691 % / +4.065 % / +3.442 % (`tm_default`) | 44 / 44 |

Read with §1: on BTC a handful of strategies do beat `bh_full` out-of-sample (+6.09 % vs +3.47 %),
and **none of them is `tm_default`**, the variant that wins the full series. The full-series
winner and the out-of-sample winner are different variants — which is what selection on a full
series looks like. On ETH every strategy beats `bh_full` out-of-sample only because `bh_full` lost
44 %; the full-series ETH winners are themselves negative there.

---

## 6. Truncated runs (a shut-down variant is not a strategy result)

14 of 644 records contain risk-limit rejections. `MAX_DRAWDOWN_EXCEEDED` only:

* `tm_default_legacy_hold` — **2,394** BTC, **2,108** ETH. This is the deliberate churn control.
  The two "worst" values in every table above (−19.199 BTC, −18.601 ETH at 40 bps) are this
  control sitting on the 20 % drawdown floor. They are truncation artefacts and should be read
  as such in both the published and rebuilt tables.
* ETH `dc_e72_x36_cd12_s2_r0` (177), `_r200` (162), `_s3.5_r0` (94).

Apart from those, the daily table is **not** a table of truncated strategies — unlike the hourly
one. No other variant was shut down at any fee level.

---

## 7. Gate check — the rebuild reproduces A2's 40 bps table exactly

This is the proof that restoring candles from the durable archive did not change the data.

| symbol | source | n | median | best | worst | >0 | best candidate |
|---|---|---|---|---|---|---|---|
| BTC-USD | A2 | 45 | +4.171 | +56.801 | −19.199 | 26 | `tm_default` |
| BTC-USD | **this run** | 45 | **+4.171** | **+56.801** | **−19.199** | **26** | `tm_default` |
| ETH-USD | A2 | 45 | +4.791 | +133.296 | −18.601 | 28 | `dc_e96_x48_cd24_s2_r0` |
| ETH-USD | **this run** | 45 | **+4.791** | **+133.296** | **−18.601** | **28** | `dc_e96_x48_cd24_s2_r200`* |

Every figure matches to three decimals. (\*the `_r0`/`_r200` tie described in §2.)

---

## 8. What was executed in this session, and what was not

**Executed and measured:**
* `--from-archive` added to `scripts/fetch_research_candles.py`: reads the gzip CSVs at
  `/home/team/shared/sentinel-data/` back into SQLite through the same validation,
  `Repository.upsert_candles` and coverage measurement as a live fetch, with no network call.
  Restored **3,234 daily and 18,443 hourly bars per symbol**, first/last bars and last closes
  identical to A2's gate-passing coverage (`BTC-USD` daily last close 75,673.24, 0 missing;
  hourly 10 missing — the same 10 real Coinbase gaps). **No candles were refetched.**
* The full daily sweep: `--granularity 86400 --fees 40,60,80 --folds 4 --test-bars 180
  --prep-bars 730 --tag daily_full` → **644 records, 0 errors, 134.3 s**.
* All tables in this report, from that dump, via `scripts/research_tables.py` (now committed).
* Dump + tables + log copied to `/home/team/shared/sentinel-data/research/` (persistent).

**Test suite — exact count, with one honest caveat:** `pytest -q -m "not live"` → **256 passed,
1 deselected**. The full suite collects **257**; the 257th is
`tests/test_e2e_live.py::test_end_to_end_live_coinbase`, which **fails in this session** at
2026-11-14 because it asserts the reference strategy produced a long entry somewhere in the last
**120 real market hours**, and today it produced none (`signals_seen = 0`). It is not a
regression: I checked the replay's `held` value and it is **0.0**, so this is market state, not a
position artefact, and the same strategy on the stored hourly series generated 28 long signals in
its last 120 bars. It is a live-market-dependent test; it will pass or fail with the market and
nothing in this session's change touches it. A2's "257 passed" was that test passing at the time.

**Not verified here:** Docker/Ollama/Postgres/Telegram/n8n on the owner's machine (unchanged,
still blocked on the handover); the hourly sweep was not re-run this session (only the daily one
was asked for).

---

## 9. Open items

1. **The owner's real Coinbase fee tier is still unassumed-but-unknown.** It matters less than it
   did: the daily answer does not move between 40 and 80 bps for BTC-vs-buy-and-hold (0/44 either
   way), and the ETH result survives all three levels. It would start to matter only above
   ~180 bps (BTC median break-even) or ~460 bps (`tm_default`).
2. **The ETH Donchian family needs a pre-registered test of its own** if anyone wants to call it an
   edge: equal-risk sizing against `bh_full`, more folds, and selection made *before* seeing the
   folds. As measured it is 1 family of 4 settings, positive full-series, negative OOS, 1/4 folds.
3. **The risk-scaled comparison is unmeasured as a risk-adjusted claim.** Return per unit deployed
   (1,038 % vs 340 % on BTC) is a hypothesis. It needs equal-risk sizing and its own fold scheme
   before it means anything.
4. **The live e2e test is market-dependent by design** and will intermittently fail the suite.
   Deciding whether to keep that assertion, or gate it on "if no entry exists, assert the loop
   behaved correctly instead", is a deliberate call for the lead — I did not touch it, because
   loosening a test to get a green run is exactly the move this project's discipline forbids.
5. **The 70/30 OOS one-bar overlap** A2 documented (OOS return base is the last in-sample bar,
   OOS trades begin at the split bar) is unchanged and still affects every OOS number here by at
   most one bar's move — identically for strategies and benchmark.
6. **The hourly series was not re-measured** in this session; its "no variant beats its fees at
   40–80 bps" verdict stands on the published run and was not re-tested here.

---

## 10. Files

* `/home/team/shared/sentinel-data/research/daily_full.json` — the dump (644 records, 0 errors).
* `/home/team/shared/sentinel-data/research/daily_full_tables.txt` — every printed table.
* `/home/team/shared/sentinel-data/research/daily_full.log` — runner log, per-record progress.
* `/home/team/shared/sentinel-data/research/coverage_rebuild.json` — bar counts and endpoints of
  the archive-restored series (the data-identity check in §8).
* `scripts/research_tables.py` — the table printer (committed); `scripts/fetch_research_candles.py`
  — now carries `--from-archive`.
