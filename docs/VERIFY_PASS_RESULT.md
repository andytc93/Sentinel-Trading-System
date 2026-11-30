# Verification pass result — 2026-11-30

Follows `VERIFY_PASS_20261130.md`. Run by the lead after the owner stopped the delegated pass; scope: the two remaining items only. The sweep dump analyzed here was produced by the interrupted pass itself (746.6 s, 0 errors) — nothing was re-run to produce it.

## 1. Suite at HEAD `1f514ae`

`pytest -m "not live"`: **256 passed, 1 deselected**, 11.5 s, exit 0. The deselected test is the live-Coinbase e2e (market-state dependent by design); its assertion was not weakened. The suite is green at the exact commit pushed to GitHub.

## 2. Truncated-window control (the flagged analysis)

Dump: `/srv/research_out/hourly_trunc.json` (durable copy committed at `docs/hourly_trunc.json`). Window: **18,164 bars/symbol**, 2024-10-01 → 2026-10-28T05:00 — exactly the published window (18,443 minus the 279 newest bars). Same grid: 44 strategies × 40/60/80 bps × BTC/ETH + benchmarks, 4-fold walk-forward. 644 records, 0 errors.

BTC full-series medians (net %):

| fee | truncated (published window) | rebuild full window | published |
|-----|------------------------------|---------------------|-----------|
| 40  | −7.306 %                     | −7.513 %            | −9.609 %  |
| 60  | −10.357 %                    | −10.517 %           | −13.017 % |
| 80  | −13.115 %                    | −13.305 %           | −16.298 % |

BTC break-even median @40: **+5.18 bps** (rebuild full-window +4.41, published −5.83).
0/44 BTC variants positive at any fee; best cell 0.000 % (`mr_p192_k1.5_r200_v0`, never trades).
ETH: same signature — 4/44 positive at 40 bps only (`dc_e168_x72_cd48` at s2/s3.5 × r0/r200), best +1.004 %; 0 positive at 60/80.
Buy-and-hold on this window @40 bps: BTC `bh_full` +26.14 % / `bh_capped` +2.63 %; ETH `bh_full` −11.43 % / `bh_capped` −1.15 %. 0/44 BTC strategies beat either benchmark at any fee.

## Verdict

**The +279-bar window difference does not explain the hourly residual.** Run on the identical published window, the rebuilt harness reproduces its own full-window numbers to ~0.2–0.3 pp and remains ~2–3 pp less negative than the published medians. The residual is **implementation-level** — attributable to the lost tree's trend-momentum/indicator path — exactly as the daily gate found and the plan records. Nothing was tuned to match.

Every hourly verdict stands unchanged on the control: fees not beaten (0/44 BTC at any fee; ETH 4/44 at 40 bps only, break-evens ≤ 57 bps, not positive in all folds), buy-and-hold not beaten on BTC.

Caveat unchanged: the 20 % drawdown limit floors mid-series runs, so medians include floored runs — like-for-like with published. The `/srv` dump is ephemeral; the committed copy under `docs/` is the durable one.
