# EDA — Findings (`common.ipynb`)

> **Status: descriptive EDA COMPLETE (Phases 1–7).** Phase 8 (data-quality) was dropped.
> Full code, tables and figures live in `eda/common.ipynb` and `eda/figs/phaseN/`.
> This file is a 1:1 copy of the per-phase Observations + overall summary. Next step: the signal phase.


---

### Observations

- **Row counts:** trades dominate — BTC 402M, ETH 706M; BBO BTC 99M, ETH 108M (trades ≈ 4–6× BBO). Liquidations are tiny: Binance 114k / 132k, Bybit 229k / 160k (btc / eth) over 90 days.
- **Time window:** identical across all 8 files — 2025-12-01 00:00:00 → 2026-02-28 23:59:59 UTC (~90 days). Split: train Dec–Jan, validation Feb.
- **dtypes:** match description.md, no surprises (timestamp Int64 µs, prices/amounts Float64, side/ticker String). `ticker` is String and constant → candidate to drop for memory.
- **ticker == filename, n_unique == 1:** true for all files (`perp:<sym>` on Binance, `<sym>` on Bybit) → safe to drop `ticker`.
- **Sample sanity:** side ∈ {buy, sell} (lowercase); BBO bid < ask, tight spreads (BTC ~0.1 ≈ 1.1 bps, ETH ~0.01 ≈ 0.03 bps); start-of-data prices BTC ~90.3k, ETH ~2990.
- **Flags for next phases:**
  - Trades have repeated identical timestamps (several rows per µs) → timestamp is not unique / strictly increasing; handle in Phase 2.
  - Bybit BTC liquidations (229k) > Binance BTC (114k) — venue asymmetry to characterize in Phase 6.
  - Trades ≫ BBO updates → many trades fall between quote changes (matters when aligning to mid later).

---

### Observations — Phase 2

- **Timestamp resolution is 1 ms, not 1 µs.** Every timestamp ends in `000` (ms stored ×1000). This drives the tie pattern below and means mid/quotes are only ms-granular.
- **Sortedness:** all Binance streams are strictly ascending. Bybit liquidations are NOT sorted (btc 63 / eth 46 decreasing steps) → must `sort` before any as-of join.
- **Same-ms fills (mislabelled "ties"):** 79% (btc) / 85% (eth) of trade rows share a timestamp with the previous row. These are **distinct fills** of one sweeping taker order (own price/amount, stepping through book levels), each printed at the same ms — not duplicate records. BBO and Binance liq have none. ⇒ timestamp is not a unique key for trades; keep **stable row order** for as-of joins and do **not** dedupe/aggregate them away.
- **Rates:** trades ~52/s (btc), ~91/s (eth); BBO ~13/s (both); liquidations 1.3–2.5k/day. Trades ≫ BBO (~4–7×).
- **Inter-arrival:** trade gaps mostly 1–100 ms; BBO gaps concentrated in 10–100 ms, none below 10 ms and no ties → BBO looks **rate-throttled** (~tens-of-ms cadence), not every-tick. Binance liq ~every few seconds; Bybit liq burstier (18% of gaps <10 ms, long tail to >100 s).
- **Coverage:** trades & BBO fully continuous (2160/2160 hours, no downtime). Binance liq has a few zero-event hours (normal sparsity). Bybit liq has many zero-event hours (btc 166 / eth 150) despite more total events → burstier and/or capture gaps — flag for Phase 6.
- **Seasonality:** trades peak ~13–15 UTC (US session) and weekdays > weekend; BBO is flat across hour-of-day and weekday → confirms BBO is a constant-cadence (throttled) feed while trades follow real activity.

**Implications for later phases:**
- mid (from BBO) is known only at ~tens-of-ms granularity → forward-fill is mandatory for markout (fine at 30/120/300 s horizons).
- Before as-of joins: sort Bybit liquidations; handle trade timestamp ties (stable order / aggregate per ms).
- Activity is session- and weekday-dependent → daily metrics (e.g., turnover constraint) carry strong calendar seasonality.

---

### Observations — Phase 3

- **Price / trend / drawdown:** the window is a **downtrend with a sharp crash**. BTC 90.4k → 66.9k (−25.9%, max DD −38.6%, range 60.0–97.8k); ETH 2996 → 1963 (−34.5%, max DD −49.3%, range 1746–3445). Both ranged/up into mid-Jan (BTC peak ~97.8k ≈ Jan 15), then sold off hard late-Jan → early-Feb (BTC ~60k ≈ Feb 4), choppy-low through Feb. **The crash straddles the train/val boundary** (train ends Jan 31; Feb = post-crash low-range regime).
- **Return tails:** strongly non-Gaussian. 1-min excess kurtosis 33.6 (BTC) / 91.9 (ETH); 0.1–99.9% moves ±~44 bps (BTC) / ±~64 bps (ETH). At 1h kurtosis drops to 7.5 / 8.5 (tails thin with aggregation but stay heavy); 1h extremes ±~300 bps (BTC) / ±~410 bps (ETH).
- **Volatility level & clustering:** annualized vol ~50–54% (BTC) / 67–74% (ETH), consistent across 1m/1h. Strong **clustering**: daily realized vol ~25–65% baseline (Dec–mid Jan), spiking to ~140% (BTC) / ~178% (ETH) during the late-Jan → early-Feb crash, then receding. ETH vol is above BTC throughout.
- **Vol seasonality:** intraday vol troughs ~04–11 UTC and peaks ~15 UTC (BTC ~12, ETH ~16 bps) — same shape as trade activity (US session). Weekday: higher Mon–Fri, drops on weekend. Calendar drives both vol and activity.
- **BTC–ETH:** tightly coupled — return corr 0.86 (1m) / 0.89 (1h); ETH vol ≈ 1.37× BTC; beta ≈ 1.2. Essentially **one risk factor**, ETH = an amplified version of BTC.
- **Implications for next phases:**
  - Regime shift at the train/val boundary → do not overfit thresholds to the calm pre-crash period; Feb (val) and the hidden test are different regimes.
  - Fat tails + vol clustering → markout will be dominated by crash / high-vol episodes; expect liquidations to cluster there (check in Phase 6).
  - One risk factor → signal logic likely transfers across BTC/ETH; cross-asset context is usable.
  - Vol and activity share a calendar seasonality (hour-of-day, weekday) → daily turnover and markout dispersion vary accordingly.

---

### Observations — Phase 4

- **Spread is ~1 tick almost always.** Median 0.013 bps (BTC) / 0.04 bps (ETH) = exactly 1 tick; `one_tick_% = 99.0 / 99.2`; p99 = 0.025 / 0.075 bps (≈2 ticks). In **ticks** both symbols are nearly identical; the bps gap (ETH wider) is just tick/price (1 tick ≈ 0.011 bps BTC / 0.033 bps ETH). Wider spreads decay fast (~10× per extra tick), tail to 15+ ticks at ~1e-4.
- **Economic implication (key):** half-spread capture ≈ 0.006–0.02 bps **≪ the 0.5 bps maker rebate**. So maker edge ≈ rebate − adverse selection, and **spread capture is irrelevant**. The task reduces to avoiding adversely-selected fills (bad markout), not capturing spread.
- **Spread over time:** flat baseline (~0.015 bps BTC, ~0.04 bps ETH) with sparse spikes; clearly more/larger spikes during the late-Jan → early-Feb crash (up to ~0.2–0.4 bps), but even stressed spreads stay < 0.5 bps. ETH always above BTC.
- **Spread seasonality is weak** (unlike vol/activity): nearly flat across hour-of-day and weekday, with only a tiny bump near the 15 UTC US-session peak. The book stays tight 24/7.
- **Top-of-book depth** ~354k USD (BTC) / 158k USD (ETH) median per side, log-normal, **bid ≈ ask (symmetric)**, with a small thin-depth tail. Our 100k USD notional clip is a meaningful fraction of L1 (esp. ETH ~63%) but usually below the full best-level size.
- **Book imbalance:** symmetric (bid/ask-heavy ≈ 50/50), mildly U-shaped — strongly one-sided (|imb|>0.9) ~19% (BTC) / 21% (ETH), near-empty side (|imb|>0.99) ~5%, balanced (|imb|<0.1) ~8%; the majority (~72%) is intermediate. Usable, symmetric, no directional bias.
- **Microprice ≈ mid.** microprice − mid = imbalance × half-spread, bounded to ±0.008 bps (BTC) / ±0.03 bps (ETH) — negligible vs markout. **Use mid as fair value;** microprice adds nothing here.
- **Data quality:** locked = crossed = 0% (bid < ask always). Mid/spread well-defined; no cleaning needed.
- **Implications for next phases:**
  - Edge = rebate − adverse selection → the filter must target bad markout, not spread.
  - Mid is the fair value for markout (microprice / L1 imbalance are negligible).
  - Spread widening is a rare, modest stress signal concentrated in the crash → likely co-located with liquidations / large moves (Phases 5–6).
  - Depth ~150–350k USD frames liquidation impact: liquidations larger than this must sweep multiple levels (Phase 6).

---

### Observations — Phase 5

- **Fills are tiny and heavy-tailed.** Median notional 253 USD (BTC) / 40 USD (ETH); mean 2996 / 1555 (mean ≫ median → fat right tail); p99 51k / 27k USD; tail reaches tens of millions. Only **0.25% (BTC) / 0.07% (ETH)** of fills exceed the 100k clip, but those few carry outsized weight. BTC fills run larger than ETH.
- **Sizes are quantized at round lots.** A few round amounts dominate the small end — BTC ~40% at a single size (0.002 BTC ≈ 180 USD), ETH clusters at 0.01–0.05; above ~0.05 coin it smooths into a continuum. ETH fills are larger in coin but smaller in USD (cheaper coin). Min lot visible (BTC ~60–100 USD, ETH ~2 USD).
- **No size asymmetry by side.** taker-buy and taker-sell notional distributions are identical → trade size carries no directional information.
- **Daily volume is huge and regime-dependent.** ~12–13 bn USD/day per symbol on average; baseline ~10–20 bn, spiking to ~45 bn (BTC) / 33 bn (ETH) at the early-Feb crash, calmer (~10–17 bn) afterwards; clear weekly dips. **Context: the 500k USD/day turnover floor is ~4–5 orders of magnitude below this → the constraint is effectively non-binding; we can filter very aggressively.**
- **Order flow is balanced, no persistent direction.** Taker-buy ≈ 49.6% of volume (tiny net-sell lean); daily OFI oscillates within ±0.07 around 0 with no persistent sign — aggressive direction flips day to day.
- **Price vs BBO confirms side semantics.** Taker buy 97–98% at/above ask, taker sell 97–98% at/below bid → `side` = taker side confirmed (maker-sign mapping correct). The residual ~2–3% wrong-side/inside is BBO staleness (throttled quotes on fast moves), larger for ETH; `inside` ~0.3–0.5% (a 1-tick book leaves no room).
- **Trade tempo.** Between distinct ms-moments: median gap 15.7 ms (BTC) / 13.7 ms (ETH), heavy-tailed (sharp decay from ~1 ms); ~11 (BTC) / 14 (ETH) trade-moments per second; same-ms ties 79% / 85%. Cadence (~tens of ms) is similar to the BBO update cadence.
- **Implications for next phases:**
  - Turnover constraint is essentially free → the problem is maximizing Score (avoiding bad markout), not keeping volume.
  - Weight (notional) is dominated by the rare large fills; the 100k clip caps that tail.
  - Size and side carry no standalone directional signal → edge must come from timing/context (liquidations), not trade size.
  - Use mid for markout; trade↔quote alignment is clean at the ~tens-of-ms scale (staleness negligible vs 30–300 s horizons).

---

### Observations — Phase 6

- **Frequency & size.** Counts/day: Bybit > Binance (BTC 2541 vs 1270; ETH 1780 vs 1464). Median liquidation ~1.1k USD (BTC) / 0.7–0.9k (ETH) — bigger than a normal fill (×4 BTC, ×18 ETH) but still small; heavy tail (mean ~11–13k, p99 ~150–200k USD). Max single print: Binance ~15M USD vs Bybit ~3–4M → Binance has the fatter single-print tail.
- **Directional pressure is net SELL.** Forced-buy share only 44% (Binance) / 30–33% (Bybit) of both count and notional → liquidations are predominantly forced **sells** (longs liquidated) = net downward pressure, consistent with the bear/crash. Bybit is even more sell-skewed.
- **Feed granularity differs sharply (KEY finding).** Binance liquidations are **throttled to ≥1 s**: median inter-arrival 4 s, ~0% within 1 s, with a pile-up exactly at 1 s (the Binance forceOrder stream is ~1/sec, aggregated/sampled). Bybit is **raw and bursty**: median 60–90 ms, ~80% within 1 s, ~55% within 100 ms → genuine cascades are visible only in Bybit.
- **Net-pressure magnitude: Bybit ≫ Binance.** Daily net pressure spikes to −200M+ USD (Bybit) during the crash vs only ±~20M (Binance) → Binance undercounts cascade volume (throttling drops events); **Bybit captures the full cascade**. The big down-spikes (net forced selling) align with the late-Jan → early-Feb crash.
- **Venues co-occur:** hourly liquidation notional Binance↔Bybit corr 0.71 (BTC) / 0.64 (ETH) → the same market-wide events hit both, though some hours are single-venue.
- **Liquidations cluster in volatility/crash:** daily liquidation notional vs daily realized vol corr 0.78 (BTC) / 0.77 (ETH); crash days are both extreme-liquidation and extreme-vol. Liquidations live exactly where the fat markout tails are (Phase 3).
- **Single prints rarely move the book:** only 0.25–1.15% of liquidations exceed the median L1 depth → impact is a **cascade** phenomenon, not single events. (Bybit-vs-Binance-depth is a proxy; no Bybit book.)
- **Implications for the signal phase:**
  - Build the signal on **aggregated liquidation pressure over a window** (cascade intensity / net side), not single prints.
  - **Bybit = the rich cascade signal** (raw, full magnitude) but lags +200 ms; **Binance = throttled/undercounting** but same-venue (no latency). Use both, accounting for Binance throttling.
  - Liquidations concentrate in high-vol / crash periods and are net-sell → that is the regime where adverse markout dominates and the filter should act.

---

### Observations — Phase 7

- **Binance liq vs mid:** prints sit on the correct side ~100% (buy ≥ mid, sell ≤ mid); the offset is a near-constant ~±39 bps → a **mechanical liquidation-buffer price, not realized impact**.
- **Bybit liq vs Binance mid:** offsets ~±40–50 bps, matching the buffer scale → the **cross-venue price gap is small; Binance and Bybit track the same price process**. (Median is negative only because Bybit liqs are mostly sells; the measure is contaminated by Bybit's own buffer, the missing Bybit book, and the deliberately-unapplied +200 ms.)
- **Clock:** every Binance liquidation coincides with a Binance trade at the same ms (median gap 0, 100% within 100 ms) → Binance streams share **one clock**; safe to as-of join on `timestamp`.
- **Verdict:** all sources are mutually consistent — same asset / price process, same clock. Liquidation `price` is a service/buffer value → for the signal use **timing + side + notional**, and take price moves from BBO mid.

---

## EDA — Summary & implications for the signal

**Data.** 3 months, BTC/ETH perps. Binance trades / BBO (L1) / liquidations + Bybit liquidations. Timestamps are ms-resolution (µs×1000), one shared clock, full coverage, no locked/crossed books. Quirks: trades are ~80% same-ms ties (sweep fills, not duplicates); Bybit liquidations are unsorted (sort before as-of joins).

**Market structure.** The book is ultra-tight (~1-tick spread, ~0.01–0.04 bps ≪ the 0.5 bps maker rebate) → maker edge = rebate − adverse selection; mid ≈ microprice → use mid. Returns are fat-tailed with clustered volatility; the window is a downtrend with a crash (late-Jan → early-Feb) straddling the train/val boundary. BTC and ETH are one risk factor (corr ~0.9) → a signal should transfer across them.

**Flow & constraint.** ~12–13 bn USD/day volume → the 500k USD/day turnover floor is effectively non-binding (we can filter aggressively; the problem is maximizing Score, not keeping volume). Trade size and side carry no standalone directional information; weight is dominated by rare large fills.

**Liquidations (the signal source).** Net-sell, concentrated in the crash / high-vol regime (daily corr with vol ~0.78); impact is cascade-driven (single prints are small vs L1 depth). Feeds differ: **Binance is throttled to ≥1 s** (undercounts cascades, but no latency); **Bybit is raw / bursty** (captures the full cascade) but is available +200 ms late. Liquidation `price` is a buffer/service value (~±0.4% from mid) → use **timing + side + notional**, not price; take price moves from BBO mid.

**Next (signal phase — out of scope here).** Build features from windowed, aggregated liquidation pressure (net side × notional, both venues, Bybit +200 ms) around each trade; target maker markout at 30 / 120 / 300 s; choose a filter/threshold that maximizes Score while clearing the (easy) turnover floor; validate on February and mind the regime shift.
