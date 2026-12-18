### Reading the selection

**What was selected.** Of 305 candidates, 60 are used: the 21 baseline features plus 39 additions.
- Only the 60-feature cap and the two correlation filters bind (counts by category in the table above): candidates are dropped either because they duplicate a baseline feature or because they duplicate an addition with a higher |ICIR|; the rest were still waiting when the cap was reached.
- The |ICIR| ≥ 0.05 floor and the sign-stability test never bind, because every factor visited before the cap passed both.
- The weakest addition has a burn-in |ICIR| of about 0.2, and the selected set is genuinely diverse (median |ρ| = 0.10).

**Composition of the additions:**
- 25 Alpha101;
- 4 candlestick / intraday;
- 3 technical indicators (RVI, DDI, …);
- 3 volatility (residual up and down semi-volatility, semibeta);
- 1 each of residual momentum, Amihud illiquidity, the Ulcer index and the formulaic factor `gp_alpha6`.

None of the relation or network features made the cut. Their burn-in |ICIR| was lower, or they were collinear with sector-neutral reversal signals that had already been selected.

**One economic theme dominates: where the close sits within the recent price range.** The strongest additions measure this in several ways:
- `alpha054` is the position of the close inside the day's high-low range, scaled by O/C;
- `alpha042` and `vc_1m` are the close relative to the VWAP proxy;
- `alpha038` and `gp_alpha6` are the close relative to the open and to (H+L);
- `will_lo_mean` is the lower Williams shadow;
- `alpha005` and `alpha030` capture short-run up-and-down streaks.

The signs point the same way as the baseline's `rev_1w` and `rev_2w` (burn-in ICIR ≈ +0.28): stocks that closed weak inside their range over the last days outperform the next week. This is the **short-term reversal premium earned by liquidity providers**, which remains measurable at a weekly horizon for large caps. My prior that Alpha101 signals, designed for holding periods of 0.6–6.4 days, would decay at weekly frequency was wrong for 2001–05.

**Two warnings temper this.**
1. **The decay is already visible inside the burn-in period.** For most of the top Alpha101 factors the 2004–05 mean IC is roughly half the 2001–03 mean (e.g. `alpha005`: 0.095 → 0.025; `alpha035`: 0.072 → 0.019). Short-term reversal profits are known to have shrunk as liquidity provision became cheaper. The out-of-sample IC by sub-period (Part 8) shows the same pattern.
2. **Multiple testing.** Screening ~305 candidates guarantees some lucky winners. The top additions have burn-in *t*-statistics of 4.5–7.8, comfortably above the *t* > 3 hurdle suggested for factor mining, and the sign-stability filter removes factors whose effect reverses. The selection is nevertheless optimistic by construction, which is why it is frozen before 2006 and never revised with out-of-sample data.

**Point-in-time checks that affected the pool:**
- 98 level-dependent factors are computed on as-traded prices.
- Every statistic in this section uses only the universe of the week in question.
