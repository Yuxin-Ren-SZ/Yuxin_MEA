# ML Burst Detection — Algorithm Reference

End-to-end description of the machine-learning burst detector, from spike trains
to the final three-level burst hierarchy. Covers feature computation, HDBSCAN
clustering, burst-cluster selection, temporal merging, and event materialization.

**Source modules**
- Orchestrator: `src/yuxin_mea/analysis/ml_burst_detector.py` (`compute_ml_bursts`)
- Features: `src/yuxin_mea/analysis/ml_burst_features.py` (`build_feature_matrix`)
- Per-unit HMM: `src/yuxin_mea/analysis/ml_burst_hmm.py` (`fit_all_units`)
- Clustering + merge: `src/yuxin_mea/analysis/ml_burst_cluster.py`
- Shared merge helpers: `src/yuxin_mea/analysis/burst_common.py`
- Config: `MLBurstConfig` (`ml_burst_detector.py`), task defaults in
  `src/yuxin_mea/tasks/ml_burst_detection.py`

**Input.** A dict `spike_times[unit_id] -> np.ndarray` of spike timestamps (seconds)
for one well, plus the recording start/end. **Output.** Three pandas DataFrames —
`burstlets`, `network_bursts`, `superbursts` — written as pickles, plus
`metrics.json`, `diagnostics.json`, `plot_signals.npy`, and (when `debug=True`)
`debug_trace.pkl`.

---

## Pipeline overview

```
spike_times
  │
  ├─ 1. Binning            → bin_size, bins, t_centers
  ├─ 2. Per-unit HMM       → fits, posteriors (burst-state prob per unit per bin)
  ├─ 3. Feature matrix     → X  (n_bins × 26), feature_names
  ├─ 4. Clustering         → z-norm → (UMAP) → HDBSCAN → labels per bin
  │      Burst selection   → burst_labels  (which clusters = burst)
  │      Burst mask        → boolean per-bin mask
  ├─ 5. Temporal merge     → morphological closing + valley merge → candidates
  ├─ 6. Burstlets          → materialize candidates + soft llr gate   [Level 1]
  └─ 7. Hierarchy merge    → network_bursts [Level 2] → superbursts   [Level 3]
```

---

## 1. Binning

`compute_ml_bursts` lines ~287-304.

- **Adaptive mode** (default, `bin_size_mode="adaptive"`): `bin_size` =
  `median(log10 ISI)` over all units, converted to ms and clamped to **[10, 30] ms**
  (`_adaptive_bin_size_s`). Also yields `biological_isi_s`, the raw median ISI,
  which scales every downstream gap.
- **Fixed mode**: `bin_size = fixed_bin_size_s` (default 0.02 s); `biological_isi_s`
  is set equal to the bin size.

Derived quantities:
- `bins` = edges, `t_centers` = bin centers, `n_bins` = count.
- `sigma_fast = clip(isi_bins, 1, 2)`, `sigma_slow = clip(5·isi_bins, 3, 8)` —
  Gaussian smoothing widths for the population signals.
- `burstlet_merge_gap_s = 3.0 · biological_isi_s`
- `network_merge_gap_s = max(10.0 · biological_isi_s, network_merge_gap_min_s)`
  (`network_merge_gap_min_s` default 0.75 s).

A spike-count matrix `spike_matrix` (n_units × n_bins) is built once and reused.

---

## 2. Per-unit HMM

`fit_all_units` (`ml_burst_hmm.py`). For each unit, fit a **2-state Hidden Markov
Model** (background vs burst) on its binned spike counts via Baum-Welch EM.

- States have Poisson emission rates `λ_bg` and `λ_burst`.
- A fit is **rejected** if `λ_burst / λ_bg < hmm_min_rate_ratio` (default 1.5), or
  if the unit has fewer than `hmm_min_spikes` (default 50) spikes.
- Output per unit: `posteriors[u]` = P(burst state | counts) per bin, plus the
  fitted rates used later for the LLR features.

Population signals computed here and carried to the output events:
- `pfr = spike_counts_total / bin_size` (population firing rate)
- `participation_raw = active_unit_fraction` — divided by **all** units, unlike the
  `participation` feature (§3.4), which divides by fit units
- `ws_sharp = gaussian_filter1d(participation_raw, sigma_fast)` — sharp synchrony
- `ws_smooth = gaussian_filter1d(rate_per_unit, sigma_slow)` — smooth rate

At least one unit must fit, else `MLBurstError`.

---

## 3. Feature matrix (26-D)

`build_feature_matrix` (`ml_burst_features.py`). Produces `X` of shape
`(n_bins, 26)` and `feature_names`. Each row describes one time bin; each column is one
feature below. Before clustering every column is z-normalised against background bins
(§4a), so the raw units (Hz, counts, nats) do not matter to HDBSCAN; they matter only for
reading the values.

### 3.1 Terms used below

- **Bin / Δt** — the time step. Adaptive: the median inter-spike interval of the well,
  clamped to 10–30 ms (often at the 30 ms cap). One feature row per bin.
- **Unit** — one sorted neuron (curated cluster). "All units" = every unit in the well.
- **Fit unit** — a unit whose own HMM was accepted: ≥ 50 spikes and λ_burst / λ_bg ≥ 1.5
  (§2), and the fit converged. Typically about 80% of units. Features built from the HMM use fit units only;
  skipped units are left out (NaN) and do not count.
- **λ_bg, λ_burst** — the unit's resting and burst firing rates (Hz), the two Poisson rates
  its HMM learned.
- **Posterior p** — for one fit unit and one bin, the HMM's probability that the unit is in
  its burst state. Computed by forward–backward over the whole recording, so it uses spikes
  both before and after the bin and is already smooth in time.
- **Across units: mean / std / q90** — for a per-unit quantity, the average, the spread
  (population standard deviation) and the 90th percentile over units in that bin.
  q90 = "the value the most active 10% of units reach".
- **ISI** — inter-spike interval, the time between two consecutive spikes of one unit.
- **`d` prefix — two meanings.** In `dfr` it means *relative to rest* (ΔFR). In
  `dPFR`, `dParticipation` and `dLLR` it means *change over time* (a derivative).
- **Ranking feature** — the column set by `cluster_ranking_feature` (default
  `post_frac_gt_0_5`) becomes the **ranking signal** that drives every "is this a burst"
  and "is this valley deep enough" decision downstream (§3.3, §4d).
- **R16** — the proposed 16-feature set that drops 10 near-duplicates
  (`doc/ml_burst_feature_redundancy.md`). Production still uses all 26.

### 3.2 Quick reference

"Built from" follows the dependency classes in `doc/ml_burst_feature_redundancy.md`:
12 of the 26 features need the HMM (posterior or λ).

| Feature | Stands for | One line | Built from | Units used | R16 |
|---|---|---|---|---|---|
| `post_frac_gt_0_5` | posterior: fraction > 0.5 | share of fit units the HMM calls "bursting" | HMM posterior | fit | **kept** (ranking feature) |
| `post_mean` | posterior mean | average burst probability | HMM posterior | fit | dropped → `post_frac_gt_0_5` |
| `post_std` | posterior std | how much units disagree | HMM posterior | fit | dropped → `post_frac_gt_0_5` |
| `post_q90` | posterior 90th percentile | burst probability of the most convinced units | HMM posterior | fit | kept (looser tier) |
| `post_entropy` | posterior entropy | how undecided the HMMs are | HMM posterior | fit | kept |
| `PFR` | population firing rate | total spikes per second, all units summed | counts | all | kept |
| `participation` | participation | how many units fired at least once | counts | all ÷ fit ¹ | dropped → `PFR` |
| `FF0`–`FF3` | Fano factor at 4 time scales | how unevenly spikes are spread across units | counts | all | `FF1` dropped (= `FF0`); others kept |
| `llr_hmm_mean` | log-likelihood ratio, mean | evidence for "burst rate" over "rest rate" | HMM λ | fit | kept |
| `llr_hmm_std` | LLR spread | — | HMM λ | fit | dropped → `llr_hmm_mean` |
| `llr_hmm_q90` | LLR 90th percentile | evidence among the most active units | HMM λ | fit | kept (looser tier) |
| `inv_isi_mean` | inverted ISI, mean | instantaneous firing speed (1/ISI) | spike times | all | kept |
| `inv_isi_std` | inverted ISI, spread | — | spike times | all | dropped → `inv_isi_mean` |
| `cv_isi_mean` | coefficient of variation of ISI | local irregularity of spike timing | spike times | all | kept |
| `lv_mean` | local variation (Shinomoto) | local irregularity, robust to rate changes | spike times | all | kept |
| `dfr_unit_mean` | ΔFR relative to rest, mean | firing as a multiple of each unit's resting rate | HMM λ | fit | dropped → `llr_hmm_mean` |
| `dfr_unit_std` | ΔFR spread | — | HMM λ | fit | dropped → `llr_hmm_mean` |
| `dPFR_short` / `_long` | change in PFR | rising (+) or falling (−) population rate | counts | all | kept |
| `dParticipation_short` / `_long` | change in participation | — | counts | all ÷ fit ¹ | dropped → `dPFR_*` |
| `dLLR_short` / `_long` | change in `llr_hmm_mean` | rising or falling burst evidence | HMM λ | fit | kept (`_long` looser tier) |

¹ Numerator counts all units, denominator is the number of fit units (see `participation`).
It is classed HMM-free because it never reads the HMM's output, but it does depend on
which units the HMM accepted.

"Looser tier" = correlated 0.8–0.94 with a kept feature; kept in R16, dropped in the
13-feature test set R13, which lost bursts.

### 3.3 HMM posterior features (5)

Per fit unit u, per bin t: `p_u(t)` = P(unit u in burst state at t | all its counts).

```
post_frac_gt_0_5 = (# fit units with p_u > 0.5) / (# fit units)
post_mean, post_std, post_q90 = mean, std, 90th percentile of p_u over fit units
post_entropy = mean over fit units of  −p·ln p − (1−p)·ln(1−p)
```

- `post_frac_gt_0_5` turns each unit's probability into a yes/no vote and counts the yes
  votes. It is the detector's **ranking feature**: it decides which clusters are "burst",
  defines the background used for z-normalisation, and each event's `posterior_peak`
  (its maximum within the event) is the gate value (≥ 0.4).
- Entropy is 0 when a unit's HMM is certain (p near 0 or 1) and peaks at ln 2 ≈ 0.69
  when p = 0.5. High `post_entropy` = many units are "in between", typically at burst
  onsets and offsets. In a few sampled real wells its maximum was about 0.4.
- Example, two fit units with p = 0.5 and 0.9: `post_frac_gt_0_5` = 0.5 (only the 0.9
  unit counts; 0.5 is not > 0.5), `post_mean` = 0.70, `post_std` = 0.20,
  `post_q90` = 0.86, `post_entropy` = 0.51.
- Redundancy: unit posteriors sit close to 0 or 1, so the mean and the fraction above 0.5
  are nearly the same number (ρ 0.965); the std rises with them over the range most bins
  occupy (ρ 0.963).

### 3.4 Population features: PFR and participation (2)

```
PFR(t)           = (total spikes of all units in bin t) / Δt                    [Hz]
participation(t) = (# units, of all units, with ≥ 1 spike in t) / (# fit units)
```

- **PFR, population firing rate** = how busy the whole well is right now. It is the summed
  rate, not a per-unit average: 100 units each firing 1 Hz give PFR ≈ 100 Hz. Medians in
  a few sampled wells were 0–130 Hz.
- **Participation** = how widespread the activity is: the share of units that fired in
  this bin. Example: 20 units fire in a bin of a well with 23 fit units → 0.87.
- Quirk: because the numerator counts all units and the denominator only fit units,
  participation can exceed 1 (1.36 seen in a well with 56 units, 25 fit).
- Redundancy: in a 10–30 ms bin a unit almost never fires twice, so total spikes ≈ number
  of units that fired; PFR and participation are ρ 0.998.

### 3.5 Fano factor at four time scales: FF0–FF3 (4)

For time scale `s = clip(m · Δt, 5 ms, 100 ms)` with m = 0.5, 1, 2, 5:

```
cut the recording into windows of length s
in each window, count spikes per unit:  c_1 … c_N   (all units)
FF = variance(c_1 … c_N) / mean(c_1 … c_N)          (across units, not over time)
copy the window's value to every bin inside it, then smooth (σ = 1.5 bins)
```

- **Fano factor** = variance divided by mean. Here it is taken *across units* within one
  window, so it measures how unevenly the window's spikes are shared out: whether many
  spikes come from a few units, or one each from many.
- 0 = silence, or every unit fired exactly the same number of spikes. Higher = a few units
  carry most of the spikes. Example: 4 units with counts 3, 0, 0, 1 → mean 1, variance 1.5,
  FF 1.5. Counts 1, 1, 1, 1 → FF 0.
- Do not read 1 as the "Poisson" value here. That holds only if all units share one rate;
  rate differences between units push FF up, and silent windows (FF 0) pull the smoothed
  value down. Medians in a few sampled wells were 0.2–1.0.
- Four scales because a short burstlet stands out at fine scales, while a long network
  burst shows at all of them. With Δt = 30 ms the scales are 15, 30, 60 and 100 ms (150 is
  capped).
- **`FF0` ≡ `FF1` (known bug).** The windows are built by summing the existing bins, so
  a window shorter than one bin (m = 0.5) cannot split a bin. Each bin lands whole in one
  half-width window, and FF0 reproduces FF1 exactly. Every stored trace has the two
  columns bit-identical; R16 drops `FF1`.

### 3.6 Log-likelihood ratio: llr_hmm_mean / _std / _q90 (3)

Per fit unit with spike count n in the bin:

```
LLR_u = 2 · [ n · ln(λ_burst / λ_bg)  −  (λ_burst − λ_bg) · Δt ]
```

then mean, std and 90th percentile over fit units. Units with λ_burst ≤ λ_bg are left
out.

- **LLR** = how much better this bin's count is explained by the unit's burst rate than by
  its resting rate, using a Poisson model. > 0 favours "burst", < 0 favours "rest". It is
  the same comparison the HMM makes, but for one bin alone, without the HMM's memory of
  neighbouring bins.
- Example, Δt = 25 ms, unit A (λ_bg 2 Hz, λ_burst 20 Hz): 0 spikes → −0.90, 1 spike →
  +3.71, 2 spikes → +8.31. Unit B (10 → 30 Hz): −1.00, +1.20, +3.39. One spike is
  stronger evidence for a unit whose burst rate is far above its resting rate.
- `llr_hmm_mean` is also read by event scoring: each event's `llr_aggregate` and
  `llr_peak` are its mean and max over the event.
- Redundancy: LLR is a straight-line function of the count n, so the std rises with the
  mean (ρ 0.992). `llr_hmm_q90` is 0.94 with the mean but only 0.84 with `PFR`, so it
  stays in R16 as a looser-tier feature.

### 3.7 Spike-timing (ISI) features (4)

These use exact spike times of **all** units, not bin counts, and average over all units
with a plain mean: a unit with nothing to report in that bin counts as 0. That makes each
of them rise with activity as well as with timing.

```
inv_isi:  for each pair of consecutive spikes of a unit, 1/ISI is placed in the bin
          containing the pair's midpoint (several in one bin → their average; none → 0)
          inv_isi_mean, inv_isi_std = mean and std over all units
CV_u  = std(ISI) / mean(ISI)                              over that unit's ISIs whose
LV_u  = mean of 3·(I_k − I_k+1)² / (I_k + I_k+1)²         later spike falls within ±12 bins
          cv_isi_mean, lv_mean = mean over all units       (needs ≥ 2 ISIs for CV, else 0)
```

- **Inverted ISI** = instantaneous firing speed. Example: spikes at 1.000 s and 1.050 s →
  ISI 50 ms → 20 Hz, placed in the bin holding 1.025 s. After averaging over all units
  (most have no ISI midpoint in a given bin), medians in a few sampled wells were 0–0.3 Hz; the feature is
  high only when many units fire rapidly at the same moment.
- **CV (coefficient of variation) of ISI** = how irregular a unit's spike timing is
  around this moment, over a ~25-bin window (≈ 0.25–0.75 s). For one unit: 0 = clock-like,
  ≈ 1 = random (Poisson), > 1 = clustered spikes.
- **LV (local variation, Shinomoto)** = the same idea but compares each ISI only to the
  next one, so a slow change in rate does not count as irregularity. For one unit: 0 =
  regular, ≈ 1 = Poisson, > 1 = bursty.
- Because silent units contribute 0, the averages sit well below the single-unit values
  (medians 0.04–0.33 in a few sampled wells) and go up when more units are active. They correlate
  ρ ≈ 0.6–0.7 with the posterior features, so read them as "irregular firing *and* activity",
  not as pure regularity measures.
- Redundancy: `inv_isi_std` grows with `inv_isi_mean` (ρ 0.989); dropped in R16.

### 3.8 ΔFR relative to rest: dfr_unit_mean / _std (2)

Per fit unit:

```
dfr_u = (n / Δt − λ_bg) / λ_bg
```

then mean and std over fit units.

- **dfr, delta firing rate** = the unit's firing in this bin as a multiple of its own
  resting rate. 0 = at rest, −1 = silent, large positive = far above rest. Not a time
  derivative.
- Example, Δt = 25 ms: unit A (λ_bg 2 Hz) with 1 spike → (40 − 2)/2 = 19; with 0 spikes →
  −1. Unit B (λ_bg 10 Hz) with 1 spike → 3. Dividing by each unit's own resting rate means
  quiet units dominate the mean.
- Redundancy: like LLR, dfr is a straight-line function of the count, only with different
  per-unit weights, so `dfr_unit_mean` vs `llr_hmm_mean` ρ = 0.974 and `dfr_unit_std`
  0.961. Both dropped in R16 in favour of `llr_hmm_mean`.

### 3.9 Temporal derivatives (6)

For each of `PFR`, `participation` and `llr_hmm_mean`:

```
d(t)   = signal(t) − signal(t−1)                     (change per bin)
_short = Gaussian-smooth(d, σ = 1.5 bins)            ≈ change over ~2–3 bins
_long  = Gaussian-smooth(d, σ = 8 bins)              ≈ change over ~0.5 s at 30 ms bins
```

- Positive = the signal is rising (burst onset); negative = falling (burst offset); ≈ 0 on
  a plateau or at rest. Units are change *per bin* (e.g. Hz per bin for `dPFR`), not per
  second.
- These are the only features that separate onsets from offsets; they correlate ≈ 0
  with every level feature.
- `dLLR_*` derive from `llr_hmm_mean`, so they depend on the HMM λ.
- Redundancy: `dParticipation_*` copy `dPFR_*` (ρ 0.988 short, 0.994 long), because the
  underlying signals are near-identical. `dLLR_long` vs `dPFR_long` is 0.83 (looser tier).

---

## 4. Clustering and burst-cluster selection

`cluster_bins` (`ml_burst_cluster.py:164`).

### 4a. Z-normalization

- `bg_mask` = bins in the bottom `background_quantile` (default 0.5) of the
  ranking feature.
- `X_norm = (X − μ_bg) / σ_bg`, where μ, σ are computed over the background bins
  only. This centers the feature space on resting activity.

### 4b. Embedding (`cluster_embedding_mode`)

- `"none"`: cluster `X_norm` directly (optionally PCA-reduced).
- `"umap"` (used in current runs): embed `X_norm` with UMAP
  (`umap_n_neighbors`=30, `umap_min_dist`=0.0, `umap_n_components`=5). Rationale:
  in raw space the burst is a low-density filament HDBSCAN dumps into noise; UMAP
  collapses it into a dense region HDBSCAN can recover. Falls back to `X_norm` if
  `umap-learn` is unavailable.

### 4c. HDBSCAN

`hdbscan.HDBSCAN` with `min_cluster_size`=30, `min_samples`=5,
`cluster_selection_epsilon`=0.0, `cluster_selection_method`="eom",
`metric`="euclidean". Output: integer `labels` per bin (`-1` = noise).

> Note: if `import hdbscan` fails, the code silently falls back to a hard
> threshold on the ranking feature at `fallback_posterior_threshold` (0.3), and
> `diagnostics["cluster_decision"] == "fallback_threshold"` for every well. Check
> this flag before trusting cluster structure.

### 4d. Cluster ranking

Each cluster is ranked by the **mean of its ranking feature** (in raw, not
z-normed, space). Produces `cluster_rank = {cluster_id: mean_score}`, descending.

### 4e. Burst-cluster selection — `_select_burst_clusters`

Burst is **multi-cluster** (the burst trajectory fragments across the manifold):

```
top, top_score = highest-ranked cluster and its score
base = ranking_values[ranking_values <= median(all)]          # background half
med  = median(base);  mad = median(|base − med|)
thr  = med + burst_mad_scale · max(mad, 1e-6)                  # burst_mad_scale = 3.0
thr  = max(thr, med + 0.25·(top_score − med))                 # MAD-floor
burst_labels = {top} ∪ {c : cluster_rank[c] > thr}
```

The MAD-floor prevents over-selection when the background MAD collapses to ~0.
**This selection step is the sole determinant of burst-vs-rest at the bin level**
— and the main lever for over/under-detection.

### 4f. Burst mask — `burst_bin_mask`

```
mask_pre_merge = np.isin(labels, burst_labels)
```
Boolean per-bin mask. At this point only cluster membership matters; temporal
continuity has not been considered yet.

---

## 5. Temporal merge — `temporal_merge`

Turns the per-bin mask into time-extent candidates. Two steps.

### 5a. Morphological closing — `_binary_closing_1d(mask, closing_bins)`

1D closing (dilate then erode), `closing_bins` default 3. **Fills gaps shorter
than `closing_bins` bins (~90 ms)**; longer gaps survive. Each remaining run of
`True` becomes a candidate `{start, end, start_idx, end_idx}` via
`_mask_to_candidates`. Output mask: `closed_mask`.

### 5b. Valley merge — `_iter_merge`

First set the merge threshold from the background (bins outside `closed_mask`):

```
bg = ranking_signal[~closed_mask]
threshold = median(bg) + merge_mad_scale · max(MAD(bg), 1e-6)   # merge_mad_scale = 0.75
```

Then walk candidates left to right; merge `cur` and `nxt` when
`gap ≤ gap_s` **AND** the valley between them passes one of:

1. No bins in the valley (truly adjacent) → fire if `gap ≤ bin_size`.
2. `gap ≤ gap_tolerance_bins · bin_size` (default 0; disabled) → fire regardless.
3. Valley minimum `vm ≥ merge_floor_frac · threshold` (`merge_floor_frac`=0.70) —
   the relaxed "still in burst regime" criterion.

Here `gap_s = burstlet_merge_gap_s = 3 · biological_isi_s`. Returns the merged
candidate list, `closed_mask`, and the effective `threshold`.

---

## 6. Burstlets (Level 1) + soft gate

`compute_ml_bursts` lines ~392-452.

Each candidate is materialized into a burstlet record with these columns:

```
start, end, duration_s, peak_synchrony, peak_time, synchrony_energy,
participation, total_spikes, burst_peak, fragment_count,
llr_aggregate, posterior_peak, posterior_mean, ff_peak
```

- `peak_synchrony`/`peak_time` from `ws_sharp`; `burst_peak` from `pfr`.
- `posterior_peak`/`posterior_mean` from the ranking signal over the event.
- `llr_aggregate` = mean of `llr_hmm_mean` over the event.

**Soft modulation gate** (`min_burst_modulation`, default 0.1): drop any burstlet
whose `llr_aggregate < min_burst_modulation`. This is the one place real
population modulation (LLR) is required, but the threshold is low.
`burst_modulation_index` = max `llr_aggregate` across burstlets (reported in
diagnostics).

Result: `burstlets_raw` = **Level 1**.

---

## 6b. Burst typing (second-stage clustering) — `ml_burst_typing`

The stage-4 HDBSCAN clusters *bins*. Stage 6b clusters the *detected bursts*
themselves so each burst gets an integer **`burst_type`** label — because one
well can hold qualitatively different bursts (e.g. short sharp vs long
sustained). Runs **per well** on the post-gate `network_bursts`, controlled by
`burst_typing_*` params. Disabled → no `burst_type` column.

**Per-burst feature vector** (`build_burst_feature_matrix`):

- Scalars: `duration_s`, `within_burst_fr` (= `total_spikes / duration_s`),
  `participation`, `llr_aggregate`, `posterior_peak`, `posterior_mean`,
  `ff_peak`, `n_distinct_clusters` (= `len(cluster_ids)`).
- Composition: `cluster_ratio_<c>` for every bin-level HDBSCAN id `c` present in
  the well = fraction of the burst's bins assigned to `c` (incl. `-1` noise).
  Each burst's ratios sum to 1. This is "the cluster ids and their ratio in the
  burst". Cluster ids are well-local, so typing is per-well by construction.

**Clustering** (`cluster_bursts`): columns are z-normed (heterogeneous units),
then **assign-all** clustering labels every burst — KMeans (k by max silhouette,
default) or GMM (`covariance_type="diag"`, k by min BIC). `burst_typing_k > 0`
fixes k; `0` auto-selects over `2..min(burst_typing_max_k, n_bursts-1)`.

**Guards** (per-well N is small, ~10-135): `n_bursts < burst_typing_min_bursts`
→ all bursts get type 0, `skipped_reason="too_few_bursts"`; identical rows / no
valid k≥2 → `"degenerate"`. Seeded by `burst_typing_random_state` (42).

Diagnostics carry a `burst_typing` block: `{method, k, score, per_type_counts,
skipped_reason, feature_names}`.

---

## 7. Hierarchy merge — network_bursts (L2) and superbursts (L3)

Two further passes with increasing gap and stricter valley criteria. Both finalize
merged groups via `_ml_finalize_event`, which aggregates sub-events and recomputes
quality columns (`n_sub_events`, `fragment_count`, posterior/llr/ff peaks).

### 7a. network_bursts — `_merge_strict_local`

- Gap: `nxt.start − cur.end ≤ burstlet_merge_gap_s` (= 3 · isi).
- Valley: `vm ≥ threshold` (stricter than `_iter_merge`'s `floor_frac · threshold`).
- Adjacent burstlets passing both are merged into one network burst.

Result: **Level 2**. (When burstlets are already well separated, L2 == L1.)

### 7b. superbursts — `_merge_clustered_local`

- Gap: `≤ network_merge_gap_s` (= max(10 · isi, 0.75 s)).
- Valley: `baseline < vm < threshold` — a shallow dip between two network bursts.
- **Keep only merged events with `n_sub_events ≥ 2`** (must genuinely combine ≥2
  network bursts).

Result: **Level 3** (often empty when bursts are isolated).

---

## 8. Outputs

Written by `PickleBurstOutputWriter` to
`{output_root}/{recording_key}/{rec}/{well}/ml_burst_detection/`:

| File | Contents |
|------|----------|
| `burstlets.pkl`, `network_bursts.pkl`, `superbursts.pkl` | The three DataFrames (schema above). |
| `metrics.json` | Per-level `{n_events, total_duration, ...}`. |
| `diagnostics.json` | `adaptive_bin_ms`, `biological_isi_s`, `cluster_decision`, `cluster_embedding_mode`, `cluster_n_clusters`, `cluster_burst_label(s)`, `cluster_ranking`, `merge_threshold`, `burstlet/network_merge_gap_s`, `ranking_feature`, `burst_modulation_index`, `feature_names`, `burst_typing` (§6b), … |
| `plot_signals.npy` | `t`, `participation_signal` (ws_sharp), `rate_signal` (ws_smooth), `ranking_signal`, `ff_signal`, `llr_signal`, `posterior_matrix_mean`, burst peak times/values, `merge_threshold`. |
| `debug_trace.pkl` *(debug)* | `MLBurstTrace`: `feature_matrix`, `posterior_matrix`, `hdbscan_labels`, `hdbscan_probabilities`, `cluster_ranking`, `burst_labels`, `burst_mask_pre_merge`, `burst_mask_post_closing`, `candidates_pre_hierarchy`, scaler stats, etc. |

---

## 9. Key parameters

| Parameter | Default | Stage | Effect |
|-----------|---------|-------|--------|
| `bin_size_mode` / `fixed_bin_size_s` | adaptive / 0.02 | 1 | Time resolution. |
| `hmm_min_rate_ratio` | 1.5 | 2 | Reject weak HMM fits. |
| `cluster_ranking_feature` | `post_frac_gt_0_5` | 3-7 | Signal driving all burst/valley decisions. |
| `cluster_embedding_mode` | `umap` | 4b | Raw vs UMAP clustering space. |
| `hdbscan_min_cluster_size` / `min_samples` | 30 / 5 | 4c | Cluster granularity. |
| `burst_mad_scale` | 3.0 | 4e | Burst-cluster selection threshold (× MAD). |
| `closing_bins` | 3 | 5a | Gap filled inside burst mask (over-merge risk). |
| `merge_mad_scale` | 0.75 | 5b | Valley merge threshold (× MAD). |
| `merge_floor_frac` | 0.70 | 5b | Relaxed valley floor for burstlet merge. |
| `network_merge_gap_min_s` | 0.75 | 7b | Floor on superburst gap. |
| `min_burst_modulation` | 0.1 | 6 | Soft LLR gate on burstlets. |
| `burst_typing_enabled` | True | 6b | Add per-burst `burst_type` label. |
| `burst_typing_method` | `kmeans` | 6b | `kmeans` (silhouette) or `gmm` (BIC). |
| `burst_typing_max_k` / `_k` | 6 / 0 | 6b | k sweep upper bound / fixed k (0=auto). |
| `burst_typing_min_bursts` | 8 | 6b | Skip typing below this many bursts. |

---

## 10. Failure modes to watch

The selection threshold (§4e) and merge threshold (§5b) are both derived from the
**background MAD** of the ranking signal. In weakly-modulated wells the MAD
collapses toward zero, both thresholds sink near baseline, and two problems follow:

- **Over-counting** — marginal clusters (real partial recruitment, or HMM-posterior
  artifacts with near-zero population activity) clear the selection floor and add
  spurious bins; isolated bins survive as very short (~1-bin) "bursts".
- **Over-merging** — a low-activity cluster paints a near-continuous mask, closing
  (§5a) welds it into a long run, and the collapsed merge threshold never lets a
  real internal valley split it.

The ranking feature `post_frac_gt_0_5` is posterior-only — it can rank a cluster as
"burst" with no corroborating `PFR` / `participation` / `llr_hmm_mean`. Requiring
population corroboration at selection time is the natural guard.
