# Trajectory-separation pilot — findings

> **Corrections, 2026-08-23.** Two measurement errors invalidated several
> headline numbers below. Both are corrected in
> `scripts/render_method_comparison.py`; the affected claims are struck through
> where they appear, and the current results live in the 4-arm comparison page
> (see *Visual comparison*).
>
> 1. **The harness never applied the burst gate.** `on_disk` was the pre-gate bin
>    mask, not shipped output — it matched `network_bursts.pkl` on only **2 of
>    100** wells (median 87 harness events vs 14 actually shipped). So the
>    "87 → 33.5 events" improvement compared two *pre-gate* quantities against
>    each other. **Withdrawn.** The arm is now called `pre_gate` and a `shipped`
>    arm reproduces `network_bursts.pkl` exactly.
> 2. **`recall_hi` is circular, and undefined exactly where it matters.** It
>    scores recall on bins with `post_frac_gt_0_5 > 0.5` — the signal the burst
>    selector already ranks on — and is `NaN` for **25 of the 100** sampled wells
>    (10.4 % of the cohort never has a bin exceed 0.5). It was nonetheless the
>    number used to disqualify the local-ID gate. **That disqualification is
>    withdrawn**: on a well where the HMM never separated baseline from burst,
>    the ID gate was the *only* method that correctly returned nothing, and
>    `recall_hi` could not see it. Judging is now done with population-firing
>    contrast from raw spikes, paired with hot-bin coverage.
>
> The clustering-fragmentation findings (median 67 clusters, trajectory shattered
> across ~12) are **unaffected** — they are measured on cluster labels and never
> routed through the gate or through `recall_hi`.

Read-only pilot over existing `debug_trace.pkl` files. Harness:
`scripts/prototype_trajectory_methods.py`. Nothing in the pipeline or in any
config was changed to produce these numbers.

## Visual comparison

`scripts/render_method_comparison.py` renders every method side by side on a
stratified random sample. It indexes all 1504 usable traces from fields the
pipeline already persisted (no UMAP, no re-clustering), assigns each well the
failure mode its existing result exhibits, then samples within each category
with a fixed seed — so the sample is guaranteed to contain the cases where the
methods actually differ.

| category | wells | rule | median n_clusters / burst % / med run |
|---|---|---|---|
| typical | 940 | no obvious pathology (control) | 21 / 5.9 % / 5 |
| flicker | 209 | med run ≤ 2 bins and > 150 events | 23 / 11.9 % / 1 |
| fragmented | 185 | ≥ 60 clusters | 77 / 8.9 % / 6 |
| silent | 86 | < 1 % burst, or < 5 clusters, or < 10 units | 4 / 0.8 % / 1 |
| over_detect | 84 | > 30 % of the recording labelled burst | 26 / 38.7 % / 4 |

Each figure carries: full-length spike raster, one classification lane per
method, the ranking signal, a zoom on the densest burst window, a metrics table,
and one 2-D embedding scatter per method plus cluster ids and local ID.

### Results on the 20-per-category sample (100 wells)

Median event length in bins — the clearest single readout, because shredding one
real burst into many fragments is the failure mode:

| method | flicker | fragmented | over_detect | silent | typical |
|---|---|---|---|---|---|
| on_disk (today) | 1.0 | 8.5 | 3.0 | 1.0 | 11.5 |
| baseline | 1.0 | 9.5 | 3.0 | 1.0 | 11.5 |
| FLASC | 2.0 | 8.5 | 4.0 | 1.0 | 12.5 |
| ε only | 1.0 | 3.5 | 2.0 | 1.0 | 6.0 |
| **ε + duration** | **5.0** | **21.5** | **10.0** | **7.5** | 24.0 |
| ε + ID + duration | 4.0 | 9.5 | 4.5 | 3.5 | 25.0 |
| ε + duration + velocity | 4.0 | 18.0 | 6.0 | 7.0 | **27.0** |

Overall medians across the 100 wells:

| method | burst % | events | med run | recall (post_frac>0.5) | clusters | selected |
|---|---|---|---|---|---|---|
| on_disk (today) | 9.46 | 87.0 | 3.0 | 0.974 | 24.5 | 10.0 |
| FLASC | 9.70 | 98.5 | 3.0 | 0.976 | 37.0 | 15.0 |
| ε only | 9.54 | 99.5 | 2.0 | 0.998 | 12.0 | 6.0 |
| **ε + duration** | 8.56 | **33.5** | **16.0** | **0.998** | 12.0 | 6.0 |
| ε + ID + duration | 4.24 | 29.5 | 6.0 | 0.987 | 12.0 | 4.0 |
| ε + duration + velocity | 8.42 | 34.5 | 14.5 | 0.997 | 11.0 | 5.0 |

~~ε + duration roughly halves the event count while quintupling event length
(87 → 33.5 events, 3 → 16 bins) and raises recall on high-posterior bins
(0.974 → 0.998).~~ **Withdrawn**: both event counts are pre-gate, and production
ships a median of 14 events, not 87 — so this compared the method against an
inflated baseline rather than against the pipeline. The recall figure is the
circular metric. See the correction banner at the top.

Concrete example — `CX169.000017.rec0000.well002` (`flicker`): today's pipeline
reports **775 events at a median of 1 bin**; ε + duration reports **164 events at
a median of 5 bins**, and the zoom panel shows those spans landing on the
raster's burst blocks while the 775 shred each block into slivers.

**This is the least circular evidence in the investigation.** Every scorecard
number elsewhere is computed from `post_frac_gt_0_5`, the same signal the burst
selector already ranks on, so agreement with it is partly self-fulfilling. A
human looking at a raster and seeing the spans land on the burst blocks is not.

**Velocity, at 100 wells: still not worth it, but not the null result the
20-well sample suggested.** An earlier draft of this section claimed
`eps+dur+vel` matched `eps+dur` "to three decimals" — that was an artefact of the
smaller sample and is **withdrawn**. Across 100 wells the two differ on 59 of
them, though the median absolute difference in burst fraction is only 0.04
percentage points. On event length the second pass is *worse* where fragmentation
is worst (fragmented 18.0 vs 21.5, over_detect 6.0 vs 10.0) and slightly better
on `typical` (27.0 vs 24.0). So it is a wash that costs one extra UMAP fit per
well — the recommendation to leave it off stands, on firmer evidence than before.

The duration filter emptied **7 of the 100** sampled wells (6 `silent`, 1
`typical`) — the same ~7 % rate seen at 20 wells. That is the cost flagged in the
Recommendation, now measured at scale.

**Read the `silent` column carefully.** An emptied well contributes `med_run = 0`
to the table above, so the 7.5 for ε + duration is a median over a mixture of
6 zeros and 14 real lengths. Among the wells that survive the filter the median
is **26.5 bins**, against 1.0 today. A duration filter can only delete events,
never lengthen one — the rise means the short junk was removed and what remained
was already long. Both numbers are honest; 7.5 is the cohort-level effect
including the wells that lost everything, 26.5 is what happens to a well that
keeps anything.

**One degenerate well found in production output.** `CX138.000050.rec0002.well012`
is labelled **100 % burst** by the current pipeline — 2 clusters, both selected,
one "event" spanning the entire 300 s recording, while `hi_frac = 0` means no bin
anywhere reaches `post_frac > 0.5`. `_select_burst_clusters` always keeps the
top-ranked cluster, so a well with no real burst activity and only two clusters
gets all of it called burst. ε + duration cannot fix this (the single event is
long); the local-ID gate is the only method that rejects it, returning 0 %. Rare
— across the full 1504-well cohort, 1 well is ≥ 99.9 % burst, 10 are ≥ 90 %, and
20 (1.3 %) are ≥ 50 % — but it is a real defect in shipped results, not an
artefact of this comparison.

**Sampling note.** `sample_wells` now seeds each category independently, because
a single shared generator made the draw depend on how many wells the *preceding*
categories had — so widening 4 → 20 per category reshuffled every stratum after
the first. The fix means a smaller draw is now a strict subset of a larger one,
but it also means this 100-well set is **not** a superset of the 20 wells
published before the fix: 15 of those 20 are outside it. Their figures were
removed rather than left to mix silently with the current sample; any of them can
be regenerated with `--wells <name>`.

### Outputs

- `method_comparison_dur90ms.html` (39 MB) — one interactive page: an overview
  matrix of all 100 wells × 7 methods with a metric selector, and a per-well
  detail view with linked time↔UMAP brushing. Drag on any time panel and every
  UMAP panel highlights exactly those bins.
- `figures_dur90ms/<category>/*.png` — the static per-well figures (101 files).
- `rasters/*.png` — 200 rasters at 500 dpi (8000 × 2250 px), **not** embedded in
  the HTML; the page loads one only when you press its button, so the file stays
  openable. 36 MB total.
- `method_comparison_dur90ms.csv` — the per-well per-method table, mirrored to
  `doc/trajectory_pilot/`.

All under `/mnt/Vol20tb2/SadeghLab/yuxin/analysis/method_comparison/`. Directory
and file names carry the duration threshold, so re-running at 60 or 150 ms
produces a comparison rather than overwriting.

## The problem, quantified

CX169/260623/T003346/Network/000041, the 10 wells that have traces:

| | median | range |
|---|---|---|
| HDBSCAN clusters/well | **67** | 3 – 118 |
| clusters tagged burst by the magnitude rule | **12** | 1 – 17 |
| contiguous burst runs | 96 | 50 – 190 |
| noise (−1) bins | 10 % | 0 – 18 % |

Production clusters a **5-D** UMAP embedding (`umap_n_components=5`,
`min_dist=0.0`), not the 2-D one shown in figures — those are separate refits
with different normalisation.

## There are two distinct junk families, and they need different tests

Established on the two hand-adjudicated wells from
`scripts/prototype_trajectory_burst.py`.

**CX138 D5 well022 — "diffuse dwelling blob".** Cluster 22 holds 3447 bins
(34 % of the well): burst-ish magnitude, huge occupancy, temporally contiguous.
It is part of the resting manifold, not a transient. Baseline labels 48.3 % of
the recording as burst because of it.

**CX138 A2 well001 — "single-bin flicker".** Clusters 2 and 3 have burst-like
magnitude but essentially no temporal extent (mean run 1.1 bins, 1–4 % of their
bins in runs ≥ 3). The baseline burst mask is 449 runs of **median length 1 bin**
(30 ms).

Neither ε nor any single geometric test handles both.

## What each method actually did

### ε (`cluster_selection_epsilon`, currently 0.0)

| well | ε=0 | 0.25 | 0.5 | 1.0 | 2.0 |
|---|---|---|---|---|---|
| CX169 well003 | 118 clu / 10.4 % noise | 43 / 1.1 | 30 / 0.2 | 23 / 0 | 16 / 0 |
| CX169 well008 | 81 / 8.1 | 36 / 0.6 | 25 / 0 | 20 / 0 | 16 / 0 |
| CX169 well017 | 94 / 10.5 | 28 / 0.6 | 19 / 0 | 11 / 0 | 9 / 0 |

Cuts fragmentation ~7× and removes the noise class. Above ε=0.25, `eom` and
`leaf` become identical. **But** the largest cluster only reaches 30–47 % of
bins — ε coarsens rest and trajectory alike and never separates them. It is a
complement, not a substitute.

### Local intrinsic dimension — strongest signal on the wells it fits, but unstable

Two results that overturn the a-priori expectation:

1. **Measure it in the embedding, not in the 25-D feature space.** Feature-space
   ID saturates near ambient for both classes (CX138 D5: real clusters 6–12,
   junk 11–12) and carries no signal. Embedding ID separates cleanly.
2. **Use TwoNN, not lPCA.** lPCA returns *integer* dimensions, so every cluster
   lands on 1/2/3/4/5 and the threshold is decided by ties. TwoNN is continuous.

Self-calibrating rule, no magnitude knob: **reject a candidate whose median
local ID is ≥ the resting cluster's local ID.** CX138 D5 (TwoNN, rest = 3.26):

| cluster | 5 | 6 | 15 | 7 | 13 | 1 | 8 | 4 | 0 | 10 | 9 | 3 | **22** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TwoNN | 1.39 | 1.25 | 2.11 | 2.86 | 3.11 | 2.02 | 2.53 | 3.37 | 3.24 | 3.30 | 2.82 | 3.23 | **3.46** |
| hand | REAL | REAL | REAL | REAL | REAL | REAL | REAL | ? | ? | ? | ? | ? | **junk** |

All 7 REAL clusters fall below rest; the known junk cluster 22 is the highest
value in the table and is dropped.

Estimator matters: on CX138 D5 the same rule scores Jaccard **0.435 with lPCA**
and **0.541 with TwoNN**, both at recall 1.0.

**But it is not uniformly good.** On CX169 well003 the ID gate at ε ≥ 0.25
over-prunes hard (16 burst clusters → 2, burst 9.9 % → 1.2 %); on well017 and on
CX138 A2 it is a no-op. It solves the dwelling-blob family and nothing else.

### Minimum event duration — solves the other family, and is the bigger win

First tried as a *per-cluster* coherence statistic (fraction of a cluster's bins
in runs ≥ 3). That works spectacularly on CX138 A2 (Jaccard **1.000**) and fails
completely on D5 (**0.045**), because the statistic is confounded by
fragmentation: when the trajectory is shattered into beads, each bead is
occupied one bin per traversal, so genuine trajectory clusters also score ~0
(D5 real clusters 7, 8, 13 score 0.00–0.03). The two wells consequently want
*opposite* ε settings, which is a sure sign the formulation is wrong.

Reformulating it at the **run level** — delete contiguous burst runs shorter
than a minimum duration — removes the confound entirely, because it never asks
which cluster a bin came from:

CX138 A2 well001 (Jaccard / precision / recall vs the hand mask):

| variant | burst % | runs | med run | Jaccard | prec | rec |
|---|---|---|---|---|---|---|
| baseline | 10.14 | 449 | 1 | 0.521 | 0.521 | 1.000 |
| + run ≥ 2 bins | 6.30 | 65 | 2 | 0.809 | 0.822 | 0.981 |
| + run ≥ 3 bins | 5.36 | 18 | 47 | 0.910 | 0.946 | 0.960 |
| + run ≥ 5 bins | 5.12 | 11 | 51 | **0.948** | 0.988 | 0.958 |

CX138 D5 well022:

| variant | burst % | runs | med run | Jaccard | prec | rec |
|---|---|---|---|---|---|---|
| baseline | 48.32 | 466 | 5 | 0.125 | 0.125 | 1.000 |
| baseline + run ≥ 5 | 44.18 | 243 | 12 | 0.135 | 0.135 | 0.990 |
| local ID (TwoNN) | 11.14 | 655 | 1 | 0.541 | 0.541 | 1.000 |
| local ID + run ≥ 2 | 6.06 | 147 | 2 | **0.599** | 0.748 | 0.751 |
| local ID + run ≥ 3 | 4.42 | 65 | 4 | 0.546 | 0.835 | 0.612 |

The threshold must be expressed in **seconds, not bins** — `bin_size` is
adaptive per well (median log-ISI clamped to 10–30 ms), so a bin threshold means
different things in different wells. At the 30 ms bins of these two wells,
run ≥ 3 is 90 ms and run ≥ 5 is 150 ms.

Nothing in the pipeline currently removes short events: `temporal_merge` closes
small *gaps* (`closing_bins`) but never deletes a brief *event*.

### FLASC, stitching, ridge — tested, none recommended

Summary before the detail: FLASC helps a little on one well and nothing on the
other; stitching and ridge geometry are no-ops or worse against synthetic ground
truth (F1 0.515, identical to baseline). None survive against ε + duration, and
each costs real complexity.

#### FLASC branch detection

`hdbscan.BranchDetector` (already installed, 0.8.43). On CX138 A2 it improved
Jaccard vs the hand mask **0.521 → 0.676** and cut runs 449 → 258.
`centralities_` is 1/eccentricity and is directly usable as a per-bin
"how far from the resting core" signal. Requires
`label_sides_as_branches=True` — a rest-core + one filament is a 2-arm shape,
and with the default FLASC treats it as a single unbranched path.
`branch_detection_method="full"` collapses to one branch; `"core"` over-splits
(14 branches on a synthetic 2-arm test). Needs a parameter sweep.

#### Cluster-adjacency stitching — did not pay off as implemented

The temporal term is effectively non-binding: with 30–118 clusters over ~10 000
bins, almost every adjacent pair clears any transition-rate threshold, and
sweeping the rate over 0.005–0.1 barely moves the result. The spatial term then
degenerates into plain distance-merging, i.e. a more expensive ε. On CX169
well003 it took 118 → 55 objects but made temporal coherence *worse* (median run
8 → 3 bins). Would need a proper null model (observed vs. expected transitions
under occupancy-preserving shuffling) to be worth keeping.

#### Ridge / elongation

PCA anisotropy is informative for tight sweeps (CX138 D5 real clusters 5, 6, 1
score 25–31 vs junk 1.07–1.29) but misses real clusters 7, 13, 15 (1.14–4.48),
and some non-candidate junk scores high (7.5, 5.4). The geodesic ratio needed a
fix — a kNN graph on a sparse cluster is often disconnected, which produced
ratios below 1. Weakest of the four on its own; possibly useful as a tiebreak.

## Recommendation — superseded 2026-08-23

The earlier recommendation (`cluster_selection_epsilon = 0.25` + 90 ms minimum
duration, ID gate off) is **withdrawn**. It rested on the `recall_hi` metric,
which is circular and `NaN` on a quarter of the sampled wells, and on a baseline
that was the pre-gate mask rather than shipped output.

What actually held up under a non-circular judge:

- **The ID gate was not unstable — it was measured wrongly.** On
  `CX169/000004/rec0000/well003` (32 of 50 units fail to fit, posterior peaks at
  0.389 and never reaches 0.5, population firing median 2 spikes/bin) the
  magnitude methods label 36–44 % of a quiet recording as burst at a population
  contrast of **0.66 MAD**. The ID gate returns 0.03 % at contrast 1.67. It was
  right, and right *because* its threshold is the resting cluster's own local
  intrinsic dimension rather than a constant.
- **Production is largely fine.** The `posterior_peak >= 0.4` gate already zeroes
  91 % of the wells whose burst calls carry no population elevation (52 of 57).
  Only **5 of 1503** ship events with no contrast. The defect was in the harness.
- **A fully data-derived alternative does not yet win.** A per-well circular-shift
  surrogate null is better *calibrated* than the constant (per-well thresholds
  span 0.046–0.563 against a fixed 0.4, differing by >0.1 in 71 % of wells), but
  as a decision rule it reaches 66.7 % on the noise wells standalone, against the
  constant's 91.2 %. Adding the rest-referenced ID gate lifts it to ~88 %.

The live question — *do the kept hyperparameters earn their keep?* — is answered
by the 4-arm comparison, not by this section. See **Visual comparison**.

## The terms compose on the hand wells — evidence

> This section is the two-well evidence that led to the ID gate. It is retained
> because the *mechanism* it establishes is sound (the two junk families are
> disjoint and each term targets one). It is **not** the recommendation: the
> CX169 validation above shows the ID gate failing on a well type absent from
> this pair. Read it as "why the gate is worth keeping as an option", not as
> "why it should be on".

Each term fixes exactly one junk family and is a no-op on the well the other one
fixes, so on these two wells combining them costs nothing:

| well | baseline | + local ID (TwoNN) | + min duration | both |
|---|---|---|---|---|
| CX138 A2 well001 | 0.521 | 0.521 (no-op) | 0.948 | 0.948 |
| CX138 D5 well022 | 0.125 | 0.541 | 0.135 (no-op) | 0.599 |

(Jaccard vs the hand mask. "Both" uses run ≥ 2 on D5, run ≥ 5 on A2; a single
shared threshold of 90 ms gives 0.910 / 0.546.)

Neither requires stitching, FLASC, ridge geometry, or a second UMAP pass. Both
are ~20 lines. The ID term needs `scikit-dimension` (installed; falls back to a
short in-repo TwoNN if that ever breaks).

Full method comparison, median over the two hand-labelled wells:

| method | Jaccard | prec | rec | n_runs | med run |
|---|---|---|---|---|---|
| baseline (today) | 0.323 | 0.323 | 1.000 | 458 | 3 |
| FLASC | 0.400 | 0.400 | 1.000 | 362 | 3 |
| min duration only | 0.520 | 0.538 | 0.978 | 160 | 29 |
| local ID only | 0.531 | 0.531 | 1.000 | 552 | 1 |
| **local ID + min duration** | **0.728** | 0.890 | 0.786 | 42 | 26 |

The gain is precision (0.32 → 0.89) bought with some recall (1.00 → 0.79); the
minimum-duration threshold is the knob that sets that trade.

### ε earns its place once synthetic ground truth is in the picture

The synthetic cultures contain neither junk family — discrete, well-separated
bursts, no diffuse dwelling state, no flicker — so their only failure mode is
fragmentation, and there ε is decisive where the ID gate is not. Scoring the
three terms jointly (Jaccard = median over the 2 hand wells; F1 = median over
the 2 synthetic cultures, scored by `score_detection`, which counts fragmented
detections as false positives):

| ε | ID gate | min duration | Jaccard (real) | F1 (synthetic) |
|---|---|---|---|---|
| 0.00 | – | – | 0.323 | 0.699 | ← today's pipeline |
| 0.50 | – | – | 0.425 | 0.929 |
| 0.00 | ✓ | 90 ms | **0.728** | 0.879 |
| 0.50 | – | 90 ms | 0.678 | **0.996** |
| 0.50 | ✓ | 90 ms | 0.678 | 0.996 |
| **0.25** | **✓** | **90 ms** | **0.716** | **0.996** |
| 0.25 | ✓ | – | 0.520 | 0.929 |

On these four wells ε = 0.25 + ID gate + 90 ms looks best (Jaccard 0.323 →
0.716, F1 0.699 → 0.996) — **but this cohort does not contain the failure mode
that disqualifies the ID gate.** See the Recommendation section: on CX169 the
same configuration takes one well's recall to 0.066. This table is why the
CX169 validation had to be run, not a result that stands on its own.

Why ε = 0.25 rather than 0: on real data the two are indistinguishable (0.728 vs
0.716, a 0.012 difference on n=2 — not a real preference). ε = 0.25 is chosen
because the synthetic strongly prefers it, 0.879 → 0.996. That is the whole
reason; there is no separate mechanism argument.

ε and the ID gate do partly substitute for each other: at ε = 0.5 the gate is a
no-op (0.678 with and without) because the merge has already dissolved the
density contrast the ID measures.

**The synthetic evidence is effectively n = 1.** `SYNTH.sparse` is degenerate —
one selected cluster in every configuration, burst % pinned at 5.63/5.55, and
neither ε nor the ID gate moves it; only the duration filter does anything
there (19 runs → 15 against 15 ground-truth bursts, precision 0.789 → 1.000),
after which every configuration ties at F1 1.000. All of the synthetic
discrimination — and therefore the entire case for ε — comes from
`SYNTH.dense`. The "median over 2 cultures" in the table above is that one
culture plus a tie.

## Velocity features

`src/yuxin_mea/analysis/ml_burst_velocity.py` builds `speed_lag{1,2,4}`,
`accel`, `dir_coherence` and `straightness_lag{2,4}` in the z-normed feature
space.

**Not redundant with the existing derivative columns.** Max |Pearson r| of each
velocity column against `dPFR_short/long`, `dParticipation_short/long`,
`dLLR_short/long` is **0.10–0.17** on both hand-labelled wells. The concern that
they would restate `_temporal_derivatives` does not materialise — those six are
first differences of three individual scalars, these are norms and angles of the
full 25-D displacement vector.

**But speed is largely a restatement of the burst signal itself.** |r| against
`post_frac_gt_0_5`, the feature the burst selector already ranks on:

| column | A2 well001 | D5 well022 |
|---|---|---|
| speed_lag1 | 0.722 | 0.813 |
| speed_lag2 | 0.734 | 0.799 |
| speed_lag4 | 0.767 | 0.755 |
| accel | 0.692 | 0.799 |
| **dir_coherence** | **0.061** | 0.525 |
| **straightness_lag2** | **0.023** | 0.506 |
| **straightness_lag4** | **0.107** | 0.515 |

So adding speed to the pass-2 UMAP mostly re-weights an axis the embedding
already has. The *directional* columns are the genuinely new information,
especially on A2 where they are nearly orthogonal to the burst signal.

### Two-pass UMAP: measured, promising on the hand wells, NOT yet validated

Velocity block appended to the z-normed matrix, rescaled with
`scale_velocity_block` so the block carries 0.1× / 0.25× / 1.0× the base block's
total variance, then a second UMAP. Median Jaccard over the two hand wells
(`doc/trajectory_pilot/velocity_sweep.csv`):

| method | no velocity | +vel 0.1 | +vel 0.25 | +vel 1.0 |
|---|---|---|---|---|
| baseline | 0.323 | 0.315 | **0.448** | 0.389 |
| min duration only | 0.520 | 0.487 | **0.643** | 0.560 |
| local ID only | 0.531 | 0.376 | 0.462 | 0.547 |
| **recommended (ε 0.25 + duration)** | 0.510 | 0.473 | **0.638** | 0.564 |
| FLASC | 0.401 | 0.371 | 0.371 | 0.388 |

**At weight 0.25 the second pass improves the shipped configuration
0.510 → 0.638** — and improves baseline and duration-only by a similar margin.
The weight matters and is not monotone: 0.1 is a slight loss, 0.25 is the peak,
1.0 gives most of it back. The block does restructure the embedding — cluster
count falls from 18 to 8.5 as the weight rises — so part of what it buys is
reduced fragmentation.

**Not recommended — and now validated at scale, not merely deferred.** The gain
above rests on the same two hand-labelled wells that made the local-ID gate look
excellent (0.728) right before CX169 showed it destroying a well. On the
100-well stratified sample (see *Visual comparison*), `eps+dur+vel` is a wash
against `eps+dur`: the two differ on 59 of 100 wells but by a median of only
0.04 percentage points of burst fraction, and on median event length the second
pass is *worse* exactly where fragmentation is worst (fragmented 18.0 vs 21.5,
over_detect 6.0 vs 10.0). It costs one extra UMAP fit per well (~10-16 s
single-threaded × ~1900 wells) for no consistent gain, so the two-pass path stays
built, tested and off.

The earlier local-ID + duration combination was the one configuration velocity
made worse (0.728 → 0.510/0.564/0.558); since that combination is not what
ships, that is no longer the headline.

Mechanism, from the correlation table above: the speed columns are ~0.72–0.81
correlated with `post_frac_gt_0_5` itself, so they mostly re-weight an axis the
embedding already has, while the directional columns are near-orthogonal to it
on A2. A direction-only block at low weight is the obvious next variant and was
not isolated in this sweep.

## Reproducibility findings

- The UMAP seed is **not** in config: `random_state=42` is a literal at
  `ml_burst_cluster.py:121` (PCA fallback at `:230`; every figure script too).
  `MLBurstConfig.from_task_params` silently drops unknown keys, so adding
  `umap_random_state` to JSON alone does nothing.
- The real end-to-end break is upstream: `tasks/analyzer.py:159-187` and
  `tasks/auto_merge.py:172-175` compute `random_spikes` with no seed, so
  templates, `unit_locations` and `template_similarity` drift every run.
  Kilosort4 is unseeded too.
- `analysis/criticality.py:38` declares `seed` and never reads it.
- Refitting UMAP+HDBSCAN today reproduces the on-disk labels exactly on the
  wells checked, so no library drift has occurred since the production run.
- `FF0` is bit-identical to `FF1` in every trace — `_compute_multiscale_ff`
  clamps `scale_dt = clip(0.5·bin_size, 5 ms, 100 ms)`, and a sub-bin scale can
  only re-derive the fine-resolution FF. That feature carries double weight in
  the Euclidean metric. Fixing it invalidates every `burst_labels` on disk.
- `metric` is shared by UMAP and HDBSCAN (`ml_burst_cluster.py:216` and `:274`).
- `pipeline_config_NAS.json` has no `burst_typing_*` block while
  `pipeline_config_local.json` does. No behavioural drift — the missing keys fall
  through to identical task defaults — and the key is deliberately **not** added,
  because `ConfigManager.get_config` snapshots the raw JSON block, so writing a
  key into a config invalidates every cached task for it and cascades to
  dependents. Noted here rather than "fixed".

### What was changed

Landed in `default_params()` only, never in a config JSON, so no cached task is
invalidated and no result on disk changes:

- `random_spikes_seed` (default 42) threaded into the `random_spikes` extension
  in `tasks/analyzer.py` and `tasks/auto_merge.py` — closes the actual
  end-to-end reproducibility break.
- `umap_random_state`, `pca_random_state`, `umap_metric` added to
  `MLBurstConfig` / `default_params()` / `params_schema()` and threaded into
  `cluster_bins` → `_umap_embed`. `umap_metric=""` follows `hdbscan_metric`, so
  the two are now separable without the silent coupling.
- `src/yuxin_mea/seeds.py` — `set_global_seeds()` for `random` / `numpy` /
  `torch`, called once from `cli/run.py` (`--seed`, default 42). A backstop for
  library code using a global RNG, not a replacement for explicit seeds; it does
  not make Kilosort reproducible and says so.
- The dead `seed` knob is removed from `CriticalityConfig` and the criticality
  task schema — the module draws no random numbers (`numboot=0`), so the knob
  advertised control that did not exist.
- `environment.yml` pins the reproducibility-critical stack (numpy, scipy,
  scikit-learn, hdbscan, umap-learn, **pynndescent, numba, llvmlite**,
  spikeinterface, kilosort) and adds `scikit-dimension`.

**Open decision:** seeding `random_spikes` means new analyzer runs draw a
different spike subset than the ~1900 wells already on disk. Nothing is
invalidated and nothing breaks, but old and new outputs become inconsistent.
Recomputing analyzer cascades to auto_curation → ml_burst_detection →
connectivity/criticality, so it should be a deliberately scheduled run.
