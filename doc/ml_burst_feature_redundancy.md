# ML burst detector: feature redundancy and the HMM dependence

Findings from 2026-10-08 → 2026-10-14 on the bin-level feature matrix that the ML burst
detector (`ml_burst_detection`, `cluster_embedding_mode="umap"`) clusters. All numbers are
pooled over the 1504 production wells under
`/mnt/Vol20tb2/SadeghLab/yuxin/analysis/ml_burst_data_umap` that reach the clustering step
(CX118 n=580, CX138 n=444, CX169 n=480). The other 341 wells have fewer than 15 HMM-fittable
units and stop before features are built.

Figures and tables: `<analysis_root>/figures/umap_feature_importance/`.

| Question | Script | Output |
|---|---|---|
| Which features shape the UMAP input / separate clusters | `scripts/umap_feature_attribution.py` | `umap_feature_importance.*`, `umap_cluster_separation.html` |
| What the HMM is built from; posterior vs its inputs | `scripts/hmm_posterior_dependence.py` | `hmm_posterior_dependence.*` |
| Feature × feature correlation | `scripts/feature_correlation_matrix.py` | `feature_correlation.*`, `feature_correlation_median.csv` |
| Does removing redundant features change detection | `scripts/feature_reduction_experiment.py` | `feature_reduction.*`, `feature_reduction_summary.json` |

"ρ" throughout is the **Spearman rank correlation**: replace each signal by its ranks and take
the Pearson correlation of the ranks. It is 1 for any monotone increasing relationship and is
robust to the heavy tails of these features (e.g. `llr_hmm_q90` reaches ~700 resting SDs).
Correlations are computed per well over its time bins (≤5000 evenly spaced), then the median
is taken over wells.

## 1. What the HMM is built from

* The 2-state Poisson HMM is fit **per unit, to that unit's binned spike counts only**. It does
  not see any of the 26 features. Units are kept if they have ≥50 spikes and
  λ_burst/λ_bg ≥ 1.5 (the "fit-unit set", median 81% of units per well).
* 12 of 26 features depend on it: 5 posterior summaries (`post_*`) and 7 built from its rates
  λ (`llr_hmm_*`, `dfr_unit_*`, `dLLR_*`).
* `post_frac_gt_0_5` reaches further than any feature: it picks the background bins (bottom
  50%) used to z-normalise **all** features, ranks HDBSCAN clusters to choose the burst set, and
  its event maximum is the burst gate (`posterior_peak ≥ 0.4`). Posterior features therefore
  have a small background SD partly by construction, which inflates their scale in UMAP.
* The posterior is largely a temporally smoothed population rate. Per unit,
  ρ(posterior, own count) is 0.25 on raw counts and peaks at **0.91** after Gaussian smoothing
  with σ = 16 bins, matching the HMM's median burst-state dwell (22.7 bins). At σ = 4 it is
  0.77 on all bins and 0.71 on rest bins only, so the posterior tracks rate outside bursts too. Ladder against
  `post_mean`: PFR of all units 0.54 → PFR of fit units 0.57 → + smoothing **0.92**; per-unit
  normalisation by λ_bg lowers it (0.55, smoothed 0.82). The HMM's main contribution at the
  population level is temporal smoothing through its transition matrix.

## 2. Redundant features

Two features are called redundant when their per-well ρ is high, holds in rest
(non-burst-cluster) bins as well as all bins, and holds in most wells individually. Groups were
formed by complete-linkage clustering on 1 − median |ρ|, so every pair inside a group clears
the threshold.

### Strict tier: every pair median |ρ| ≥ 0.9 → drop 10, keep 16

| Drop | Keep (representative) | median ρ | 10th pct over wells | rest bins | wells ≥ 0.9 | Why they coincide |
|---|---|---|---|---|---|---|
| `FF1` | `FF0` | 1.000 | 1.000 | 1.000 | 100% | Bit-identical: upstream bug, FF ×0.5 and ×1 scales collapse |
| `participation` | `PFR` | 0.998 | 0.994 | 0.998 | 100% | In 20–30 ms bins a unit fires 0 or 1 spike, so total count ≈ number of active units |
| `dParticipation_short` | `dPFR_short` | 0.988 | 0.975 | 0.995 | 100% | Derivatives of the pair above |
| `dParticipation_long` | `dPFR_long` | 0.994 | 0.984 | 0.996 | 100% | Derivatives of the pair above |
| `inv_isi_std` | `inv_isi_mean` | 0.989 | 0.969 | 0.988 | 100% | Spread scales with level |
| `llr_hmm_std` | `llr_hmm_mean` | 0.992 | 0.977 | 0.991 | 99% | Spread scales with level |
| `dfr_unit_mean` | `llr_hmm_mean` | 0.974 | 0.937 | 0.972 | 98% | Per unit, LLR = 2[n·ln(λb/λbg) − (λb−λbg)Δt] and ΔFR = n/(Δt·λbg) − 1 are both affine in the unit's count n; only the per-unit weights differ |
| `dfr_unit_std` | `llr_hmm_mean` | 0.961 | 0.902 | 0.960 | 91% | As above |
| `post_mean` | `post_frac_gt_0_5` | 0.965 | 0.842 | 0.955 | 82% | Per-unit posteriors are nearly binary, so mean ≈ fraction above 0.5 |
| `post_std` | `post_frac_gt_0_5` | 0.963 | 0.852 | 0.960 | 83% | √(p(1−p)) rises with p over the range most bins occupy |

`post_frac_gt_0_5` is kept because the detector uses it as its ranking feature, z-norm
background and gate. `llr_hmm_mean` is kept because event scoring reads it. `PFR` is kept
over `participation` because it does not depend on the fit-unit set.

### Looser tier: fails the every-pair rule → drop 3 more, keep 13

Each of these reaches median |ρ| ≥ 0.8 with its closest kept feature but falls below 0.9 with
at least one other member of that group, so complete linkage at 0.9 leaves it out. The
closest-pair ρ itself can exceed 0.9: `llr_hmm_q90` is 0.944 with `llr_hmm_mean` but only
0.836 with `PFR` (and 0.862 with `dfr_unit_std`).

| Drop | Closest kept feature | median ρ | 10th pct | rest bins | wells ≥ 0.9 |
|---|---|---|---|---|---|
| `post_q90` | `post_frac_gt_0_5` | 0.870 | 0.504 | 0.825 | 41% |
| `llr_hmm_q90` | `llr_hmm_mean` | 0.944 | 0.890 | 0.931 | 86% |
| `dLLR_long` | `dPFR_long` | 0.832 | 0.637 | 0.795 | 19% |

These are weaker and less consistent across wells (`post_q90` and `dLLR_long` vary a lot
from well to well), so they are a test of how far reduction can go, not a recommendation.

### What is left

After the strict tier the 16 features fall into roughly six independent signals:
posterior (`post_frac_gt_0_5`, `post_q90`, `post_entropy`), rate (`PFR`, `llr_hmm_mean`,
`llr_hmm_q90`), ISI irregularity (`cv_isi_mean`, `lv_mean`), inverted ISI (`inv_isi_mean`),
Fano factor (`FF0`, `FF2`, `FF3`), and short / long temporal derivatives (`dPFR_short`,
`dLLR_short`, `dPFR_long`, `dLLR_long`). Derivatives correlate ≈ 0 with every level feature.
Before reduction the rate signal alone occupied ~7 near-duplicate columns, which over-weights it
in UMAP's euclidean distances and explains why single-feature ablation barely moved the
neighbour graph while dropping whole families did.

### Correlation after the reduction (R16)

Figure: `figures/umap_feature_importance/feature_correlation_R16.png` (interactive:
`feature_correlation_R16.html`; tables: `feature_correlation_R16_pairs.csv`,
`feature_correlation_R16_summary.json`). Same per-well ρ matrices as the 25-feature figure,
restricted to the kept columns, so no new computation and no new sampling noise. Rest bins
are still defined by the production (26-feature) burst clusters.

| | full (25) | R16 (16) | R13 (13) |
|---|---|---|---|
| Pairs with median \|ρ\| ≥ 0.9 | 16 | 1 | 0 |
| Pairs with median \|ρ\| ≥ 0.8 | 27 | 6 | 1 |
| Same, rest bins only | 21 | 3 | 0 |
| Pairs with \|ρ\| ≥ 0.9 per well, median (IQR) | 17 (15–21) | 2 (1–3) | 0 (0–1) |
| Mean \|ρ\| over pairs | 0.32 | 0.28 | 0.26 |
| Per-well condition number, median | 11 555 | 145 | 38 |
| Effective dimensions (participation ratio), per-well median (IQR) | 4.5 (3.6–5.4) | 5.0 (4.0–6.2) | 5.1 (4.1–6.4) |
| Largest eigenvalue's share of variance, median | 0.42 | 0.39 | 0.38 |

Spectral numbers are computed from each well's own ρ matrix (a true correlation matrix) and
then pooled; a median of matrices is not guaranteed to be one.

- **The duplicates are gone.** One pair stays at ≥ 0.9: `llr_hmm_mean` × `llr_hmm_q90`
  (0.944; rest 0.931; 86% of wells ≥ 0.9). It survives because `llr_hmm_q90` fails the
  every-pair rule (above), not because the rule was applied inconsistently.
- **What remains strong is almost all looser-tier.** Of the six pairs ≥ 0.8, five involve
  `llr_hmm_q90`, `post_q90` or `dLLR_long`. The only strict-kept pair is `PFR` ×
  `llr_hmm_mean` (0.81, rest 0.76, 10–90% of wells 0.57–0.94): two views of the rate, but
  with a weighting difference (per-unit log rate ratios) large enough that it varies by well.
- **Effective dimensionality unchanged.** The effective number of dimensions does not
  drop; it rises slightly (4.5 → 5.0). This is a linear-correlation summary and cannot show
  that burst-relevant information survived; section 3's detector test is the functional
  check, and it shows a small change in burst calls. The duplicates had piled variance onto the rate
  direction (largest eigenvalue 42% → 39%), so removing them spreads the spectrum more
  evenly. This is a different count from the "≈ six blocks" above (blocks counted by eye at
  |ρ| ≈ 0.6; participation ratio weights directions by variance), and the two agree in order
  of magnitude.
- **Collinearity drops ~80-fold** (condition number 11 555 → 145). R13 removes the last
  ≥ 0.9 pair and takes it to 38, but section 3 shows that costs burst calls.

## 3. Removing the redundant features: effect on detection

### Setup

The real detector (`compute_ml_bursts`: HMM → features → 5-D UMAP → HDBSCAN → temporal merge
→ `posterior_peak` gate) was re-run with only the matrix handed to `cluster_bins` reduced. The
ranking signal, gate and per-event columns still read the full matrix, so any difference comes
from the clustering space alone.

| Config | Features | Purpose |
|---|---|---|
| `full` | 26 | Reference, production settings (UMAP seed 42) |
| `full_seed43` | 26 | **Noise floor**: same features, different UMAP seed. Shows how much output moves under a perturbation that should change nothing |
| `R16` | 16 | Strict tier removed (section 2) |
| `R13` | 13 | Strict + looser tier removed |

* **Real wells:** 300 production wells sampled evenly across CX118/CX138/CX169; 250 reach
  clustering (the rest have < 15 fit units). HMM fits and the feature matrix come from each
  well's stored debug trace, which skips minutes of HMM fitting per well; the `full` rerun
  reproduces the stored burst count in 99.2% of wells. Scored against the `full` rerun.
* **Synthetic:** cascade cultures (60 units, 300 s, bursts every 3–15 s lasting 0.3–0.8 s)
  at four difficulties, plus Poisson negative controls, 6 seeds each, scored against ground
  truth (`synthetic_validation.score_detection`, ≥ 30 ms overlap).

### Real wells (n = 250, 231 with bursts)

| vs `full` | `full_seed43` (noise floor) | `R16` | `R13` |
|---|---|---|---|
| Event F1, mean | 0.999 | **0.993** | 0.967 |
| Wells with F1 ≥ 0.9 | 100% | **99%** | 93% |
| Burst-time overlap (Jaccard, median) | 0.990 | 0.944 | 0.820 |
| Same burst count | 98.8% | 95.2% | 86.0% |
| Mean burst-count change per well | −0.03 | −0.06 | −0.46 |
| Wells flipping between 0 and ≥1 burst | 0 | 1 | 0 |
| Burst rate, Spearman vs `full` | 1.000 | 0.997 | 0.970 |
| Mean burst duration, Spearman vs `full` | 0.942 | 0.942 | 0.752 |
| HDBSCAN clusters (median) | 20 | 19 | 14 |
| UMAP + HDBSCAN time (median) | 12.7 s | 12.0 s | 12.3 s |

### Synthetic (mean F1 vs ground truth, 6 seeds)

| Case | `full` | `full_seed43` | `R16` | `R13` |
|---|---|---|---|---|
| Easy: 80% recruited, 50 Hz | 0.980 | 0.989 | **0.993** | 0.978 |
| Mid: 40%, 30 Hz | 1.000 | 1.000 | 1.000 | 1.000 |
| Weak rate: 60%, 12 Hz, 1 Hz background | 0.978 | 0.978 | 0.978 | 0.978 |
| Hard: 30%, 10 Hz, 2 Hz background | 0 | 0 | 0 | 0 |
| Poisson (false bursts / 5 min) | 0 | 0 | 0 | 0 |

### Conclusions

* **R16 changes burst calls only slightly, and a little more than a seed change does.** Same
  bursts in 99% of wells (mean F1 0.993 vs 0.999 for the seed change), burst rate ρ = 0.997, and
  mean-duration agreement equal to the seed change (0.942). It does move more than the seed
  change on burst count (12 wells differ vs 3) and on burst edges (median overlap 0.94 vs 0.99),
  so per-burst timing is the quantity to watch. One alternate seed is a single draw, not a full
  noise distribution; running more seeds would firm up the noise floor.
* **The synthetic bench cannot tell the feature sets apart.** Three cases are at the ceiling
  and one is at zero for every configuration; the small easy-case differences (0.978–0.993)
  are within seed noise (SD ≈ 0.03).
* **R13 goes too far.** Dropping the 0.8–0.9 tier loses bursts (−0.46 per well), shifts burst
  edges (overlap 0.82) and degrades duration agreement (ρ 0.75). `post_q90`, `llr_hmm_q90` and
  `dLLR_long` carry information the remaining features do not.
* **No speed gain.** UMAP/HDBSCAN cost scales with the number of bins, not features.
* **The hard synthetic case is missed by every configuration.** That is a sensitivity limit of
  the HMM/gate, not of the feature set.
* Burst duration is seed-sensitive even with all features (ρ 0.94 between seeds), which is
  worth remembering when comparing durations across conditions.

### Recommendation

Adopt the 16-feature set in the next detector revision for interpretability, not because it
is equivalent, together with the FF0/FF1 fix (which
already changes every stored burst label). Concretely: drop FF1 (or fix its scale), and remove
`participation`, `dParticipation_short/long`, `inv_isi_std`, `llr_hmm_std`, `dfr_unit_mean`,
`dfr_unit_std`, `post_mean`, `post_std` from the clustering matrix. Keep them in the trace if
any viewer reads them. Benefits are interpretability and balanced distance weighting (no
signal counted several times), not speed. Re-run the cohort and the report statistics after
the change, since fine cluster labels will move.

## 4. Caveats

* Redundancy is judged by rank correlation per bin. Two features with ρ ≈ 0.97 can still
  differ in a few extreme bins; the detection experiment is the real test.
* The real-well bench has no ground truth. It shows R16 reproduces current behaviour, not that
  current behaviour is correct. The synthetic bench is the ground-truth check, but its
  cascade model is simple (all-or-none bursts, homogeneous Poisson background) and too coarse
  to separate the configurations.
* 341 of 1845 wells never reach clustering, and that loss differs by treatment arm, so every
  result here conditions on wells with ≥ 15 fit units.
* Correlations within the HMM-λ group (`llr_hmm_*`, `dfr_unit_*`) are partly mechanical
  (both are affine in each unit's counts).

## Reproduce

```bash
python scripts/feature_correlation_matrix.py --workers 16            # ~2 min, cached
python scripts/feature_correlation_matrix.py --reduced R16             # R16 report from the same cache, seconds
python scripts/hmm_posterior_dependence.py --workers 16              # ~2 min, cached
python scripts/feature_reduction_experiment.py real --n-wells 300 --workers 16   # ~35 min
python scripts/feature_reduction_experiment.py synthetic --workers 12            # ~45 min
python scripts/feature_reduction_experiment.py report
```
