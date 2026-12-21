# Pilot evidence tables

Raw numbers behind `doc/trajectory_pilot_findings.md`. Each file states which
cohort it covers, because the pilot ran at three different scales and mixing them
up is the easiest way to misread the findings.

| file | cohort | backs which section |
|---|---|---|
| `method_comparison_dur90ms.csv` | **100 wells**, 20 per category, seed 42 | *Visual comparison* — the per-method medians and the per-category event-length table. The current headline numbers. |
| `cx169_ablation.csv` | 10 CX169 wells, all methods x ε x ID x duration | *Recommendation* — the ablation showing every ID-gate configuration has a catastrophic minimum recall. |
| `cx169_check.csv` | the same 10 CX169 wells, duration swept at 60/90/150 ms | *Recommendation* — per-well recall and burst % behind the min-recall column. |
| `velocity_sweep.csv` | **2 hand-labelled wells** (CX138 A2 / D5) | *Two-pass UMAP* — the velocity-weight sweep at 0.1 / 0.25 / 1.0. Superseded as evidence by the 100-well result, but it is what that table quotes. |
| `scorecard.csv` | the same 2 hand-labelled wells, baseline vs recommended only | Nothing current. Kept as the record of the first comparison run; use `method_comparison_dur90ms.csv` instead. |

Figures and the interactive page live outside the repo, next to the analysis
outputs: `/mnt/Vol20tb2/SadeghLab/yuxin/analysis/method_comparison/`.

Regenerate any of it with:

```
python scripts/render_method_comparison.py \
    --out /mnt/Vol20tb2/SadeghLab/yuxin/analysis/method_comparison \
    --per-category 20 --seed 42 --html
```

Sampling is seeded per category, so a smaller `--per-category` is a strict subset
of a larger one. Note this does **not** hold against results published before
that fix — see the *Sampling note* in the findings doc.
