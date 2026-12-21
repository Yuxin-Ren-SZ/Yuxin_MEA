"""Precompute the resting-centroid table the migration panels read.

Walking the ~9 GB of ``debug_trace.pkl`` files is the only expensive step in the
migration analysis; everything after it is arithmetic on a small table. This
script does that walk once, populates the panel cache, and also writes a durable
Parquet copy under ``report/_derived/`` so the table survives a cache wipe and
can be inspected outside the report code.

    python -m scripts.report.build_migration_centroids --workers 12

Re-running is cheap: without ``--refresh`` the cached table is returned as-is.
"""
from __future__ import annotations

import argparse
import logging
import sys

from . import migration as M
from . import panel_data as D
from .report_style import report_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None, help="pipeline config JSON")
    ap.add_argument("--workers", type=int, default=8, help="parallel trace readers")
    ap.add_argument("--rest-mode", default="detector", choices=list(M.REST_MODES))
    ap.add_argument("--refresh", action="store_true", help="ignore cached tables")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    ctx = D.context(args.config, refresh=args.refresh)
    cent = M.rest_centroids(ctx, rest_mode=args.rest_mode, workers=args.workers)

    out_dir = report_dir(ctx.figure_root, "_derived")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"rest_centroids_{args.rest_mode}.parquet"
    try:
        cent.to_parquet(path, index=False)
        print(f"wrote {path}  ({len(cent)} rows)")
    except Exception as exc:  # noqa: BLE001 — the cache is the source of truth
        print(f"parquet write failed ({exc}); cached table is still usable")

    ok = cent[cent.trace_ok]
    print(f"\nusable: {len(ok)}/{len(cent)} recordings, "
          f"{ok.well_uid.nunique()} wells")
    print("\n-- usable fraction by arm and phase --")
    cov = M.coverage(ctx, rest_mode=args.rest_mode, workers=args.workers)
    pre = cov[cov.tauc < 0].set_index("arm").frac_usable.round(2)
    post = (cov[cov.tauc > 0].groupby("arm")
            .apply(lambda d: d.n_usable.sum() / d.n_recordings.sum(),
                   include_groups=False).round(2))
    for arm in sorted(set(pre.index) | set(post.index)):
        print(f"  {arm:<10} pre {pre.get(arm, float('nan')):.2f}   "
              f"post {post.get(arm, float('nan')):.2f}")
    print("\n-- why recordings dropped --")
    print(M.drop_reasons(ctx, rest_mode=args.rest_mode,
                         workers=args.workers).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
