"""Process-wide random seeding.

Call :func:`set_global_seeds` once at process start. This covers the *implicit*
sources of randomness — library code that reaches for a global RNG rather than
accepting a seed argument. It is a backstop, not a substitute for passing
explicit seeds: every call site that takes a ``random_state`` / ``seed``
parameter should still be given one, because a global seed only makes a run
reproducible when nothing else consumes the same RNG stream in between, and
anything running in a worker process or thread has its own state.

Worker processes are NOT covered by the caller
----------------------------------------------
``cli/run.py`` calls this once in ``main()``. That covers the serial drain path
only. The parallel path (``--jobs`` > 1) hands work to a ``ProcessPoolExecutor``,
and child processes re-import and start with fresh RNG state rather than
inheriting the parent's — so ``_run_one_worker`` seeds itself. If you add another
multiprocessing entry point, seed inside the worker too; a seed set only in the
parent silently does nothing there.

What this does not fix
----------------------
* **Kilosort4.** Its clustering runs on GPU and takes no seed parameter.
  ``torch.use_deterministic_algorithms`` is deliberately not enabled here: it
  makes several CUDA kernels raise instead of falling back, which would break
  sorting outright. Sorting is therefore reproducible only in the sense that the
  same input plus the same library versions usually gives the same output.
* **Library version drift.** UMAP's seed-determinism runs through pynndescent
  and numba; a numba bump can move an embedding at a fixed seed. Pin the
  environment (``environment.yml``) — a seed alone is not enough.
"""
from __future__ import annotations

import logging
import os
import random

logger = logging.getLogger(__name__)

DEFAULT_SEED = 42


def set_global_seeds(seed: int = DEFAULT_SEED, *, deterministic_torch: bool = False) -> None:
    """Seed ``random``, ``numpy``, and (if installed) ``torch``.

    Parameters
    ----------
    seed
        Value applied to every global RNG.
    deterministic_torch
        Also set ``torch.backends.cudnn.deterministic`` and disable
        ``cudnn.benchmark``. Off by default: it costs throughput and does not
        make Kilosort reproducible anyway.

    ``PYTHONHASHSEED`` is set for completeness but only takes effect in child
    processes — CPython reads it at interpreter start, so setting it here does
    not change the current process's hash randomisation.
    """
    seed = int(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))

    random.seed(seed)

    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy is a hard dependency in practice
        pass
    else:
        np.random.seed(seed)

    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except AttributeError:  # pragma: no cover - non-CUDA builds
            logger.debug("cudnn determinism flags unavailable")
