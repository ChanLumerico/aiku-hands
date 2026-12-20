"""Combine the action chunks of several independently trained policies by consensus (medoid), not by averaging.

Each member answers the same observation with an absolute joint-target chunk. Averaging the chunks can blend two
different plans (one member reaching for orange 1, another for orange 2) into a target between them, so the ensemble
instead returns one member's chunk unchanged: the medoid, i.e. the member whose executed span is closest (mean absolute
difference, lerobot units) to all the others. With three members this is a vote: if two agree and one deviates, one of
the two that agree is returned. Ties go to the lower member index.
"""

from __future__ import annotations

import numpy as np


def medoid_chunk(chunks: np.ndarray, horizon: int | None = 25) -> tuple[np.ndarray, int]:
    """chunks (K, T, D) -> (the medoid member's chunk (T, D), its index). Distances use the first `horizon` steps."""
    chunks = np.asarray(chunks)
    if chunks.ndim != 3 or len(chunks) == 0:
        raise ValueError(f"expected (K, T, D) chunks, got shape {chunks.shape}")
    if not np.isfinite(chunks).all():  # a NaN member would have distance NaN to all and could be returned
        raise ValueError("member chunks contain non-finite values")
    span = chunks[:, :horizon] if horizon else chunks
    flat = span.reshape(len(span), -1).astype(np.float64)
    dist = np.abs(flat[:, None, :] - flat[None, :, :]).mean(axis=2)  # (K, K) mean absolute difference
    idx = int(np.argmin(dist.sum(axis=1)))
    return chunks[idx], idx
