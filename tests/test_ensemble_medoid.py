import numpy as np
import pytest

from aiku_hands.inference.ensemble import medoid_chunk


def const(v, t=50):
    return np.full((t, 6), v, dtype=np.float32)


def test_two_agree_one_deviates_returns_an_agreeing_member_unchanged():
    chunks = np.stack([const(80.0), const(10.0), const(12.0)])
    out, idx = medoid_chunk(chunks)
    assert idx in (1, 2)
    assert np.array_equal(out, chunks[idx])  # a member's own chunk, never a blend


def test_distance_uses_only_the_executed_span():
    a, b, c = const(0.0), const(0.0), const(5.0)
    b[25:] = 100.0  # b differs from a only after the executed span
    c[25:] = 0.0
    _, idx = medoid_chunk(np.stack([c, a, b]), horizon=25)
    assert idx == 1  # a and b are identical on the first 25 steps, a has the lower index


def test_single_member_and_bad_shape():
    one = const(3.0)[None]
    out, idx = medoid_chunk(one)
    assert idx == 0 and np.array_equal(out, one[0])
    with pytest.raises(ValueError):
        medoid_chunk(const(1.0))


def test_non_finite_member_is_refused():
    chunks = np.stack([const(1.0), const(2.0), const(3.0)])
    chunks[0, 3, 2] = np.nan
    with pytest.raises(ValueError):
        medoid_chunk(chunks)
