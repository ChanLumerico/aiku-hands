import numpy as np
import pytest

from aiku_hands.sampling.exclude_frames import ExcludeFramesSampler, parse_ranges

FROM, TO = [0, 10, 20, 30], [10, 20, 30, 40]  # four episodes of 10 frames


def epoch(s):
    return np.array(list(iter(s)))


def test_parse_ranges():
    assert parse_ranges("11:16-231,33:789-996") == [(11, 16, 231), (33, 789, 996)]


def test_listed_frames_never_drawn_and_the_rest_once():
    s = ExcludeFramesSampler(FROM, TO, exclude=[(1, 2, 5), (3, 0, 10)], seed=0)
    assert len(s) == 27 and s.n_excluded == 13
    e = epoch(s)
    assert sorted(e.tolist()) == [i for i in range(30) if i not in (12, 13, 14)]


def test_epochs_differ_and_repeat_with_the_seed():
    a = ExcludeFramesSampler(FROM, TO, exclude=[(1, 2, 5)], seed=0)
    b = ExcludeFramesSampler(FROM, TO, exclude=[(1, 2, 5)], seed=0)
    e1, e2 = epoch(a), epoch(a)
    assert not np.array_equal(e1, e2) and np.array_equal(e1, epoch(b))


def test_ranges_in_unused_episodes_change_nothing():
    s = ExcludeFramesSampler(FROM, TO, exclude=[(3, 0, 10)], episode_indices_to_use=[0, 1, 2], seed=0)
    assert len(s) == 30 and s.n_excluded == 0


def test_range_outside_the_episode_is_refused():
    with pytest.raises(ValueError):
        ExcludeFramesSampler(FROM, TO, exclude=[(1, 5, 11)], seed=0)
