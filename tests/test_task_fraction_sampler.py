import numpy as np
import pytest

from aiku_hands.sampling.task_fraction import TaskFractionSampler

FROM, TO = [0, 10, 20, 30], [10, 20, 30, 40]  # episodes 0, 1: other task; 2, 3: target task (20 of 40 frames)


def epoch(s):
    return np.array(list(iter(s)))


def test_other_frames_once_and_target_subset_at_the_fraction():
    s = TaskFractionSampler(FROM, TO, target_episodes=[2, 3], fraction=0.2, seed=0)
    assert len(s) == 25 and s.n_target_per_epoch == 5  # 20 * 0.2 / 0.8
    e = epoch(s)
    assert len(e) == 25 and len(set(e.tolist())) == 25  # no frame twice in an epoch
    assert sorted(e[e < 20].tolist()) == list(range(20))
    assert np.all(e[e >= 20] < 40) and (e >= 20).sum() == 5


def test_target_subset_changes_between_epochs_and_repeats_with_the_seed():
    a = TaskFractionSampler(FROM, TO, target_episodes=[2, 3], fraction=0.2, seed=0)
    b = TaskFractionSampler(FROM, TO, target_episodes=[2, 3], fraction=0.2, seed=0)
    e1, e2 = epoch(a), epoch(a)
    assert set(e1[e1 >= 20].tolist()) != set(e2[e2 >= 20].tolist())
    assert np.array_equal(e1, epoch(b))


def test_unused_episodes_stay_out():
    s = TaskFractionSampler(FROM, TO, target_episodes=[2, 3], fraction=0.2, episode_indices_to_use=[0, 1, 2], seed=0)
    e = epoch(s)
    assert e.max() < 30 and s.n_target_per_epoch == 5


def test_fraction_must_be_below_the_natural_share():
    with pytest.raises(ValueError):
        TaskFractionSampler(FROM, TO, target_episodes=[2, 3], fraction=0.5, seed=0)


def test_group_shares_fixed_and_rest_once():
    from aiku_hands.sampling.task_fraction import GroupFractionSampler

    # episode 0 = rest (10 frames, all once = 50 %); group A = episode 1 (10 frames) at 25 %; group B = episodes 2, 3 at 25 %
    s = GroupFractionSampler(FROM, TO, groups=[([1], 0.25), ([2, 3], 0.25)], seed=0)
    assert len(s) == 20 and s.n_group == [5, 5]
    e = epoch(s)
    assert sorted(e[e < 10].tolist()) == list(range(10))
    assert ((e >= 10) & (e < 20)).sum() == 5 and (e >= 20).sum() == 5
    assert len(set(e[e >= 10].tolist())) == 10  # enough frames: no repetition inside a group


def test_group_repeats_when_short():
    from aiku_hands.sampling.task_fraction import GroupFractionSampler

    # rest = episodes 0-2 (30 frames) at 25 % -> epoch 120; group = episode 3 (10 frames) at 75 % -> 90 draws = 9 passes
    s = GroupFractionSampler(FROM, TO, groups=[([3], 0.75)], seed=0)
    e = epoch(s)
    assert len(e) == 120 and (e >= 30).sum() == 90 and np.bincount(e[e >= 30] - 30).tolist() == [9] * 10


def test_head_boost_moves_draws_to_the_first_rows():
    kw = dict(target_episodes=[0, 1], fraction=0.5 - 1e-9, seed=0)  # target = the human demos, other = two corrective segments
    s = TaskFractionSampler([0, 100, 200, 220], [100, 200, 220, 240], head_rows=5, head_share=0.5, **kw)
    e = epoch(s)
    other = e[e >= 200]
    assert len(s) == 80 and len(e) == 80 and len(other) == 40  # sizes as without the boost
    head = ((other - 200) % 20) < 5
    assert s.n_head_per_epoch == 20 and head.sum() >= 20  # 20 draws from the 10 head frames, some of the rest land there too
    assert len(set(other[head].tolist())) == 10
    plain = epoch(TaskFractionSampler([0, 100, 200, 220], [100, 200, 220, 240], **kw))
    assert sorted(plain[plain >= 200].tolist()) == list(range(200, 240))  # off by default: every frame once


def test_head_boost_needs_both_numbers():
    with pytest.raises(ValueError):
        TaskFractionSampler(FROM, TO, target_episodes=[2, 3], fraction=0.2, head_rows=5, seed=0)


def test_groups_with_a_head_boost_for_the_rest():
    from aiku_hands.sampling.task_fraction import GroupFractionSampler

    # human = episode 0 (100 frames), small group = episode 1 (100 frames), rest = two corrective segments of 20 frames
    bounds, groups = ([0, 100, 200, 220], [100, 200, 220, 240]), [([0], 0.4), ([1], 0.1)]
    s = GroupFractionSampler(*bounds, groups=groups, head_rows=5, head_share=0.5, seed=0)
    e = epoch(s)
    rest = e[e >= 200]
    assert len(s) == len(e) == 80 and s.n_group == [32, 8] and len(rest) == 40
    assert s.n_head_per_epoch == 20 and (((rest - 200) % 20) < 5).sum() >= 20
    assert ((e < 100).sum(), ((e >= 100) & (e < 200)).sum()) == (32, 8)
    plain = epoch(GroupFractionSampler(*bounds, groups=groups, seed=0))
    assert sorted(plain[plain >= 200].tolist()) == list(range(200, 240))  # off by default: every frame once
