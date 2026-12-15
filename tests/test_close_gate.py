import numpy as np

from aiku_hands.inference.close_gate import CloseGate


def chunk(grip):
    """(len, 6) chunk whose five arm joints count up with the index, so a held pose is visible."""
    grip = np.asarray(grip, dtype=np.float32)
    c = np.zeros((len(grip), 6), dtype=np.float32)
    c[:, :5] = np.arange(len(grip), dtype=np.float32)[:, None]
    c[:, 5] = grip
    return c


LATE = chunk([60] * 12 + [10] * 38)  # opens, then closes at index 12 of the executed span


def test_late_close_is_held_five_steps_before():
    gate = CloseGate()
    out = gate(LATE)
    assert gate.last_onset == 12 and gate.last_gated
    assert np.array_equal(out[:8], LATE[:8])  # unchanged up to index 7
    assert np.all(out[7:] == LATE[7])  # pose and open gripper of index 7 from there on
    assert LATE[12, 5] == 10  # the input chunk is not modified


def test_chunk_after_a_gated_one_passes_then_gating_resumes():
    gate = CloseGate()
    gate(LATE)
    assert gate(LATE) is LATE and not gate.last_gated and gate.last_onset == 12
    assert gate(LATE) is not LATE and gate.last_gated


def test_unchanged_when_the_close_is_early_absent_or_beyond_the_executed_span():
    for grip in ([60] * 3 + [10] * 47, [60] * 50, [10] * 50, [60] * 30 + [10] * 20):
        gate, x = CloseGate(), chunk(grip)
        assert gate(x) is x and not gate.last_gated


def test_onset_values():
    gate = CloseGate()
    gate(chunk([60] * 3 + [10] * 47))
    assert gate.last_onset == 3
    gate.reset()
    gate(chunk([60] * 30 + [10] * 20))
    assert gate.last_onset == -1


def test_half_closed_gripper_at_the_hold_index_is_left_alone():
    gate = CloseGate()
    x = chunk([60] * 8 + [36, 33, 30, 27, 24, 22] + [10] * 36)  # onset 14, command at index 9 is 33
    assert gate(x) is x and gate.last_onset == 14 and not gate.last_gated


def test_open_memory_carries_over_and_reset_clears_it():
    gate = CloseGate()
    gate(chunk([60] * 50))  # the gripper has been open
    x = chunk([30] * 10 + [10] * 40)  # never >= 38 inside this chunk
    assert gate(x) is x and gate.last_onset == 10
    gate.reset()
    gate(x)
    assert gate.last_onset == -1


def test_memory_follows_what_was_returned():
    gate = CloseGate()
    gate(LATE)  # gated: the close did not happen
    x = chunk([30] * 4 + [10] * 46)  # closes at index 4 only if the gripper is still counted as open
    gate(x)
    assert gate.last_onset == 4
