#!/usr/bin/env python
"""lerobot-train, with ACT's L1 action loss weighted per chunk offset while training.

    python scripts/train_chunk_weight.py --chunk_weight=25:0.5 <lerobot-train args>

`--chunk_weight=<front>:<back_weight>`: the first `front` predicted actions of each chunk keep weight 1 and the
rest get `back_weight`; the L1 is divided by the summed weights of the valid steps times the number of joints
(src/aiku_hands/losses/chunk_weighted_l1.py). The KL term, the model, the data, the held-out eval_loss and the
checkpoint format are those of plain lerobot-train, so `sim/act_policy_server.py` loads the checkpoint unchanged.
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

from pathlib import Path

_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # aiku_hands, also when it is not pip-installed

FLAG = "--chunk_weight="


def main() -> None:
    values = [a[len(FLAG):] for a in _sys.argv[1:] if a.startswith(FLAG)]
    if len(values) != 1:
        raise SystemExit(f"{FLAG}<front>:<back_weight> is required once")
    front, back_weight = int(values[0].split(":")[0]), float(values[0].split(":")[1])
    _sys.argv = [a for a in _sys.argv if not a.startswith(FLAG)]

    import lerobot.scripts.lerobot_train as lerobot_train
    from lerobot.policies.act.modeling_act import ACTPolicy

    from aiku_hands.losses.chunk_weighted_l1 import make_weighted_forward

    ACTPolicy.forward = make_weighted_forward(ACTPolicy.forward, front, back_weight)
    print(f"{FLAG}: training L1 weight 1 for chunk offsets < {front}, {back_weight} after; eval_loss unweighted", flush=True)
    lerobot_train.main()


if __name__ == "__main__":
    main()
