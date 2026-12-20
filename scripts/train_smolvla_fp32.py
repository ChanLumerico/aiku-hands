#!/usr/bin/env python
"""lerobot-train for SmolVLA with every weight in float32.

    python scripts/train_smolvla_fp32.py --policy.path=lerobot/smolvla_base <lerobot-train args>

lerobot 0.7.0 builds SmolVLA's VLM in bfloat16 (the dtype named in the VLM's own config; also with
`--policy.load_vlm_weights=false`) and keeps it there, while the action expert is float32. This repo's hardware rule is
float32 only (AGENTS.md section 3). The policy is cast right after lerobot builds it, before the optimizer is created;
nothing else changes, and the saved checkpoint holds float32 weights (`sim/act_policy_server.py --policy_class smolvla`).
"""

from __future__ import annotations

import sys as _sys

_sys.dont_write_bytecode = True  # repo rule: never create __pycache__ (CLAUDE.md §3.9)

import logging


def main() -> None:
    import lerobot.scripts.lerobot_train as lerobot_train

    make_policy = lerobot_train.make_policy

    def make_policy_fp32(*args, **kwargs):
        policy = make_policy(*args, **kwargs).float()
        dtypes = sorted({str(p.dtype) for p in policy.parameters()})
        logging.info(f"train_smolvla_fp32: parameter dtypes after the cast: {dtypes}")
        return policy

    lerobot_train.make_policy = make_policy_fp32
    lerobot_train.main()


if __name__ == "__main__":
    main()
