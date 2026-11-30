# AGENTS.md — instructions for AI coding agents working on an improvement proposal

You are helping an AIKU member implement **one improvement to the baseline policy** in a fork of
`ChanLumerico/aiku-hands`, to be submitted as a pull request. The maintainer trains and evaluates every PR on
fixed hardware. Read this file fully before changing code. Human-facing details: `README.md` (§3 baseline,
§5 evaluation, §6 results, §7 failure modes, §8 contribution workflow).

> `CLAUDE.md`, `docs/01_*`, `docs/02_*`, `docs/07_*`, `docs/08_*`, `scripts/ah`, and anything mentioning
> `ssh hands`, `macstudio`, tmux, or `~/Desktop/...` describe the **maintainer's machines**. Do not follow those
> procedures or try to reach those hosts from a contributor's environment.

## 1. Facts you can rely on (do not re-derive or contradict)
**Task.** LeIsaac 0.4.0 `LeIsaac-SO101-PickOrange-v0` (Isaac Sim 5.1, Isaac Lab 2.3): a single SO-101 arm moves
3 oranges onto a plate. Object positions are randomized at every reset. The policy controls absolute joint targets.

**Data.** HF `edge-inference/cohab-so101-pick-orange-dataset` (LeRobot v3.0): 100 episodes, 60,541 frames,
cameras `observation.images.front` and `observation.images.wrist` (480×640 RGB, AV1 video, decode with
`--dataset.video_backend=pyav`), `observation.state` and `action` are 6-D in lerobot units
([pan, lift, elbow, wrist_flex, wrist_roll] in −100..100, gripper in 0..100).
One frame is one simulator step (1/60 s), although the metadata says 30 fps. Training uses
`--dataset.eval_split=0.1`: 90 train episodes and the last 10% held out.

**Baseline = E003** (`configs/train/act_orange_2cam_b8_val10_c50.yaml`). It is lerobot 0.7.0 ACT
(`lerobot/policies/act/configuration_act.py`, `modeling_act.py`) with these effective values:

| field (`--policy.<field>`) | value | field | value |
|---|---|---|---|
| `type` | act | `n_obs_steps` | 1 (no history) |
| `chunk_size` | **50** (E001/E002: 100) | `n_action_steps` | **25** |
| `vision_backbone` | resnet18 | `pretrained_backbone_weights` | ResNet18_Weights.IMAGENET1K_V1 |
| `dim_model` | 512 | `n_heads` | 8 |
| `dim_feedforward` | 3200 | `feedforward_activation` | relu |
| `n_encoder_layers` | 4 | `n_decoder_layers` | **1** |
| `use_vae` | true | `latent_dim` | 32 |
| `n_vae_encoder_layers` | 4 | `kl_weight` | 10.0 |
| `dropout` | 0.1 | `pre_norm` | false |
| `temporal_ensemble_coeff` | null | `optimizer_lr` / `optimizer_lr_backbone` | 1e-5 / 1e-5 |
| `optimizer_weight_decay` | 1e-4 | normalization | mean/std for visual, state, action |

Trainer: AdamW, grad clip 10, no LR scheduler, batch size 8, seed 1000, **40,000 steps**, fp32.
Loss: L1 on the action chunk + `kl_weight` × KL(q(z | actions, state) ‖ N(0, I)). At inference the VAE encoder
is unused and z = 0. About 51.7M parameters.

**Differences from the ACT paper (arXiv 2304.13705, Table III).** All training hyperparameters are identical
except `n_decoder_layers` = 1 rather than 7. lerobot sets 1 on purpose because the original ACT code only used
the first decoder layer (tonyzhaozh/act issue #25). Inference is also different: we execute 25 actions per query
(h25) instead of the paper's temporal ensembling. In our simulator, temporal ensembling scored 5/20 against
12/20 for h25. Sensors and robot differ too: 2 cameras rather than 4, and a 6-DoF single arm rather than a
14-DoF bimanual one.

**Evaluation (fixed, ADR-0004).** `success` (protocol_v1) requires three conditions:
- all oranges inside the plate box (x, y ±10 cm; z ±7 cm)
- the gripper and jaw bodies more than 0.10 m from every orange
- both held for 60 consecutive steps (1 s), within 1800 policy steps (30 s)

Execution is h25, preceded by a 120-step warmup to `[27.3, -99.7, 96.6, 67.5, 30.6, 9.0]`. Each condition runs
50 episodes with seed 1000, so all conditions see the same 50 layouts. Report success with a Wilson 95% CI;
paired comparisons use an exact McNemar test.

**Results to date** (sim, protocol v1):
- E003 @40k: 36/50 (72%, CI [0.58, 0.83]); E002 @40k: 27/50 (54%, CI [0.40, 0.67])
- E003 vs E002, paired: 18 vs 9, p = 0.12
- Training longer does not help: E002 held-out L1 stays flat at 0.51–0.53 from 5k to 100k steps
- Run-to-run noise is large, so n = 50 only resolves differences of about 20 percentage points

**Observed failure modes** (`README.md` §7.1):
- `stall_jitter`: the arm freezes near the plate rim when an orange touches the plate
- `grasp_pos`: repeated failed grasps on oranges clustered near the robot base
- `place_pos`: the last orange is left just outside the plate, with no retry

Failures concentrate on layouts that are rare in the data. The CVAE posterior collapses: KL < 5e-4 after
about 35k steps in E001.

## 2. What a proposal may change, and what it must not
**May change** (pick one axis and keep the change minimal and attributable):
- model architecture
- loss formulation
- data curation or augmentation
- training procedure
- inference, if it is implementable inside the policy server

**Must not change:**
- The evaluation protocol: `sim/leisaac_act_rollout.py` (judge, warmup, time limit), `configs/eval/*`, ADR-0004
- The dataset or the split (`eval_split=0.1`), seed 1000, or the 40k step budget, unless the proposal is
  explicitly about one of these and says so in the PR
- Shared infrastructure without a stated reason: `scripts/run_train.py`, `src/aiku_hands/logging/*`,
  `sim/eval.py`, `sim/act_bridge.py`
- Installed packages: never edit `site-packages/lerobot/...`. Put new code under
  `src/aiku_hands/<area>/` (for example `src/aiku_hands/policies/<name>/`)

**Fairness note.** Image augmentation overlaps with the project's Domain Randomization study (Model B). If you
propose augmentation, state it in the PR, because an adopted change will be applied to both Model A and Model B.

## 3. How to implement
**Config-only change** (any existing `lerobot-train` flag):
1. Copy `configs/train/act_orange_2cam_b8_val10_c50.yaml` to `configs/train/<run_id>.yaml`.
2. Set `exp_id: E0XX`, `exp_dir: E0XX_<slug>`, `run_id`, `--output_dir=runs/<run_id>`, and `--job_name=<run_id>`.
   The maintainer assigns the final E-number, so use `E0XX` if you do not know it.
3. Change only the flags your hypothesis needs. Verify flag names with `lerobot-train --help` or the dataclass
   fields in `configuration_act.py`.

**Code change** (new module, loss, data transform, policy subclass):
1. Implement under `src/aiku_hands/`. Prefer subclassing or wrapping lerobot's `ACTConfig` / `ACTPolicy` over copying.
2. Training must still start from a `configs/train/*.yaml` through `lerobot-train` or a thin entry script in
   `scripts/` that the YAML's `entrypoint` names.
3. **The sim evaluation server loads checkpoints with `lerobot.policies.act.modeling_act.ACTPolicy`**
   (`sim/act_policy_server.py`). If your checkpoint cannot be loaded that way, add a loader path there behind a
   new flag (for example `--policy_class`), keeping the existing behaviour as the default. The server must still
   answer `infer` with a `(chunk_size, 6)` array in lerobot units.
4. Every new executable script needs the bytecode guard right after `from __future__ import annotations`:
   `import sys as _sys; _sys.dont_write_bytecode = True` (repo rule: no `__pycache__`).

**Hardware compatibility** (the maintainer runs on all three):
- Apple MPS (Mac Studio M4 Max, 36 GB)
- CUDA sm_86 (RTX 3060, 12 GB)
- CUDA sm_61 (Titan Xp, 12 GB): no bf16, no FlashAttention, very slow fp16

Use fp32 only, and avoid CUDA-only kernels or ops that MPS does not support. Keep peak training memory under
about 10 GB at batch size 8, and state your estimate in the PR. Software: Python 3.12, `lerobot==0.7.0`
(`[dataset,training]`), torch 2.15. Do not use Python 3.14.

## 4. Verify before opening the PR
```bash
huggingface-cli download edge-inference/cohab-so101-pick-orange-dataset --repo-type dataset \
    --local-dir ~/datasets/cohab_orange                                    # 1.1 GB, once
python scripts/smoke_train.py --config configs/train/<run_id>.yaml --print  # inspect the command
python scripts/smoke_train.py --config configs/train/<run_id>.yaml          # 200 steps, writes runs/smoke/ (gitignored)
PYTHONDONTWRITEBYTECODE=1 pytest -q -p no:cacheprovider                    # existing tests must pass
```
- The smoke run must finish without errors and log decreasing loss. Paste its last lines into the PR.
- If you touched the policy server, show that a smoke checkpoint loads: instantiate your loader on
  `runs/smoke/<...>/checkpoints/last/pretrained_model` and call `infer` on dummy inputs of the documented shapes.

## 5. Pull request
- Target `main`. Use branch `exp/<name>-<short-slug>`. Fill `.github/pull_request_template.md`: axis, hypothesis
  (which failure mode it targets), changes, smoke log, expected cost.
- Never commit checkpoints, datasets, videos, `runs/`, `outputs/`, files over 50 MB, `.env`, tokens, or `__pycache__`.
- Commit style: Conventional Commits (`feat:`, `exp(E0XX):`, `fix:`, `docs:`).
- The maintainer runs 40k steps, then protocol v1 with 50 episodes on the same layouts as E003, compares paired
  against E003 @40k, and posts the result in the PR. Promising results get 50 more episodes.

## 6. Where to look
| need | file |
|---|---|
| baseline numbers, results, failure modes | `README.md` §3, §6, §7 · `experiments/E00{1,2,3}_*/README.md` |
| raw results (recompute, do not copy) | `experiments/*/metrics/rollouts_sim.jsonl` · `python3 scripts/analyze_sim_rollouts.py <file>` |
| training logs | `experiments/*/metrics/train.jsonl`, `offline_eval.jsonl` |
| evaluation definition | `docs/decisions/ADR-0004-sim-success-protocol.md` · `sim/leisaac_act_rollout.py` (`ProtocolJudge`) |
| policy server contract | `sim/act_policy_server.py` · `sim/act_bridge.py` |
| dataset facts | `docs/03_data.md` · `scripts/analyze_dataset_rest_pose.py` |
| logging schema | `docs/05_logging_spec.md` |
