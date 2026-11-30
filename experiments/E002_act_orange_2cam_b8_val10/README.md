# E002 · act orange 2cam b8 val10
> TL;DR (EN): E001 recipe with a 90/10 episode split and held-out L1 every 5k steps, trained to 100k.
> Train L1 falls 0.426 → 0.111 while held-out L1 stays flat at 0.51–0.53 from 5k on. In sim (eval protocol v1,
> 50 ep) 40k and 100k are indistinguishable: 27/50 vs 30/50 (paired McNemar p = 0.65). **More steps do not help.**
> E002 @ 40k is the reference point for the improvement experiments (E003+).

| 항목 | 값 |
|---|---|
| 상태 / Status | done |
| 목적 / Purpose | held-out 오차가 70k 이후에도 줄어드는지 → 학습 step 수와 checkpoint 선택 기준 결정 |
| 데이터 | cohab_orange 100 ep → train 90 ep (≈55.8k frame) / held-out 10 ep (task별 마지막 10%) |
| 모델 | ACT (E001과 동일), cams=front+wrist |
| 하드웨어 | Mac Studio M4 Max 36GB, MPS fp32 |
| 시간 | start 2026-11-27 21:27 / end 2026-11-28 07:20 / wall 9.89 h (0.353 s/step, eval 포함) |
| 커밋 | `ec0eb7d` (+ 미커밋 config, manifest 참조) |
| Config | [configs/train/act_orange_2cam_b8_val10.yaml](../../configs/train/act_orange_2cam_b8_val10.yaml) |

## 1. 설정 / Setup
- E001과 같은 인자 + `--dataset.eval_split=0.1 --eval_steps=5000 --steps=100000 --save_freq=10000`
- held-out L1은 `policy.eval()` 상태에서 계산됨: CVAE encoder 미사용 ($z=0$), KL 없음 → **추론과 같은 조건의 L1**

## 2. 학습 dynamics / Training dynamics
![E002 train vs held-out](../../figures/e002_train_vs_heldout.png)

| step | 5k | 10k | 20k | 40k | 60k | 80k | 100k |
|---|---|---|---|---|---|---|---|
| train L1 | 0.426 | 0.318 | 0.234 | 0.172 | 0.144 | 0.126 | 0.111 |
| held-out L1 | 0.520 | 0.515 | 0.521 | 0.529 | 0.526 | 0.523 | 0.525 |
- 📏 [`metrics/train.jsonl`](metrics/train.jsonl), [`metrics/offline_eval.jsonl`](metrics/offline_eval.jsonl)

## 3. 평가 / Evaluation (sim, eval protocol v1)
- HANDS run `20261128-205006_E002_v1_baseline` ([plan](eval/sim_v1_plan.json)): protocol_v1 success ([ADR-0004](../../docs/decisions/ADR-0004-sim-success-protocol.md)), h25, warmup → dataset frame-15 중앙값 자세, 30 s, seed 1000 (50개 배치)

| checkpoint | success | Wilson 95% CI | LeIsaac task_done | max_placed 평균 | 0/1/2/3개 |
|---|---|---|---|---|---|
| **40k** | **27/50** | [0.40, 0.67] | 10/50 | 2.46 | 2/5/11/32 |
| 100k | 30/50 | [0.46, 0.72] | 13/50 | 2.44 | 1/7/11/31 |
- paired (같은 trial, 49/50 배치 동일): 100k만 성공 11 / 40k만 성공 8, McNemar p = 0.65
- 📏 [`metrics/rollouts_sim.jsonl`](metrics/rollouts_sim.jsonl) · 재현 `python3 scripts/analyze_sim_rollouts.py experiments/E002_act_orange_2cam_b8_val10/metrics/rollouts_sim.jsonl`

## 4. 관찰 / Observations
- train–held-out gap이 학습 내내 커짐. 5k 이후 held-out L1 개선 없음
- sim 성공률도 40k ≈ 100k → offline 지표와 closed-loop 지표가 같은 결론 (학습량은 병목이 아님)

## 5. 한계 · 주의 / Caveats
- held-out 10 ep는 task별 마지막 10% (무작위 아님) → teleop 후반 데모의 특성이 섞였을 수 있음
- 100-step chunk의 L1은 다봉(multimodal) 미래에서 줄일 수 없는 오차를 포함함 → 절대값보다 추세로 해석
- sim 반복 간 편차가 큼 (README §6.5) → 50 ep 비교도 큰 차이만 판별 가능

## 6. 다음 단계 / Next
- E003+의 학습 step은 40k로 고정, 비교 기준은 E002 @ 40k와 E003 @ 40k

## 7. 재현 / Reproduce
```bash
caffeinate -is python scripts/run_train.py --config configs/train/act_orange_2cam_b8_val10.yaml
python3 sim/eval.py run configs/eval/E002_v1_baseline.json      # HANDS
```

## Open questions / 미해결
- held-out L1이 sim 성공률의 대리지표가 되는가 (checkpoint 간 상관): 2개 점으로는 판단 불가
