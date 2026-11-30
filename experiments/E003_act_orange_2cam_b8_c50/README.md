# E003 · act orange 2cam b8 c50
> TL;DR (EN): E002 recipe with chunk_size 50 / n_action_steps 25 (train on the horizon we execute), 40k steps.
> Sim success (eval protocol v1, same 50 layouts as E002): 36/50 = 72% [0.58, 0.83] vs E002 @ 40k 27/50 = 54%
> [0.40, 0.67]; paired +18/−9, McNemar p = 0.12. Direction is positive but not significant at n = 50.
> Current best recipe → base recipe for the next round of improvement proposals.

| 항목 | 값 |
|---|---|
| 상태 / Status | done |
| 목적 / Purpose | sweep 2에서 "100개 예측 중 25개만 실행"이 가장 좋았음 → 학습도 그 horizon에 맞추면 나아지는가 |
| 데이터 | E002와 동일 (train 90 ep / held-out 10 ep) |
| 모델 | ACT, `chunk_size=50`, `n_action_steps=25`, 나머지 E002와 동일 (≈51.6M params) |
| 하드웨어 | Mac Studio M4 Max 36GB, MPS fp32 |
| 시간 | start 2026-11-28 20:48 / end 2026-11-29 00:43 / wall 3.93 h (0.344 s/step) |
| 커밋 | `684d0fd` (+ 미커밋 config, manifest 참조) |
| Config | [configs/train/act_orange_2cam_b8_val10_c50.yaml](../../configs/train/act_orange_2cam_b8_val10_c50.yaml) |

## 1. 설정 / Setup
- E002 대비 변경: `--policy.chunk_size=50 --policy.n_action_steps=25 --steps=40000`
- 근거 (📏 [E001 sweep 2](../E001_act_orange_2cam_b8/README.md)): 70k 모델에서 h25 12/20 > h100 6/20 (McNemar p = 0.031), h10·temporal ensembling은 h25보다 나쁨

## 2. 학습 dynamics / Training dynamics
| step | 5k | 10k | 20k | 30k | 40k |
|---|---|---|---|---|---|
| train L1 | 0.367 | 0.288 | 0.210 | 0.173 | 0.153 |
| held-out L1 | 0.415 | 0.416 | 0.419 | 0.432 | 0.432 |
- held-out L1 수치는 chunk 길이가 달라 E002 (100 step)와 직접 비교 불가 (짧은 horizon이 원래 쉬움)
- 📏 [`metrics/train.jsonl`](metrics/train.jsonl), [`metrics/offline_eval.jsonl`](metrics/offline_eval.jsonl)

## 3. 평가 / Evaluation (sim, eval protocol v1)
- HANDS run `20261129-004719_E003_v1` ([plan](eval/sim_v1_plan.json)), E002 @ 40k와 같은 50개 배치 (50/50 동일 확인)

| 모델 @40k | success | Wilson 95% CI | LeIsaac task_done | max_placed 평균 | 0/1/2/3개 |
|---|---|---|---|---|---|
| E002 (chunk 100) | 27/50 | [0.40, 0.67] | 10/50 | 2.46 | 2/5/11/32 |
| **E003 (chunk 50)** | **36/50** | **[0.58, 0.83]** | 6/50 | 2.54 | 4/2/7/37 |
- paired: E003만 성공 18 / E002만 성공 9 → McNemar p = 0.12. max_placed 차이 +0.08 [−0.26, +0.42]
- 📏 [`metrics/rollouts_sim.jsonl`](metrics/rollouts_sim.jsonl)

## 4. 관찰 / Observations (영상, 🔮 소수 사례)
- trial 4: 접시에 붙은 오렌지 배치 → 팔이 접시 가장자리 위에서 30 s 정지 (`stall_jitter`)
- trial 5: base 근처에 몰린 오렌지 → 반복 grasp 시도, 밀기만 하고 들지 못함 (`grasp_pos`)
- 실패가 **드문 배치** (접시 인접, base 근처 군집)에 몰리는 경향

## 5. 한계 · 주의 / Caveats
- 50개 배치 중 27개에서 두 모델 결과가 갈림 → sim 반복 간 편차가 커서 n = 50으로는 약 20%p 이상만 판별 가능
- 단일 학습 seed

## 6. 다음 단계 / Next
- 다음 개선 실험의 기준 레시피 (README §8)
- 최종 후보는 같은 배치로 50 ep 추가 (총 100 ep) 평가

## 7. 재현 / Reproduce
```bash
caffeinate -is python scripts/run_train.py --config configs/train/act_orange_2cam_b8_val10_c50.yaml
python3 sim/eval.py run configs/eval/E003_v1.json      # HANDS
```

## Open questions / 미해결
- chunk 50의 효과가 "실행 horizon 정렬" 때문인지 "예측 대상 단축" 때문인지 분리 안 됨 (chunk 50 / n_action_steps 50 대조군 없음)
