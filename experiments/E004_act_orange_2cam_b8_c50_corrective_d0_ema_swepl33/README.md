# E004 · act orange 2cam b8 c50 corrective d0 ema swepl33
> TL;DR (EN): The best single-model recipe (corrective_d0_ema) retrained on the Mac with 516 distillation episodes from
> the swepl teacher pair added at 1/3 of every epoch. Only the data root, episode list, sampler shares, seed and names
> differ from the base config. Running since 2026-12-21 19:25 KST; results pending (sim evaluation on the HANDS PC).

| 항목 | 값 |
|---|---|
| 상태 / Status | running |
| 목적 / Purpose | teacher(swepl pair, 283/300) → 단일 ACT distillation 효과 확인 |
| 데이터 | `distill_swepl_s2_mix816_v1` (1,332 ep / 531,482 frames / 7 tasks) |
| 모델 | ACT, cams=front+wrist, chunk 50 / n_action_steps 25, dropout 0, EMA(warmup) |
| 하드웨어 | Mac Studio M4 Max 36GB, MPS fp32 |
| 시간 | start 2026-12-21 19:25 KST / end – / wall – |
| 커밋 | manifest.json 참조 |
| Config | [configs/train/act_orange_2cam_b8_val10_c50_corrective_d0_ema_swepl33.yaml](../../configs/train/act_orange_2cam_b8_val10_c50_corrective_d0_ema_swepl33.yaml) |

## 1. 설정 / Setup
- base: `configs/train/act_orange_2cam_b8_val10_c50_corrective_d0_ema.yaml` (RunPod 6 seed, swepl pair 안에서 283/300)
- 바꾼 것: dataset root, episode list (기존 552 ep + 합성 816–1331 전부), `--task_fraction`, `--seed=5000`, 이름
- 합성 데이터 (task 6, `distill swepl s2_trim_stall`)
  - 생성: HANDS `runs/gen/20261221-022955_distill_swepl`, teacher swepl, 6 layout seed 그룹 × 83–84 ep
  - 📏 teacher 성공 480/500 = 0.96, Wilson 95% CI [0.94, 0.97] (`gen.py summary`)
  - curation `scripts/curate_distill.py --rule s2_trim_stall --tail 66`: 성공 480 ep + 실패 ep의 안정 배치 구간 18개 → 516 ep, 254,845 frames
  - 📏 정책 frame 대비 13.5% 제거 (tail 이후 + switch/release 대기 2.5%)
  - normalization stats는 human 100 demo 그대로 (sha256 `9e083ac6…`)
- epoch 구성 (📏 학습 로그, train split 기준)

  | 그룹 | share | train frames | epoch당 draw |
  |---|---|---|---|
  | human demo (task 0) | 0.1138 | 55,771 | 16,167 |
  | 정책 자기 step (task 4) | 0.2195 | 71,014 | 31,184 |
  | 합성 distill (task 6) | 0.3333 | 228,485 | 47,351 |
  | 교정 (task 1–3) | 0.3334 | 47,365 | 47,365 |
  | 합계 (epoch) | | | 142,067 |

- train/eval split: 960 train / 108 eval ep (eval_split 0.1, task별 마지막 10%)

## 2. 학습 dynamics / Training dynamics
- (학습 종료 후 `metrics/train.jsonl`, `metrics/offline_eval.jsonl`에서 작성)

## 3. 평가 / Evaluation
- 계획: HANDS PC에서 protocol v1 judge, base와 같은 평가 seed(61000, 62000)로 50 ep씩. 단일 모델 그리고 takeover pair의 main으로

## 4. 관찰 / Observations
## 5. 한계 · 주의 / Caveats
- 🔮 40k step × batch 8 = 320k samples ≈ 2.25 epoch. 합성 frame당 평균 약 0.47회만 보게 됨 → 합성 데이터 일부는 한 번도 보지 않을 수 있음
- seed 5000은 swepl main(`rp_r2d0e_t5000ema`)과 숫자만 같음. base는 RunPod CUDA, 이번은 Mac MPS라 짝지은 비교가 아님
- base config의 측정치(283/300)는 6 seed 결과이므로, 단일 seed인 E004와 직접 비교하면 seed 분산이 섞임

## 6. 다음 단계 / Next
- 학습 종료 후 40k EMA checkpoint를 HANDS로 sync → sim 평가

## 7. 재현 / Reproduce
```bash
caffeinate -is python scripts/run_train.py --exp E004 --config configs/train/act_orange_2cam_b8_val10_c50_corrective_d0_ema_swepl33.yaml
```
- 데이터셋 재현: HANDS에서 `scripts/curate_distill.py --run <gen run> --rule s2_trim_stall --human <816 ep 사본> --in_place --out <같은 사본> --tail 66`

## Open questions / 미해결
- s2는 실패 episode의 부분 성공 구간(18개)도 포함함. Notion 팁(성공 ep만 사용)과 다름
- 합성 영상은 생성 시 crf 18 → curation에서 다시 libsvtav1 crf 30으로 인코딩됨 (이중 손실 압축)
- tail 66은 human 기준 frame 수. 합성 데이터 fps도 30이라 같은 시간이지만, teacher 동작 속도 차이는 반영하지 않음
- EDA에서 교정 task의 영상 통계가 human과 구별되는 것으로 나옴. 합성 데이터도 sim 렌더링이라 같은 문제가 있을 수 있음
- teacher 283/300은 teacher를 고른 평가 seed에서 측정한 값임. 새 layout에서는 아직 측정하지 않음
- `leisaac_success`로 끝난 합성 ep(84/500)에는 post phase가 없음
