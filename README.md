# aiku-hands — Sim-to-Real ACT on SO-101 with Domain Randomization

> **TL;DR (EN)**: AIKU × HANDS research repo. We train ACT purely on Isaac Lab (LeIsaac) simulation demos and will
> deploy it on a real SO-101 arm, testing whether sim-side Domain Randomization improves real-world robustness.
> **Current best (sim, eval protocol v1, 50 ep): 72% [58, 83]** with ACT + chunk 50 (E003); reference baseline 54%
> [40, 67] (E002 @ 40k). Training longer does not help; how actions are executed and which layouts appear in the data
> matter more. Every number here is recomputed from committed JSONL and reported with a Wilson 95% CI.
> **Improvement proposals: §8** (fork → implement → PR, we run them on Mac Studio + RTX 3060 + 8× Titan Xp).
> **AI coding agents: read [AGENTS.md](AGENTS.md) first** (exact baseline config, fixed evaluation, implementation and PR rules).

## 목차 / Contents
1. [목표와 연구 질문](#1-목표와-연구-질문--goal--rqs) · 2. [현재 상태](#2-현재-상태--status-2026-11-30) · 3. [베이스라인 모델](#3-베이스라인-모델--baseline-act)
4. [데이터와 sim 환경](#4-데이터와-sim-환경--data--simulator) · 5. [평가 프로토콜 v1](#5-평가-프로토콜-v1--evaluation-protocol)
6. [실험 목록과 결과](#6-실험-목록과-결과--experiments--results) · 7. [알려진 실패 유형과 열린 문제](#7-알려진-실패-유형과-열린-문제--failure-modes--open-problems)
8. [**개선안 기여 방법**](#8-개선안-기여-방법--how-to-contribute-an-improvement) · 9. [재현](#9-재현--reproduce) · 10. [디렉터리·문서](#10-디렉터리문서--layout--docs) · 11. [참고문헌](#11-참고문헌--references)

---

## 1. 목표와 연구 질문 / Goal & RQs
- sim 데이터만으로 학습한 ACT가 실제 SO-101에서 pick-and-place를 수행하는지 확인하고, sim-side DR이 실제 환경 변화에 대한 robustness를 높이는지 검증함 → [docs/00](docs/00_project_overview.md)

| ID | 질문 | 지표 |
|---|---|---|
| RQ1 | sim-only ACT가 실제 SO-101에서 동작하는가 | sim-to-real gap $S_{\text{sim}} - S_{\text{real}}$ |
| RQ2 | sim DR이 실제 성능·robustness를 높이는가 | 조건별 $S$, $S_{\text{normal}} - S_{\text{changed}}$ |
| RQ3 (선택) | real demo 10/20/30 ep 추가 효과 | fine-tune 비교 |

- **Model A** nominal ACT (지금 개선 중인 모델) · **Model B** DR sim 데이터로 학습한 ACT (A와 같은 hyperparameter) · **Model C** B + real demo fine-tune

## 2. 현재 상태 / Status (2026-11-30)
| 영역 | 상태 |
|---|---|
| 학습 pipeline (Mac Studio, MPS) | ✅ `scripts/run_train.py` + JSONL 로깅 (train / system / events / offline_eval) |
| sim 평가 pipeline (HANDS, RTX 3060) | ✅ `sim/eval.py` 한 줄 실행, 진행 막대, Wilson CI, resume ([docs/08](docs/08_sim_eval.md)) |
| 평가 기준 | ✅ **protocol v1** 확정 ([ADR-0004](docs/decisions/ADR-0004-sim-success-protocol.md), §5) |
| Model A 성능 (sim) | E003 **36/50 = 72% [58, 83]** · 기준점 E002 @40k 27/50 = 54% [40, 67] |
| real SO-101 | ⚠️ follower USB: 케이블 불량 확인 (보드 정상), 허브 경유 시 EMI 끊김 미해결 · 카메라 허브 분리 |
| real wrist camera | ⚠️ intrinsics 측정 완료, **mount offset 미측정** |
| RQ1 (real rollout) | ⬜ 미착수 |

![sim success summary](figures/eval_summary.png)

---

## 3. 베이스라인 모델 / Baseline (ACT)
lerobot 0.7.0의 ACT 구현을 그대로 사용함 (`--policy.type=act`). 📏 값은 E001 checkpoint의 `config.json`, `train_config.json`에서 읽음.

### 3.1 구조 / Architecture
```
학습 시                                                    추론 시 (z = 0)
 joint state (6) ─┐                                          
 action chunk     ├─ CVAE encoder (Transformer 4층) ──► μ, logσ² (32) ──► z ~ N(μ, σ²)
 (k × 6)  [CLS] ──┘        * 이미지는 넣지 않음                                    │
                                                                                    ▼
 front 480×640 ─ ResNet18 (ImageNet) ─► 15×20×512 ─► 300 tokens ─┐
 wrist 480×640 ─ ResNet18 (ImageNet) ─► 15×20×512 ─► 300 tokens ─┼─► Transformer encoder (4층) ──┐
 joint state (6) ─ linear ─► 1 token ─────────────────────────────┤      (602 tokens, d=512)       │
 z (32) ─ linear ─► 1 token ──────────────────────────────────────┘                                ▼
                                       k개의 decoder query ─► Transformer decoder (1층, cross-attn) ─► linear ─► k × 6 actions
```
- 출력: 다음 $k$ step의 **절대 관절 목표값** (6-D, lerobot 단위). 입력은 현재 1 frame만 사용 (`n_obs_steps=1`, history 없음)
- 손실: $\mathcal{L} = \lVert \hat a_{t:t+k} - a_{t:t+k} \rVert_1 + \beta \, D_{\mathrm{KL}}\big(q_\phi(z \mid a_{t:t+k}, s_t) \,\Vert\, \mathcal{N}(0, I)\big)$, $\beta = 10$
- 추론: CVAE encoder는 버리고 $z = 0$으로 decoding. 정규화는 state·action·image 모두 mean/std
- 파라미터 수: 약 51.7M (📏 fp32 `model.safetensors` 206.7 MB ÷ 4 B)

### 3.2 학습 설정과 ACT 논문 대비 / Hyperparameters vs. the ACT paper
| 항목 | 원 논문 (Table III) | 우리 baseline | 비고 |
|---|---|---|---|
| learning rate | 1e-5 | 1e-5 (backbone도 1e-5) | ✅ 동일 |
| batch size | 8 | 8 | ✅ |
| encoder layers | 4 | 4 | ✅ |
| **decoder layers** | **7** | **1** | ⚠️ lerobot 기본값. 원 공식 코드에 버그가 있어 실제로는 첫 층만 쓰였고, lerobot은 그 동작을 재현하려고 1로 둠 ([act#25](https://github.com/tonyzhaozh/act/issues/25)) |
| hidden / heads / FFN | 512 / 8 / 3200 | 512 / 8 / 3200 | ✅ |
| chunk size $k$ | 100 | 100 (E001·E002) → **50 (E003)** | E003에서 변경 |
| $\beta$ (KL weight) | 10 | 10 | ✅ |
| dropout | 0.1 | 0.1 | ✅ |
| latent dim / CVAE encoder | 32 / 4층 | 32 / 4층 | ✅ (논문 Fig. 11) |
| optimizer | Adam(W) | AdamW, weight decay 1e-4, grad clip 10, scheduler 없음 | lerobot preset |
| 재구성 손실 | L1 (본문) | L1 | 논문 Algorithm 1에는 MSE로 적혀 있으나 본문은 L1 |
| **추론 실행** | temporal ensembling (매 step 질의, $w_i = e^{-m i}$) | **chunk 실행 h25** (25 step마다 질의) | 우리 sim에서는 TE가 h25보다 나빴음 (§6.3) |
| checkpoint 선택 | 최저 validation loss | 고정 step (40k) | held-out L1이 5k 이후 평평 (§6.2) |
| 관측 / 행동 | 카메라 4대, 14-DoF 양팔 (실제) | 카메라 2대 (front + wrist), 6-DoF 한 팔 (sim) | 과제·로봇이 다름 |
| 데이터 | task당 50 demo (사람 teleop, real) | 100 demo (sim teleop) | §4 |

- 정리: **학습 hyperparameter는 논문 Table III와 같고, decoder 층 수만 lerobot 관례(1층)를 따름.** 추론은 TE 대신 chunk 실행을 씀

### 3.3 학습 비용 / Cost (📏 Mac Studio M4 Max, MPS fp32)
| 실험 | step | wall | s/step |
|---|---|---|---|
| E001 | 70k | 6.66 h | 0.342 |
| E002 | 100k | 9.89 h | 0.353 (eval 포함) |
| E003 | 40k | 3.93 h | 0.344 |

---

## 4. 데이터와 sim 환경 / Data & simulator
### 4.1 데이터셋
- [`edge-inference/cohab-so101-pick-orange-dataset`](https://huggingface.co/datasets/edge-inference/cohab-so101-pick-orange-dataset) (LeRobot v3.0, 1.1 GB): Isaac Sim 5.1 부엌 장면에서 SO-101 leader arm으로 teleop한 sim 데모
- 100 ep, 60,541 frame (평균 약 605 frame/ep, long tail: ep33 2,564 · ep40 1,912 frame)
- 관측: front + wrist RGB 640×480 (AV1), joint state 6-D · 행동: 절대 관절 목표 6-D (−100..100, gripper 0..100)
- ⚠️ 메타데이터는 30 fps지만 **1 frame = sim 1 step (1/60 s)** 으로 기록됨 → 정책도 60 Hz step 기준으로 실행함
- 시작 자세: 녹화 시작 후 약 15 frame 만에 접힌 자세를 지나 작업 시작 (📏 [`scripts/analyze_dataset_rest_pose.py`](scripts/analyze_dataset_rest_pose.py))
- 끝 자세: LeIsaac rest 범위(관절별 ±30°) 안에서 끝나는 ep는 **18/100**뿐 (wrist_roll 77, pan 48개 위반)
- E002 이후 split: train 90 ep / held-out 10 ep (task별 마지막 10%, `--dataset.eval_split=0.1`)

### 4.2 sim 환경
- LeIsaac 0.4.0 `LeIsaac-SO101-PickOrange-v0` (Isaac Sim 5.1, Isaac Lab 2.3): 오렌지 3개를 접시로 옮기는 과제, reset마다 물체 위치 무작위화
- 정책 서버(lerobot 0.7.0 env)와 sim(LeIsaac env)을 TCP로 연결 → [sim/act_policy_server.py](sim/act_policy_server.py), [sim/leisaac_act_rollout.py](sim/leisaac_act_rollout.py), [docs/07](docs/07_sim_rollout_guide.md)
- 속도 (📏 RTX 3060): 약 24 step/s (카메라 2대 렌더링이 병목, 추론은 약 21 ms/회)

---

## 5. 평가 프로토콜 v1 / Evaluation protocol
**모든 개선안은 이 기준으로만 비교함.** ([ADR-0004](docs/decisions/ADR-0004-sim-success-protocol.md), config 예: [configs/eval/E003_v1.json](configs/eval/E003_v1.json))

| 항목 | 값 |
|---|---|
| **success (`protocol_v1`)** | 오렌지 3개 모두 접시 안 (x·y ±10 cm, z ±7 cm) **+** gripper·jaw가 모든 오렌지에서 0.10 m 이상 떨어짐, **1 s 연속 유지**, 정책 시작 후 **30 s 안** |
| 보조 기록 | LeIsaac `task_done` (`success_leisaac`, rest 자세 조건 포함), `max_objects_placed` (0–3), `end_reason`, `init_layout` |
| 실행 | chunk 실행, 25 step마다 재질의 (h25) |
| 시작 자세 | reset 후 120 step 동안 데이터 frame-15 중앙값 자세 `[27.3, −99.7, 96.6, 67.5, 30.6, 9.0]` 유지 후 정책 시작 |
| 시행 | **50 ep**, seed 1000 → 모든 조건이 같은 50개 초기 배치 (paired) |
| 보고 | 성공률 + Wilson 95% CI + $n$, 조건 비교는 같은 배치끼리 exact McNemar |

- **LeIsaac 기본 success를 쓰지 않는 이유**: rest 자세 조건을 데이터 데모 18%만 만족해서, 오렌지 3개를 다 옮기고 멈춰 있어도 실패로 셈 (sweep 1에서 31/120 ep)
- 소요 시간: 50 ep 약 0.8–1 h (성공 ep는 일찍 끝남)

---

## 6. 실험 목록과 결과 / Experiments & results
### 6.1 실험 목록
| ID | 내용 | 학습 | sim 평가 | 결과 리포트 |
|---|---|---|---|---|
| E000 | 200-step 스모크 | ✅ | — | [README](experiments/E000_act_orange_smoke/README.md) |
| E001 | ACT 2cam, 100 ep 전부, 70k | ✅ | sweep 1 (step × horizon, LeIsaac 기준) · sweep 2 (실행 방식 × 시작 자세, protocol v1) | [README](experiments/E001_act_orange_2cam_b8/README.md) |
| E002 | E001 + held-out 10%, 100k | ✅ | v1 baseline (40k, 100k × 50 ep) | [README](experiments/E002_act_orange_2cam_b8_val10/README.md) |
| E003 | E002 + chunk 50 / 실행 25, 40k | ✅ | v1 (40k × 50 ep) | [README](experiments/E003_act_orange_2cam_b8_c50/README.md) |

<!-- results:begin -->
| ID | date | status | model | dataset | steps | batch | cams | best metric | report |
|---|---|---|---|---|---|---|---|---|---|
| E000_act_orange_smoke | 2026-11-27 | done | ACT | cohab_orange | 200 | 8 | front+wrist | loss@200=3.545 (train) | [README](experiments/E000_act_orange_smoke/README.md) |
| E001_act_orange_2cam_b8 | 2026-11-27 | done | ACT | cohab_orange | 70000 | 8 | front+wrist | sim protocol_v1 15/20 (h25, median start); l1@70k=0.140 (train) | [README](experiments/E001_act_orange_2cam_b8/README.md) |
| E002_act_orange_2cam_b8_val10 | 2026-11-27 | done | ACT | cohab_orange | 100000 | 8 | front+wrist | sim protocol_v1 27/50 @40k, 30/50 @100k (h25); heldout L1 flat 0.51-0.53 | [README](experiments/E002_act_orange_2cam_b8_val10/README.md) |
| E003_act_orange_2cam_b8_c50 | 2026-11-28 | done | ACT | cohab_orange | 40000 | 8 | front+wrist | sim protocol_v1 36/50 @40k (h25); vs E002@40k +18/-9 McNemar p=0.12 | [README](experiments/E003_act_orange_2cam_b8_c50/README.md) |
<!-- results:end -->

### 6.2 학습량: 늘려도 좋아지지 않음
![E002 train vs held-out](figures/e002_train_vs_heldout.png)
- 📏 E002: train L1 0.426 → 0.111, **held-out L1은 5k부터 100k까지 0.51–0.53으로 평평**
- 📏 sim: E002 40k 27/50 vs 100k 30/50 (McNemar p = 0.65) · E001 sweep 1에서 28k → 70k의 오렌지 배치 수 paired 차이 +0.30 [−0.20, +0.80]
- → 학습 step은 40k로 고정함

### 6.3 실행 방식과 시작 자세 (E001 70k, sweep 2, protocol v1, 20 ep)
| 조건 | success | Wilson 95% CI | max_placed 평균 |
|---|---|---|---|
| h100 (100개 예측 전부 실행) | 6/20 | [0.15, 0.52] | 2.00 |
| **h25** (25개 실행 후 재질의) | 12/20 | [0.39, 0.78] | 2.45 |
| h10 | 4/20 | [0.08, 0.42] | 1.55 |
| temporal ensembling ($m = 0.01$) | 5/20 | [0.11, 0.47] | 1.25 |
| h25 + 시작 자세 맞추기 없음 | 10/20 | [0.30, 0.70] | 2.15 |
| **h25 + 데이터 중앙값 시작 자세** | **15/20** | **[0.53, 0.89]** | 2.70 |
- 📏 h25 > h100: 6 vs 0 trial (McNemar p = 0.031), sweep 1에서도 같은 방향 (all3_end 12 vs 8)
- 📏 너무 자주 재질의하면 나빠짐: h25 대비 h10 8 vs 0 (p = 0.008), TE 8 vs 1 (p = 0.039)
- 시작 자세 효과는 작고 유의하지 않음 (h25 대비 무조정 1 vs 3, 중앙값 4 vs 1). 중앙값 자세를 표준으로 채택한 근거: 수치상 최고 + 기존 자세는 접는 동작 중 오렌지를 5.8 cm 밀어낸 사례가 있음 (trial 1)

### 6.4 chunk 50 (E003) vs baseline (E002), 40k, 같은 50개 배치
| 모델 | success | Wilson 95% CI | max_placed | 0/1/2/3개 |
|---|---|---|---|---|
| E002 (chunk 100, 실행 25) | 27/50 | [0.40, 0.67] | 2.46 | 2/5/11/32 |
| **E003 (chunk 50, 실행 25)** | **36/50** | **[0.58, 0.83]** | 2.54 | 4/2/7/37 |
- 📏 paired: E003만 성공 18 / E002만 성공 9, McNemar p = 0.12 → **방향은 긍정적이나 n = 50에서 유의하지 않음**. 비용이 같으므로 다음 실험의 기준 레시피로 채택

### 6.5 측정 노이즈: sim이 결정적이지 않음
- 📏 같은 checkpoint·같은 배치·같은 h100을 두 번 돌렸을 때 성공 여부 일치 10/20 (h25는 16/20). 시간 제한이 더 짧은 쪽이 성공한 trial도 4개 있음
- 🔮 원인: 렌더링·물리 엔진의 비결정성 → 작은 이미지 차이가 다른 행동으로 증폭됨
- 의미: **n = 50 비교로는 약 20%p 이상의 차이만 확실히 판별 가능**. 최종 후보는 같은 배치로 50 ep를 더 돌려 100 ep로 판정함

### 6.6 그 밖의 관찰
- 📏 E001에서 KL loss가 35.5k 이후 5e-4 미만 → CVAE latent가 사실상 쓰이지 않음 (posterior collapse). 추론은 원래 $z = 0$이라 직접적 손해는 아니지만, 데이터의 여러 행동 방식을 구분하지 못함 (🔮 §7의 정지 현상과 연결 가능)
- 정정: 미팅 GUI 롤아웃의 "허공 집기"를 시작 자세(OOD reset) 탓으로 봤으나, 시작 자세를 안 맞춰도 h25가 10/20 성공함 → 그 가설은 지지되지 않음 (원인 미확정)

---

## 7. 알려진 실패 유형과 열린 문제 / Failure modes & open problems
### 7.1 실패 유형 (영상 확인, 🔮 사례 수 적음)
| 유형 | 관찰 | 태그 |
|---|---|---|
| 정지 | 오렌지가 접시에 붙어 있는 배치에서 팔이 접시 가장자리 위에 30 s 정지 (E003 trial 4, TE 실패도 동일) | `stall_jitter` |
| 반복 grasp 실패 | 오렌지가 base 근처에 몰린 배치에서 계속 집으려 하지만 밀어내기만 함 (E003 trial 5) | `grasp_pos` |
| 잘못 놓고 재시도 안 함 | 마지막 오렌지를 접시 가장자리 밖에 놓고 팔을 접음 (E001 h25) | `place_pos` |
- 공통점: **데이터에 드문 배치** (접시 인접, base 근처 군집)에서 실패가 몰림. 성공 ep는 5–14 s 만에 끝나고, 실패 ep는 30 s 내내 막혀 있음

### 7.2 개선 여지가 있는 지점 (축별)
| 축 | 현재 상태 / 열린 문제 |
|---|---|
| model architecture | decoder 1층 (논문 7층), 단일 frame 관측 (history 없음), ResNet18 global feature, CVAE latent 미사용 (KL collapse), 한 가지 행동만 내는 결정적 decoding |
| loss formulation | L1 + β·KL (β = 10에서 collapse), chunk 내 모든 step 동일 가중, gripper와 관절 동일 가중 |
| data curation | 100 demo, 드문 배치 부족, augmentation 없음, 길이·끝 자세가 제각각인 데모 (long tail, 18/100만 rest로 끝남) |
| inference | chunk 실행 h25 확정, TE는 나빴음, 시작 자세 표준화 |
- ⚠️ 이미지 augmentation은 Model B의 DR과 영역이 겹침 → 채택하면 Model A·B에 **똑같이** 넣어야 RQ2 비교가 공정함

---

## 8. 개선안 기여 방법 / How to contribute an improvement
**일정 (AIKU)**: 아이디어 **12/1 (월) – 12/2 (화) 정오** → 동시에 약 3개 실험 실행 → **12/2 (수) 결과 공유**
- 축이 서로 겹치지 않게 고안함 (예: model architecture / loss formulation / data curation). 이 셋에 한정할 필요는 없음

### 8.1 절차
0. **AI로 구현한다면** [AGENTS.md](AGENTS.md)를 먼저 읽히면 됨 (정확한 baseline 설정값, 바꾸면 안 되는 것, 구현 위치, 스모크·PR 규칙). Claude Code는 `CLAUDE.md`, Copilot은 `.github/copilot-instructions.md`를 통해서도 이 파일로 안내됨
1. **Notion**: 프로젝트 페이지 아래 각자 페이지에 정리 (가설, 축, 바꾸는 것, 예상 효과, 어떤 실패 유형(§7.1)을 겨냥하는지)
2. **Fork** → 브랜치 `exp/<이름>-<짧은설명>` (예: `exp/minsu-decoder7`)
3. **구현**
   - **기준 레시피는 E003** ([configs/train/act_orange_2cam_b8_val10_c50.yaml](configs/train/act_orange_2cam_b8_val10_c50.yaml)): 복사해서 `configs/train/<run_id>.yaml`을 만들고 `exp_id`, `run_id`, `output_dir`, `job_name`을 바꿈. **40k step, 90/10 split은 유지**
   - lerobot-train 인자만 바꾸는 개선 (예: 층 수, chunk, β, augmentation)은 **config 파일 하나로 끝남**. `lerobot-train --help`로 인자 이름 확인
   - 코드가 필요한 개선 (새 loss, 새 모듈, 데이터 전처리)은 `src/aiku_hands/` 아래에 둠. 정책 클래스가 바뀌면 sim 평가 서버 [sim/act_policy_server.py](sim/act_policy_server.py)가 그 checkpoint를 불러올 수 있게 수정까지 포함함 (현재 `ACTPolicy`만 로드)
   - 새 실행 스크립트 맨 위에 bytecode guard를 넣음 (`import sys as _sys; _sys.dont_write_bytecode = True`, [CLAUDE.md §3.9](CLAUDE.md))
4. **스모크**: `python scripts/smoke_train.py --config configs/train/<run_id>.yaml` (200 step, device 자동 선택, 결과는 gitignore된 `runs/smoke/`). 에러 없이 끝나고 loss가 줄어드는 로그를 PR에 첨부
   - 데이터 1회 다운로드: `huggingface-cli download edge-inference/cohab-so101-pick-orange-dataset --repo-type dataset --local-dir ~/datasets/cohab_orange`
   - 다른 위치면 `--root <경로>`, 명령만 보려면 `--print`
5. **PR** → `main`. 템플릿([.github/pull_request_template.md](.github/pull_request_template.md))의 가설, 변경, config 경로, 스모크 로그, 예상 비용을 채움
6. 학습과 평가는 이찬이 실행함: 40k 학습 → protocol v1 50 ep → E003과 같은 배치로 paired 비교 → 결과를 PR과 Notion에 공유

### 8.2 판정 기준
- 비교 대상: **E003 @40k (36/50 = 72%)**, 같은 50개 배치에서 exact McNemar
- n = 50 노이즈 때문에 큰 차이만 판별됨 (§6.5). 유망한 후보는 50 ep를 더 돌려 100 ep로 최종 판정함
- 성공률이 같아도 `max_objects_placed`, 실패 유형 변화를 함께 봄

### 8.3 실행 자원과 제약
| 자원 | 사양 | 용도 | 제약 |
|---|---|---|---|
| Mac Studio | M4 Max 32-core GPU, 36 GB | 학습 (40k ≈ 3.8 h) | **MPS, fp32 고정** |
| HANDS PC | RTX 3060 12 GB | sim 평가 (Isaac Sim은 RTX 필요) · 빌 때 학습 | Isaac 렌더링과 GPU 공유 |
| AIKU 서버 | Titan Xp × 8 (Pascal sm_61, 12 GB) | 병렬 학습 (GPU당 1 config) | **bf16·FlashAttention 불가, fp16 매우 느림 → fp32**. PyTorch sm_61 지원 여부는 아직 미확인 |
- 공통: Python 3.12, lerobot 0.7.0, torch 2.15. 12 GB에 들어가는 크기로 설계함 (현재 baseline bs 8 fp32는 충분히 들어감)
- 메모리를 크게 늘리는 변경 (큰 backbone, 긴 history)은 PR에 예상 VRAM을 적어 줌

---

## 9. 재현 / Reproduce
```bash
# 학습 (Mac Studio, tmux 안에서)
source ~/venvs/lerobot/bin/activate                       # Python 3.12.16, lerobot 0.7.0
python scripts/run_train.py --config configs/train/act_orange_2cam_b8_val10_c50.yaml --dry-run
caffeinate -is python scripts/run_train.py --config configs/train/act_orange_2cam_b8_val10_c50.yaml

# sim 평가 (HANDS PC의 repo clone, 또는 MacBook에서 scripts/ah로 원격 구동)
python3 sim/eval.py run configs/eval/E003_v1.json         # 진행 막대: python3 sim/eval.py watch
python3 sim/eval.py summary latest

# 분석·그림 (커밋된 JSONL에서 다시 계산)
python3 scripts/analyze_sim_rollouts.py experiments/E003_act_orange_2cam_b8_c50/metrics/rollouts_sim.jsonl
python3 scripts/plot_eval_summary.py                      # figures/eval_summary.png 등
python scripts/make_figures.py E002_act_orange_2cam_b8_val10   # 학습 곡선
```
- 원격 평가 사용법 전체: [docs/08](docs/08_sim_eval.md) · 로깅 스키마: [docs/05](docs/05_logging_spec.md)

## 10. 디렉터리·문서 / Layout & docs
| 경로 | 내용 |
|---|---|
| `configs/train/` | lerobot-train 인자 목록 (YAML, 유일한 원천) |
| `configs/eval/` | sim 평가 config (조건 목록, protocol 파라미터) |
| `experiments/<ID>/` | 실험별 README, config, manifest, `metrics/*.jsonl` (`rollouts_sim.jsonl` 포함), `eval/` plan |
| `sim/` | 정책 서버, LeIsaac rollout, 평가 orchestrator (`eval.py`) |
| `scripts/` | run_train, **smoke_train (기여자용)**, analyze_sim_rollouts, analyze_dataset_rest_pose, plot_eval_summary, make_figures, `ah` (원격 구동) |
| `AGENTS.md` | 기여자의 AI agent용 지침 (baseline 정확한 설정, 변경 금지 항목, 구현·PR 규칙) |
| `src/aiku_hands/` | logging, eval (wilson, rollout schema), viz, data |
| `docs/` | 00 개요 · 01 Mac Studio · 02 HANDS PC · 03 데이터 · 04 평가 · 05 로깅 · 06 규칙 · 07 sim 롤아웃 · 08 원격 평가 · camera · ADR |
| `runs/ logs/ data/` | git 제외 (checkpoint, raw 로그, 영상) |
- 결정 기록: [ADR-0001](docs/decisions/ADR-0001-sim-to-real-act-dr.md) 방향 · [ADR-0002](docs/decisions/ADR-0002-logging-v0-wrapper.md) 로깅 · [ADR-0003](docs/decisions/ADR-0003-lerobot070-investigation.md) lerobot 0.7.0 · [ADR-0004](docs/decisions/ADR-0004-sim-success-protocol.md) 평가 success 정의
- 변경 이력: [CHANGELOG.md](CHANGELOG.md)

## 11. 참고문헌 / References
- Zhao, Kumar, Levine, Finn. *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT). [arXiv:2304.13705](https://arxiv.org/abs/2304.13705), 2023
- LeRobot 0.7.0 ACT 구현: [huggingface/lerobot](https://github.com/huggingface/lerobot) (`policies/act/`)
- LeIsaac 0.4.0 (SO-101 Isaac Lab 과제), Isaac Sim 5.1 / Isaac Lab 2.3
- 데이터: [edge-inference/cohab-so101-pick-orange-dataset](https://huggingface.co/datasets/edge-inference/cohab-so101-pick-orange-dataset)
