# EDA: 통합 교정 데이터셋 (816 ep) / Combined correction dataset

> **TL;DR (EN)**
> - The 816-episode dataset is intact: SHA256SUMS match, there are 100/94/19/149/257/197 episodes in tasks 0–5, task 0 is byte-identical to the public dataset, and `meta/stats.json` is the public file unchanged (human-only statistics). The 552-episode list is the same, in the same order, in the code zip, in the repo config and in the 4-1 checkpoint.
> - With `--task_fraction="0:0.1707;4:0.3293"`, human frames make up 17.1 % of every epoch, against a natural 32.0 % of the 552-list training frames. Each human frame is drawn about 0.98 times over 40k steps, each correction frame (tasks 1–3) about 3.38 times.
> - The scripted corrections in tasks 1–2 move 2.45–2.49× slower than the human demos (median grasp-point speed while moving). The task-5 teacher is 1.26× slower. Corrective segments end right after the release, over the plate (task 1: 2 % move toward rest in the last 1 s, against 95 % of the human demos).
> - **Source shortcut:** a linear probe on 12 background grid cells of the frames tells human frames from corrective frames with 0.93–0.999 balanced accuracy, whole episodes held out. The corrective renders are about 0.7–2.3/255 darker on the static background.
> - **Conflict probe (4-1 backbone):** no task-5 frame is as close to a task-0 frame as the closest 10 % of human–human pairs. Among each set's own closest 10 % of pairs, 7.2 % of task-5 pairs [5.1, 10.0] and 6.9 % of task-1 pairs differ in the next 25 actions by more than the human 90th percentile, against 1.1 % for human–human pairs. At equal feature distance, task-5 action differences are not larger than the human ones.

- 작성: 2026-12-20, 스크립트 `scripts/eda_correction_dataset.py` (모든 수치 = [summary.json](summary.json), 📏)
- 재현: §1.4 참고. 데이터·영상·checkpoint·feature cache는 git 밖 (`~/datasets/orange_correction/`)

---

## 1. 데이터 / Data

### 1.1 출처·위치 / Source and location
- Google Drive 공유 폴더에서 `gdown`(uvx, venv 변경 없음)으로 받음: `README.md`, `code/` (`orange_release_code.zip`, `SHA256SUMS.txt`), `dataset/` part1–6, `exp4-1_correction_no_dropout_seed3000.zip`, `exp7_stalled_scene_demos_seed3000.zip`
  - 원본 보관: `~/datasets/orange_correction/drive/` (Drive 폴더 구조 그대로)
- 무결성 (📏 `summary.json › verify`)
  - SHA256SUMS에 있는 파일 중 받은 9개 (dataset zip 6, checkpoint zip 2, code zip 1)가 sha256과 크기 모두 일치함
  - zip 6개를 한 폴더에 풀었음. 74개 파일 모두 zip entry의 CRC-32와 일치함 (압축 해제 4,756,689,240 B)
- **dataset root: `~/datasets/orange_correction/orange_correction_dataset`**
  - repo config 두 개(`configs/train/*corrective_d0_ema.yaml`, `*takeover.yaml`)에는 `$HOME/datasets/orange_correction_dataset`로 적혀 있음 → 경로가 다름 (§5)
- code zip: `~/datasets/orange_correction/code_src/`에 풀었음. 읽기만 함 (`runs/l050/r2_pair_clean.json`만 사용)
- checkpoint (`~/datasets/orange_correction/checkpoints/<name>/pretrained_model/`, 📏)

| 모델 | `model.safetensors` sha256 | 학습 설정 (`train_config.json`) |
|---|---|---|
| exp4-1 seed3000 (일상 정책) | `7b860cea1a130d56ee2744a1ffb5f8522584498ff07c6e272b762331edfa31fd` | 552 ep, dropout 0.0, seed 3000, 40k step, `ema: null`, root `l050r2_v4c` |
| exp7 seed3000 (이어받기 정책) | `1c67811f3175f4ccd5214c2d9dba349eed418b4d1303753965032c73acf99f98` | episodes 지정 없음, dropout 0.1, seed 3000, 40k step, root `l059v4c` |

- 두 checkpoint 모두 이 816-ep 합본이 아니라 각자의 원래 데이터(`l050r2_v4c`, `l059v4c`)로 학습됨 (📏 `train_config.json` › `dataset.root`). exp7을 합본으로 다시 학습한 적은 없다고 Drive README에 적혀 있음

### 1.2 구성 / Composition (📏 `summary.json › integrity.lengths`)
- 길이 단위는 frame. 1 frame = sim 1 step = 1/60 s임 (metadata는 30 fps, 루트 README §2)

| task | 내용 | ep (816) | frames (816) | 길이 median [IQR] | ep / frames (552) | 552 중 학습 ep / frames (eval_split 0.1) |
|---|---|---|---|---|---|---|
| 0 | 사람 시범 | 100 | 60,541 | 522.5 [469–633] | 100 / 60,541 | 90 / 55,771 |
| 1 | 밀려난 오렌지 다시 집기 | 94 | 41,390 | 432 [386.25–468.75] | 94 / 41,390 | 84 / 37,027 |
| 2 | 접시에 놓기 돕기 | 19 | 3,646 | 168 [156–194] | 19 / 3,646 | 17 / 3,224 |
| 3 | 닫기 전 위치 맞추기 | 149 | 7,888 | 51 [49–56] | 149 / 7,888 | 134 / 7,114 |
| 4 | policy가 혼자 움직인 구간 | 257 | 120,815 | 452 [223–531] | 190 / 78,948 (median 452.5 [250–509.5]) | 171 / 71,014 |
| 5 | 멈춘 장면에서 이어받기 | 197 | 42,357 | 213 [190–235] | 0 / 0 | – (exp7 목록: 177 / 37,770) |
| 합계 | | **816** | **276,637** | | **552 / 192,413** | **496 / 174,150** |

![episode length](figures/fig2_episode_lengths.png)

### 1.3 방법 요약 / Methods
- parquet(action, state)는 pyarrow로 직접 읽음. 영상은 PyAV로 순차 decode함. 같은 frame을 `LeRobotDataset`(video_backend=pyav)으로 읽어 6개 frame에서 일치를 확인함 (colour 통계 최대 차 4.8e-05)
- lerobot이 영상 파일이 없을 때 public dataset을 root에 내려받지 않도록 `HF_HUB_OFFLINE=1`로 실행함
- §3-D/E는 모든 episode에서 `frame_index % 10 == 0`인 frame만 씀 (28,014 frame × 2 camera)
- forward kinematics(grasp point)는 repo의 `src/aiku_hands/losses/grasp_point.py` (`SO101GraspPoint`)를 씀. gripper 임계값은 repo 상수 OPEN 38 / CLOSED 20 (`src/aiku_hands/inference/takeover.py`)

### 1.4 재현 / Reproduction
```bash
PY="PYTHONDONTWRITEBYTECODE=1 ~/venvs/lerobot/bin/python -B"
$PY scripts/eda_correction_dataset.py verify      # sha256 / CRC / public-dataset identity
$PY scripts/eda_correction_dataset.py integrity   # §2
$PY scripts/eda_correction_dataset.py dist        # §3-A
$PY scripts/eda_correction_dataset.py speed       # §3-B
$PY scripts/eda_correction_dataset.py ending      # §3-C
$PY scripts/eda_correction_dataset.py features --subsample 10 --device mps   # 13 min on M4 Max, cache 207 MB
$PY scripts/eda_correction_dataset.py visual      # §3-D
$PY scripts/eda_correction_dataset.py conflict    # §3-E
```
- `summary.json › _meta.git_commit` = `085b5c2` (스크립트 커밋). `features` 단계(feature cache, 13분)만 커밋 전 작업본으로 실행했고 다시 돌리지 않았음. 나머지 단계는 커밋 뒤에 다시 실행해 수치가 같음을 확인함 (실행 시간 1개 값만 다름)

---

## 2. 결과 / Results

### 2.1 무결성·구성 / Integrity (§2, 📏 `summary.json › integrity`)
- **episode 수**: metadata와 parquet 모두 816 ep, 276,637 frame. task 0–5는 100 / 94 / 19 / 149 / 257 / 197 → 기대값과 같음
  - task 0·4·5는 episode 번호가 한 구간임 (0–99, 362–618, 619–815). task 1–3은 100–361 안에 섞여 있음 (연속 구간 수 task 1 / 2 / 3 = 17 / 13 / 6, 📏 `integrity.counts.episode_runs_per_task`)
  - index, frame_index, timestamp(= frame_index/30)가 연속이고, 한 episode 안에서 task가 바뀌지 않음
  - task 문자열 6개가 모두 다름 → `eval_split`이 task마다 따로 적용됨
- **features·fps**: 9개 feature의 dtype, shape, names, video info가 `~/datasets/cohab_orange`와 같음. fps 30, v3.0, `so101_follower`도 같음
- **task 0 = public dataset**
  - action, state, frame_index, episode 길이, 영상 구간이 모두 public dataset과 같음
  - public dataset의 data 11, episodes meta 12, 영상 22개, `stats.json` 1개 = 46개 파일이 byte 단위로 같음. 다른 파일은 `info.json`과 `tasks.parquet` 두 개뿐임 (episode·task가 늘었으므로)
- **`LeRobotDataset` 로드** (pyav): 816 ep, 276,637 frame. task마다 한 frame씩 읽은 결과 image (3, 480, 640) float32 [0, 1]이고 action은 parquet와 같음

#### `meta/stats.json` (사람 시범 기준인지)
- `stats.json`은 public dataset의 파일과 sha256이 같음 (`9e083ac6…`, docs/03_data.md에 고정된 값). count는 60,541임
- task 0만으로 다시 계산한 값과의 차이 (action): mean 최대 5.8e-05, std 1.5e-04, min·max 0
  - q01–q99는 전체 frame의 분위수가 아님. episode별 분위수를 frame 수로 가중 평균한 값과 최대 0.008 차이로 일치함 → 예전 lerobot의 집계 방식으로 보임
  - ACT는 MEAN_STD 정규화만 쓰므로 분위수는 학습에 영향이 없음
- 두 checkpoint 정규화기의 action·state mean/std가 `stats.json`과 같음
- image 정규화는 데이터 통계가 아니라 ImageNet mean/std임 (`use_imagenet_stats: true`, 두 checkpoint 모두)
- 통합 데이터로 다시 계산했을 때 달라지는 정도 (action, 사람 std 단위; state도 비슷함):

| joint | stats.json μ (σ) | 816 전체 μ (σ) | Δμ/σ_human (816) | σ_816/σ_human | Δμ/σ_human (552 학습) | σ_552/σ_human |
|---|---|---|---|---|---|---|
| shoulder_pan | 22.73 (23.86) | 22.94 (24.17) | 0.009 | 1.013 | 0.013 | 0.975 |
| shoulder_lift | 3.03 (49.16) | 11.74 (43.09) | 0.177 | 0.876 | 0.217 | 0.837 |
| elbow_flex | −3.36 (53.41) | −12.71 (47.77) | −0.175 | 0.894 | −0.226 | 0.879 |
| wrist_flex | 83.44 (14.00) | 86.07 (11.83) | 0.188 | 0.845 | 0.189 | 0.859 |
| wrist_roll | 18.20 (20.07) | 13.43 (16.23) | −0.237 | 0.809 | −0.226 | 0.809 |
| gripper | 28.55 (23.83) | 31.78 (24.30) | 0.136 | 1.020 | 0.029 | 1.020 |

- 다시 계산했다면 평균이 최대 0.24 σ 움직이고 std는 0.81–1.02배가 되었을 것임. 고정해 둔 덕분에 이 변화가 없음
- 메타데이터에서 발견한 점 (학습 영향 없음, 📏)
  - data parquet 14개 중 `file-013` (task 5)만 action/state가 `list<float>`이고 나머지는 `fixed_size_list<float>[6]`임
  - public dataset에서 온 episode 9의 per-episode `count`가 6개 값 `[727]×6`으로 저장되어 있음
  - per-episode image std가 task 0은 사실상 0이고 (public dataset 그대로), 교정 episode는 0.10–0.25임 → 계산 방식이 다름. 학습은 ImageNet 통계를 쓰므로 영향이 없음

#### 552 목록 / episode lists (📏 `integrity.episode_lists`, `split552`)
- `runs/l050/r2_pair_clean.json`, `configs/train/act_orange_2cam_b8_val10_c50_corrective_d0_ema.yaml`, 4-1 checkpoint의 `train_config.json` 세 목록이 **순서까지 같음** (552개, 중복 없음, 최대 618)
- task별 구성: 100 / 94 / 19 / 149 / **190** / 0
  - task 4에서 빠진 67 ep = manifest의 `policy_before` 26 + `policy_after` 41. `policy_success` 108개는 모두 들어 있음
- **held-out**: lerobot 0.7.0은 목록 순서를 유지한 채 task마다 마지막 ceil(0.1·n)개를 뺌 (`datasets/factory.py`, `utils.resolve_episode_indices`)
  - 552 목록은 held-out 56 ep(task별 10 / 10 / 2 / 15 / 19)을 목록 맨 끝에 모아 둠 → held-out = 목록의 꼬리 56개
  - 목록을 정렬하면 held-out 집합이 바뀜 → **순서가 의미를 가짐**
- exp7 목록 (0–99 + 619–815)의 held-out은 90–99 + 796–815임. task 5 부분은 manifest의 `split: held_out` 20개와 같음

#### `--task_fraction`이 frame으로 뜻하는 것 (📏 `integrity.task_fraction_41`, `task_fraction_exp7`)
- `GroupFractionSampler` 규칙(`src/aiku_hands/sampling/task_fraction.py`)을 552 목록의 학습 frame에 적용함
  - 이름이 없는 task 1–3은 frame마다 epoch당 1번씩 뽑힘 = 50 %
  - task 0과 task 4는 각자의 share만큼 새로 뽑힘
  - epoch 길이는 94,730 draw → 40k step × batch 8 = 3.378 epoch

| task | 학습 frame | 자연 비율 | epoch 안 비율 | frame당 epoch당 draw | 학습 전체 frame당 기대 draw |
|---|---|---|---|---|---|
| 0 | 55,771 | 0.3202 | 0.1707 | 0.290 | 0.98 |
| 1 | 37,027 | 0.2126 | 0.3909 | 1.0 | 3.38 |
| 2 | 3,224 | 0.0185 | 0.0340 | 1.0 | 3.38 |
| 3 | 7,114 | 0.0408 | 0.0751 | 1.0 | 3.38 |
| 4 | 71,014 | 0.4078 | 0.3293 | 0.439 | 1.48 |

- 교정 frame(1–3)이 자연 비율 0.272에서 0.5로 1.84배 늘어남. 사람 frame은 0.53배, task 4는 0.81배가 됨
- 0.1707 : 0.3293 = 0.3414 : 0.6586은 아래 후보 중 어느 비율과도 정확히 같지 않음 (§5)

| 0.3414와 비교한 후보 | 값 |
|---|---|
| task 0 / (task 0 + task 4), 학습 frame | 0.4399 |
| 같은 비율, 552 전체 frame | 0.4340 |
| 같은 비율, 학습 episode 수 | 0.3448 |
| task 0 / (task 0 + task 4 전체 257 ep), frame | 0.3338 |

- exp7 (`0:0.5`, `TaskFractionSampler`): task 0의 자연 비율 0.5962가 0.5로 줄어듦
  - 사람 frame은 epoch당 0.677번, task 5 frame은 1.0번 뽑힘 (4.236 epoch → 학습 전체 2.87번 / 4.24번)
  - `head_boost=25:0.25`는 task 5 안에서 무엇을 뽑을지만 바꿈. task 비율은 바꾸지 않음

### 2.2 action/state 분포 (§3-A, 📏 `summary.json › dist`)
![action hist](figures/fig3A_action_hist.png)
![state hist](figures/fig3A_state_hist.png)

- task 0과의 W1 거리 (action, 사람 std 단위, joint 순서 pan / lift / elbow / wflex / wroll / grip):
  - task 1: 0.26 / 0.29 / 0.28 / 0.27 / 0.50 / 0.19
  - task 2: 1.12 / 0.79 / 1.00 / 0.44 / 1.04 / 0.28
  - task 3: 0.25 / 0.58 / 0.61 / 0.54 / 0.48 / 0.31
  - task 4: 0.09 / 0.21 / 0.17 / 0.23 / 0.28 / 0.24
  - task 5: 0.22 / 0.17 / 0.20 / 0.31 / 0.37 / 0.32

![start state](figures/fig3A_start_state.png)

- **시작 자세**
  - task 0 시작 state의 median은 `[28.8, −47.4, 55.2, 49.9, 25.6, 6.3]`임. 평가 warmup 자세 `[27.3, −99.7, 96.6, 67.5, 30.6, 9.0]`와 다름 (팔 관절 L2 거리 median 71.0)
  - task 4는 warmup 자세에서 시작함 (거리 1.3)
  - task 5 시작 median은 `[8.4, 32.4, −21.1, 87.4, 13.6, 50.0]`임. 팔을 뻗고 gripper가 열린 자세이고, warmup 자세와의 거리는 181.3임
- 정규화 state(6-D, `stats.json` 기준)에서 가장 가까운 사람 데이터까지의 L2 거리 (median):

| 대상 | task 5 시작 state | 기준선: task 0 시작 state (leave-one-out) |
|---|---|---|
| 사람 시범의 시작 state | 3.79 | 0.205 |
| 사람 시범의 아무 frame state | 0.303 (1.0 초과 1.0 %) | 0.205 |

- 즉 task 5는 사람 시범이 시작하는 자세와는 멀지만, 사람 시범 도중에 지나가는 자세와는 가까움 (task 1–3도 0.24–0.27로 비슷함)

### 2.3 속도와 대기 (§3-B, 📏 `summary.json › speed`)
- **정의**
  - |Δa|_t = ‖a_{t+1} − a_t‖₂ (6 dim, lerobot 단위)
  - **ε = 0.2751 = 사람 |Δa|의 25번째 분위수**
    - 사람 |Δa|의 14.2 %가 정확히 0이라 q10은 0임. 그래서 q25를 씀 (q15 0.085, q20 0.160, q30 0.463도 summary.json에 있음)
  - 대기 = |Δa| < ε가 30 step(0.5 s, 60 step/s 기준) 이상 이어진 구간
  - 대기(보조) = 0.5 s 순변위 ‖a_{t+30} − a_t‖ < 30ε
- teacher 행동에는 step마다 작은 떨림이 있음 (task 1–5에서 |Δa| = 0인 비율 0–2.4 %). 그래서 첫 번째 정의로는 교정 데이터의 대기가 거의 잡히지 않음 → 보조 정의를 함께 보고함

| 그룹 | ep | |Δa| 평균 | 대기 (|Δa|<ε ≥0.5 s) | 대기 (0.5 s 순변위) | 움직일 때 grasp point 속도 median [m/s] | 사람/이 그룹: 속도 median | 사람/이 그룹: 움직일 때 |Δa| |
|---|---|---|---|---|---|---|---|
| 0 사람 | 100 | 3.358 | 0.074 | 0.078 | 0.290 | 1.00 | 1.00 |
| 1 다시 집기 | 94 | 1.022 | 0.013 | 0.045 | 0.118 | **2.45** | 4.08 |
| 2 놓기 돕기 | 19 | 1.133 | 0.041 | 0.101 | 0.117 | **2.49** | 3.54 |
| 3 위치 맞추기 | 149 | 3.808 | 0.000 | 0.000 | 0.327 | 0.89 | 1.17 |
| 4 policy | 257 | 3.121 | 0.000 | 0.148 | 0.151 | 1.92 | 1.36 |
| 5 이어받기 | 197 | 2.744 | 0.000 | 0.004 | 0.231 | 1.26 | 1.53 |
| 4: policy_success | 108 | 3.704 | 0.000 | 0.015 | 0.184 | 1.58 | 1.17 |
| 4: policy_before | 61 | 3.041 | 0.000 | 0.109 | 0.147 | 1.97 | 1.44 |
| 4: policy_after | 88 | 2.448 | 0.000 | 0.322 | 0.127 | 2.28 | 1.66 |

- 오렌지 1개당 걸리는 시간 (median): 사람 2.90 s (episode 길이/3), task 1 7.2 s, task 5 3.55 s
- 노션 기록 "실험 5 teacher는 사람보다 약 2.5배 느림"과 비교
  - task 1·2의 scripted teacher가 2.45–2.49배임 (grasp point 속도 기준)
  - 실험 5가 어느 task에 해당하는지는 이 데이터만으로 확인하지 못함 (§5)

![speed](figures/fig3B_speed_idle.png)

### 2.4 episode 끝 구간 (§3-C, 📏 `summary.json › ending`)
- 정의 (마지막 W frame, W = 60 = 1 s)
  - 열림 = 마지막 gripper 명령 ≥ 38, 닫힘 = ≤ 20
  - release = 구간 안에서 ≤ 20이었다가 마지막에 ≥ 38
  - 물러남 = grasp point가 2 cm 이상 올라감 **또는** 팔 관절이 warmup 자세 쪽으로 L2 10 이상 가까워짐
  - 정지 = grasp point 이동 경로가 1 cm 미만

| 그룹 | 끝에 열림 | 끝에 닫힘 | 1 s 안 release | rest 쪽으로 | **물러남** | 정지 | rest 도착 | z 변화 median [cm] |
|---|---|---|---|---|---|---|---|---|
| 0 사람 | 0.12 | 0.87 | 0.00 | 0.95 | **0.95** | 0.03 | 0.20 | −3.8 |
| 1 다시 집기 | 0.97 | 0.00 | 0.80 | 0.02 | **0.59** | 0.00 | 0.00 | +4.3 |
| 2 놓기 돕기 | 1.00 | 0.00 | 0.68 | 0.16 | **0.58** | 0.05 | 0.00 | +2.8 |
| 3 위치 맞추기 | 0.00 | 1.00 | 0.00 | 0.17 | **0.99** | 0.00 | 0.00 | +7.5 |
| 4 policy | 0.25 | 0.66 | 0.11 | 0.73 | **0.77** | 0.00 | 0.14 | −3.6 |
| 5 이어받기 | 0.63 | 0.33 | 0.63 | 0.92 | **0.94** | 0.00 | 0.03 | −0.1 |
| 4: policy_before | 0.64 | 0.28 | 0.38 | 0.41 | 0.57 | 0.00 | 0.00 | −1.1 |

- 2 s 창(W = 120)으로 보면 물러남 비율이 task 0 0.97, task 1 **0.21**, task 2 **0.37**, task 5 0.99임
- task 3은 끝까지 오렌지를 쥐고 들어 올리며 끝남 (닫힘 1.00, z +7.5 cm). "물러남"이 아니라 들어 올림임
- task 5의 `after_release` × 끝 gripper: `next`/열림 101, `between`/열림 21, `last`/닫힘 73, `last`/열림 2
- 정지한 채 끝나는 episode는 모든 task에서 0–5 %임

![ending](figures/fig3C_ending.png)

### 2.5 시각적 출처 구별 (§3-D, 📏 `summary.json › visual`)
![montage front](figures/fig3D_montage_front.png)
![montage wrist](figures/fig3D_montage_wrist.png)

- 통계는 frame마다 4 px 간격으로 계산함: RGB mean/std, luma, HSV saturation, 6×8 격자 칸별 RGB 평균
- **front 전체 luma** median: task 0 0.459, task 1–5 0.442–0.456
  - episode 평균 기준 Cohen's d: −0.44 / −2.05 / −0.63 / −0.81 / −0.95
  - saturation의 d: +1.21 / +3.73 / +1.12 / +1.44 / +1.75
- **정적 배경 칸** = front 격자 48칸 중 사람 frame에서 가장 변하지 않는 12칸 (시간 std 0.0007–0.0012)
  - 교정 task에서 이 칸들이 task 0보다 median 0.0028 / 0.0089 / 0.0063 / 0.0067 / 0.0056 어두움 ([0, 1] 기준, ≈ 0.7–2.3/255)
  - task 0 std로 나누면 median |z| 2.4 / 7.3 / 5.6 / 5.5 / 4.8
- **구별 가능성**: task 0 vs task k를 logistic regression으로 구별함. 클래스 균형, episode 단위 5-fold CV
  - 0.5 = 구별 못 함

| feature | t1 | t2 | t3 | t4 | t5 |
|---|---|---|---|---|---|
| 전역 colour 통계 (16) | 0.828 / 0.909 | 0.944 / 0.981 | 0.921 / 0.977 | 0.881 / 0.933 | 0.890 / 0.951 |
| **정적 배경 칸 RGB (72)** | **0.996 / 1.000** | 0.931 / 0.956 | **0.998 / 1.000** | **0.998 / 1.000** | **0.999 / 0.999** |
| ImageNet ResNet18 (1024) | 0.995 / 1.000 | 1.000 / 1.000 | 0.997 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |

  (balanced accuracy / AUC)
- ImageNet feature에는 장면 내용(팔 자세, 오렌지 배치)도 들어 있음. 그래서 화면 렌더링 차이를 보여 주는 것은 정적 배경 칸 결과임

![colour](figures/fig3D_colour_stats.png)
![cell diff](figures/fig3D_cell_luma_diff.png)

### 2.6 행동 충돌 진단 (§3-E, 📏 `summary.json › conflict`)
- **방법**
  - backbone 3개: 4-1 checkpoint의 ResNet18 (`b41`, 주 결과), exp7 checkpoint (`b7`), ImageNet ResNet18 (`imagenet`, 기준)
  - image는 checkpoint 정규화기 그대로 넣음 (ImageNet mean/std. checkpoint 전처리기와 최대 차 0)
  - feature = layer4 global average pool (camera마다 512). camera마다 L2 정규화한 뒤 front+wrist를 이어 붙임 (1024)
  - 거리 = Euclidean (cosine과 단조 관계)
  - action 차이 = 앞 25개 action 행(현재 행 포함)의 6-dim L1을 행마다 구해 평균함 (lerobot 단위)
    - 어느 한쪽이 episode 끝에 닿으면 겹치는 행만 비교함 (잘린 비율: B1 9.9 %, task 5 16.3 %, task 3 41.2 %)
  - reference = task 0의 표본 frame 6,101개
  - 기준선 B1 = task 0 frame의 최근접 이웃을 **다른 episode**에서 찾음
  - 기준선 B2 = 같은 episode도 허용하되 ±60 step(1 s) 안은 제외함
- **feature 거리** (최근접 이웃, median)

| backbone | B1 | B2 | task 1 | task 5 | task 5 / B1 |
|---|---|---|---|---|---|
| b41 | 0.224 | 0.215 | 0.330 | 0.357 | 1.59 |
| b7 | 0.252 | 0.247 | 0.465 | 0.559 | 2.21 |
| imagenet | 0.188 | 0.185 | 0.226 | 0.229 | 1.22 |

  - b41에서 task 5의 q05(0.285)가 B1의 median보다 큼
- **절대 기준 "화면이 비슷함"** = B1 거리의 하위 x %. 해당 query 수 (x = 10 / 25 / 50):
  - b41: task 5는 0 / 1 / 12개 (4,326개 중), task 1은 2 / 33 / 249개 (4,180개 중)
  - imagenet: task 5는 6 / 48 / 267개
  - → 절대 기준으로는 비교할 쌍이 거의 없음
- **각 집합 자기 기준 하위 x % ("relative")**: 충돌 = action 차이 > B1의 q90 (b41 160.1). 괄호는 Wilson 95 % CI. frame은 episode 안에서 상관되어 있으므로 실제 CI는 더 넓음

| backbone | 집합 | x = 10 % (n) | x = 50 % (n) | 무조건 (전체 query) |
|---|---|---|---|---|
| b41 | B1 | 0.011 [0.006, 0.023] (612) | 0.032 (3,051) | 0.100 |
| b41 | B2 | 0.018 (611) | 0.032 (3,051) | 0.086 |
| b41 | **task 5** | **0.072 [0.051, 0.100]** (433) | 0.090 (2,163) | 0.132 |
| b41 | **task 1** | **0.069 [0.049, 0.098]** (418) | 0.102 (2,090) | 0.126 |
| b41 | task 2 / 3 / 4 | 0.105 (38) / 0.000 (85) / 0.002 (1,219) | 0.161 / 0.012 / 0.025 | 0.153 / 0.027 / 0.057 |
| b7 | B1 / task 5 / task 1 | 0.021 / 0.079 / 0.151 | 0.037 / 0.107 / 0.178 | 0.100 / 0.138 / 0.165 |
| imagenet | B1 / task 5 / task 1 | 0.011 / 0.030 / 0.081 | 0.032 / 0.076 / 0.096 | 0.100 / 0.122 / 0.154 |

- action 차이 median의 B1 대비 비율 (b41): task 1 1.31, task 5 1.20, task 3 0.87, task 4 0.88
- **같은 feature 거리에서 비교** (b41, 거리 decile bin의 action 차이 median)
  - bin [0.276, 0.302): B1 113.6 (n = 370), task 5 68.1 (297), task 1 96.3 (498)
  - bin [0.223, 0.249): B1 70.2 (1,458), task 1 95.9 (341), task 5 69.2 (29)
  - → task 5는 같은 거리에서 B1보다 크지 않음. task 1은 거리가 가까운 bin에서 B1보다 큼 (그림 오른쪽 열)
- **충돌 쌍의 state 차이** (b41, relative x10, 정규화 state L1 median)
  - task 5: 충돌 4.64 / 비충돌 1.57
  - task 1: 3.72 / 2.23
  - B1: 2.95 / 1.21

![conflict](figures/fig3E_conflict_distributions.png)

- 몽타주 (b41, relative x10 ∩ 충돌, query episode마다 1쌍, action 차이가 큰 순)
  - task 5의 6쌍 중 4쌍이 같은 task-0 frame (ep 34, frame 660)을 최근접 이웃으로 가짐
  - 6쌍 모두 query가 segment의 frame 0 또는 10 (시작 부분)임
  - wrist 화면이 탁자만 보이는 frame이 많음

![pairs task5](figures/fig3E_pairs_task5.png)
![pairs task1](figures/fig3E_pairs_task1.png)

---

## 3. 관찰 / Observations
- 📏 데이터는 설명과 일치함: 816 ep, task별 개수, task 0 = public dataset, `stats.json` = 사람 시범 기준, 552 목록이 세 곳에서 같음. 수정할 결함은 찾지 못함 (메타데이터 특이점 3가지는 §2.1, 학습 영향 없음)
- 📏 4-1의 sampler는 교정 frame(task 1–3)을 자연 비율의 1.84배로 올림. 40k step 동안 교정 frame은 평균 3.38번, 사람 frame은 0.98번 보게 됨
- 📏 교정 segment는 사람 시범과 끝나는 방식이 다름
  - task 1·2는 release 직후 접시 위에서 끝남 (1 s 안 rest 쪽 이동 0.02 / 0.16, 2 s 창의 물러남 0.21 / 0.37)
  - 사람 시범은 rest 쪽으로 돌아가며 끝남 (0.95)
  - 정지한 채 끝나는 경우는 어느 task에도 거의 없음 (≤ 5 %)
  - 🔮 학습 데이터에 "release 다음에 할 일"이 사람 시범과 task 4에만 있다는 뜻일 수 있음. sim 확인이 필요함
- 📏 task 1·2의 scripted teacher는 사람보다 약 2.5배 느림 (grasp point 속도 기준). task 5 teacher는 1.26배임. 대기(정지) 비율은 사람 7.4 %보다 오히려 낮음 (step마다 떨림이 있기 때문)
- 📏 **교정 frame은 정적 배경 픽셀만으로 사람 frame과 거의 완벽하게 구별됨** (balanced accuracy 0.93–0.999). 밝기 차이는 1–2/255 수준으로 작음
  - 🔮 원인 후보: 렌더러 설정, GPU·드라이버, 영상 인코딩 설정 등 수집 환경 차이. 확인하지 못함
  - 🔮 ACT가 이 차이를 "출처 표시"로 쓸 수 있는지는 이 분석으로 알 수 없음
- 📏 학습된 backbone일수록 task 0과 교정 frame을 더 멀리 떼어 놓음 (task 5/B1 거리 비: imagenet 1.22 < b41 1.59 < b7 2.21)
- 📏 §3-E: "화면이 비슷하면 행동도 비슷한가"
  - 절대 기준(사람끼리의 하위 10 %)으로는 task 5에 비교할 쌍이 없음 (b41 0개)
  - 각 집합 자기 기준 하위 10 %에서는 충돌 비율이 task 5 0.072, task 1 0.069로 B1 0.011의 약 6–7배임
  - 같은 feature 거리 bin끼리 보면 task 5의 action 차이는 B1보다 크지 않음
  - 충돌 쌍은 state 차이도 큼 (task 5 median 4.64 vs 비충돌 1.57)

## 4. 한계 / Limitations
- §3-D/E는 10 frame마다 1개만 씀. 한 episode 안의 frame끼리는 독립이 아니어서 Wilson CI가 실제보다 좁음
- "충돌" 임계값(B1 q90/q95)과 "비슷함"의 정의(절대·상대 x %)는 분석자가 정한 것임. 다른 선택지의 값도 summary.json에 있음 (q95, x = 25)
- feature는 global average pool 512-d임. ACT 자체는 15×20 공간 token을 transformer에 넣으므로 정책이 보는 유사도와 다를 수 있음
- 정적 배경 칸은 사람 frame 기준으로 고른 front 12칸임. 그 칸에 가끔 팔이나 오렌지가 들어올 수 있음 (사람 frame의 시간 std는 ≤ 0.0012로 작음)
- 끝 구간의 "물러남"은 joint 공간과 FK z로만 정의함. 접시 위치나 오렌지 위치는 쓰지 않음
- 두 checkpoint는 이 합본이 아닌 원래 데이터로 학습되었음. 학습 데이터 frame이 합본과 같은지는 확인하지 못함

## 5. 미해결 / Open questions
- `0.1707 : 0.3293` (= 0.3414 : 0.6586)의 출처. 학습 frame 비율 0.4399, episode 비율 0.3448, task 4 전체 기준 0.3338 모두 정확히 맞지 않음. 원래 데이터 `l050r2_v4c`의 frame 수 기준일 가능성이 있음 (🔮)
- repo config의 `--dataset.root=$HOME/datasets/orange_correction_dataset`와 이 머신의 실제 위치 `~/datasets/orange_correction/orange_correction_dataset`가 다름. symlink로 맞출지, config를 고칠지 결정이 필요함 (이번 작업에서는 바꾸지 않음)
- 노션의 "실험 5 teacher"가 어느 task인지. task 1·2는 2.45–2.49배로 비슷하지만 매핑은 확인하지 못함
- 정적 배경 밝기 차이의 원인 (렌더링 설정 / 인코딩 / 수집 PC). 같은 장면을 두 환경에서 렌더링해 비교하면 확인할 수 있음
- 이 출처 차이가 정책 출력에 영향을 주는지. 예: task 0 frame의 배경 밝기만 −2/255 바꿔서 4-1의 출력 변화를 보는 실험
- task 5 `after_release=last` segment 73개가 gripper를 닫은 채 끝나는 이유
- 4-1 checkpoint의 `ema: null`. repo config는 `--ema.type=warmup`이 있는 변형임 → Drive의 4-1은 EMA가 없는 모델로 보임 (📏 `train_config.json`)
