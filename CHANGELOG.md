# CHANGELOG
날짜별 주요 변경과 결정 로그 (최신이 위).

## 2026-11-30
- **README 전면 개정**: 베이스라인 구조·학습 설정 (ACT 논문 Table III 대비, decoder 1층 차이 명시), 데이터·sim, 평가 프로토콜 v1, 실험 목록·결과 (E001–E003, sweep 1·2, v1 50 ep), 실패 유형, 축별 열린 문제, **개선안 기여 절차 (§8)**
- E002·E003 실험 기록 커밋 (config, manifest, metrics JSONL, README 결과), sim 평가 rollouts (`experiments/*/metrics/rollouts_sim.jsonl`, plan)
- `scripts/plot_eval_summary.py` + `figures/eval_summary`, `figures/e002_train_vs_heldout` (PNG 300 dpi + PDF)
- `.github/pull_request_template.md` (개선안 PR 양식)
- **`AGENTS.md`** (기여자 AI agent용: baseline 정확한 설정값, ACT 논문 대비 차이, 고정 평가, 구현 위치, 하드웨어 호환, 스모크·PR 규칙) + `CLAUDE.md` 상단 안내 + `.github/copilot-instructions.md`
- `scripts/smoke_train.py`: config로 200-step 로컬 학습 (experiments/에 기록하지 않음)

## 2026-11-28
- **ADR-0004: sim success = protocol_v1** (오렌지 3개 in-box + released 0.10 m, 1 s 유지, 30 s 제한). LeIsaac `task_done`은 rest 자세 ±30°를 추가로 요구하는데 데이터 데모의 18/100만 만족함 (📏 `scripts/analyze_dataset_rest_pose.py`) → `success_leisaac`로 보조 기록
- `leisaac_act_rollout.py`: `ProtocolJudge`, `--max_policy_steps` (30 s), 성공 시 조기 종료 + reset 1회 (pairing 유지, `init_layout` 기록), `--policy_mode step` (temporal ensembling)
- `act_policy_server.py --temporal_ensemble` + bridge `act` 명령, `eval.py` 서버 그룹 키 (ckpt, TE), 조건별 `rest`·protocol 파라미터, summary에 LeIsaac 열
- E001 sweep 1 결과 커밋 (`experiments/E001_act_orange_2cam_b8/metrics/rollouts_sim.jsonl`, README §3), `scripts/analyze_sim_rollouts.py` (Wilson, bootstrap, paired sign/McNemar)
- sweep 2 config `configs/eval/E001_eval2_exec_warmup.json` (실행 방식 × 시작 자세)
- 📏 stub-Isaac으로 6 시나리오 검증 (protocol 성공, TE, warmup 0, rest 변경, 30 s 제한, 조건 간 layout 일치)

## 2026-11-27 (밤)
- **통합 sim 평가**: `sim/eval.py` (sweep orchestrator + 진행 막대 `watch` + Wilson `summary` + `--resume`, stdlib only) + MacBook용 `scripts/ah` (setup/sync/eval/watch/fetch) + docs/08. preset `configs/eval/E001_smoke.json`, `E001_ckpt_sweep.json`
- `leisaac_act_rollout.py`: `--warmup_steps/--rest` (HANDS GUI pilot에서 발견한 OOD reset 자세·무텍스처 첫 프레임 대응), `--progress`, `--video_dir` (ffmpeg pipe, front|wrist), `--dump_dir`, 보조 지표 `max_objects_placed` (🔮 best-effort), `state0` 기록
- 📏 mock + stub-Isaac으로 실제 rollout 스크립트 경로를 끝까지 검증함. 실제 Isaac 실행은 미검증
- HANDS 작업 위치를 `~/sim_tools/` → Desktop repo clone으로 변경함 (CLAUDE.md §2.2)

## 2026-11-27 (저녁)
- **sim 롤아웃 브리지**: `sim/act_policy_server.py` (lerobot 0.7.0) + `sim/leisaac_act_rollout.py` (leisaac env) + docs/07. LeIsaac v0.4.0 내장 lerobot 클라이언트가 lerobot v0.3.3 gRPC 전용이라 0.7.0 checkpoint와 호환되지 않음을 확인함. 서버는 Mac에서 실제 ckpt로 검증함. sim 스크립트는 HANDS PC에서 미검증

## 2026-11-27 (오후)
- **E001 완료**: 02:14→08:54, exit 0, 6.662 h. train L1 0.695→0.140 (미수렴), KL이 35.5k step 이후 <5e-4 (collapse), ckpt 5 × 590.86 MB
- repo public 전환 (사용자 지시)
- fix: manifest의 `git_dirty`를 env 파일 쓰기 전에 계산함 / viz: kld가 0으로 출력되면 symlog 축을 씀

## 2026-11-27
- **repo bootstrap**: CLAUDE.md, 디렉터리 구조, `aiku_hands` 패키지, 문서 00–06, camera, ADR-0001~0003
- **로깅 v0**: `run_train.py` (preflight + manifest + live JSONL + sysmon), `backfill_from_log.py`, `make_figures.py`, 28 unit tests
- **발견 (📏 소스)**: lerobot 0.7.0은 `step`/`smpl`/`ep`를 `format_big_number`로 축약 출력함 (banker's rounding 포함) → step 복원 로직과 `step_exact` 플래그를 추가함
- **발견 (📏 소스)**: `--dataset.eval_split` + `--eval_steps`로 held-out loss를 내장 지원함. `--rename_map`은 fresh init에서 쓸 수 없음
- **E000** (smoke, 200 step): tmux 기록에서 backfill. 2.94 step/s, compute-bound, loss 25.0→3.55
- **상태 정정**: 지침은 E001이 01:50부터 실행 중이라고 가정했으나, 실제로는 미실행이었음 → E001을 `planned`로 등록함
- **데이터**: cohab orange의 episode 길이 long-tail을 확인함 (ep33 2564 frames, ep40 1912 frames)
