## 개선안 / Improvement proposal
- **축 / Axis**: model architecture · loss formulation · data curation · inference · 기타
- **Notion 페이지**: (링크)

### 가설 / Hypothesis
<!-- 무엇을 바꾸면 왜 좋아질 것으로 보는지. README §7.1의 어떤 실패 유형(stall_jitter / grasp_pos / place_pos 등)을 겨냥하는지 -->

### 변경 / Changes
- config: `configs/train/<run_id>.yaml` (E003 레시피 기준: 40k step, 90/10 split 유지)
- 코드 (있다면):
- sim 평가 서버 수정 필요 여부 (`sim/act_policy_server.py`가 새 checkpoint를 로드할 수 있는가):

### 스모크 / Smoke test
<!-- 200 step 실행 로그 마지막 몇 줄 -->
```
```

### 예상 비용 / Expected cost
- 학습 시간 추정, VRAM (bs 8, fp32), Titan Xp (sm_61, fp32 전용)에서 실행 가능 여부:

### 체크리스트
- [ ] `lerobot-train --help`로 인자 이름 확인
- [ ] 새 실행 스크립트에 bytecode guard (`_sys.dont_write_bytecode = True`)
- [ ] 50 MB 넘는 파일, checkpoint, 데이터, 영상, secret 없음
