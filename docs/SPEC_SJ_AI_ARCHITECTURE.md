# SJ-AI: 캔버스 네이티브 AI 아키텍처 명세

**버전**: v0.1 — 2026-03-25
**상태**: Phase 9.3 AI-Canvas v3 + Pipeline v2 (n-gram) 완료, 확장 설계

---

## 0. 한 줄 요약

> **캔버스 셀이 곧 뉴런이다. 학습도, 추론도, 설명도, 분기도 전부 캔버스 위에서 일어난다.**

---

## 1. 기존 AI와 SJ-AI의 근본적 차이

```
기존 AI (GPT 등):
  거대 데이터 → GPU 수개월 훈련 → 파라미터 덩어리(블랙박스) → 추론
  • 왜 이 답인지 모름
  • 수정하려면 재훈련
  • 입력 다 받아야 응답 시작
  • 모델 파일 따로, 실행 환경 따로

SJ-AI:
  데이터 → 캔버스 셀에 누산 → 셀 자체가 모델 → 추론
  • 셀을 보면 왜 이 답인지 보임
  • 셀을 고치면 = 모델 수정
  • 바이트 하나 들어올 때마다 예측 시작
  • 캔버스 = 모델 = 메모리 = 화면 = 파일 (전부 하나)
```

---

## 2. 5대 핵심 능력

### 능력 1: 해석 가능한 AI (Explainable AI)

**문제**: 기존 AI는 수십억 파라미터의 블랙박스. 왜 이 답이 나왔는지 설명 불가능.
XAI(Explainable AI)를 별도로 연구해야 함.

**SJ 해법**: 캔버스를 렌더하면 = 설명 완료.

```
입력 "hel" →
  셀(358,512) DICT R='h' G=255  ← 'h' 매칭, 최대 활성
  셀(361,512) DICT R='e' G=255  ← 'e' 매칭
  셀(364,512) DICT R='l' G=255  ← 'l' 매칭
  셀(364,513) SEQ  R='l' G=191  ← 'l' 다음 'l' 예측 (3/4 감쇠)
  셀(367,512) ASSOC R='o' G=127 ← 'o' 연상 활성화 (1/2 감쇠)

→ 밝은 셀 = 높은 확신. 경로가 눈에 보임.
→ "왜 'l'을 예측했나?" → SEQ 셀 (364,513)이 켜져 있으니까.
```

**기존 AI에 없는 것**: 별도 설명 모듈 불필요. 구조 자체가 해석 가능.

**구현 상태**: `sj_ai_pipe_dump_active()` + SJ Canvas Renderer Level 1 (활성 타일만 렌더)

---

### 능력 2: 확률 기반 응답 생성 (Autoregressive Generation)

**문제**: 기존 AI는 "다음 토큰 확률 분포 → 샘플링"으로 텍스트 생성.
수십억 파라미터에서 softmax 계산. GPU 필수.

**SJ 해법**: n-gram 해시 테이블에서 **가장 빈도 높은 다음 바이트** 반환.
예측 결과를 윈도우에 넣어서 다시 예측 → 체인 생성.

```
"hel" → n-gram 조회 → freq("hel"→'l')=200, freq("hel"→'p')=3
      → 'l' 선택 (최빈)
      → 윈도우 = "ell"
      → n-gram 조회 → freq("ell"→'o')=200
      → 'o' 선택
      → ... → "lo world hello worl"
```

**기존과 본질적으로 같은 구조**: 다음 토큰 확률 → 최빈 선택 → 연쇄.
**차이**: 파라미터가 아니라 **캔버스 셀의 밝기값**.

**구현 상태**: `sj_ai_pipe_query()` — 52/52 PASS.
- "hel" → "lo world hello w" (정확 예측)
- "he" → "llo world hello worl" (20자 예측)

**다음 단계**:
- Top-K 샘플링: 최빈 1개가 아니라 상위 K개 중 가중 선택 → 다양한 응답
- Temperature: 빈도 차이를 감쇠시켜 창의적 응답 유도

---

### 능력 3: 브랜치 예측 앙상블 (Branch Ensemble)

**문제**: 기존 AI에서 여러 해석을 비교하려면 모델을 여러 번 돌리거나 (beam search),
여러 모델을 유지해야 함 (ensemble). GPU 비용 × N.

**SJ 해법**: 캔버스 branch가 이미 있다. 분기 비용 = 캔버스 복사 한 번.

```
질문 "hel" 입력

Branch 0 (원본):
  n-gram 예측 → "lo world" (빈도 기반)

Branch 1 (변형: ASSOC 가중치 2배):
  연상 확장 → "lp wanted" (연관어 우선)

Branch 2 (변형: SEQ만 사용):
  시퀀스 전용 → "ll hello" (반복 패턴)

→ 각 브랜치의 최종 활성 강도(G 합계) 비교
→ 가장 높은 브랜치 채택 또는 merge
```

**기존 AI의 beam search를 OS 레벨에서 수행**.
GPU 추가 비용 없음. branch/merge는 이미 구현됨 (Phase 5, Patch-E).

**구현 계획**:
- `sj_ai_pipe_query_branched()` — 질문 1개, N개 브랜치 동시 예측
- 각 브랜치에 다른 config (depth, threshold 변형)
- 최종: G 합산 가중 merge 또는 투표

---

### 능력 4: 동시 입출력 (Streaming Inference)

**문제**: 기존 AI는 턴 기반. 질문 전체를 받아야 응답 시작.
"아, 그게..." 하면서 중간에 끊을 수 없음.

**SJ 해법**: 캔버스는 **항상 ON**. 바이트 하나 들어올 때마다 즉시 활성화.

```
시간  입력     캔버스 상태          예측 출력
─────────────────────────────────────────────
t=0   'h'      DICT 'h' G=255      → 예측: 'e' (대기)
t=1   'e'      DICT 'e' G=255      → 예측: 'l' (대기)
t=2   'l'      DICT 'l' G=255      → 예측: 'l' → 출력 시작!
t=3   (없음)   SEQ 전파 중          → 'o' 출력
t=4   'p'      ← 사용자가 'p' 입력 → 예측 수정! "lp" 경로로 전환
```

**입력과 출력이 같은 캔버스 위에서 동시에 일어남.**
Gate OPEN/CLOSE로 입력 스트림과 출력 스트림을 독립 제어.

**구현 계획**:
- `sj_ai_pipe_feed_and_predict()` — 바이트 1개 입력 + 즉시 예측 반환
- 예측 버퍼와 입력 버퍼가 같은 캔버스 위 다른 영역
- 입력이 예측과 다르면 → 즉시 경로 수정 (speculative execution 취소)

---

### 능력 5: 풀 듀플렉스 대화 (Full-Duplex Dialogue)

**문제**: 기존 AI 대화는 반이중(half-duplex). 내가 말할 때 AI는 듣기만.
AI가 말할 때 나는 듣기만. 사람 대화처럼 끊거나 겹치는 게 불가능.

**SJ 해법**: SJ-Stream 패킷이 양방향 동시 전송. 캔버스의 입력 영역과 출력 영역이 분리.

```
SJ-Stream 입력 채널 ──→ [입력 영역] ──→ 활성화
                         캔버스            ↓
SJ-Stream 출력 채널 ←── [출력 영역] ←── 예측

두 채널이 동시에 동작.
입력이 들어오는 중에도 출력이 나감.
Gate로 "지금 듣는 중" / "지금 말하는 중" / "동시" 제어.
```

**오디오 확장 시**:
- 음성 입력 → SJ-Stream 패킷 (1024B) → 캔버스 배치 → 활성화
- 캔버스 출력 영역 → SJ-Stream 패킷 → 음성 합성
- 사용자가 말하는 중에도 AI가 "아, 그거?" 하면서 끊기 가능
- Gate CLOSE = "잠깐, 내가 말할게" → 입력 스트림 일시 차단

**구현 계획**:
1. 오디오 입력 → 바이트 스트림 변환 (8-bit PCM 또는 μ-law)
2. SJ-Stream 패킷으로 캔버스에 실시간 배치
3. 출력 영역에서 동시에 예측 바이트 추출
4. 바이트 → 오디오 출력 변환

---

## 3. 기술적 기반 (이미 구현됨)

| 능력 | 필요한 기반 | 구현 상태 |
|------|------------|-----------|
| 해석 가능 AI | Renderer + dump_active | ✅ 완료 |
| 확률 응답 | n-gram 해시 + 체인 예측 | ✅ 52/52 PASS |
| 브랜치 앙상블 | canvas_branch + merge | ✅ Phase 5 완료 |
| 동시 입출력 | Always-ON + Gate | ✅ 엔진 코어 완료 |
| 풀 듀플렉스 | SJ-Stream 양방향 | ✅ 패킷 구조 완료 |

**모든 기반이 이미 있다.** 연결만 하면 된다.

---

## 4. 개발 로드맵

### Phase A: Top-K 샘플링 + Temperature (능력 2 강화)

현재: 최빈 1개만 반환 → 항상 같은 답.
목표: 상위 K개 후보 중 가중 선택 → 다양한 응답.

```
구현:
  sj_ai_pipe_query_topk(pipe, input, K, temperature, out)
  - K=1, temp=0: 현재와 동일 (greedy)
  - K=3, temp=1: 상위 3개 중 빈도 비례 선택
  - K=5, temp=2: 더 랜덤한 응답

테스트:
  - 같은 입력, K=1 → 항상 동일 응답
  - 같은 입력, K=3 → 가끔 다른 응답
  - temperature=0 → greedy와 동일
```

### Phase B: 브랜치 예측 앙상블 (능력 3)

현재: 단일 예측 경로.
목표: N개 브랜치 동시 예측 → 최적 선택.

```
구현:
  sj_ai_pipe_query_branched(pipe, input, N, results[])
  - 각 브랜치에 다른 ngram_depth / threshold
  - 결과 비교: 활성 강도 합산
  - 최고 브랜치 채택 또는 가중 merge

테스트:
  - N=1: 기존과 동일
  - N=3: 더 정확한 예측 (앙상블 효과)
  - 브랜치 간 결과 다름 확인
```

### Phase C: 실시간 입출력 (능력 4)

현재: 전체 입력 → 전체 출력 (배치).
목표: 바이트 단위 입력 → 즉시 예측.

```
구현:
  sj_ai_pipe_feed_byte(pipe, byte) → predicted_next
  - 내부 문맥 윈도우 자동 업데이트
  - 매 바이트마다 즉시 예측 반환
  - 예측이 틀렸으면 다음 입력에서 자동 수정

테스트:
  - "hello" 한 글자씩 입력 → 각 시점 예측 확인
  - 중간에 예상과 다른 입력 → 경로 전환 확인
```

### Phase D: 자기 수정 학습 (능력 3 확장)

현재: 데이터를 먹여야 학습.
목표: 추론 결과를 자동으로 재학습.

```
구현:
  sj_ai_pipe_query()의 결과를 자동으로 learn()에 피드백
  - 질문 + 응답 = 새로운 학습 데이터
  - 대화할수록 모델이 개선됨
  - 잘못된 예측 → 빈도 감소 (부정 피드백)

테스트:
  - 100회 질문 후 예측 정확도 측정
  - 피드백 ON vs OFF 비교
```

### Phase E: 풀 듀플렉스 스트림 (능력 5)

현재: 배치 입출력.
목표: 두 스트림 동시 처리.

```
구현:
  SjDuplexCtx {
    SjAiPipeline *pipe;
    SjStreamPacket input_stream;   // 입력 채널
    SjStreamPacket output_stream;  // 출력 채널
    uint8_t mode;  // LISTEN / SPEAK / DUPLEX
  }

  sj_duplex_tick(ctx)
  - 입력 패킷에서 바이트 추출 → feed
  - 동시에 출력 영역에서 예측 바이트 추출 → 출력 패킷
  - Gate로 모드 전환 (듣기/말하기/동시)

테스트:
  - 입력 스트림 진행 중 출력 스트림 동시 동작
  - LISTEN 모드: 입력만, 출력 차단
  - DUPLEX 모드: 양쪽 동시
```

---

## 5. 기존 AI 연구와의 대응표

| 기존 AI 연구 분야 | 별도 연구 필요? | SJ-CANVAOS에서는 |
|---|---|---|
| Explainable AI (XAI) | 논문 수천 편 | 캔버스 렌더 = 설명 끝 |
| Autoregressive LM | GPT 아키텍처 | n-gram 셀 체인 |
| Beam Search | 디코딩 알고리즘 | Branch + Merge |
| Ensemble Methods | 모델 × N | 캔버스 분기 × N |
| Streaming ASR/TTS | 별도 파이프라인 | SJ-Stream 양방향 |
| Full-Duplex Dialogue | 미해결 연구 과제 | Gate OPEN/CLOSE |
| Continual Learning | 재앙 방지 연구 | 점진적 learn() + rebuild |
| Model Interpretability | SHAP/LIME 등 | dump_active() |

**8개 분야가 하나의 캔버스 구조에서 자연스럽게 나온다.**

---

## 6. 왜 이게 가능한가

CanvasOS의 5가지 설계 원칙이 AI 능력의 기반:

```
1. Cell = Pixel = Instruction = File = Neuron
   → 별도 AI 모듈 불필요. 셀이 곧 뉴런.

2. Always-ON + Gate
   → 입출력 동시. 턴제 불필요.

3. WhiteHole 결정론
   → 같은 입력 → 같은 예측. 재현 가능.

4. Branch + Merge
   → 앙상블/beam search를 OS가 제공.

5. 에너지 기반 스케줄링
   → 활성 셀만 처리. 비활성 = 비용 0.
```

---

*SJ-CANVAOS AI Architecture · v0.1 · 2026-03-25 · sjpupro-lab*
