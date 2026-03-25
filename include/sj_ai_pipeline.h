#pragma once
/*
 * sj_ai_pipeline.h — 전체 AI 파이프라인 (학습 → 추론)
 *
 * ================================================================
 * 흐름
 * ================================================================
 *
 *   [학습]
 *   데이터 → Stream Bridge → Canvas 배치
 *         → Pattern Reader → 구간 분류
 *         → SJ Spatial V3F → 빈도 누산
 *         → 자동 셀 빌더 → DICT/ASSOC/SEQ 셀 생성
 *
 *   [추론]
 *   질문 입력 → AI-Canvas 매칭 활성화
 *            → B타입 전파 (ASSOC 연상, SEQ 예측)
 *            → 활성 셀 수집 → 응답 추출
 *
 * ================================================================
 * 핵심 원칙
 * ================================================================
 *
 *   1. 별도 훈련 루프 없음. 데이터를 먹이면 = 학습 완료.
 *   2. 캔버스가 곧 모델. 파라미터 파일 따로 없음.
 *   3. 활성 셀만 저장/처리 (G>0). 나머지는 무시.
 *   4. DK-2 준수: 정수 연산만. float 없음.
 *   5. CVP 저장 = 학습된 모델 저장. 별도 체크포인트 불필요.
 *
 * ================================================================
 * 사용법
 * ================================================================
 *
 *   SjAiPipeline pipe;
 *   sj_ai_pipe_init(&pipe, &engine_ctx);
 *
 *   // 학습: 데이터 먹이기
 *   sj_ai_pipe_learn(&pipe, "hello world hello", 17);
 *   sj_ai_pipe_learn(&pipe, more_data, more_len);
 *   sj_ai_pipe_build(&pipe);  // DICT/ASSOC/SEQ 셀 자동 생성
 *
 *   // 추론: 질문하기
 *   char answer[256];
 *   int  confidence;
 *   sj_ai_pipe_query(&pipe, "hel", 3, answer, 256, &confidence);
 *   // → answer = "lo" (예측), confidence = 활성 강도
 *
 *   sj_ai_pipe_free(&pipe);
 */

#ifndef SJ_AI_PIPELINE_H
#define SJ_AI_PIPELINE_H

#include <stdint.h>
#include <stdbool.h>
#include "canvasos_types.h"
#include "canvasos_engine_ctx.h"
#include "canvascraft_ai.h"
#include "sj_pattern.h"
#include "sj_stream_bridge.h"
#include "../spatial/c_native/sj_spatial_v3f.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ── 파이프라인 상태 ──────────────────────────────── */
typedef enum {
    SJ_PIPE_EMPTY = 0,    /* 초기 상태 */
    SJ_PIPE_LEARNING,     /* 데이터 누산 중 */
    SJ_PIPE_BUILT,        /* DICT/ASSOC/SEQ 셀 생성 완료 */
    SJ_PIPE_READY         /* 추론 가능 */
} SjPipeState;

/* ── N-gram 해시 테이블 ────────────────────────────── */
/*
 * 바이그램(2글자)만으로는 "wo" 루프에 빠진다.
 * N-gram(최대 8글자) 문맥을 보면 "hel" → "lo world" 수준 예측 가능.
 *
 * 구조:
 *   context[0..n-1] + next_byte → 빈도
 *   FNV-1a 해시로 버킷 인덱싱, 체이닝으로 충돌 해소.
 *   예측 시 가장 긴 매칭부터 시도 (8→7→...→2→1 폴백).
 */
#define SJ_NGRAM_MAX_N       8     /* 최대 문맥 길이 */
#define SJ_NGRAM_BUCKETS     4096  /* 해시 버킷 수 (2의 거듭제곱) */
#define SJ_NGRAM_POOL_SIZE   16384 /* 엔트리 풀 크기 */

typedef struct {
    uint8_t  ctx[SJ_NGRAM_MAX_N]; /* 문맥 바이트열 */
    uint8_t  ctx_len;             /* 문맥 길이 (1~8) */
    uint8_t  next_byte;           /* 다음에 온 바이트 */
    uint32_t freq;                /* 출현 횟수 */
    int32_t  chain;               /* 다음 엔트리 인덱스 (-1=끝) */
} SjNgramEntry;

typedef struct {
    SjNgramEntry pool[SJ_NGRAM_POOL_SIZE]; /* 엔트리 풀 */
    int32_t      buckets[SJ_NGRAM_BUCKETS]; /* 버킷 → 풀 인덱스 (-1=빈칸) */
    uint32_t     pool_used;                /* 사용된 풀 엔트리 수 */
    uint32_t     total_updates;            /* 총 업데이트 횟수 */
} SjNgramTable;

/* ── 문맥 윈도우 (최근 N바이트 링버퍼) ─────────────── */
typedef struct {
    uint8_t  buf[SJ_NGRAM_MAX_N];
    uint8_t  len;    /* 현재 저장된 바이트 수 (0~MAX_N) */
    uint8_t  pos;    /* 다음 쓰기 위치 */
} SjContextWindow;

/* ── 바이그램 테이블 (빠른 경로용, 유지) ───────────── */
#define SJ_BIGRAM_SIZE 256
typedef struct {
    uint32_t freq[SJ_BIGRAM_SIZE][SJ_BIGRAM_SIZE];
    uint32_t total;
} SjBigramTable;

/* ── 파이프라인 설정 ──────────────────────────────── */
typedef struct {
    uint8_t  min_freq;          /* DICT 등록 최소 빈도 (기본: 2) */
    uint8_t  assoc_threshold;   /* ASSOC 연결 최소 동시출현 (기본: 3) */
    uint8_t  seq_threshold;     /* SEQ 연결 최소 연속출현 (기본: 3) */
    uint16_t max_dict_entries;  /* DICT 최대 엔트리 수 (기본: 256) */
    uint16_t max_assoc_entries; /* ASSOC 최대 연결 수 (기본: 128) */
    uint16_t max_seq_entries;   /* SEQ 최대 연결 수 (기본: 128) */
    uint8_t  predict_length;    /* 예측 최대 길이 (기본: 16) */
    uint8_t  ngram_depth;       /* n-gram 최대 깊이 (기본: 4, 최대: 8) */
} SjPipeConfig;

/* ── 학습 통계 ────────────────────────────────────── */
typedef struct {
    uint32_t total_bytes_fed;    /* 먹인 총 바이트 */
    uint32_t total_tokens;       /* 누산된 토큰 수 */
    uint32_t unique_tokens;      /* 고유 토큰 수 */
    uint32_t dict_cells_created; /* 생성된 DICT 셀 */
    uint32_t assoc_cells_created;/* 생성된 ASSOC 셀 */
    uint32_t seq_cells_created;  /* 생성된 SEQ 셀 */
    uint32_t active_cells;       /* 현재 G>0 셀 수 */
    uint32_t queries_answered;   /* 응답한 질문 수 */
    uint32_t ngram_entries;      /* n-gram 테이블 엔트리 수 */
    uint32_t longest_match;      /* 최근 질문의 최장 매칭 길이 */
} SjPipeStats;

/* ── 스트림 상태 (전방 선언) ──────────────────────── */
typedef struct {
    SjContextWindow window;       /* 실시간 문맥 윈도우 */
    uint8_t         last_predict; /* 직전 틱의 예측값 */
    uint32_t        total_fed;    /* 총 입력 바이트 */
    uint32_t        correct_predictions; /* 예측 적중 수 */
    uint32_t        total_predictions;   /* 총 예측 수 */
    bool            active;       /* 스트림 활성 상태 */
} SjStreamState;

/* ── 렌즈: 가중치 조합 (전방 선언) ───────────────── */
typedef struct {
    int16_t w_energy;    /* G값 가중치 */
    int16_t w_recency;   /* Y축 가중치 */
    int16_t w_tick;      /* 틱 순서 가중치 */
    int16_t w_data;      /* R값 가중치 */
    int16_t w_depth;     /* 전파 깊이 가중치 */
} SjLens;

/* ── 파이프라인 메인 구조체 ────────────────────────── */
typedef struct {
    /* 상태 */
    SjPipeState    state;
    SjPipeConfig   config;
    SjPipeStats    stats;

    /* 구성 요소 */
    EngineContext  *engine;       /* OS 캔버스 (외부 소유) */
    CcAiContext     ai;           /* AI-Canvas v3 컨텍스트 */
    SjBigramTable   bigram;       /* 바이그램 (빠른 경로) */
    SjNgramTable   *ngram;        /* n-gram 해시 테이블 (힙 할당) */
    SjContextWindow context;      /* 최근 문맥 윈도우 */
    SjStreamState   stream;       /* 실시간 스트리밍 상태 */

    /* 단일 바이트 빈도 (256 bins) */
    uint32_t        byte_freq[256];

    /* 학습 상태 */
    uint8_t         prev_byte;    /* 이전 바이트 (바이그램용) */
    bool            has_prev;     /* 이전 바이트 유효? */
} SjAiPipeline;

/* ════════════════════════════════════════════════════
 * API — 생명주기
 * ════════════════════════════════════════════════════ */

/* 초기화. config=NULL이면 기본값 사용 */
int  sj_ai_pipe_init(SjAiPipeline *pipe, EngineContext *ctx,
                     const SjPipeConfig *config);

/* 해제 */
void sj_ai_pipe_free(SjAiPipeline *pipe);

/* 리셋 (캔버스 AI 영역 클리어, 다시 학습 가능) */
void sj_ai_pipe_reset(SjAiPipeline *pipe);

/* ════════════════════════════════════════════════════
 * API — 학습 (데이터 먹이기)
 * ════════════════════════════════════════════════════ */

/*
 * 바이트 데이터 먹이기.
 * 내부에서 V3F 누산 + 바이그램 테이블 업데이트.
 * 여러 번 호출 가능 (점진적 학습).
 */
int sj_ai_pipe_learn(SjAiPipeline *pipe,
                     const uint8_t *data, uint32_t len);

/*
 * 텍스트 먹이기 (UTF-8 바이트로 처리)
 */
int sj_ai_pipe_learn_text(SjAiPipeline *pipe,
                          const char *text, uint32_t len);

/*
 * 빈도 테이블 기반으로 DICT/ASSOC/SEQ 셀 자동 생성.
 *
 * 1. byte_freq[token] >= min_freq → DICT 셀 생성
 * 2. bigram[a][b] >= assoc_threshold → ASSOC 셀 (a→b 연관)
 * 3. bigram[a][b] >= seq_threshold 이고 연속 → SEQ 셀 (a→b 예측)
 *
 * 반환: 생성된 총 셀 수
 */
uint32_t sj_ai_pipe_build(SjAiPipeline *pipe);

/* ════════════════════════════════════════════════════
 * API — 추론 (질문하기)
 * ════════════════════════════════════════════════════ */

/*
 * 입력 토큰으로 활성화 → 전파 → 예측 결과 추출.
 *
 * input:      질문 바이트열
 * input_len:  길이
 * out_buf:    예측 결과 버퍼
 * out_max:    버퍼 크기
 * confidence: 최고 활성 강도 (0~255, NULL 가능)
 *
 * 반환: 출력 바이트 수 (0이면 예측 없음, 음수=에러)
 */
int sj_ai_pipe_query(SjAiPipeline *pipe,
                     const uint8_t *input, uint32_t input_len,
                     uint8_t *out_buf, uint32_t out_max,
                     uint8_t *confidence);

/*
 * 텍스트 질문 (편의 래퍼)
 */
int sj_ai_pipe_query_text(SjAiPipeline *pipe,
                          const char *question, uint32_t q_len,
                          char *answer, uint32_t ans_max,
                          uint8_t *confidence);

/*
 * 다음 바이트 1개 예측 (n-gram 문맥 활용).
 * context + context_len으로 가장 긴 매칭 시도.
 * context=NULL이면 바이그램 폴백.
 * 반환: 예측 바이트 (0=예측 없음)
 */
uint8_t sj_ai_pipe_predict_next(SjAiPipeline *pipe, uint8_t current);

/*
 * 문맥 기반 예측 (n-gram 윈도우 직접 지정)
 */
uint8_t sj_ai_pipe_predict_with_context(
    SjAiPipeline *pipe,
    const uint8_t *context, uint8_t ctx_len);

/* ════════════════════════════════════════════════════
 * API — 실시간 스트리밍 (바이트 단위 입출력)
 * ════════════════════════════════════════════════════
 *
 * 바이트 하나 입력 → 즉시 예측 반환.
 * 내부 문맥 윈도우 자동 관리.
 * 예측이 틀렸으면 다음 입력에서 경로 자동 수정.
 *
 * 사용법:
 *   sj_ai_pipe_stream_reset(&pipe);
 *
 *   // 한 글자씩 입력
 *   SjStreamTick t;
 *   sj_ai_pipe_feed_byte(&pipe, 'h', &t);
 *   // t.predicted = 'e', t.confidence = 200, t.corrected = false
 *
 *   sj_ai_pipe_feed_byte(&pipe, 'e', &t);
 *   // t.predicted = 'l', t.corrected = false (예측 맞음!)
 *
 *   sj_ai_pipe_feed_byte(&pipe, 'x', &t);  // 예상과 다름
 *   // t.predicted = '?', t.corrected = true (경로 전환)
 */

/* ── 틱 결과 (매 바이트 입력마다 반환) ────────────── */
typedef struct {
    uint8_t  input;          /* 입력된 바이트 */
    uint8_t  predicted;      /* 다음 바이트 예측 (0=예측 없음) */
    uint8_t  confidence;     /* 예측 강도 (n-gram freq 기반) */
    bool     corrected;      /* 이전 예측과 달랐는가? (경로 수정 발생) */
    uint8_t  prev_predicted; /* 이전 틱의 예측값 (비교용) */
    uint8_t  ctx_len;        /* 현재 문맥 윈도우 길이 */
    uint8_t  match_depth;    /* 매칭에 사용된 n-gram 깊이 */
} SjStreamTick;

/*
 * 스트림 리셋 (새 입력 시작)
 */
void sj_ai_pipe_stream_reset(SjAiPipeline *pipe);

/*
 * 바이트 1개 입력 → 즉시 다음 바이트 예측.
 *
 * pipe:  파이프라인 (BUILT 또는 READY 상태)
 * byte:  입력 바이트
 * out:   틱 결과 (NULL 가능)
 * lens:  사용할 렌즈 (NULL이면 BALANCED)
 *
 * 반환: 예측된 다음 바이트 (0=예측 없음)
 */
uint8_t sj_ai_pipe_feed_byte(SjAiPipeline *pipe, uint8_t byte,
                             SjStreamTick *out, const SjLens *lens);

/*
 * 현재 문맥에서 다음 N바이트 예측 (peek, 입력 안 함)
 *
 * 반환: 예측된 바이트 수
 */
int sj_ai_pipe_peek_ahead(SjAiPipeline *pipe,
                          uint8_t *out_buf, uint32_t out_max,
                          const SjLens *lens);

/*
 * 스트리밍 정확도 통계
 */
typedef struct {
    uint32_t total_fed;
    uint32_t total_predictions;
    uint32_t correct_predictions;
    uint32_t corrections;       /* 경로 수정 횟수 */
    uint8_t  accuracy_pct;      /* 적중률 (0~100) */
} SjStreamStats;

void sj_ai_pipe_stream_stats(const SjAiPipeline *pipe, SjStreamStats *out);

/* ================================================================
 * API — Branch Turing (동시 활성 브랜치)
 * ================================================================
 *
 * 하나의 입력에 대해 모든 연상 브랜치를 동시에 반환.
 * "아버지" → [안쓰러움 G=120, 존경 G=100, 후회 G=60, 기쁨 G=80]
 * 1등만 고르는 게 아니라 — 전부 느끼는 것.
 */
#define SJ_BT_MAX 16

typedef struct {
    uint8_t  token;      /* 연상된 바이트/토큰 */
    uint8_t  strength;   /* 활성 강도 (G값, 0~255) */
    uint8_t  type;       /* CC_AI_ASSOC 또는 CC_AI_SEQ */
    uint8_t  slot;       /* 캔버스 슬롯 번호 */
} SjBTBranch;

typedef struct {
    SjBTBranch branches[SJ_BT_MAX];
    uint8_t         count;           /* 활성 브랜치 수 */
    uint8_t         input;           /* 입력 토큰 */
    uint32_t        total_energy;    /* 전체 G 합산 */
} SjBTResult;

int sj_ai_pipe_bt_match(SjAiPipeline *pipe, uint8_t input_token, SjBTResult *out);
int sj_ai_pipe_bt_query(SjAiPipeline *pipe, const uint8_t *input,
                         uint32_t input_len, SjBTResult *out);
int sj_bt_str(const SjBTResult *f, char *buf, int buf_size);

/* ════════════════════════════════════════════════════
 * API — 렌즈 시스템 (결정론적 다양성)
 * ════════════════════════════════════════════════════
 *
 * 같은 활성 셀을 다른 기준으로 읽으면 → 다른 응답.
 * 전부 결정론적. 같은 입력 + 같은 렌즈 = 항상 같은 답.
 *
 * 복합 점수 = G×w_energy + (1024-Y)×w_recency
 *           + tick_order×w_tick + R×w_data + depth×w_depth
 *
 * 렌즈가 다르면 → 점수 순위가 바뀜 → 다른 후보 선택.
 * 브랜치마다 렌즈가 다르면 → 결정론적 앙상블.
 */

/* ── 활성 셀 정보 (수집용) ────────────────────────── */
typedef struct {
    uint32_t idx;        /* 캔버스 인덱스 */
    uint16_t x, y;       /* 좌표 */
    uint8_t  B;          /* 셀 타입 (DICT/ASSOC/SEQ) */
    uint8_t  G;          /* 에너지 (활성 강도) */
    uint8_t  R;          /* 데이터 (토큰) */
    uint8_t  depth;      /* 전파 깊이: DICT=0, ASSOC=1, SEQ=2 */
    uint32_t tick;       /* 활성화 틱 순서 */
} SjActiveCell;

#define SJ_LENS_COLLECT_MAX 256

/* 프리셋 렌즈 ID */
typedef enum {
    SJ_LENS_ENERGY   = 0,  /* 가장 밝은 셀 우선 (확신) */
    SJ_LENS_RECENT   = 1,  /* 최근 학습 우선 (신선함) */
    SJ_LENS_FAST     = 2,  /* 먼저 활성화된 우선 (직관) */
    SJ_LENS_CREATIVE = 3,  /* 깊은 전파 우선 (연상 확장) */
    SJ_LENS_BALANCED = 4,  /* 균형 (기본값) */
    SJ_LENS_CUSTOM   = 5,  /* 사용자 정의 가중치 */
    SJ_LENS_COUNT    = 6
} SjLensPreset;

/* 프리셋 렌즈 가져오기 */
SjLens sj_lens_preset(SjLensPreset preset);

/* 활성 셀 수집 → 렌즈 점수 계산 → 정렬 → 상위 셀 반환 */
int sj_ai_pipe_collect_active(const SjAiPipeline *pipe,
                              SjActiveCell *out, int out_max);

/* 렌즈 기반 점수 계산 */
int32_t sj_lens_score(const SjLens *lens, const SjActiveCell *cell);

/*
 * 렌즈 기반 질의: 같은 입력 + 다른 렌즈 = 다른 응답 (결정론적).
 */
int sj_ai_pipe_query_lens(SjAiPipeline *pipe,
                          const uint8_t *input, uint32_t input_len,
                          const SjLens *lens,
                          uint8_t *out_buf, uint32_t out_max,
                          uint8_t *confidence);

/* ════════════════════════════════════════════════════
 * API — 브랜치 앙상블 (결정론적 멀티버스)
 * ════════════════════════════════════════════════════
 *
 * 같은 질문을 N개 렌즈로 동시 예측.
 * 각 브랜치 결과 비교 → 가장 강한 응답 채택.
 * 전부 결정론적. N=1이면 기존과 동일.
 */
#define SJ_BRANCH_MAX 6

typedef struct {
    uint8_t  answer[64];    /* 예측 결과 */
    int      answer_len;    /* 결과 길이 */
    uint8_t  confidence;    /* 활성 강도 */
    int32_t  total_score;   /* 렌즈 점수 합계 */
    SjLensPreset lens_used; /* 사용된 렌즈 */
} SjBranchResult;

/*
 * N개 렌즈로 동시 질의 → 결과 배열 반환.
 * best_idx: 최고 점수 브랜치 인덱스 (NULL 가능).
 * 반환: 실행된 브랜치 수.
 */
int sj_ai_pipe_query_branched(SjAiPipeline *pipe,
                              const uint8_t *input, uint32_t input_len,
                              const SjLensPreset *lenses, int n_branches,
                              SjBranchResult *results,
                              int *best_idx);

/* ════════════════════════════════════════════════════
 * API — 진단
 * ════════════════════════════════════════════════════ */

/* 통계 출력 */
int  sj_ai_pipe_stats_str(const SjAiPipeline *pipe,
                          char *buf, int buf_size);

/* 활성 셀 수 (G>0) */
uint32_t sj_ai_pipe_active_count(const SjAiPipeline *pipe);

/* 활성 셀 덤프 (디버그용) */
int  sj_ai_pipe_dump_active(const SjAiPipeline *pipe,
                            char *buf, int buf_size);

#ifdef __cplusplus
}
#endif

#endif /* SJ_AI_PIPELINE_H */
