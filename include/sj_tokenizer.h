#pragma once
/*
 * sj_tokenizer.h — 바이트 → 단어 → 토큰 ID 변환기
 *
 * ================================================================
 * 3단계 패턴 인식
 * ================================================================
 *
 *   Level 0: 바이트 (현재) — 'h','e','l','l','o'
 *   Level 1: 단어           — "hello", "world"
 *   Level 2: 토큰 ID        — hello=42, world=17
 *
 *   단어 단위 n-gram이면 "hello" → "world" 가 1-gram.
 *   바이트 n-gram으로는 depth=5 필요했던 것이 depth=1로 해결.
 *
 * ================================================================
 * 원칙
 * ================================================================
 *
 *   1. DK-2: 정수 전용. float 없음.
 *   2. 캔버스 네이티브: 토큰 사전도 캔버스 셀에 저장 가능.
 *   3. 점진적: 새 단어 등장 → 자동 등록.
 *   4. 결정론: 같은 입력 → 같은 토큰 시퀀스.
 */

#ifndef SJ_TOKENIZER_H
#define SJ_TOKENIZER_H

#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── 상수 ──────────────────────────────────────────── */
#define SJ_TOK_MAX_WORD_LEN   32    /* 단어 최대 길이 */
#define SJ_TOK_VOCAB_SIZE     4096  /* 어휘 사전 크기 */
#define SJ_TOK_HASH_BUCKETS   8192  /* 해시 버킷 수 */
#define SJ_TOK_UNKNOWN        0     /* 미등록 토큰 ID */
#define SJ_TOK_SPACE          1     /* 공백 토큰 ID */
#define SJ_TOK_NEWLINE        2     /* 줄바꿈 토큰 ID */
#define SJ_TOK_RESERVED       3     /* 예약 토큰 수 (0,1,2) */

/* ── 어휘 엔트리 ───────────────────────────────────── */
typedef struct {
    char     word[SJ_TOK_MAX_WORD_LEN]; /* 단어 문자열 */
    uint16_t id;                        /* 토큰 ID (3~4095) */
    uint32_t freq;                      /* 출현 빈도 */
    uint8_t  len;                       /* 단어 길이 */
    int32_t  hash_chain;                /* 해시 체인 다음 인덱스 */
} SjVocabEntry;

/* ── 토크나이저 ────────────────────────────────────── */
typedef struct {
    SjVocabEntry vocab[SJ_TOK_VOCAB_SIZE];    /* 어휘 사전 */
    int32_t      hash[SJ_TOK_HASH_BUCKETS];   /* 해시 → vocab 인덱스 */
    uint16_t     vocab_used;                   /* 사용 중인 어휘 수 */
    uint32_t     total_tokens;                 /* 총 토큰 수 */

    /* 현재 단어 버퍼 (바이트 축적 중) */
    char         word_buf[SJ_TOK_MAX_WORD_LEN];
    uint8_t      word_len;
} SjTokenizer;

/* ── 단어 단위 n-gram ──────────────────────────────── */
#define SJ_WNGRAM_MAX_N      6      /* 최대 단어 문맥 길이 */
#define SJ_WNGRAM_BUCKETS    8192
#define SJ_WNGRAM_POOL_SIZE  32768

typedef struct {
    uint16_t ctx[SJ_WNGRAM_MAX_N];  /* 문맥 토큰 ID 시퀀스 */
    uint8_t  ctx_len;                /* 문맥 길이 */
    uint16_t next_token;             /* 다음 토큰 ID */
    uint32_t freq;                   /* 빈도 */
    int32_t  chain;                  /* 해시 체인 */
} SjWordNgramEntry;

typedef struct {
    SjWordNgramEntry pool[SJ_WNGRAM_POOL_SIZE];
    int32_t          buckets[SJ_WNGRAM_BUCKETS];
    uint32_t         pool_used;
    uint32_t         total_updates;
} SjWordNgramTable;

/* ── 단어 문맥 윈도우 ──────────────────────────────── */
typedef struct {
    uint16_t buf[SJ_WNGRAM_MAX_N];
    uint8_t  len;
    uint8_t  pos;
} SjWordWindow;

/* ════════════════════════════════════════════════════
 * API — 토크나이저
 * ════════════════════════════════════════════════════ */

void     sj_tok_init(SjTokenizer *tok);
void     sj_tok_reset(SjTokenizer *tok);

/* 단어 → 토큰 ID (없으면 자동 등록) */
uint16_t sj_tok_encode(SjTokenizer *tok, const char *word, uint8_t len);

/* 토큰 ID → 단어 문자열 */
const char* sj_tok_decode(const SjTokenizer *tok, uint16_t id);

/* 단어 조회 (등록 안 함) */
uint16_t sj_tok_lookup(const SjTokenizer *tok, const char *word, uint8_t len);

/*
 * 바이트 스트림 → 토큰 ID 시퀀스 변환.
 *
 * 구분자: 공백, 탭, 줄바꿈, 구두점 등.
 * 연속된 영문자/숫자 = 1 단어.
 * 구분자 자체도 토큰으로 발행 (SPACE, NEWLINE 등).
 *
 * out_ids:  토큰 ID 출력 배열
 * out_max:  최대 출력 수
 * 반환: 출력된 토큰 수
 */
int sj_tok_tokenize(SjTokenizer *tok,
                    const uint8_t *data, uint32_t len,
                    uint16_t *out_ids, uint32_t out_max);

/*
 * 토큰 ID 시퀀스 → 텍스트 복원
 */
int sj_tok_detokenize(const SjTokenizer *tok,
                      const uint16_t *ids, uint32_t id_count,
                      char *out_buf, uint32_t out_max);

/* ════════════════════════════════════════════════════
 * API — 단어 단위 n-gram
 * ════════════════════════════════════════════════════ */

void     sj_wng_init(SjWordNgramTable *wng);

/* 문맥 토큰 시퀀스 + 다음 토큰 기록 */
void     sj_wng_update(SjWordNgramTable *wng,
                       const uint16_t *ctx, uint8_t ctx_len,
                       uint16_t next_token);

/* 문맥에서 다음 토큰 예측 (가장 긴 매칭 폴백) */
uint16_t sj_wng_predict(const SjWordNgramTable *wng,
                        const uint16_t *ctx, uint8_t ctx_len,
                        uint32_t min_freq, uint32_t *out_freq);

/* 윈도우 */
void     sj_wwin_init(SjWordWindow *w);
void     sj_wwin_push(SjWordWindow *w, uint16_t token);
uint8_t  sj_wwin_get(const SjWordWindow *w, uint16_t *out, uint8_t max);

/* ════════════════════════════════════════════════════
 * API — 통계
 * ════════════════════════════════════════════════════ */

int sj_tok_stats_str(const SjTokenizer *tok, char *buf, int buf_size);
int sj_wng_stats_str(const SjWordNgramTable *wng, char *buf, int buf_size);

#ifdef __cplusplus
}
#endif

#endif /* SJ_TOKENIZER_H */
