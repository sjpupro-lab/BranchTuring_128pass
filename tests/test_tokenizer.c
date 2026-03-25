/*
 * test_tokenizer.c — 토크나이저 + 단어 n-gram + 파이프라인 통합 테스트
 *
 * W1~W8:   토크나이저 기본
 * W9~W12:  단어 n-gram
 * W13~W18: 파이프라인 통합 (바이트 + 단어 복합 예측)
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "../include/sj_tokenizer.h"
#include "../include/sj_ai_pipeline.h"

static int g_pass = 0, g_fail = 0;

#define ASSERT_EQ(a, b, msg) do { \
    if ((a) == (b)) g_pass++; \
    else { g_fail++; printf("  FAIL: %s (got %d, want %d)\n", msg, (int)(a), (int)(b)); } \
} while(0)
#define ASSERT_GT(a, b, msg) do { \
    if ((a) > (b)) g_pass++; \
    else { g_fail++; printf("  FAIL: %s (got %d, want >%d)\n", msg, (int)(a), (int)(b)); } \
} while(0)
#define ASSERT_TRUE(c, msg) do { \
    if (c) g_pass++; else { g_fail++; printf("  FAIL: %s\n", msg); } \
} while(0)
#define ASSERT_STREQ(a, b, msg) do { \
    if (strcmp((a),(b))==0) g_pass++; \
    else { g_fail++; printf("  FAIL: %s (got '%s', want '%s')\n", msg, (a), (b)); } \
} while(0)

/* ── W1: 토크나이저 초기화 ─────────────────────────── */
static void test_w1(void) {
    printf("W1: tokenizer init\n");
    SjTokenizer tok;
    sj_tok_init(&tok);
    ASSERT_EQ(tok.vocab_used, SJ_TOK_RESERVED, "reserved tokens = 3");
    ASSERT_STREQ(sj_tok_decode(&tok, SJ_TOK_SPACE), " ", "space token");
}

/* ── W2: 단어 등록 + 조회 ──────────────────────────── */
static void test_w2(void) {
    printf("W2: encode/decode\n");
    SjTokenizer tok;
    sj_tok_init(&tok);

    uint16_t id1 = sj_tok_encode(&tok, "hello", 5);
    uint16_t id2 = sj_tok_encode(&tok, "world", 5);
    uint16_t id3 = sj_tok_encode(&tok, "hello", 5); /* 재등록 = 빈도 증가 */

    ASSERT_EQ(id1, SJ_TOK_RESERVED, "first word id = 3");
    ASSERT_EQ(id2, SJ_TOK_RESERVED + 1, "second word id = 4");
    ASSERT_EQ(id3, id1, "duplicate returns same id");
    ASSERT_EQ(tok.vocab[id1].freq, 2, "hello freq = 2");
    ASSERT_STREQ(sj_tok_decode(&tok, id1), "hello", "decode hello");
    ASSERT_STREQ(sj_tok_decode(&tok, id2), "world", "decode world");
}

/* ── W3: 텍스트 토큰화 ────────────────────────────── */
static void test_w3(void) {
    printf("W3: tokenize text\n");
    SjTokenizer tok;
    sj_tok_init(&tok);

    uint16_t ids[32];
    int n = sj_tok_tokenize(&tok, (const uint8_t *)"hello world", 11, ids, 32);

    /* "hello" + " " + "world" = 3 토큰 */
    ASSERT_EQ(n, 3, "3 tokens");
    ASSERT_STREQ(sj_tok_decode(&tok, ids[0]), "hello", "token 0 = hello");
    ASSERT_EQ(ids[1], SJ_TOK_SPACE, "token 1 = SPACE");
    ASSERT_STREQ(sj_tok_decode(&tok, ids[2]), "world", "token 2 = world");
}

/* ── W4: 구두점 토큰화 ────────────────────────────── */
static void test_w4(void) {
    printf("W4: punctuation\n");
    SjTokenizer tok;
    sj_tok_init(&tok);

    uint16_t ids[32];
    int n = sj_tok_tokenize(&tok, (const uint8_t *)"hi, bye!", 8, ids, 32);

    /* "hi" + "," + " " + "bye" + "!" = 5 */
    ASSERT_EQ(n, 5, "5 tokens with punctuation");
    ASSERT_STREQ(sj_tok_decode(&tok, ids[0]), "hi", "hi");
    ASSERT_STREQ(sj_tok_decode(&tok, ids[1]), ",", "comma");
    ASSERT_EQ(ids[2], SJ_TOK_SPACE, "space");
    ASSERT_STREQ(sj_tok_decode(&tok, ids[3]), "bye", "bye");
    ASSERT_STREQ(sj_tok_decode(&tok, ids[4]), "!", "exclaim");
}

/* ── W5: 디토큰화 (복원) ──────────────────────────── */
static void test_w5(void) {
    printf("W5: detokenize\n");
    SjTokenizer tok;
    sj_tok_init(&tok);

    uint16_t ids[32];
    int n = sj_tok_tokenize(&tok, (const uint8_t *)"hello world", 11, ids, 32);

    char restored[64];
    int rlen = sj_tok_detokenize(&tok, ids, n, restored, 64);
    ASSERT_STREQ(restored, "hello world", "restored = original");
    ASSERT_EQ(rlen, 11, "restored length = 11");
}

/* ── W6: 빈도 누적 ────────────────────────────────── */
static void test_w6(void) {
    printf("W6: frequency accumulation\n");
    SjTokenizer tok;
    sj_tok_init(&tok);

    uint16_t ids[64];
    for (int i = 0; i < 10; i++)
        sj_tok_tokenize(&tok, (const uint8_t *)"hello world ", 12, ids, 64);

    uint16_t hello_id = sj_tok_lookup(&tok, "hello", 5);
    ASSERT_GT(hello_id, 0, "hello registered");
    ASSERT_EQ(tok.vocab[hello_id].freq, 10, "hello freq = 10");
}

/* ── W7: 대량 어휘 ────────────────────────────────── */
static void test_w7(void) {
    printf("W7: large vocabulary\n");
    SjTokenizer tok;
    sj_tok_init(&tok);

    char word[8];
    for (int i = 0; i < 500; i++) {
        int len = snprintf(word, 8, "w%d", i);
        sj_tok_encode(&tok, word, (uint8_t)len);
    }
    ASSERT_EQ(tok.vocab_used, 500 + SJ_TOK_RESERVED, "503 vocab entries");

    /* 랜덤 조회 */
    uint16_t id = sj_tok_lookup(&tok, "w42", 3);
    ASSERT_GT(id, 0, "w42 found");
    ASSERT_STREQ(sj_tok_decode(&tok, id), "w42", "decode w42");
}

/* ── W8: 통계 출력 ────────────────────────────────── */
static void test_w8(void) {
    printf("W8: stats\n");
    SjTokenizer tok;
    sj_tok_init(&tok);

    uint16_t ids[64];
    for (int i = 0; i < 20; i++)
        sj_tok_tokenize(&tok, (const uint8_t *)"hello world foo ", 16, ids, 64);

    char buf[256];
    sj_tok_stats_str(&tok, buf, 256);
    ASSERT_TRUE(strstr(buf, "hello") != NULL, "stats mentions hello");
    printf("  %s", buf);
}

/* ── W9: 단어 n-gram 기본 ─────────────────────────── */
static void test_w9(void) {
    printf("W9: word n-gram basic\n");
    SjWordNgramTable *wng = calloc(1, sizeof(SjWordNgramTable));
    sj_wng_init(wng);

    /* "hello" → "world" 패턴 등록 */
    uint16_t ctx[] = { 10 }; /* hello=10 */
    sj_wng_update(wng, ctx, 1, 20); /* world=20 */
    sj_wng_update(wng, ctx, 1, 20);
    sj_wng_update(wng, ctx, 1, 20);

    uint32_t freq;
    uint16_t pred = sj_wng_predict(wng, ctx, 1, 2, &freq);
    ASSERT_EQ(pred, 20, "hello -> world");
    ASSERT_EQ(freq, 3, "freq = 3");

    free(wng);
}

/* ── W10: 단어 n-gram 긴 문맥 ─────────────────────── */
static void test_w10(void) {
    printf("W10: word n-gram long context\n");
    SjWordNgramTable *wng = calloc(1, sizeof(SjWordNgramTable));
    sj_wng_init(wng);

    /* "I love you" → "too" */
    uint16_t ctx3[] = { 5, 6, 7 }; /* I=5, love=6, you=7 */
    for (int i = 0; i < 10; i++)
        sj_wng_update(wng, ctx3, 3, 8); /* too=8 */

    /* "you" → "too"도 등록 (1-gram) */
    uint16_t ctx1[] = { 7 };
    for (int i = 0; i < 5; i++)
        sj_wng_update(wng, ctx1, 1, 8);

    /* 3-gram 매칭이 우선 */
    uint32_t freq;
    uint16_t pred = sj_wng_predict(wng, ctx3, 3, 2, &freq);
    ASSERT_EQ(pred, 8, "I love you -> too (3-gram)");
    ASSERT_EQ(freq, 10, "3-gram freq = 10");

    free(wng);
}

/* ── W11: 단어 윈도우 ─────────────────────────────── */
static void test_w11(void) {
    printf("W11: word window\n");
    SjWordWindow w;
    sj_wwin_init(&w);

    sj_wwin_push(&w, 10);
    sj_wwin_push(&w, 20);
    sj_wwin_push(&w, 30);

    uint16_t out[6];
    uint8_t n = sj_wwin_get(&w, out, 6);
    ASSERT_EQ(n, 3, "window has 3 items");
    ASSERT_EQ(out[0], 10, "first = 10");
    ASSERT_EQ(out[1], 20, "second = 20");
    ASSERT_EQ(out[2], 30, "third = 30");
}

/* ── W12: 실제 텍스트 → 단어 n-gram → 예측 ─────── */
static void test_w12(void) {
    printf("W12: text -> word n-gram -> predict\n");
    SjTokenizer tok;
    sj_tok_init(&tok);
    SjWordNgramTable *wng = calloc(1, sizeof(SjWordNgramTable));
    sj_wng_init(wng);

    /* 학습: 반복 텍스트 */
    const char *text = "the cat sat on the mat ";
    uint32_t tlen = (uint32_t)strlen(text);

    for (int rep = 0; rep < 50; rep++) {
        uint16_t ids[64];
        int n = sj_tok_tokenize(&tok, (const uint8_t *)text, tlen, ids, 64);

        /* 단어 n-gram 업데이트 (공백 토큰 제외, 단어만) */
        SjWordWindow win;
        sj_wwin_init(&win);
        for (int i = 0; i < n; i++) {
            if (ids[i] == SJ_TOK_SPACE || ids[i] == SJ_TOK_NEWLINE) continue;
            uint16_t ctx[SJ_WNGRAM_MAX_N];
            uint8_t ctx_len = sj_wwin_get(&win, ctx, 4);
            if (ctx_len > 0)
                for (uint8_t k = 1; k <= ctx_len; k++)
                    sj_wng_update(wng, ctx + (ctx_len - k), k, ids[i]);
            sj_wwin_push(&win, ids[i]);
        }
    }

    /* 예측: "the cat" → ? */
    uint16_t the_id = sj_tok_lookup(&tok, "the", 3);
    uint16_t cat_id = sj_tok_lookup(&tok, "cat", 3);
    ASSERT_GT(the_id, 0, "the registered");
    ASSERT_GT(cat_id, 0, "cat registered");

    uint16_t ctx2[] = { the_id, cat_id };
    uint32_t freq;
    uint16_t pred = sj_wng_predict(wng, ctx2, 2, 2, &freq);
    ASSERT_GT(pred, 0, "prediction exists");

    const char *pred_word = sj_tok_decode(&tok, pred);
    printf("  'the cat' -> '%s' (freq=%u)\n", pred_word, freq);
    ASSERT_STREQ(pred_word, "sat", "the cat -> sat");

    /* "sat on" → "the" */
    uint16_t sat_id = sj_tok_lookup(&tok, "sat", 3);
    uint16_t on_id = sj_tok_lookup(&tok, "on", 2);
    uint16_t ctx_so[] = { sat_id, on_id };
    pred = sj_wng_predict(wng, ctx_so, 2, 2, &freq);
    pred_word = sj_tok_decode(&tok, pred);
    printf("  'sat on' -> '%s' (freq=%u)\n", pred_word, freq);
    ASSERT_STREQ(pred_word, "the", "sat on -> the");

    /* 전체 체인: the → cat → sat → on → the → mat */
    printf("  Chain: ");
    SjWordWindow chain;
    sj_wwin_init(&chain);
    sj_wwin_push(&chain, the_id);
    printf("'the'");
    for (int step = 0; step < 6; step++) {
        uint16_t cctx[SJ_WNGRAM_MAX_N];
        uint8_t clen = sj_wwin_get(&chain, cctx, 4);
        uint16_t next = sj_wng_predict(wng, cctx, clen, 2, NULL);
        if (next == SJ_TOK_UNKNOWN) { printf(" -> (end)"); break; }
        printf(" -> '%s'", sj_tok_decode(&tok, next));
        sj_wwin_push(&chain, next);
    }
    printf("\n");

    /* 통계 */
    char stats[256];
    sj_tok_stats_str(&tok, stats, 256);
    printf("  %s", stats);
    sj_wng_stats_str(wng, stats, 256);
    printf("  %s", stats);

    free(wng);
}

/* ── W13~W18: 파이프라인 통합 테스트는 별도 세션에서 진행 ── */

/* ── W13: 다중 문장 학습 + 예측 ────────────────────── */
static Cell      g_cells[CANVAS_W * CANVAS_H];
static GateState g_gates[TILE_COUNT];
static uint8_t   g_active_set[TILE_COUNT];

static EngineContext make_ctx(void) {
    memset(g_cells, 0, sizeof(g_cells));
    memset(g_gates, 0, sizeof(g_gates));
    memset(g_active_set, 0, sizeof(g_active_set));
    for (int i = 0; i < TILE_COUNT; i++) g_active_set[i] = 1;
    EngineContext ctx;
    engctx_init(&ctx, g_cells, CANVAS_W * CANVAS_H,
                g_gates, g_active_set, NULL);
    return ctx;
}

static void test_w13(void) {
    printf("W13: multi-sentence word prediction\n");
    SjTokenizer tok;
    sj_tok_init(&tok);
    SjWordNgramTable *wng = calloc(1, sizeof(SjWordNgramTable));
    sj_wng_init(wng);

    /* 여러 문장 학습 */
    const char *corpus[] = {
        "I like coffee ",
        "I like coffee ",
        "I like tea ",
        "I hate bugs ",
        "you like coffee ",
    };
    for (int rep = 0; rep < 50; rep++) {
        for (int s = 0; s < 5; s++) {
            uint16_t ids[32];
            int n = sj_tok_tokenize(&tok, (const uint8_t *)corpus[s],
                                    (uint32_t)strlen(corpus[s]), ids, 32);
            SjWordWindow win;
            sj_wwin_init(&win);
            for (int i = 0; i < n; i++) {
                if (ids[i] == SJ_TOK_SPACE) continue;
                uint16_t ctx[SJ_WNGRAM_MAX_N];
                uint8_t clen = sj_wwin_get(&win, ctx, 4);
                if (clen > 0)
                    for (uint8_t k = 1; k <= clen; k++)
                        sj_wng_update(wng, ctx + (clen - k), k, ids[i]);
                sj_wwin_push(&win, ids[i]);
            }
        }
    }

    /* "I like" → "coffee" (3번) or "tea" (1번) → coffee 우세 */
    uint16_t i_id = sj_tok_lookup(&tok, "I", 1);
    uint16_t like_id = sj_tok_lookup(&tok, "like", 4);

    uint16_t ctx[] = { i_id, like_id };
    uint32_t freq;
    uint16_t pred = sj_wng_predict(wng, ctx, 2, 2, &freq);
    printf("  'I like' -> '%s' (freq=%u)\n", sj_tok_decode(&tok, pred), freq);
    ASSERT_STREQ(sj_tok_decode(&tok, pred), "coffee", "I like -> coffee (most frequent)");

    /* "I" → "like" (3문장) vs "hate" (1문장) → like 우세 */
    uint16_t ctx_i[] = { i_id };
    pred = sj_wng_predict(wng, ctx_i, 1, 2, &freq);
    printf("  'I' -> '%s' (freq=%u)\n", sj_tok_decode(&tok, pred), freq);
    ASSERT_STREQ(sj_tok_decode(&tok, pred), "like", "I -> like");

    free(wng);
}

/* ── W14: 바이트 + 단어 복합 파이프라인 ────────────── */
static void test_w14(void) {
    printf("W14: byte + word combined pipeline\n");
    EngineContext ctx = make_ctx();
    SjAiPipeline pipe;
    SjPipeConfig cfg = {
        .min_freq = 3, .assoc_threshold = 3, .seq_threshold = 3,
        .max_dict_entries = 256, .max_assoc_entries = 128,
        .max_seq_entries = 128, .predict_length = 20, .ngram_depth = 6
    };
    sj_ai_pipe_init(&pipe, &ctx, &cfg);

    SjTokenizer tok;
    sj_tok_init(&tok);
    SjWordNgramTable *wng = calloc(1, sizeof(SjWordNgramTable));
    sj_wng_init(wng);

    /* 동시 학습: 바이트 레벨 + 단어 레벨 */
    const char *text = "hello world hello world hello world ";
    uint32_t tlen = (uint32_t)strlen(text);

    for (int rep = 0; rep < 50; rep++) {
        /* 바이트 레벨 */
        sj_ai_pipe_learn_text(&pipe, text, tlen);

        /* 단어 레벨 */
        uint16_t ids[64];
        int n = sj_tok_tokenize(&tok, (const uint8_t *)text, tlen, ids, 64);
        SjWordWindow win;
        sj_wwin_init(&win);
        for (int i = 0; i < n; i++) {
            if (ids[i] == SJ_TOK_SPACE) continue;
            uint16_t wctx[SJ_WNGRAM_MAX_N];
            uint8_t clen = sj_wwin_get(&win, wctx, 4);
            if (clen > 0)
                for (uint8_t k = 1; k <= clen; k++)
                    sj_wng_update(wng, wctx + (clen - k), k, ids[i]);
            sj_wwin_push(&win, ids[i]);
        }
    }
    sj_ai_pipe_build(&pipe);

    /* 바이트 레벨: "hel" → "lo world..." */
    char byte_answer[64];
    uint8_t conf;
    int blen = sj_ai_pipe_query_text(&pipe, "hel", 3, byte_answer, 64, &conf);
    printf("  Byte:  'hel' -> '%s' (len=%d)\n", byte_answer, blen);
    ASSERT_GT(blen, 3, "byte prediction > 3 chars");

    /* 단어 레벨: "hello" → "world" */
    uint16_t hello_id = sj_tok_lookup(&tok, "hello", 5);
    uint16_t wctx[] = { hello_id };
    uint32_t wfreq;
    uint16_t wpred = sj_wng_predict(wng, wctx, 1, 2, &wfreq);
    printf("  Word:  'hello' -> '%s' (freq=%u)\n",
           sj_tok_decode(&tok, wpred), wfreq);
    ASSERT_STREQ(sj_tok_decode(&tok, wpred), "world", "hello -> world");

    sj_ai_pipe_free(&pipe);
    free(wng);
}

int main(void) {
    printf("=== SJ Tokenizer + Word N-gram Tests ===\n\n");

    test_w1();
    test_w2();
    test_w3();
    test_w4();
    test_w5();
    test_w6();
    test_w7();
    test_w8();
    test_w9();
    test_w10();
    test_w11();
    test_w12();
    test_w13();
    test_w14();

    printf("\n=== Results: PASS %d / FAIL %d ===\n",
           g_pass, g_fail);
    return g_fail > 0 ? 1 : 0;
}
