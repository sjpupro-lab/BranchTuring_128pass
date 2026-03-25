/*
 * test_ai_pipeline.c — AI 파이프라인 End-to-End 테스트
 *
 * P1: 초기화/해제
 * P2: 단일 바이트 학습 → 빈도 확인
 * P3: 텍스트 학습 → 바이그램 확인
 * P4: build → DICT 셀 생성 확인
 * P5: build → ASSOC 셀 생성 확인
 * P6: build → SEQ 셀 생성 확인
 * P7: 질문 → 활성화 확인 (G>0)
 * P8: 질문 → 시퀀스 예측
 * P9: 리셋 후 재학습
 * P10: 통계 출력
 * P11: 활성 셀 카운트
 * P12: 큰 데이터 학습 (반복 패턴)
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "../include/sj_ai_pipeline.h"

/* ── 테스트 인프라 ─────────────────────────────────── */
static int g_pass = 0, g_fail = 0;

#define ASSERT_EQ(a, b, msg) do { \
    if ((a) == (b)) { g_pass++; } \
    else { g_fail++; printf("  FAIL: %s (got %d, want %d)\n", msg, (int)(a), (int)(b)); } \
} while(0)

#define ASSERT_GT(a, b, msg) do { \
    if ((a) > (b)) { g_pass++; } \
    else { g_fail++; printf("  FAIL: %s (got %d, want >%d)\n", msg, (int)(a), (int)(b)); } \
} while(0)

#define ASSERT_GE(a, b, msg) do { \
    if ((a) >= (b)) { g_pass++; } \
    else { g_fail++; printf("  FAIL: %s (got %d, want >=%d)\n", msg, (int)(a), (int)(b)); } \
} while(0)

#define ASSERT_TRUE(cond, msg) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; printf("  FAIL: %s\n", msg); } \
} while(0)

/* ── 공유 캔버스 ───────────────────────────────────── */
static Cell      g_cells[CANVAS_W * CANVAS_H];
static GateState g_gates[TILE_COUNT];
static uint8_t   g_active[TILE_COUNT];

static EngineContext make_ctx(void) {
    memset(g_cells,  0, sizeof(g_cells));
    memset(g_gates,  0, sizeof(g_gates));
    memset(g_active, 0, sizeof(g_active));

    /* AI 영역의 게이트 열기 */
    for (int i = 0; i < TILE_COUNT; i++) {
        g_active[i] = 1;
    }

    EngineContext ctx;
    engctx_init(&ctx, g_cells, CANVAS_W * CANVAS_H,
                g_gates, g_active, NULL);
    return ctx;
}

/* ── P1: 초기화/해제 ──────────────────────────────── */
static void test_p1_init_free(void) {
    printf("P1: init/free\n");
    EngineContext ctx = make_ctx();
    SjAiPipeline pipe;

    int rc = sj_ai_pipe_init(&pipe, &ctx, NULL);
    ASSERT_EQ(rc, 0, "init returns 0");
    ASSERT_EQ(pipe.state, SJ_PIPE_LEARNING, "state = LEARNING after init");

    sj_ai_pipe_free(&pipe);
    ASSERT_EQ(pipe.state, SJ_PIPE_EMPTY, "state = EMPTY after free");
}

/* ── P2: 단일 바이트 학습 ─────────────────────────── */
static void test_p2_learn_byte(void) {
    printf("P2: learn byte frequency\n");
    EngineContext ctx = make_ctx();
    SjAiPipeline pipe;
    sj_ai_pipe_init(&pipe, &ctx, NULL);

    uint8_t data[] = { 'a', 'b', 'a', 'c', 'a', 'b' };
    int rc = sj_ai_pipe_learn(&pipe, data, 6);
    ASSERT_EQ(rc, 0, "learn returns 0");
    ASSERT_EQ(pipe.byte_freq['a'], 3, "freq[a] = 3");
    ASSERT_EQ(pipe.byte_freq['b'], 2, "freq[b] = 2");
    ASSERT_EQ(pipe.byte_freq['c'], 1, "freq[c] = 1");
    ASSERT_EQ(pipe.stats.total_bytes_fed, 6, "total_bytes = 6");
    ASSERT_EQ(pipe.stats.unique_tokens, 3, "unique = 3");

    sj_ai_pipe_free(&pipe);
}

/* ── P3: 텍스트 학습 + 바이그램 ───────────────────── */
static void test_p3_learn_bigram(void) {
    printf("P3: learn text + bigram\n");
    EngineContext ctx = make_ctx();
    SjAiPipeline pipe;
    sj_ai_pipe_init(&pipe, &ctx, NULL);

    /* "abab" → bigram[a][b]=2, bigram[b][a]=1 */
    sj_ai_pipe_learn_text(&pipe, "abab", 4);
    ASSERT_EQ(pipe.bigram.freq['a']['b'], 2, "bigram[a][b] = 2");
    ASSERT_EQ(pipe.bigram.freq['b']['a'], 1, "bigram[b][a] = 1");
    ASSERT_EQ(pipe.bigram.total, 3, "bigram total = 3");

    sj_ai_pipe_free(&pipe);
}

/* ── P4: build → DICT 셀 ─────────────────────────── */
static void test_p4_build_dict(void) {
    printf("P4: build DICT cells\n");
    EngineContext ctx = make_ctx();
    SjAiPipeline pipe;
    sj_ai_pipe_init(&pipe, &ctx, NULL);

    /* 'a' 3번, 'b' 2번 → min_freq=2이므로 둘 다 DICT 생성 */
    sj_ai_pipe_learn_text(&pipe, "aabba", 5);
    uint32_t created = sj_ai_pipe_build(&pipe);

    ASSERT_GT(created, 0, "created > 0");
    ASSERT_GE(pipe.stats.dict_cells_created, 2, "dict >= 2 (a,b)");

    /* DICT 셀 확인: cells[dict_idx].B == CC_AI_DICT */
    uint32_t idx_a = cc_ai_dict_idx('a', 0);
    ASSERT_EQ(g_cells[idx_a].B, CC_AI_DICT, "cell[a].B = DICT");
    ASSERT_EQ(g_cells[idx_a].R, 'a', "cell[a].R = 'a'");

    ASSERT_EQ(pipe.state, SJ_PIPE_BUILT, "state = BUILT");

    sj_ai_pipe_free(&pipe);
}

/* ── P5: build → ASSOC 셀 ────────────────────────── */
static void test_p5_build_assoc(void) {
    printf("P5: build ASSOC cells\n");
    EngineContext ctx = make_ctx();
    SjAiPipeline pipe;
    SjPipeConfig cfg = {
        .min_freq = 2, .assoc_threshold = 2, .seq_threshold = 2,
        .max_dict_entries = 256, .max_assoc_entries = 128,
        .max_seq_entries = 128, .predict_length = 16
    };
    sj_ai_pipe_init(&pipe, &ctx, &cfg);

    /* "ababab" → bigram[a][b]=3, bigram[b][a]=2 */
    sj_ai_pipe_learn_text(&pipe, "ababab", 6);
    sj_ai_pipe_build(&pipe);

    ASSERT_GT(pipe.stats.assoc_cells_created, 0, "assoc > 0");

    /* ASSOC 셀 확인 */
    uint32_t idx_a1 = cc_ai_dict_idx('a', 1);
    ASSERT_EQ(g_cells[idx_a1].B, CC_AI_ASSOC, "cell[a,1].B = ASSOC");

    sj_ai_pipe_free(&pipe);
}

/* ── P6: build → SEQ 셀 ──────────────────────────── */
static void test_p6_build_seq(void) {
    printf("P6: build SEQ cells\n");
    EngineContext ctx = make_ctx();
    SjAiPipeline pipe;
    SjPipeConfig cfg = {
        .min_freq = 2, .assoc_threshold = 2, .seq_threshold = 2,
        .max_dict_entries = 256, .max_assoc_entries = 128,
        .max_seq_entries = 128, .predict_length = 16
    };
    sj_ai_pipe_init(&pipe, &ctx, &cfg);

    sj_ai_pipe_learn_text(&pipe, "ababab", 6);
    sj_ai_pipe_build(&pipe);

    ASSERT_GT(pipe.stats.seq_cells_created, 0, "seq > 0");

    /* SEQ 셀 확인 */
    uint32_t idx_a2 = cc_ai_dict_idx('a', 2);
    ASSERT_EQ(g_cells[idx_a2].B, CC_AI_SEQ, "cell[a,2].B = SEQ");

    sj_ai_pipe_free(&pipe);
}

/* ── P7: 질문 → 활성화 ──────────────────────────── */
static void test_p7_query_activation(void) {
    printf("P7: query activates cells\n");
    EngineContext ctx = make_ctx();
    SjAiPipeline pipe;
    SjPipeConfig cfg = {
        .min_freq = 2, .assoc_threshold = 2, .seq_threshold = 2,
        .max_dict_entries = 256, .max_assoc_entries = 128,
        .max_seq_entries = 128, .predict_length = 16
    };
    sj_ai_pipe_init(&pipe, &ctx, &cfg);

    sj_ai_pipe_learn_text(&pipe, "hello hello hello", 17);
    sj_ai_pipe_build(&pipe);

    /* 질문 전: 활성 셀 = 0 (build 후 G는 0) */
    /* 질문: "hel" 입력 */
    uint8_t answer[64];
    uint8_t conf = 0;
    sj_ai_pipe_query(&pipe, (const uint8_t *)"hel", 3,
                     answer, sizeof(answer), &conf);

    /* 활성 셀이 존재해야 함 */
    uint32_t active = sj_ai_pipe_active_count(&pipe);
    ASSERT_GT(active, 0, "active cells > 0 after query");

    sj_ai_pipe_free(&pipe);
}

/* ── P8: 시퀀스 예측 ─────────────────────────────── */
static void test_p8_predict_sequence(void) {
    printf("P8: sequence prediction\n");
    EngineContext ctx = make_ctx();
    SjAiPipeline pipe;
    SjPipeConfig cfg = {
        .min_freq = 2, .assoc_threshold = 2, .seq_threshold = 2,
        .max_dict_entries = 256, .max_assoc_entries = 128,
        .max_seq_entries = 128, .predict_length = 8
    };
    sj_ai_pipe_init(&pipe, &ctx, &cfg);

    /* 반복 패턴: "abcabc" → a→b, b→c, c→a 예측 가능 */
    sj_ai_pipe_learn_text(&pipe, "abcabcabc", 9);
    sj_ai_pipe_build(&pipe);

    /* 'a' 다음 예측 */
    uint8_t next = sj_ai_pipe_predict_next(&pipe, 'a');
    ASSERT_EQ(next, 'b', "after 'a' predict 'b'");

    /* 'b' 다음 예측 */
    next = sj_ai_pipe_predict_next(&pipe, 'b');
    ASSERT_EQ(next, 'c', "after 'b' predict 'c'");

    /* 'c' 다음 예측 */
    next = sj_ai_pipe_predict_next(&pipe, 'c');
    ASSERT_EQ(next, 'a', "after 'c' predict 'a'");

    sj_ai_pipe_free(&pipe);
}

/* ── P9: 리셋 후 재학습 ──────────────────────────── */
static void test_p9_reset_relearn(void) {
    printf("P9: reset and relearn\n");
    EngineContext ctx = make_ctx();
    SjAiPipeline pipe;
    sj_ai_pipe_init(&pipe, &ctx, NULL);

    sj_ai_pipe_learn_text(&pipe, "aaa", 3);
    ASSERT_EQ(pipe.byte_freq['a'], 3, "freq[a]=3 before reset");

    sj_ai_pipe_reset(&pipe);
    ASSERT_EQ(pipe.byte_freq['a'], 0, "freq[a]=0 after reset");
    ASSERT_EQ(pipe.state, SJ_PIPE_LEARNING, "state = LEARNING after reset");

    sj_ai_pipe_learn_text(&pipe, "bb", 2);
    ASSERT_EQ(pipe.byte_freq['b'], 2, "freq[b]=2 after relearn");

    sj_ai_pipe_free(&pipe);
}

/* ── P10: 통계 출력 ──────────────────────────────── */
static void test_p10_stats(void) {
    printf("P10: stats output\n");
    EngineContext ctx = make_ctx();
    SjAiPipeline pipe;
    sj_ai_pipe_init(&pipe, &ctx, NULL);

    sj_ai_pipe_learn_text(&pipe, "test data", 9);
    sj_ai_pipe_build(&pipe);

    char buf[512];
    int len = sj_ai_pipe_stats_str(&pipe, buf, sizeof(buf));
    ASSERT_GT(len, 0, "stats string length > 0");
    ASSERT_TRUE(strstr(buf, "SJ-AI Pipeline") != NULL, "stats contains header");
    ASSERT_TRUE(strstr(buf, "BUILT") != NULL, "stats shows BUILT state");

    sj_ai_pipe_free(&pipe);
}

/* ── P11: 활성 셀 카운트 ─────────────────────────── */
static void test_p11_active_count(void) {
    printf("P11: active cell count\n");
    EngineContext ctx = make_ctx();
    SjAiPipeline pipe;
    sj_ai_pipe_init(&pipe, &ctx, NULL);

    uint32_t before = sj_ai_pipe_active_count(&pipe);
    ASSERT_EQ(before, 0, "active = 0 initially");

    sj_ai_pipe_learn_text(&pipe, "hello", 5);
    sj_ai_pipe_build(&pipe);

    /* feed로 활성화 */
    cc_ai_feed_text(&pipe.ai, "h", 1);
    uint32_t after = sj_ai_pipe_active_count(&pipe);
    ASSERT_GT(after, 0, "active > 0 after feeding 'h'");

    sj_ai_pipe_free(&pipe);
}

/* ── P12: 큰 데이터 반복 패턴 ────────────────────── */
static void test_p12_large_pattern(void) {
    printf("P12: large repeated pattern (n-gram)\n");
    EngineContext ctx = make_ctx();
    SjAiPipeline pipe;
    SjPipeConfig cfg = {
        .min_freq = 5, .assoc_threshold = 5, .seq_threshold = 5,
        .max_dict_entries = 256, .max_assoc_entries = 128,
        .max_seq_entries = 128, .predict_length = 16, .ngram_depth = 4
    };
    sj_ai_pipe_init(&pipe, &ctx, &cfg);

    const char *pattern = "hello world ";
    for (int i = 0; i < 100; i++)
        sj_ai_pipe_learn_text(&pipe, pattern, 12);

    uint32_t created = sj_ai_pipe_build(&pipe);
    ASSERT_GT(created, 10, "many cells created");

    /* n-gram 테이블에 엔트리가 있어야 함 */
    ASSERT_GT(pipe.stats.ngram_entries, 0, "ngram entries > 0");

    /* 'h' 다음 = 'e' */
    uint8_t next_h = sj_ai_pipe_predict_next(&pipe, 'h');
    ASSERT_EQ(next_h, 'e', "after 'h' predict 'e'");

    /* "hel" 문맥으로 예측 → 'l' (hello의 다음) */
    uint8_t pred = sj_ai_pipe_predict_with_context(
        &pipe, (const uint8_t *)"hel", 3);
    ASSERT_EQ(pred, 'l', "after 'hel' predict 'l' (not 'd')");

    /* 전체 질의: "hel" → "lo world ..." */
    char answer[64];
    uint8_t conf;
    int alen = sj_ai_pipe_query_text(&pipe, "hel", 3,
                                     answer, sizeof(answer), &conf);
    ASSERT_GT(alen, 0, "query returns prediction");
    ASSERT_EQ(answer[0], 'l', "first predicted char = 'l'");
    ASSERT_EQ(answer[1], 'o', "second predicted char = 'o'");

    printf("  Query 'hel' -> '%s' (conf=%u, len=%d, longest_match=%u)\n",
           answer, conf, alen, pipe.stats.longest_match);

    char stats[512];
    sj_ai_pipe_stats_str(&pipe, stats, sizeof(stats));
    printf("  %s\n", stats);

    sj_ai_pipe_free(&pipe);
}

/* ── P13: n-gram 깊이 비교 (depth=2 vs depth=6) ─── */
static void test_p13_ngram_depth_comparison(void) {
    printf("P13: ngram depth comparison\n");

    const char *data = "abcdefabcdefabcdef";
    uint32_t dlen = 18;

    /* depth=2: "ef" 다음 = ? (바이그램만) */
    EngineContext ctx2 = make_ctx();
    SjAiPipeline pipe2;
    SjPipeConfig cfg2 = {
        .min_freq = 2, .assoc_threshold = 2, .seq_threshold = 2,
        .max_dict_entries = 256, .max_assoc_entries = 128,
        .max_seq_entries = 128, .predict_length = 8, .ngram_depth = 2
    };
    sj_ai_pipe_init(&pipe2, &ctx2, &cfg2);
    sj_ai_pipe_learn_text(&pipe2, data, dlen);
    sj_ai_pipe_build(&pipe2);

    /* depth=6: "cdef" 다음 = 'a' (긴 문맥 활용) */
    EngineContext ctx6 = make_ctx();
    SjAiPipeline pipe6;
    SjPipeConfig cfg6 = cfg2;
    cfg6.ngram_depth = 6;
    sj_ai_pipe_init(&pipe6, &ctx6, &cfg6);
    sj_ai_pipe_learn_text(&pipe6, data, dlen);
    sj_ai_pipe_build(&pipe6);

    uint8_t pred6 = sj_ai_pipe_predict_with_context(
        &pipe6, (const uint8_t *)"cdef", 4);
    ASSERT_EQ(pred6, 'a', "depth=6: after 'cdef' predict 'a'");
    ASSERT_GT(pipe6.stats.longest_match, 1, "depth=6 uses longer match");

    printf("  depth=6 longest_match=%u\n", pipe6.stats.longest_match);

    sj_ai_pipe_free(&pipe2);
    sj_ai_pipe_free(&pipe6);
}

/* ── P14: "hello world" 완전 예측 ─────────────────── */
static void test_p14_full_sentence_prediction(void) {
    printf("P14: full sentence prediction\n");
    EngineContext ctx = make_ctx();
    SjAiPipeline pipe;
    SjPipeConfig cfg = {
        .min_freq = 3, .assoc_threshold = 3, .seq_threshold = 3,
        .max_dict_entries = 256, .max_assoc_entries = 128,
        .max_seq_entries = 128, .predict_length = 20, .ngram_depth = 6
    };
    sj_ai_pipe_init(&pipe, &ctx, &cfg);

    /* 200회 반복: 강한 패턴 */
    for (int i = 0; i < 200; i++)
        sj_ai_pipe_learn_text(&pipe, "hello world ", 12);
    sj_ai_pipe_build(&pipe);

    char answer[64];
    uint8_t conf;
    int alen = sj_ai_pipe_query_text(&pipe, "he", 2,
                                     answer, sizeof(answer), &conf);

    /* "he" → "llo world h" 정도를 기대 */
    printf("  Query 'he' -> '%s' (len=%d)\n", answer, alen);
    ASSERT_GT(alen, 5, "predicts at least 5 chars");

    /* 처음 3자가 "llo"인지 확인 */
    if (alen >= 3) {
        ASSERT_EQ(answer[0], 'l', "he+[l]lo...");
        ASSERT_EQ(answer[1], 'l', "hel[l]o...");
        ASSERT_EQ(answer[2], 'o', "hell[o]...");
    }

    sj_ai_pipe_free(&pipe);
}

/* ── P15: 여러 패턴 공존 ──────────────────────────── */
static void test_p15_multiple_patterns(void) {
    printf("P15: multiple coexisting patterns\n");
    EngineContext ctx = make_ctx();
    SjAiPipeline pipe;
    SjPipeConfig cfg = {
        .min_freq = 3, .assoc_threshold = 3, .seq_threshold = 3,
        .max_dict_entries = 256, .max_assoc_entries = 128,
        .max_seq_entries = 128, .predict_length = 8, .ngram_depth = 4
    };
    sj_ai_pipe_init(&pipe, &ctx, &cfg);

    /* 두 패턴 동시 학습 */
    for (int i = 0; i < 100; i++) {
        sj_ai_pipe_learn_text(&pipe, "aaabbb ", 7);
        sj_ai_pipe_learn_text(&pipe, "cccxxx ", 7);
    }
    sj_ai_pipe_build(&pipe);

    /* "aaa" 다음 = 'b' */
    uint8_t p1 = sj_ai_pipe_predict_with_context(
        &pipe, (const uint8_t *)"aaa", 3);
    ASSERT_EQ(p1, 'b', "after 'aaa' predict 'b'");

    /* "ccc" 다음 = 'x' */
    uint8_t p2 = sj_ai_pipe_predict_with_context(
        &pipe, (const uint8_t *)"ccc", 3);
    ASSERT_EQ(p2, 'x', "after 'ccc' predict 'x'");

    printf("  'aaa' -> '%c', 'ccc' -> '%c'\n", p1, p2);
    sj_ai_pipe_free(&pipe);
}

/* ── P16: 점진적 학습 (여러 번 learn + rebuild) ──── */
static void test_p16_incremental_learning(void) {
    printf("P16: incremental learning\n");
    EngineContext ctx = make_ctx();
    SjAiPipeline pipe;
    SjPipeConfig cfg = {
        .min_freq = 2, .assoc_threshold = 2, .seq_threshold = 2,
        .max_dict_entries = 256, .max_assoc_entries = 128,
        .max_seq_entries = 128, .predict_length = 8, .ngram_depth = 4
    };
    sj_ai_pipe_init(&pipe, &ctx, &cfg);

    /* 1차 학습 */
    for (int i = 0; i < 50; i++)
        sj_ai_pipe_learn_text(&pipe, "abc ", 4);
    sj_ai_pipe_build(&pipe);

    uint8_t p1 = sj_ai_pipe_predict_with_context(
        &pipe, (const uint8_t *)"ab", 2);
    ASSERT_EQ(p1, 'c', "phase1: ab -> c");

    /* 2차 학습 추가 (rebuild 필요) */
    for (int i = 0; i < 50; i++)
        sj_ai_pipe_learn_text(&pipe, "xyz ", 4);
    sj_ai_pipe_build(&pipe);

    /* 둘 다 예측 가능 */
    uint8_t p2 = sj_ai_pipe_predict_with_context(
        &pipe, (const uint8_t *)"ab", 2);
    ASSERT_EQ(p2, 'c', "phase2: ab -> c still works");

    uint8_t p3 = sj_ai_pipe_predict_with_context(
        &pipe, (const uint8_t *)"xy", 2);
    ASSERT_EQ(p3, 'z', "phase2: xy -> z new pattern");

    printf("  After incremental: ab->%c, xy->%c\n", p2, p3);
    sj_ai_pipe_free(&pipe);
}

/* ── 메인 ─────────────────────────────────────────── */
int main(void) {
    printf("=== SJ-AI Pipeline Tests ===\n\n");

    test_p1_init_free();
    test_p2_learn_byte();
    test_p3_learn_bigram();
    test_p4_build_dict();
    test_p5_build_assoc();
    test_p6_build_seq();
    test_p7_query_activation();
    test_p8_predict_sequence();
    test_p9_reset_relearn();
    test_p10_stats();
    test_p11_active_count();
    test_p12_large_pattern();
    test_p13_ngram_depth_comparison();
    test_p14_full_sentence_prediction();
    test_p15_multiple_patterns();
    test_p16_incremental_learning();

    /* ── 렌즈 + 브랜치 테스트 ── */

    /* P17: 렌즈 프리셋 */
    printf("P17: lens presets\n");
    {
        SjLens energy = sj_lens_preset(SJ_LENS_ENERGY);
        ASSERT_EQ(energy.w_energy, 100, "ENERGY lens w_energy=100");
        ASSERT_EQ(energy.w_depth, 0, "ENERGY lens w_depth=0");

        SjLens creative = sj_lens_preset(SJ_LENS_CREATIVE);
        ASSERT_EQ(creative.w_depth, 100, "CREATIVE lens w_depth=100");
        ASSERT_EQ(creative.w_energy, 10, "CREATIVE lens w_energy=10");
    }

    /* P18: 렌즈 점수 계산 */
    printf("P18: lens score calculation\n");
    {
        SjLens energy = sj_lens_preset(SJ_LENS_ENERGY);
        SjActiveCell cell = { .G = 200, .y = 512, .tick = 0, .R = 'a', .depth = 0 };
        int32_t score_e = sj_lens_score(&energy, &cell);
        ASSERT_GT(score_e, 0, "energy score > 0");

        SjLens creative = sj_lens_preset(SJ_LENS_CREATIVE);
        SjActiveCell deep_cell = { .G = 50, .y = 512, .tick = 0, .R = 'a', .depth = 2 };
        int32_t score_c = sj_lens_score(&creative, &deep_cell);
        /* creative: depth=2 × 100 = 200 vs energy: G=50 × 10 = 500 */
        ASSERT_GT(score_c, 0, "creative score > 0");
    }

    /* P19: 활성 셀 수집 */
    printf("P19: collect active cells\n");
    {
        EngineContext ctx = make_ctx();
        SjAiPipeline pipe;
        SjPipeConfig cfg = {
            .min_freq = 2, .assoc_threshold = 2, .seq_threshold = 2,
            .max_dict_entries = 256, .max_assoc_entries = 128,
            .max_seq_entries = 128, .predict_length = 8, .ngram_depth = 4
        };
        sj_ai_pipe_init(&pipe, &ctx, &cfg);
        for (int i = 0; i < 50; i++)
            sj_ai_pipe_learn_text(&pipe, "hello ", 6);
        sj_ai_pipe_build(&pipe);

        cc_ai_feed_text(&pipe.ai, "hel", 3);

        SjActiveCell collected[64];
        int n = sj_ai_pipe_collect_active(&pipe, collected, 64);
        ASSERT_GT(n, 0, "collected active cells > 0");

        sj_ai_pipe_free(&pipe);
    }

    /* P20: 렌즈 기반 질의 */
    printf("P20: lens-based query\n");
    {
        EngineContext ctx = make_ctx();
        SjAiPipeline pipe;
        SjPipeConfig cfg = {
            .min_freq = 3, .assoc_threshold = 3, .seq_threshold = 3,
            .max_dict_entries = 256, .max_assoc_entries = 128,
            .max_seq_entries = 128, .predict_length = 16, .ngram_depth = 4
        };
        sj_ai_pipe_init(&pipe, &ctx, &cfg);
        for (int i = 0; i < 100; i++)
            sj_ai_pipe_learn_text(&pipe, "hello world ", 12);
        sj_ai_pipe_build(&pipe);

        SjLens energy = sj_lens_preset(SJ_LENS_ENERGY);
        uint8_t answer_e[64];
        uint8_t conf_e;
        int len_e = sj_ai_pipe_query_lens(&pipe, (const uint8_t *)"hel", 3,
                                          &energy, answer_e, 63, &conf_e);
        ASSERT_GT(len_e, 0, "energy lens query returns result");

        SjLens creative = sj_lens_preset(SJ_LENS_CREATIVE);
        uint8_t answer_c[64];
        uint8_t conf_c;
        int len_c = sj_ai_pipe_query_lens(&pipe, (const uint8_t *)"hel", 3,
                                          &creative, answer_c, 63, &conf_c);
        ASSERT_GT(len_c, 0, "creative lens query returns result");

        answer_e[len_e] = '\0';
        answer_c[len_c] = '\0';
        printf("  ENERGY:   'hel' -> '%s' (conf=%u)\n", answer_e, conf_e);
        printf("  CREATIVE: 'hel' -> '%s' (conf=%u)\n", answer_c, conf_c);

        sj_ai_pipe_free(&pipe);
    }

    /* P21: 브랜치 앙상블 */
    printf("P21: branch ensemble\n");
    {
        EngineContext ctx = make_ctx();
        SjAiPipeline pipe;
        SjPipeConfig cfg = {
            .min_freq = 3, .assoc_threshold = 3, .seq_threshold = 3,
            .max_dict_entries = 256, .max_assoc_entries = 128,
            .max_seq_entries = 128, .predict_length = 16, .ngram_depth = 4
        };
        sj_ai_pipe_init(&pipe, &ctx, &cfg);
        for (int i = 0; i < 100; i++)
            sj_ai_pipe_learn_text(&pipe, "hello world ", 12);
        sj_ai_pipe_build(&pipe);

        SjLensPreset lenses[] = {
            SJ_LENS_ENERGY, SJ_LENS_RECENT, SJ_LENS_CREATIVE, SJ_LENS_BALANCED
        };
        SjBranchResult results[4];
        int best = -1;

        int ran = sj_ai_pipe_query_branched(&pipe,
            (const uint8_t *)"hel", 3,
            lenses, 4, results, &best);

        ASSERT_EQ(ran, 4, "4 branches executed");
        ASSERT_GE(best, 0, "best branch >= 0");

        printf("  Branches:\n");
        const char *lens_names[] = {"ENERGY","RECENT","CREATIVE","BALANCED"};
        for (int b = 0; b < ran; b++) {
            printf("    [%d] %-9s -> '%s' (score=%d, conf=%u)%s\n",
                   b, lens_names[b],
                   results[b].answer, results[b].total_score,
                   results[b].confidence,
                   b == best ? " ★ BEST" : "");
        }

        /* 최소 1개 브랜치는 결과를 반환해야 함 */
        ASSERT_GT(results[best].answer_len, 0, "best branch has answer");

        sj_ai_pipe_free(&pipe);
    }

    /* P22: 같은 입력 + 같은 렌즈 = 항상 같은 결과 (결정론) */
    printf("P22: determinism — same input + same lens = same answer\n");
    {
        EngineContext ctx = make_ctx();
        SjAiPipeline pipe;
        SjPipeConfig cfg = {
            .min_freq = 3, .assoc_threshold = 3, .seq_threshold = 3,
            .max_dict_entries = 256, .max_assoc_entries = 128,
            .max_seq_entries = 128, .predict_length = 16, .ngram_depth = 4
        };
        sj_ai_pipe_init(&pipe, &ctx, &cfg);
        for (int i = 0; i < 100; i++)
            sj_ai_pipe_learn_text(&pipe, "deterministic ", 14);
        sj_ai_pipe_build(&pipe);

        SjLens lens = sj_lens_preset(SJ_LENS_BALANCED);
        uint8_t a1[64], a2[64];
        uint8_t c1, c2;

        int l1 = sj_ai_pipe_query_lens(&pipe, (const uint8_t *)"det", 3,
                                       &lens, a1, 63, &c1);
        int l2 = sj_ai_pipe_query_lens(&pipe, (const uint8_t *)"det", 3,
                                       &lens, a2, 63, &c2);

        ASSERT_EQ(l1, l2, "same length both runs");
        ASSERT_TRUE(l1 > 0 && memcmp(a1, a2, l1) == 0,
                    "identical output both runs (deterministic)");
        ASSERT_EQ(c1, c2, "same confidence both runs");

        a1[l1] = '\0';
        printf("  Run 1: '%s', Run 2: identical ✓\n", a1);

        sj_ai_pipe_free(&pipe);
    }

    /* ── 실시간 스트리밍 테스트 ── */

    /* P23: feed_byte 기본 동작 */
    printf("P23: feed_byte basic\n");
    {
        EngineContext ctx = make_ctx();
        SjAiPipeline pipe;
        SjPipeConfig cfg = {
            .min_freq = 3, .assoc_threshold = 3, .seq_threshold = 3,
            .max_dict_entries = 256, .max_assoc_entries = 128,
            .max_seq_entries = 128, .predict_length = 8, .ngram_depth = 4
        };
        sj_ai_pipe_init(&pipe, &ctx, &cfg);
        for (int i = 0; i < 100; i++)
            sj_ai_pipe_learn_text(&pipe, "hello ", 6);
        sj_ai_pipe_build(&pipe);
        sj_ai_pipe_stream_reset(&pipe);

        SjStreamTick t;
        uint8_t p;

        p = sj_ai_pipe_feed_byte(&pipe, 'h', &t, NULL);
        ASSERT_EQ(t.input, 'h', "tick input = 'h'");
        ASSERT_EQ(p, t.predicted, "return matches tick.predicted");
        ASSERT_EQ(t.corrected, false, "first byte: no correction");

        p = sj_ai_pipe_feed_byte(&pipe, 'e', &t, NULL);
        ASSERT_EQ(t.input, 'e', "tick input = 'e'");
        printf("  h->pred=%c, then e->pred=%c corrected=%d\n",
               t.prev_predicted ? t.prev_predicted : '?',
               t.predicted ? t.predicted : '?', t.corrected);

        sj_ai_pipe_free(&pipe);
    }

    /* P24: 연속 입력 → 예측 변화 추적 */
    printf("P24: streaming prediction trace\n");
    {
        EngineContext ctx = make_ctx();
        SjAiPipeline pipe;
        SjPipeConfig cfg = {
            .min_freq = 3, .assoc_threshold = 3, .seq_threshold = 3,
            .max_dict_entries = 256, .max_assoc_entries = 128,
            .max_seq_entries = 128, .predict_length = 8, .ngram_depth = 4
        };
        sj_ai_pipe_init(&pipe, &ctx, &cfg);
        for (int i = 0; i < 100; i++)
            sj_ai_pipe_learn_text(&pipe, "hello world ", 12);
        sj_ai_pipe_build(&pipe);
        sj_ai_pipe_stream_reset(&pipe);

        const char *input = "hello";
        printf("  Trace: ");
        SjStreamTick t;
        for (int i = 0; input[i]; i++) {
            sj_ai_pipe_feed_byte(&pipe, (uint8_t)input[i], &t, NULL);
            printf("'%c'->", input[i]);
            if (t.predicted >= 0x20 && t.predicted < 0x7F)
                printf("'%c'", t.predicted);
            else
                printf("(0x%02X)", t.predicted);
            if (t.corrected) printf("!");
            printf("  ");
        }
        printf("\n");

        uint8_t peek[16];
        int plen = sj_ai_pipe_peek_ahead(&pipe, peek, 15, NULL);
        peek[plen] = '\0';
        printf("  After 'hello' peek: '%s' (len=%d)\n", peek, plen);
        ASSERT_GT(plen, 0, "peek returns predictions");

        sj_ai_pipe_free(&pipe);
    }

    /* P25: 경로 수정 (예측과 다른 입력) */
    printf("P25: path correction\n");
    {
        EngineContext ctx = make_ctx();
        SjAiPipeline pipe;
        SjPipeConfig cfg = {
            .min_freq = 3, .assoc_threshold = 3, .seq_threshold = 3,
            .max_dict_entries = 256, .max_assoc_entries = 128,
            .max_seq_entries = 128, .predict_length = 8, .ngram_depth = 4
        };
        sj_ai_pipe_init(&pipe, &ctx, &cfg);
        for (int i = 0; i < 100; i++)
            sj_ai_pipe_learn_text(&pipe, "hello ", 6);
        for (int i = 0; i < 80; i++)
            sj_ai_pipe_learn_text(&pipe, "help ", 5);
        sj_ai_pipe_build(&pipe);
        sj_ai_pipe_stream_reset(&pipe);

        SjStreamTick t;
        sj_ai_pipe_feed_byte(&pipe, 'h', &t, NULL);
        sj_ai_pipe_feed_byte(&pipe, 'e', &t, NULL);
        sj_ai_pipe_feed_byte(&pipe, 'l', &t, NULL);
        uint8_t pred_after_l = t.predicted;

        sj_ai_pipe_feed_byte(&pipe, 'p', &t, NULL);
        ASSERT_EQ(t.corrected, true, "path correction on unexpected 'p'");
        printf("  After 'hel': predicted '%c', got 'p' -> corrected=%d\n",
               pred_after_l >= 0x20 ? pred_after_l : '?', t.corrected);
        printf("  New prediction after 'help': '%c'\n",
               t.predicted >= 0x20 ? t.predicted : '?');

        sj_ai_pipe_free(&pipe);
    }

    /* P26: 스트리밍 정확도 통계 */
    printf("P26: streaming accuracy stats\n");
    {
        EngineContext ctx = make_ctx();
        SjAiPipeline pipe;
        SjPipeConfig cfg = {
            .min_freq = 3, .assoc_threshold = 3, .seq_threshold = 3,
            .max_dict_entries = 256, .max_assoc_entries = 128,
            .max_seq_entries = 128, .predict_length = 8, .ngram_depth = 4
        };
        sj_ai_pipe_init(&pipe, &ctx, &cfg);
        for (int i = 0; i < 200; i++)
            sj_ai_pipe_learn_text(&pipe, "abcabc ", 7);
        sj_ai_pipe_build(&pipe);
        sj_ai_pipe_stream_reset(&pipe);

        const char *test = "abcabcabc";
        SjStreamTick t;
        for (int i = 0; test[i]; i++)
            sj_ai_pipe_feed_byte(&pipe, (uint8_t)test[i], &t, NULL);

        SjStreamStats ss;
        sj_ai_pipe_stream_stats(&pipe, &ss);
        printf("  Fed=%u Pred=%u Correct=%u Accuracy=%u%%\n",
               ss.total_fed, ss.total_predictions,
               ss.correct_predictions, ss.accuracy_pct);
        ASSERT_GT(ss.accuracy_pct, 50, "accuracy > 50%% on known pattern");

        sj_ai_pipe_free(&pipe);
    }

    /* P27: peek_ahead 윈도우 비파괴 확인 */
    printf("P27: peek_ahead non-destructive\n");
    {
        EngineContext ctx = make_ctx();
        SjAiPipeline pipe;
        SjPipeConfig cfg = {
            .min_freq = 3, .assoc_threshold = 3, .seq_threshold = 3,
            .max_dict_entries = 256, .max_assoc_entries = 128,
            .max_seq_entries = 128, .predict_length = 8, .ngram_depth = 4
        };
        sj_ai_pipe_init(&pipe, &ctx, &cfg);
        for (int i = 0; i < 100; i++)
            sj_ai_pipe_learn_text(&pipe, "hello world ", 12);
        sj_ai_pipe_build(&pipe);
        sj_ai_pipe_stream_reset(&pipe);

        SjStreamTick t;
        sj_ai_pipe_feed_byte(&pipe, 'h', &t, NULL);
        sj_ai_pipe_feed_byte(&pipe, 'e', &t, NULL);

        /* peek 2번 → 결과 동일해야 함 (비파괴) */
        uint8_t peek1[16], peek2[16];
        int l1 = sj_ai_pipe_peek_ahead(&pipe, peek1, 15, NULL);
        int l2 = sj_ai_pipe_peek_ahead(&pipe, peek2, 15, NULL);
        ASSERT_EQ(l1, l2, "peek twice: same length");
        ASSERT_TRUE(l1 > 0 && memcmp(peek1, peek2, l1) == 0,
                    "peek twice: identical result (non-destructive)");

        peek1[l1] = '\0';
        printf("  'he' + peek: '%s' (x2 identical)\n", peek1);

        sj_ai_pipe_free(&pipe);
    }

    /* P28: 멀티 브랜치 ASSOC 생성 확인 */
    printf("P28: multi-branch ASSOC build\n");
    {
        EngineContext ctx = make_ctx();
        SjAiPipeline pipe;
        SjPipeConfig cfg = {
            .min_freq = 3, .assoc_threshold = 3, .seq_threshold = 3,
            .max_dict_entries = 256, .max_assoc_entries = 512,
            .max_seq_entries = 512, .predict_length = 16, .ngram_depth = 4
        };
        sj_ai_pipe_init(&pipe, &ctx, &cfg);

        /* 'h' 다음에 여러 글자가 옴: e(100), a(80), i(60), o(40) */
        for (int i = 0; i < 100; i++) sj_ai_pipe_learn_text(&pipe, "he", 2);
        for (int i = 0; i < 80; i++)  sj_ai_pipe_learn_text(&pipe, "ha", 2);
        for (int i = 0; i < 60; i++)  sj_ai_pipe_learn_text(&pipe, "hi", 2);
        for (int i = 0; i < 40; i++)  sj_ai_pipe_learn_text(&pipe, "ho", 2);
        sj_ai_pipe_build(&pipe);

        /* ASSOC 셀이 여러 개 생성되어야 함 */
        ASSERT_GT(pipe.stats.assoc_cells_created, 3, "multiple ASSOC branches created");
        printf("  ASSOC created: %u, SEQ created: %u\n",
               pipe.stats.assoc_cells_created, pipe.stats.seq_cells_created);

        sj_ai_pipe_free(&pipe);
    }

    /* P29: match() — 동시 활성 브랜치 */
    printf("P29: match() multi-branch activation\n");
    {
        EngineContext ctx = make_ctx();
        SjAiPipeline pipe;
        SjPipeConfig cfg = {
            .min_freq = 3, .assoc_threshold = 3, .seq_threshold = 3,
            .max_dict_entries = 256, .max_assoc_entries = 512,
            .max_seq_entries = 512, .predict_length = 16, .ngram_depth = 4
        };
        sj_ai_pipe_init(&pipe, &ctx, &cfg);

        for (int i = 0; i < 100; i++) sj_ai_pipe_learn_text(&pipe, "he", 2);
        for (int i = 0; i < 80; i++)  sj_ai_pipe_learn_text(&pipe, "ha", 2);
        for (int i = 0; i < 60; i++)  sj_ai_pipe_learn_text(&pipe, "hi", 2);
        for (int i = 0; i < 40; i++)  sj_ai_pipe_learn_text(&pipe, "ho", 2);
        sj_ai_pipe_build(&pipe);

        SjBTResult match;
        int n = sj_ai_pipe_bt_match(&pipe, 'h', &match);

        ASSERT_GT(n, 1, "multiple matches for 'h'");
        ASSERT_GT(match.total_energy, 0, "total energy > 0");

        /* 시각화 */
        char buf[512];
        sj_bt_str(&match, buf, 512);
        printf("%s", buf);

        /* 1등(e)이 가장 강하고, 나머지도 존재 */
        if (match.count >= 2) {
            ASSERT_GT(match.branches[0].strength, match.branches[2].strength,
                      "1st ASSOC stronger than 2nd ASSOC");
        }

        sj_ai_pipe_free(&pipe);
    }

    /* P30: bt_query() — 텍스트 입력 BT 매치 */
    printf("P30: bt_query()\n");
    {
        EngineContext ctx = make_ctx();
        SjAiPipeline pipe;
        SjPipeConfig cfg = {
            .min_freq = 3, .assoc_threshold = 3, .seq_threshold = 3,
            .max_dict_entries = 256, .max_assoc_entries = 512,
            .max_seq_entries = 512, .predict_length = 16, .ngram_depth = 4
        };
        sj_ai_pipe_init(&pipe, &ctx, &cfg);

        /* 다양한 문맥에서 'o' 학습 */
        for (int i = 0; i < 100; i++) sj_ai_pipe_learn_text(&pipe, "hello world ", 12);
        for (int i = 0; i < 80; i++)  sj_ai_pipe_learn_text(&pipe, "cool tool ", 10);
        for (int i = 0; i < 60; i++)  sj_ai_pipe_learn_text(&pipe, "good food ", 10);
        sj_ai_pipe_build(&pipe);

        SjBTResult match;
        sj_ai_pipe_bt_match(&pipe, 'o', &match);

        printf("  'o' branches: %u, energy: %u\n", match.count, match.total_energy);
        char buf[512];
        sj_bt_str(&match, buf, 512);
        printf("%s", buf);

        ASSERT_GT(match.count, 0, "o has match branches");

        sj_ai_pipe_free(&pipe);
    }

    /* P31: 결정론 — 같은 학습 + 같은 입력 = 같은 BT 매치 */
    printf("P31: Branch Turing determinism\n");
    {
        EngineContext ctx = make_ctx();
        SjAiPipeline pipe;
        SjPipeConfig cfg = {
            .min_freq = 3, .assoc_threshold = 3, .seq_threshold = 3,
            .max_dict_entries = 256, .max_assoc_entries = 512,
            .max_seq_entries = 512, .predict_length = 16, .ngram_depth = 4
        };
        sj_ai_pipe_init(&pipe, &ctx, &cfg);

        for (int i = 0; i < 50; i++) {
            sj_ai_pipe_learn_text(&pipe, "ab", 2);
            sj_ai_pipe_learn_text(&pipe, "ac", 2);
            sj_ai_pipe_learn_text(&pipe, "ad", 2);
        }
        sj_ai_pipe_build(&pipe);

        SjBTResult f1, f2;
        sj_ai_pipe_bt_match(&pipe, 'a', &f1);
        sj_ai_pipe_bt_match(&pipe, 'a', &f2);

        ASSERT_EQ(f1.count, f2.count, "same branch count");
        ASSERT_EQ(f1.total_energy, f2.total_energy, "same total energy");
        if (f1.count > 0 && f1.count == f2.count) {
            ASSERT_EQ(f1.branches[0].token, f2.branches[0].token, "same 1st token");
            ASSERT_EQ(f1.branches[0].strength, f2.branches[0].strength, "same 1st strength");
        }

        sj_ai_pipe_free(&pipe);
    }


    printf("\n=== Results: PASS %d / FAIL %d ===\n",
           g_pass, g_fail);
    return g_fail > 0 ? 1 : 0;
}
