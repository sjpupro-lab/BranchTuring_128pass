/*
 * sj_ai_pipeline.c — AI 파이프라인 (n-gram 확장)
 *
 * v2: 바이그램 → n-gram(최대 8) 폴백 체인.
 *     가장 긴 문맥 매칭부터 시도, 짧은 것으로 폴백.
 *     "hel" → "lo world" 수준 예측 가능.
 */
#include "../include/sj_ai_pipeline.h"
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

static const SjPipeConfig DEFAULT_CONFIG = {
    .min_freq = 2, .assoc_threshold = 3, .seq_threshold = 3,
    .max_dict_entries = 256, .max_assoc_entries = 128,
    .max_seq_entries = 128, .predict_length = 16, .ngram_depth = 4
};

/* ══ N-gram 내부 함수 ══════════════════════════════ */

static uint32_t ng_hash(const uint8_t *d, uint8_t len) {
    uint32_t h = 2166136261u;
    for (uint8_t i = 0; i < len; i++) { h ^= d[i]; h *= 16777619u; }
    return h;
}

static void ng_init(SjNgramTable *ng) {
    memset(ng->pool, 0, sizeof(ng->pool));
    for (uint32_t i = 0; i < SJ_NGRAM_BUCKETS; i++) ng->buckets[i] = -1;
    ng->pool_used = 0; ng->total_updates = 0;
}

static void ng_update(SjNgramTable *ng, const uint8_t *ctx, uint8_t ctx_len, uint8_t next) {
    if (!ctx_len || ctx_len > SJ_NGRAM_MAX_N) return;
    uint8_t key[SJ_NGRAM_MAX_N + 1];
    memcpy(key, ctx, ctx_len); key[ctx_len] = next;
    uint32_t h = ng_hash(key, ctx_len + 1) & (SJ_NGRAM_BUCKETS - 1);

    int32_t idx = ng->buckets[h];
    while (idx >= 0) {
        SjNgramEntry *e = &ng->pool[idx];
        if (e->ctx_len == ctx_len && e->next_byte == next &&
            memcmp(e->ctx, ctx, ctx_len) == 0) { e->freq++; ng->total_updates++; return; }
        idx = e->chain;
    }
    if (ng->pool_used >= SJ_NGRAM_POOL_SIZE) return;
    SjNgramEntry *e = &ng->pool[ng->pool_used];
    memcpy(e->ctx, ctx, ctx_len);
    e->ctx_len = ctx_len; e->next_byte = next; e->freq = 1;
    e->chain = ng->buckets[h]; ng->buckets[h] = (int32_t)ng->pool_used;
    ng->pool_used++; ng->total_updates++;
}

static uint8_t ng_predict(const SjNgramTable *ng, const uint8_t *ctx, uint8_t ctx_len, uint32_t *out_freq) {
    if (!ctx_len || ctx_len > SJ_NGRAM_MAX_N) return 0;
    uint8_t best = 0; uint32_t best_f = 0;
    for (uint32_t bi = 0; bi < SJ_NGRAM_BUCKETS; bi++) {
        int32_t idx = ng->buckets[bi];
        while (idx >= 0) {
            const SjNgramEntry *e = &ng->pool[idx];
            if (e->ctx_len == ctx_len && memcmp(e->ctx, ctx, ctx_len) == 0 && e->freq > best_f)
                { best_f = e->freq; best = e->next_byte; }
            idx = e->chain;
        }
    }
    if (out_freq) *out_freq = best_f;
    return best_f > 0 ? best : 0;
}

/* ══ 문맥 윈도우 ═══════════════════════════════════ */

static void cw_init(SjContextWindow *w) { memset(w, 0, sizeof(*w)); }

static void cw_push(SjContextWindow *w, uint8_t b) {
    w->buf[w->pos] = b;
    w->pos = (w->pos + 1) % SJ_NGRAM_MAX_N;
    if (w->len < SJ_NGRAM_MAX_N) w->len++;
}

static uint8_t cw_get(const SjContextWindow *w, uint8_t *out, uint8_t max) {
    uint8_t n = w->len < max ? w->len : max;
    if (!n) return 0;
    uint8_t start = (w->len < SJ_NGRAM_MAX_N) ? 0 : w->pos;
    for (uint8_t i = 0; i < n; i++)
        out[i] = w->buf[(start + (w->len - n) + i) % SJ_NGRAM_MAX_N];
    return n;
}

/* ══ 생명주기 ══════════════════════════════════════ */

int sj_ai_pipe_init(SjAiPipeline *pipe, EngineContext *ctx, const SjPipeConfig *config) {
    if (!pipe || !ctx) return -1;
    memset(pipe, 0, sizeof(*pipe));
    pipe->engine = ctx;
    pipe->config = config ? *config : DEFAULT_CONFIG;
    if (pipe->config.ngram_depth > SJ_NGRAM_MAX_N) pipe->config.ngram_depth = SJ_NGRAM_MAX_N;
    if (pipe->config.ngram_depth < 2) pipe->config.ngram_depth = 2;

    pipe->ngram = (SjNgramTable *)calloc(1, sizeof(SjNgramTable));
    if (!pipe->ngram) return -3;
    ng_init(pipe->ngram);
    cw_init(&pipe->context);

    if (cc_ai_init(&pipe->ai, ctx) != 0) { free(pipe->ngram); pipe->ngram = NULL; return -2; }
    cc_ai_dict_init(ctx);
    pipe->state = SJ_PIPE_LEARNING;
    return 0;
}

void sj_ai_pipe_free(SjAiPipeline *pipe) {
    if (!pipe) return;
    cc_ai_free(&pipe->ai);
    free(pipe->ngram); pipe->ngram = NULL;
    memset(pipe, 0, sizeof(*pipe));
}

void sj_ai_pipe_reset(SjAiPipeline *pipe) {
    if (!pipe || !pipe->engine) return;
    memset(pipe->byte_freq, 0, sizeof(pipe->byte_freq));
    memset(&pipe->bigram, 0, sizeof(pipe->bigram));
    if (pipe->ngram) ng_init(pipe->ngram);
    cw_init(&pipe->context);
    cc_ai_reset_context(&pipe->ai);
    cc_ai_dict_init(pipe->engine);
    memset(&pipe->stats, 0, sizeof(pipe->stats));
    pipe->has_prev = false;
    pipe->state = SJ_PIPE_LEARNING;
}

/* ══ 학습 ══════════════════════════════════════════ */

int sj_ai_pipe_learn(SjAiPipeline *pipe, const uint8_t *data, uint32_t len) {
    if (!pipe || !data || !len) return -1;
    if (pipe->state != SJ_PIPE_LEARNING && pipe->state != SJ_PIPE_EMPTY)
        pipe->state = SJ_PIPE_LEARNING;

    uint8_t depth = pipe->config.ngram_depth;

    for (uint32_t i = 0; i < len; i++) {
        uint8_t b = data[i];
        pipe->byte_freq[b]++;

        if (pipe->has_prev) {
            pipe->bigram.freq[pipe->prev_byte][b]++;
            pipe->bigram.total++;
        }

        /* n-gram: 문맥 윈도우의 모든 서브문맥 등록 */
        if (pipe->ngram) {
            uint8_t ctx_buf[SJ_NGRAM_MAX_N];
            uint8_t ctx_len = cw_get(&pipe->context, ctx_buf, depth);
            for (uint8_t n = 1; n <= ctx_len; n++) {
                ng_update(pipe->ngram, ctx_buf + (ctx_len - n), n, b);
            }
        }

        cw_push(&pipe->context, b);
        cc_ai_feed_token(&pipe->ai, b, CC_AI_DELTA_DEFAULT);
        pipe->prev_byte = b;
        pipe->has_prev = true;
    }

    pipe->stats.total_bytes_fed += len;
    pipe->stats.total_tokens += len;
    uint32_t u = 0;
    for (int t = 0; t < 256; t++) if (pipe->byte_freq[t]) u++;
    pipe->stats.unique_tokens = u;
    if (pipe->state == SJ_PIPE_EMPTY) pipe->state = SJ_PIPE_LEARNING;
    return 0;
}

int sj_ai_pipe_learn_text(SjAiPipeline *pipe, const char *text, uint32_t len) {
    return sj_ai_pipe_learn(pipe, (const uint8_t *)text, len);
}

/* ══ 빌드 ══════════════════════════════════════════ */

uint32_t sj_ai_pipe_build(SjAiPipeline *pipe) {
    if (!pipe || !pipe->engine) return 0;
    uint32_t total = 0;
    EngineContext *ctx = pipe->engine;
    const SjPipeConfig *cfg = &pipe->config;

    /* DICT */
    uint16_t dc = 0;
    for (int t = 0; t < 256 && dc < cfg->max_dict_entries; t++) {
        if (pipe->byte_freq[t] >= cfg->min_freq) {
            cc_ai_dict_set(ctx, (uint8_t)t, 0, (uint8_t)t);
            dc++; total++;
        }
    }
    pipe->stats.dict_cells_created = dc;

    /*
     * MULTI-BRANCH ASSOC:
     * 토큰 하나에 연결된 모든 연상을 동시에 활성화.
     * "아버지" → [안쓰러움 G=120, 존경 G=100, 후회 G=60, 즐거운기억 G=80]
     * 1등만 사는 게 아니라 — 전부 느끼는 것.
     *
     * slot 배치: slot 1,3,5,7... = ASSOC (최대 4개)
     *            slot 2,4,6,8... = SEQ   (최대 4개)
     * G값 = 빈도에 비례 (최빈=255, 나머지 비례 스케일)
     */
    uint16_t ac = 0;
    uint8_t max_br = 4; /* 토큰당 최대 브랜치 수 */
    if (max_br > CC_AI_DICT_H / 2) max_br = CC_AI_DICT_H / 2;

    for (int a = 0; a < 256 && ac < cfg->max_assoc_entries; a++) {
        if (pipe->byte_freq[a] < cfg->min_freq) continue;

        /* 이 토큰의 모든 동반자를 빈도순으로 수집 */
        typedef struct { uint8_t byte; uint32_t freq; } Cand;
        Cand top[4]; uint8_t top_n = 0;
        memset(top, 0, sizeof(top));

        for (int b = 0; b < 256; b++) {
            if (b == a) continue;
            uint32_t f = pipe->bigram.freq[a][b];
            if (f < cfg->assoc_threshold) continue;

            /* 삽입 정렬로 top-4 유지 */
            for (uint8_t k = 0; k < max_br; k++) {
                if (f > top[k].freq) {
                    /* 뒤로 밀기 */
                    for (uint8_t m = max_br - 1; m > k; m--)
                        top[m] = top[m-1];
                    top[k].byte = (uint8_t)b;
                    top[k].freq = f;
                    if (top_n < max_br) top_n++;
                    break;
                }
            }
        }

        /* 최빈 빈도 (G 스케일링 기준) */
        uint32_t max_freq = top_n > 0 ? top[0].freq : 1;

        /* 각 브랜치를 ASSOC 셀로 배치 */
        for (uint8_t k = 0; k < top_n && ac < cfg->max_assoc_entries; k++) {
            uint8_t slot = 1 + k * 2; /* slot 1,3,5,7 */
            uint16_t target_x = CC_AI_DICT_X0 + top[k].byte;
            uint16_t target_y = CC_AI_DICT_Y0;
            cc_ai_assoc_set(ctx, (uint8_t)a, slot, target_x, target_y);

            /* G값을 빈도 비례로 설정: 최빈=255, 나머지 비례 */
            uint32_t cell_idx = cc_ai_dict_idx((uint8_t)a, slot);
            ctx->cells[cell_idx].G = (uint8_t)((top[k].freq * 255) / max_freq);

            ac++; total++;
        }
    }
    pipe->stats.assoc_cells_created = ac;

    /* MULTI-BRANCH SEQ: 마찬가지로 top-4 */
    uint16_t sc = 0;
    for (int a = 0; a < 256 && sc < cfg->max_seq_entries; a++) {
        if (pipe->byte_freq[a] < cfg->min_freq) continue;

        typedef struct { uint8_t byte; uint32_t freq; } SCand;
        SCand stop[4]; uint8_t stop_n = 0;
        memset(stop, 0, sizeof(stop));

        for (int b = 0; b < 256; b++) {
            uint32_t f = pipe->bigram.freq[a][b];
            if (f < cfg->seq_threshold) continue;
            for (uint8_t k = 0; k < max_br; k++) {
                if (f > stop[k].freq) {
                    for (uint8_t m = max_br - 1; m > k; m--)
                        stop[m] = stop[m-1];
                    stop[k].byte = (uint8_t)b;
                    stop[k].freq = f;
                    if (stop_n < max_br) stop_n++;
                    break;
                }
            }
        }

        uint32_t max_freq = stop_n > 0 ? stop[0].freq : 1;

        for (uint8_t k = 0; k < stop_n && sc < cfg->max_seq_entries; k++) {
            uint8_t slot = 2 + k * 2; /* slot 2,4,6,8 */
            uint16_t next_x = CC_AI_DICT_X0 + stop[k].byte;
            uint16_t next_y = CC_AI_DICT_Y0;
            cc_ai_seq_set(ctx, (uint8_t)a, slot, next_x, next_y);

            uint32_t cell_idx = cc_ai_dict_idx((uint8_t)a, slot);
            ctx->cells[cell_idx].G = (uint8_t)((stop[k].freq * 255) / max_freq);

            sc++; total++;
        }
    }
    pipe->stats.seq_cells_created = sc;
    pipe->stats.ngram_entries = pipe->ngram ? pipe->ngram->pool_used : 0;
    pipe->state = SJ_PIPE_BUILT;
    return total;
}

/* ══ 추론 ══════════════════════════════════════════ */

uint8_t sj_ai_pipe_predict_with_context(SjAiPipeline *pipe,
    const uint8_t *context, uint8_t ctx_len)
{
    if (!pipe || !pipe->ngram || !context || !ctx_len) return 0;
    uint8_t depth = pipe->config.ngram_depth;
    if (ctx_len > depth) ctx_len = depth;

    /* 가장 긴 문맥부터 폴백 */
    for (uint8_t n = ctx_len; n >= 1; n--) {
        uint32_t freq = 0;
        uint8_t pred = ng_predict(pipe->ngram, context + (ctx_len - n), n, &freq);
        if (pred && freq >= pipe->config.seq_threshold) {
            pipe->stats.longest_match = n;
            return pred;
        }
    }

    /* 바이그램 폴백 */
    uint8_t last = context[ctx_len - 1];
    uint32_t bf = 0; uint8_t bn = 0;
    for (int b = 0; b < 256; b++) {
        if (pipe->bigram.freq[last][b] > bf) { bf = pipe->bigram.freq[last][b]; bn = (uint8_t)b; }
    }
    if (bf >= pipe->config.seq_threshold) { pipe->stats.longest_match = 1; return bn; }
    pipe->stats.longest_match = 0;
    return 0;
}

uint8_t sj_ai_pipe_predict_next(SjAiPipeline *pipe, uint8_t current) {
    if (!pipe) return 0;
    return sj_ai_pipe_predict_with_context(pipe, &current, 1);
}

int sj_ai_pipe_query(SjAiPipeline *pipe, const uint8_t *input, uint32_t input_len,
                     uint8_t *out_buf, uint32_t out_max, uint8_t *confidence)
{
    if (!pipe || !input || !out_buf || !out_max) return -1;
    if (pipe->state != SJ_PIPE_BUILT && pipe->state != SJ_PIPE_READY) return -2;

    EngineContext *ctx = pipe->engine;
    pipe->state = SJ_PIPE_READY;

    /* AI-Canvas 활성화 */
    cc_ai_reset_context(&pipe->ai);
    for (uint32_t i = 0; i < input_len; i++)
        cc_ai_feed_token(&pipe->ai, input[i], CC_AI_DELTA_DEFAULT);
    cc_ai_propagate(&pipe->ai);
    (void)cc_ai_infer(&pipe->ai, ctx);
    if (confidence) *confidence = pipe->ai.top_confidence;

    /* n-gram 시퀀스 예측 (슬라이딩 윈도우) */
    uint32_t out_len = 0;
    uint32_t max_pred = pipe->config.predict_length;
    if (max_pred > out_max) max_pred = out_max;

    if (input_len > 0) {
        uint8_t depth = pipe->config.ngram_depth;
        uint8_t window[SJ_NGRAM_MAX_N];
        uint8_t win_len = 0;

        uint32_t start = (input_len > depth) ? input_len - depth : 0;
        for (uint32_t i = start; i < input_len && win_len < SJ_NGRAM_MAX_N; i++)
            window[win_len++] = input[i];

        for (uint32_t p = 0; p < max_pred; p++) {
            uint8_t next = sj_ai_pipe_predict_with_context(pipe, window, win_len);
            if (!next) break;
            out_buf[out_len++] = next;

            /* 윈도우 슬라이드 */
            if (win_len >= depth) {
                memmove(window, window + 1, win_len - 1);
                window[win_len - 1] = next;
            } else {
                window[win_len++] = next;
            }
        }
    }

    pipe->stats.queries_answered++;
    return (int)out_len;
}

int sj_ai_pipe_query_text(SjAiPipeline *pipe, const char *q, uint32_t q_len,
                          char *ans, uint32_t ans_max, uint8_t *conf)
{
    int r = sj_ai_pipe_query(pipe, (const uint8_t *)q, q_len,
                             (uint8_t *)ans, ans_max > 0 ? ans_max - 1 : 0, conf);
    if (r >= 0 && (uint32_t)r < ans_max) ans[r] = '\0';
    return r;
}


/* == Branch Turing ================================= */

int sj_ai_pipe_bt_match(SjAiPipeline *pipe, uint8_t input_token, SjBTResult *out) {
    if (!pipe || !pipe->engine || !out) return -1;
    if (pipe->state != SJ_PIPE_BUILT && pipe->state != SJ_PIPE_READY) return -2;
    memset(out, 0, sizeof(*out));
    out->input = input_token;
    const Cell *cells = pipe->engine->cells;
    for (uint8_t slot = 1; slot < CC_AI_DICT_H && out->count < SJ_BT_MAX; slot++) {
        uint32_t idx = cc_ai_dict_idx(input_token, slot);
        Cell c = cells[idx];
        if (c.B == CC_AI_ASSOC || c.B == CC_AI_SEQ) {
            uint32_t target_idx = cc_ai_a_to_idx(c.A);
            uint8_t assoc_token = cells[target_idx].R;
            uint8_t strength = c.G;
            if (strength == 0) continue;
            SjBTBranch *br = &out->branches[out->count];
            br->token = assoc_token; br->strength = strength;
            br->type = c.B; br->slot = slot;
            out->total_energy += strength;
            out->count++;
        }
    }
    return out->count;
}

int sj_ai_pipe_bt_query(SjAiPipeline *pipe, const uint8_t *input,
                         uint32_t input_len, SjBTResult *out) {
    if (!input || !input_len) return -1;
    return sj_ai_pipe_bt_match(pipe, input[input_len - 1], out);
}

int sj_bt_str(const SjBTResult *f, char *buf, int buf_size) {
    if (!f || !buf || buf_size < 1) return -1;
    int w = snprintf(buf, (size_t)buf_size,
        "'%c' matches (%u branches, energy=%u):\n",
        (f->input >= 0x20 && f->input < 0x7F) ? f->input : '?',
        f->count, f->total_energy);
    for (uint8_t i = 0; i < f->count && w < buf_size - 60; i++) {
        const SjBTBranch *br = &f->branches[i];
        const char *ts = (br->type == CC_AI_ASSOC) ? "ASSOC" : "SEQ  ";
        char bar[17];
        uint8_t bl = (br->strength * 16) / 255;
        if (bl > 16) bl = 16;
        for (uint8_t b = 0; b < 16; b++) bar[b] = (b < bl) ? '#' : '.';
        bar[16] = '\0';
        w += snprintf(buf + w, (size_t)(buf_size - w),
            "  [%s] '%c' G=%-3u |%s|\n", ts,
            (br->token >= 0x20 && br->token < 0x7F) ? br->token : '.', br->strength, bar);
    }
    return w;
}
/* ══ 전방 선언 ════════════════════════════════════ */
static uint8_t predict_with_lens(SjAiPipeline *pipe,
                                 const uint8_t *ctx, uint8_t ctx_len,
                                 const SjLens *lens);

/* ══ 실시간 스트리밍 ═══════════════════════════════ */

void sj_ai_pipe_stream_reset(SjAiPipeline *pipe) {
    if (!pipe) return;
    memset(&pipe->stream, 0, sizeof(pipe->stream));
    cw_init(&pipe->stream.window);
    pipe->stream.active = true;
}

uint8_t sj_ai_pipe_feed_byte(SjAiPipeline *pipe, uint8_t byte,
                             SjStreamTick *out, const SjLens *lens)
{
    if (!pipe) return 0;
    if (pipe->state != SJ_PIPE_BUILT && pipe->state != SJ_PIPE_READY) return 0;
    pipe->state = SJ_PIPE_READY;

    SjStreamState *st = &pipe->stream;
    if (!st->active) sj_ai_pipe_stream_reset(pipe);

    /* 1. 이전 예측과 비교 → 경로 수정 감지 */
    bool corrected = false;
    uint8_t prev_pred = st->last_predict;
    if (st->total_fed > 0 && prev_pred != 0) {
        st->total_predictions++;
        if (byte == prev_pred) {
            st->correct_predictions++;
        } else {
            corrected = true;
        }
    }

    /* 2. 문맥 윈도우에 입력 추가 */
    cw_push(&st->window, byte);
    st->total_fed++;

    /* 3. AI-Canvas 활성화 (선택적 — 이전 상태 위에 누적) */
    cc_ai_feed_token(&pipe->ai, byte, CC_AI_DELTA_DEFAULT);

    /* 4. 현재 문맥으로 다음 바이트 예측 */
    uint8_t ctx_buf[SJ_NGRAM_MAX_N];
    uint8_t ctx_len = cw_get(&st->window, ctx_buf, pipe->config.ngram_depth);

    uint8_t predicted;
    if (lens) {
        predicted = predict_with_lens(pipe, ctx_buf, ctx_len, lens);
    } else {
        predicted = sj_ai_pipe_predict_with_context(pipe, ctx_buf, ctx_len);
    }

    st->last_predict = predicted;

    /* 5. 결과 기록 */
    if (out) {
        out->input          = byte;
        out->predicted      = predicted;
        out->prev_predicted = prev_pred;
        out->corrected      = corrected;
        out->ctx_len        = ctx_len;
        out->match_depth    = (uint8_t)pipe->stats.longest_match;

        /* confidence: 현재 문맥의 n-gram 빈도 기반 */
        if (predicted && pipe->ngram) {
            uint32_t freq = 0;
            for (uint8_t n = ctx_len; n >= 1; n--) {
                uint8_t tmp = ng_predict(pipe->ngram, ctx_buf + (ctx_len - n), n, &freq);
                if (tmp == predicted && freq > 0) break;
            }
            out->confidence = (uint8_t)(freq > 255 ? 255 : freq);
        } else {
            out->confidence = 0;
        }
    }

    return predicted;
}

int sj_ai_pipe_peek_ahead(SjAiPipeline *pipe,
                          uint8_t *out_buf, uint32_t out_max,
                          const SjLens *lens)
{
    if (!pipe || !out_buf || !out_max) return 0;
    if (pipe->state != SJ_PIPE_BUILT && pipe->state != SJ_PIPE_READY) return 0;

    SjStreamState *st = &pipe->stream;
    uint8_t depth = pipe->config.ngram_depth;

    /* 현재 윈도우 복사 (peek는 윈도우를 변경하지 않음) */
    uint8_t window[SJ_NGRAM_MAX_N];
    uint8_t win_len = cw_get(&st->window, window, depth);

    uint32_t out_len = 0;
    uint32_t max_pred = pipe->config.predict_length;
    if (max_pred > out_max) max_pred = out_max;

    for (uint32_t p = 0; p < max_pred; p++) {
        uint8_t next;
        if (lens) {
            next = predict_with_lens(pipe, window, win_len, lens);
        } else {
            next = sj_ai_pipe_predict_with_context(pipe, window, win_len);
        }
        if (!next) break;
        out_buf[out_len++] = next;

        /* 윈도우 슬라이드 (로컬 복사본만) */
        if (win_len >= depth) {
            memmove(window, window + 1, win_len - 1);
            window[win_len - 1] = next;
        } else {
            window[win_len++] = next;
        }
    }
    return (int)out_len;
}

void sj_ai_pipe_stream_stats(const SjAiPipeline *pipe, SjStreamStats *out) {
    if (!pipe || !out) return;
    const SjStreamState *st = &pipe->stream;
    out->total_fed = st->total_fed;
    out->total_predictions = st->total_predictions;
    out->correct_predictions = st->correct_predictions;
    out->corrections = st->total_predictions - st->correct_predictions;
    out->accuracy_pct = (st->total_predictions > 0)
        ? (uint8_t)((st->correct_predictions * 100) / st->total_predictions)
        : 0;
}

/* ══ 렌즈 시스템 ═══════════════════════════════════ */

static const SjLens LENS_PRESETS[SJ_LENS_COUNT] = {
    [SJ_LENS_ENERGY]   = { .w_energy=100, .w_recency=  0, .w_tick=  0, .w_data= 0, .w_depth=  0 },
    [SJ_LENS_RECENT]   = { .w_energy= 20, .w_recency=100, .w_tick=  0, .w_data= 0, .w_depth=  0 },
    [SJ_LENS_FAST]     = { .w_energy= 20, .w_recency=  0, .w_tick=100, .w_data= 0, .w_depth=  0 },
    [SJ_LENS_CREATIVE] = { .w_energy= 10, .w_recency=  0, .w_tick=  0, .w_data= 0, .w_depth=100 },
    [SJ_LENS_BALANCED] = { .w_energy= 40, .w_recency= 20, .w_tick= 10, .w_data= 5, .w_depth= 25 },
    [SJ_LENS_CUSTOM]   = { .w_energy= 40, .w_recency= 20, .w_tick= 10, .w_data= 5, .w_depth= 25 },
};

SjLens sj_lens_preset(SjLensPreset preset) {
    if (preset >= SJ_LENS_COUNT) preset = SJ_LENS_BALANCED;
    return LENS_PRESETS[preset];
}

int32_t sj_lens_score(const SjLens *lens, const SjActiveCell *cell) {
    if (!lens || !cell) return 0;
    /*
     * 복합 점수 (정수 연산만, DK-2 준수):
     *   G값: 높을수록 확신 → × w_energy
     *   Y위치: 캔버스 아래 = 최근 학습 → (1024-Y) × w_recency
     *   틱순서: 낮을수록 빨리 활성화 → (256-tick) × w_tick
     *   R값: 데이터 순서 → R × w_data
     *   전파깊이: DICT=0→직관, SEQ=2→창의 → depth × w_depth
     */
    int32_t score = 0;
    score += (int32_t)cell->G * lens->w_energy;
    score += (int32_t)(1024 - cell->y) * lens->w_recency;
    score += (int32_t)(256 - (cell->tick & 0xFF)) * lens->w_tick;
    score += (int32_t)cell->R * lens->w_data;
    score += (int32_t)cell->depth * lens->w_depth;
    return score;
}

int sj_ai_pipe_collect_active(const SjAiPipeline *pipe,
                              SjActiveCell *out, int out_max)
{
    if (!pipe || !pipe->engine || !out || out_max <= 0) return 0;

    const Cell *cells = pipe->engine->cells;
    int count = 0;
    uint32_t tick_order = 0;

    /* Dictionary Zone 스캔 */
    for (uint32_t y = CC_AI_DICT_Y0;
         y < CC_AI_DICT_Y0 + CC_AI_DICT_H && count < out_max; y++) {
        for (uint32_t x = CC_AI_DICT_X0;
             x < CC_AI_DICT_X0 + CC_AI_DICT_W && count < out_max; x++) {
            uint32_t idx = y * CANVAS_W + x;
            Cell c = cells[idx];
            if (c.G > 0) {
                SjActiveCell *ac = &out[count++];
                ac->idx   = idx;
                ac->x     = (uint16_t)x;
                ac->y     = (uint16_t)y;
                ac->B     = c.B;
                ac->G     = c.G;
                ac->R     = c.R;
                ac->tick  = tick_order++;

                /* 전파 깊이: 셀 타입으로 추정 */
                switch (c.B) {
                    case CC_AI_DICT:   ac->depth = 0; break;
                    case CC_AI_ASSOC:  ac->depth = 1; break;
                    case CC_AI_SEQ:    ac->depth = 2; break;
                    case CC_AI_OUTPUT: ac->depth = 3; break;
                    default:           ac->depth = 0; break;
                }
            }
        }
    }
    return count;
}

/*
 * 렌즈 기반 n-gram 예측:
 * 같은 n-gram 후보들의 점수를 렌즈로 재계산해서 다른 결과 선택.
 *
 * 핵심: n-gram 테이블에서 context에 대한 모든 후보(next_byte)를 꺼내고,
 * 각 후보의 DICT 셀 정보로 렌즈 점수를 계산.
 * 최종 점수 = ngram_freq × 기본 + lens_score × 보정.
 */
static uint8_t predict_with_lens(SjAiPipeline *pipe,
                                 const uint8_t *ctx, uint8_t ctx_len,
                                 const SjLens *lens)
{
    if (!pipe || !pipe->ngram || !ctx || !ctx_len || !lens) return 0;

    uint8_t depth = pipe->config.ngram_depth;
    if (ctx_len > depth) ctx_len = depth;

    /* 각 가능한 next에 대해 복합 점수 계산 */
    int32_t best_score = -1;
    uint8_t best_next = 0;

    const Cell *cells = pipe->engine->cells;

    for (uint8_t n = ctx_len; n >= 1; n--) {
        const uint8_t *sub = ctx + (ctx_len - n);
        bool found_any = false;

        /* 이 문맥 길이에서 모든 후보 수집 */
        for (uint32_t bi = 0; bi < SJ_NGRAM_BUCKETS; bi++) {
            int32_t idx = pipe->ngram->buckets[bi];
            while (idx >= 0) {
                const SjNgramEntry *e = &pipe->ngram->pool[idx];
                if (e->ctx_len == n && memcmp(e->ctx, sub, n) == 0 &&
                    e->freq >= pipe->config.seq_threshold) {

                    /* 후보의 DICT 셀 정보로 렌즈 점수 계산 */
                    uint32_t dict_idx = cc_ai_dict_idx(e->next_byte, 0);
                    Cell dc = cells[dict_idx];

                    SjActiveCell ac = {
                        .idx   = dict_idx,
                        .x     = (uint16_t)(CC_AI_DICT_X0 + e->next_byte),
                        .y     = (uint16_t)CC_AI_DICT_Y0,
                        .B     = dc.B,
                        .G     = dc.G > 0 ? dc.G : (uint8_t)(e->freq > 255 ? 255 : e->freq),
                        .R     = e->next_byte,
                        .depth = 0,
                        .tick  = 0
                    };

                    /* 복합 점수: n-gram 빈도 × 100 + 렌즈 점수 */
                    int32_t score = (int32_t)e->freq * 100 + sj_lens_score(lens, &ac);

                    /* 같은 문맥 길이 우선 (긴 매칭 보너스) */
                    score += (int32_t)n * 1000;

                    if (score > best_score) {
                        best_score = score;
                        best_next = e->next_byte;
                    }
                    found_any = true;
                }
                idx = e->chain;
            }
        }

        if (found_any) break; /* 가장 긴 매칭에서 결과를 찾았으면 폴백 중단 */
    }

    return best_next;
}

int sj_ai_pipe_query_lens(SjAiPipeline *pipe,
                          const uint8_t *input, uint32_t input_len,
                          const SjLens *lens,
                          uint8_t *out_buf, uint32_t out_max,
                          uint8_t *confidence)
{
    if (!pipe || !input || !out_buf || !out_max || !lens) return -1;
    if (pipe->state != SJ_PIPE_BUILT && pipe->state != SJ_PIPE_READY) return -2;

    EngineContext *ctx = pipe->engine;
    pipe->state = SJ_PIPE_READY;

    /* AI-Canvas 활성화 */
    cc_ai_reset_context(&pipe->ai);
    for (uint32_t i = 0; i < input_len; i++)
        cc_ai_feed_token(&pipe->ai, input[i], CC_AI_DELTA_DEFAULT);
    cc_ai_propagate(&pipe->ai);
    (void)cc_ai_infer(&pipe->ai, ctx);
    if (confidence) *confidence = pipe->ai.top_confidence;

    /* 렌즈 기반 시퀀스 예측 */
    uint32_t out_len = 0;
    uint32_t max_pred = pipe->config.predict_length;
    if (max_pred > out_max) max_pred = out_max;

    if (input_len > 0) {
        uint8_t depth = pipe->config.ngram_depth;
        uint8_t window[SJ_NGRAM_MAX_N];
        uint8_t win_len = 0;

        uint32_t start = (input_len > depth) ? input_len - depth : 0;
        for (uint32_t i = start; i < input_len && win_len < SJ_NGRAM_MAX_N; i++)
            window[win_len++] = input[i];

        for (uint32_t p = 0; p < max_pred; p++) {
            uint8_t next = predict_with_lens(pipe, window, win_len, lens);
            if (!next) break;
            out_buf[out_len++] = next;

            if (win_len >= depth) {
                memmove(window, window + 1, win_len - 1);
                window[win_len - 1] = next;
            } else {
                window[win_len++] = next;
            }
        }
    }

    pipe->stats.queries_answered++;
    return (int)out_len;
}

/* ══ 브랜치 앙상블 ════════════════════════════════= */

int sj_ai_pipe_query_branched(SjAiPipeline *pipe,
                              const uint8_t *input, uint32_t input_len,
                              const SjLensPreset *lenses, int n_branches,
                              SjBranchResult *results, int *best_idx)
{
    if (!pipe || !input || !lenses || !results || n_branches <= 0) return 0;
    if (n_branches > SJ_BRANCH_MAX) n_branches = SJ_BRANCH_MAX;

    int32_t best_score = -1;
    int     best = 0;

    for (int b = 0; b < n_branches; b++) {
        SjLens lens = sj_lens_preset(lenses[b]);
        SjBranchResult *r = &results[b];

        r->lens_used = lenses[b];
        r->confidence = 0;

        int len = sj_ai_pipe_query_lens(pipe, input, input_len,
                                        &lens, r->answer, 63,
                                        &r->confidence);
        r->answer_len = len > 0 ? len : 0;
        if (r->answer_len < 64) r->answer[r->answer_len] = '\0';

        /* 브랜치 총점: 응답 길이 × 100 + 확신도 */
        r->total_score = (int32_t)r->answer_len * 100 + (int32_t)r->confidence;

        if (r->total_score > best_score) {
            best_score = r->total_score;
            best = b;
        }
    }

    if (best_idx) *best_idx = best;
    return n_branches;
}

/* ══ 진단 ══════════════════════════════════════════ */

uint32_t sj_ai_pipe_active_count(const SjAiPipeline *pipe) {
    if (!pipe || !pipe->engine) return 0;
    uint32_t count = 0;
    const Cell *c = pipe->engine->cells;
    uint32_t tot = CANVAS_W * CANVAS_H;
    for (uint32_t y = CC_AI_DICT_Y0; y < CC_AI_DICT_Y0 + CC_AI_DICT_H; y++)
        for (uint32_t x = CC_AI_DICT_X0; x < CC_AI_DICT_X0 + CC_AI_DICT_W; x++) {
            uint32_t i = y * CANVAS_W + x;
            if (i < tot && c[i].G > 0) count++;
        }
    for (uint32_t y = CC_AI_OUT_Y0; y < CC_AI_OUT_Y0 + CC_AI_OUT_H; y++)
        for (uint32_t x = CC_AI_OUT_X0; x < CC_AI_OUT_X0 + CC_AI_OUT_W; x++) {
            uint32_t i = y * CANVAS_W + x;
            if (i < tot && c[i].G > 0) count++;
        }
    return count;
}

int sj_ai_pipe_stats_str(const SjAiPipeline *pipe, char *buf, int buf_size) {
    if (!pipe || !buf || buf_size < 1) return -1;
    const SjPipeStats *s = &pipe->stats;
    const char *st;
    switch (pipe->state) {
        case SJ_PIPE_EMPTY: st="EMPTY"; break; case SJ_PIPE_LEARNING: st="LEARNING"; break;
        case SJ_PIPE_BUILT: st="BUILT"; break; case SJ_PIPE_READY: st="READY"; break;
        default: st="?"; break;
    }
    return snprintf(buf, (size_t)buf_size,
        "SJ-AI Pipeline [%s]  (ngram_depth=%u)\n"
        "  Fed:     %u bytes (%u unique tokens)\n"
        "  Cells:   DICT=%u  ASSOC=%u  SEQ=%u  (total=%u)\n"
        "  N-gram:  %u entries in hash table\n"
        "  Active:  %u cells (G>0)\n"
        "  Queries: %u answered (longest_match=%u)\n",
        st, pipe->config.ngram_depth,
        s->total_bytes_fed, s->unique_tokens,
        s->dict_cells_created, s->assoc_cells_created, s->seq_cells_created,
        s->dict_cells_created + s->assoc_cells_created + s->seq_cells_created,
        s->ngram_entries, sj_ai_pipe_active_count(pipe),
        s->queries_answered, s->longest_match);
}

int sj_ai_pipe_dump_active(const SjAiPipeline *pipe, char *buf, int buf_size) {
    if (!pipe || !pipe->engine || !buf || buf_size < 1) return -1;
    int w = 0; const Cell *cells = pipe->engine->cells;
    w += snprintf(buf+w, (size_t)(buf_size-w), "Active cells (G>0):\n");
    uint32_t shown = 0;
    for (uint32_t y = CC_AI_DICT_Y0; y < CC_AI_DICT_Y0+CC_AI_DICT_H && w < buf_size-40; y++)
        for (uint32_t x = CC_AI_DICT_X0; x < CC_AI_DICT_X0+CC_AI_DICT_W; x++) {
            uint32_t i = y*CANVAS_W+x; Cell c = cells[i];
            if (c.G > 0 && w < buf_size-60) {
                const char *ts = c.B==CC_AI_DICT?"DICT":c.B==CC_AI_ASSOC?"ASSC":
                    c.B==CC_AI_SEQ?"SEQ":c.B==CC_AI_OUTPUT?"OUT":"???";
                w += snprintf(buf+w,(size_t)(buf_size-w),"  (%u,%u) %s R='%c' G=%u\n",
                    x,y,ts,(c.R>=0x20&&c.R<0x7F)?c.R:'.',c.G);
                if (++shown >= 32) goto done;
            }
        }
done:
    if (!shown) w += snprintf(buf+w,(size_t)(buf_size-w),"  (none)\n");
    return w;
}
