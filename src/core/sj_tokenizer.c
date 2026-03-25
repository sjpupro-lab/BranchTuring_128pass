/*
 * sj_tokenizer.c — 바이트 → 단어 → 토큰 ID + 단어 n-gram
 */
#include "../include/sj_tokenizer.h"
#include <string.h>
#include <stdio.h>

/* ── 해시 (FNV-1a) ────────────────────────────────── */
static uint32_t tok_hash(const char *s, uint8_t len) {
    uint32_t h = 2166136261u;
    for (uint8_t i = 0; i < len; i++) { h ^= (uint8_t)s[i]; h *= 16777619u; }
    return h;
}

static uint32_t wng_hash(const uint16_t *ids, uint8_t len, uint16_t next) {
    uint32_t h = 2166136261u;
    for (uint8_t i = 0; i < len; i++) { h ^= ids[i]; h *= 16777619u; }
    h ^= next; h *= 16777619u;
    return h;
}

/* ── 단어 경계 판별 ───────────────────────────────── */
static bool is_word_char(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_' || c >= 0x80; /* UTF-8 연속 바이트 포함 */
}

/* ══ 토크나이저 ═══════════════════════════════════ */

void sj_tok_init(SjTokenizer *tok) {
    memset(tok, 0, sizeof(*tok));
    for (uint32_t i = 0; i < SJ_TOK_HASH_BUCKETS; i++) tok->hash[i] = -1;

    /* 예약 토큰 등록 */
    /* 0 = UNKNOWN (비어있음) */
    tok->vocab[0].id = 0; strcpy(tok->vocab[0].word, "<UNK>"); tok->vocab[0].len = 5;
    tok->vocab[1].id = 1; strcpy(tok->vocab[1].word, " ");     tok->vocab[1].len = 1;
    tok->vocab[2].id = 2; strcpy(tok->vocab[2].word, "\n");    tok->vocab[2].len = 1;
    tok->vocab_used = SJ_TOK_RESERVED;
}

void sj_tok_reset(SjTokenizer *tok) { sj_tok_init(tok); }

uint16_t sj_tok_lookup(const SjTokenizer *tok, const char *word, uint8_t len) {
    if (!tok || !word || !len) return SJ_TOK_UNKNOWN;
    uint32_t h = tok_hash(word, len) & (SJ_TOK_HASH_BUCKETS - 1);
    int32_t idx = tok->hash[h];
    while (idx >= 0) {
        const SjVocabEntry *e = &tok->vocab[idx];
        if (e->len == len && memcmp(e->word, word, len) == 0)
            return e->id;
        idx = e->hash_chain;
    }
    return SJ_TOK_UNKNOWN;
}

uint16_t sj_tok_encode(SjTokenizer *tok, const char *word, uint8_t len) {
    if (!tok || !word || !len) return SJ_TOK_UNKNOWN;
    if (len >= SJ_TOK_MAX_WORD_LEN) len = SJ_TOK_MAX_WORD_LEN - 1;

    /* 기존 조회 */
    uint16_t existing = sj_tok_lookup(tok, word, len);
    if (existing != SJ_TOK_UNKNOWN) {
        tok->vocab[existing].freq++;
        return existing;
    }

    /* 새 등록 */
    if (tok->vocab_used >= SJ_TOK_VOCAB_SIZE) return SJ_TOK_UNKNOWN; /* 사전 가득 */

    uint16_t id = tok->vocab_used;
    SjVocabEntry *e = &tok->vocab[id];
    memcpy(e->word, word, len);
    e->word[len] = '\0';
    e->len = len;
    e->id = id;
    e->freq = 1;

    /* 해시 등록 */
    uint32_t h = tok_hash(word, len) & (SJ_TOK_HASH_BUCKETS - 1);
    e->hash_chain = tok->hash[h];
    tok->hash[h] = (int32_t)id;

    tok->vocab_used++;
    return id;
}

const char* sj_tok_decode(const SjTokenizer *tok, uint16_t id) {
    if (!tok || id >= tok->vocab_used) return "<UNK>";
    return tok->vocab[id].word;
}

int sj_tok_tokenize(SjTokenizer *tok, const uint8_t *data, uint32_t len,
                    uint16_t *out_ids, uint32_t out_max)
{
    if (!tok || !data || !out_ids || !out_max) return 0;

    uint32_t out_count = 0;
    tok->word_len = 0;

    for (uint32_t i = 0; i <= len && out_count < out_max; i++) {
        uint8_t c = (i < len) ? data[i] : 0; /* 끝에서 flush용 */
        bool wc = (i < len) && is_word_char(c);

        if (wc) {
            /* 단어 문자 → 버퍼에 축적 */
            if (tok->word_len < SJ_TOK_MAX_WORD_LEN - 1) {
                tok->word_buf[tok->word_len++] = (char)c;
            }
        } else {
            /* 비단어 문자 또는 끝 → 축적된 단어 발행 */
            if (tok->word_len > 0) {
                uint16_t id = sj_tok_encode(tok, tok->word_buf, tok->word_len);
                out_ids[out_count++] = id;
                tok->word_len = 0;
                tok->total_tokens++;
            }

            /* 구분자 자체도 토큰으로 발행 */
            if (i < len && out_count < out_max) {
                if (c == ' ' || c == '\t') {
                    out_ids[out_count++] = SJ_TOK_SPACE;
                    tok->total_tokens++;
                } else if (c == '\n' || c == '\r') {
                    out_ids[out_count++] = SJ_TOK_NEWLINE;
                    tok->total_tokens++;
                } else {
                    /* 구두점 등: 1글자 토큰으로 등록 */
                    char punct[2] = { (char)c, '\0' };
                    uint16_t id = sj_tok_encode(tok, punct, 1);
                    out_ids[out_count++] = id;
                    tok->total_tokens++;
                }
            }
        }
    }
    return (int)out_count;
}

int sj_tok_detokenize(const SjTokenizer *tok, const uint16_t *ids, uint32_t count,
                      char *out_buf, uint32_t out_max)
{
    if (!tok || !ids || !out_buf || !out_max) return 0;
    uint32_t written = 0;
    for (uint32_t i = 0; i < count && written < out_max - 1; i++) {
        const char *word = sj_tok_decode(tok, ids[i]);
        uint32_t wlen = (uint32_t)strlen(word);
        if (written + wlen >= out_max) break;
        memcpy(out_buf + written, word, wlen);
        written += wlen;
    }
    out_buf[written] = '\0';
    return (int)written;
}

int sj_tok_stats_str(const SjTokenizer *tok, char *buf, int buf_size) {
    if (!tok || !buf || buf_size < 1) return -1;
    /* 상위 10 빈도 단어 찾기 */
    uint16_t top[10]; uint32_t top_f[10];
    memset(top_f, 0, sizeof(top_f));
    for (uint16_t i = SJ_TOK_RESERVED; i < tok->vocab_used; i++) {
        uint32_t f = tok->vocab[i].freq;
        for (int k = 0; k < 10; k++) {
            if (f > top_f[k]) {
                memmove(top + k + 1, top + k, (9 - k) * sizeof(uint16_t));
                memmove(top_f + k + 1, top_f + k, (9 - k) * sizeof(uint32_t));
                top[k] = i; top_f[k] = f; break;
            }
        }
    }
    int w = snprintf(buf, (size_t)buf_size,
        "Tokenizer: %u words, %u total tokens\n  Top words: ",
        tok->vocab_used - SJ_TOK_RESERVED, tok->total_tokens);
    for (int k = 0; k < 10 && top_f[k] > 0 && w < buf_size - 30; k++) {
        w += snprintf(buf + w, (size_t)(buf_size - w), "'%s'(%u) ",
                      tok->vocab[top[k]].word, top_f[k]);
    }
    if (w < buf_size - 1) { buf[w++] = '\n'; buf[w] = '\0'; }
    return w;
}

/* ══ 단어 n-gram ══════════════════════════════════ */

void sj_wng_init(SjWordNgramTable *wng) {
    memset(wng->pool, 0, sizeof(wng->pool));
    for (uint32_t i = 0; i < SJ_WNGRAM_BUCKETS; i++) wng->buckets[i] = -1;
    wng->pool_used = 0; wng->total_updates = 0;
}

void sj_wng_update(SjWordNgramTable *wng, const uint16_t *ctx, uint8_t ctx_len,
                   uint16_t next_token)
{
    if (!wng || !ctx || !ctx_len || ctx_len > SJ_WNGRAM_MAX_N) return;
    uint32_t h = wng_hash(ctx, ctx_len, next_token) & (SJ_WNGRAM_BUCKETS - 1);

    /* 기존 조회 */
    int32_t idx = wng->buckets[h];
    while (idx >= 0) {
        SjWordNgramEntry *e = &wng->pool[idx];
        if (e->ctx_len == ctx_len && e->next_token == next_token &&
            memcmp(e->ctx, ctx, ctx_len * sizeof(uint16_t)) == 0) {
            e->freq++; wng->total_updates++; return;
        }
        idx = e->chain;
    }

    if (wng->pool_used >= SJ_WNGRAM_POOL_SIZE) return;
    SjWordNgramEntry *e = &wng->pool[wng->pool_used];
    memcpy(e->ctx, ctx, ctx_len * sizeof(uint16_t));
    e->ctx_len = ctx_len; e->next_token = next_token; e->freq = 1;
    e->chain = wng->buckets[h]; wng->buckets[h] = (int32_t)wng->pool_used;
    wng->pool_used++; wng->total_updates++;
}

uint16_t sj_wng_predict(const SjWordNgramTable *wng, const uint16_t *ctx,
                        uint8_t ctx_len, uint32_t min_freq, uint32_t *out_freq)
{
    if (!wng || !ctx || !ctx_len) return SJ_TOK_UNKNOWN;
    if (ctx_len > SJ_WNGRAM_MAX_N) ctx_len = SJ_WNGRAM_MAX_N;

    /* 가장 긴 문맥부터 폴백 */
    for (uint8_t n = ctx_len; n >= 1; n--) {
        const uint16_t *sub = ctx + (ctx_len - n);
        uint16_t best = SJ_TOK_UNKNOWN;
        uint32_t best_f = 0;

        for (uint32_t bi = 0; bi < SJ_WNGRAM_BUCKETS; bi++) {
            int32_t idx = wng->buckets[bi];
            while (idx >= 0) {
                const SjWordNgramEntry *e = &wng->pool[idx];
                if (e->ctx_len == n &&
                    memcmp(e->ctx, sub, n * sizeof(uint16_t)) == 0 &&
                    e->freq > best_f) {
                    best_f = e->freq; best = e->next_token;
                }
                idx = e->chain;
            }
        }
        if (best != SJ_TOK_UNKNOWN && best_f >= min_freq) {
            if (out_freq) *out_freq = best_f;
            return best;
        }
    }
    if (out_freq) *out_freq = 0;
    return SJ_TOK_UNKNOWN;
}

void sj_wwin_init(SjWordWindow *w) { memset(w, 0, sizeof(*w)); }

void sj_wwin_push(SjWordWindow *w, uint16_t token) {
    w->buf[w->pos] = token;
    w->pos = (w->pos + 1) % SJ_WNGRAM_MAX_N;
    if (w->len < SJ_WNGRAM_MAX_N) w->len++;
}

uint8_t sj_wwin_get(const SjWordWindow *w, uint16_t *out, uint8_t max) {
    uint8_t n = w->len < max ? w->len : max;
    if (!n) return 0;
    uint8_t start = (w->len < SJ_WNGRAM_MAX_N) ? 0 : w->pos;
    for (uint8_t i = 0; i < n; i++)
        out[i] = w->buf[(start + (w->len - n) + i) % SJ_WNGRAM_MAX_N];
    return n;
}

int sj_wng_stats_str(const SjWordNgramTable *wng, char *buf, int buf_size) {
    if (!wng || !buf || buf_size < 1) return -1;
    return snprintf(buf, (size_t)buf_size,
        "Word N-gram: %u entries, %u updates\n",
        wng->pool_used, wng->total_updates);
}
