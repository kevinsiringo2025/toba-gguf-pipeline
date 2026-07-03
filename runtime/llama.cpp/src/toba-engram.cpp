#include "toba-engram.h"

#include "llama-batch.h"

#include <stdexcept>
#include <vector>

static int64_t toba_positive_mod_i64(int64_t value, int64_t mod) {
    int64_t result = value % mod;
    return result < 0 ? result + mod : result;
}

static void toba_validate_hash_hparams(const llama_hparams_toba_engram & hp) {
    if (hp.max_ngram < 2 || hp.max_ngram > LLAMA_TOBA_ENGRAM_MAX_NGRAM) {
        throw std::runtime_error("invalid TOBA Engram max_ngram");
    }
    if (hp.n_heads == 0 || hp.total_heads == 0 || hp.total_heads > LLAMA_TOBA_ENGRAM_MAX_HEADS) {
        throw std::runtime_error("invalid TOBA Engram head count");
    }
    if (hp.total_heads != (hp.max_ngram - 1) * hp.n_heads) {
        throw std::runtime_error("invalid TOBA Engram total_heads");
    }
}

static std::vector<int64_t> toba_head_offsets(const llama_hparams_toba_engram & hp) {
    std::vector<int64_t> offsets(hp.total_heads, 0);
    int64_t current_offset = 0;
    for (uint32_t head = 0; head < hp.total_heads; ++head) {
        offsets[head] = current_offset;
        current_offset += hp.head_vocab_sizes[head];
    }

    return offsets;
}

static int32_t toba_shifted_hash(
        const llama_hparams_toba_engram & hp,
        const std::vector<int64_t> & offsets,
        uint32_t ngram,
        uint32_t head,
        const llama_token * ngram_tokens) {
    uint64_t mix = uint64_t(int64_t(ngram_tokens[0])) * uint64_t(hp.hash_multipliers[0]);
    for (uint32_t k = 1; k < ngram; ++k) {
        mix ^= uint64_t(int64_t(ngram_tokens[k])) * uint64_t(hp.hash_multipliers[k]);
    }

    const int64_t signed_mix = int64_t(mix);
    const int64_t hash = toba_positive_mod_i64(signed_mix, hp.head_vocab_sizes[head]);
    return int32_t(hash + offsets[head]);
}

static void toba_hash_one_position(
        const llama_hparams_toba_engram & hp,
        const std::vector<int64_t> & offsets,
        const llama_token * window,
        llama_toba_engram_hash_result & out,
        int64_t token_index) {
    uint32_t head_offset = 0;
    for (uint32_t ngram = 2; ngram <= hp.max_ngram; ++ngram) {
        for (uint32_t local_head = 0; local_head < hp.n_heads; ++local_head) {
            const uint32_t head = head_offset + local_head;
            out.shifted_indices[size_t(head * out.n_tokens + token_index)] =
                toba_shifted_hash(hp, offsets, ngram, head, window);
        }

        head_offset += hp.n_heads;
    }
}

static void toba_hash_prev_bigram(
        const llama_hparams_toba_engram & hp,
        const std::vector<int64_t> & offsets,
        const llama_token prev_token,
        const llama_token prev_prev_token,
        llama_toba_engram_hash_result & out,
        int64_t token_index) {
    const llama_token bigram[2] = { prev_token, prev_prev_token };
    for (uint32_t local_head = 0; local_head < hp.n_heads; ++local_head) {
        out.prev_bigram_shifted_indices[size_t(local_head * out.n_tokens + token_index)] =
            toba_shifted_hash(hp, offsets, 2, local_head, bigram);
    }
}

static llama_toba_engram_hash_result toba_alloc_hash_result(
        const llama_hparams_toba_engram & hp,
        int64_t n_tokens) {
    llama_toba_engram_hash_result out;
    out.n_tokens = n_tokens;
    out.total_heads = hp.total_heads;
    out.n_bigram_heads = hp.n_heads;
    out.shifted_indices.resize(size_t(n_tokens * hp.total_heads));
    out.prev_bigram_shifted_indices.resize(size_t(n_tokens * hp.n_heads));
    out.prev_bigram_mask.resize(size_t(n_tokens), 0.0f);

    return out;
}

llama_toba_engram_hash_result llama_toba_engram_hash_tokens(
        const llama_hparams_toba_engram & hp,
        const llama_token * tokens,
        int64_t n_tokens) {
    toba_validate_hash_hparams(hp);
    const auto offsets = toba_head_offsets(hp);
    auto out = toba_alloc_hash_result(hp, n_tokens);

    std::vector<llama_token> recent;
    recent.reserve(hp.max_ngram);

    for (int64_t t = 0; t < n_tokens; ++t) {
        llama_token window[LLAMA_TOBA_ENGRAM_MAX_NGRAM] = {};
        window[0] = tokens[t];
        for (uint32_t k = 1; k < hp.max_ngram; ++k) {
            window[k] = recent.size() >= k ? recent[recent.size() - k] : llama_token(hp.pad_token_id);
        }

        toba_hash_one_position(hp, offsets, window, out, t);

        if (!recent.empty()) {
            out.prev_bigram_mask[size_t(t)] = 1.0f;
            const llama_token prev_token      = recent.back();
            const llama_token prev_prev_token = recent.size() >= 2 ? recent[recent.size() - 2] : llama_token(hp.pad_token_id);
            toba_hash_prev_bigram(hp, offsets, prev_token, prev_prev_token, out, t);
        }

        recent.push_back(tokens[t]);
        if (recent.size() > hp.max_ngram) {
            recent.erase(recent.begin());
        }
    }

    return out;
}

llama_toba_engram_hash_result llama_toba_engram_state::hash_ubatch(
        const llama_hparams_toba_engram & hp,
        const llama_ubatch & ubatch) {
    toba_validate_hash_hparams(hp);
    if (ubatch.token == nullptr) {
        throw std::runtime_error("TOBA Engram currently requires token input");
    }

    const auto offsets = toba_head_offsets(hp);
    auto out = toba_alloc_hash_result(hp, ubatch.n_tokens);

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_seq_id seq_id =
            ubatch.n_seq_id && ubatch.n_seq_id[i] > 0 && ubatch.seq_id && ubatch.seq_id[i]
                ? ubatch.seq_id[i][0]
                : 0;

        seq_state & seq = seqs[seq_id];
        const llama_pos pos =
            ubatch.pos != nullptr
                ? ubatch.pos[i]
                : (seq.initialized ? seq.last_pos + 1 : llama_pos(i));

        if (!seq.initialized || pos <= seq.last_pos || pos != seq.last_pos + 1) {
            seq.recent_tokens.clear();
        }

        llama_token window[LLAMA_TOBA_ENGRAM_MAX_NGRAM] = {};
        window[0] = ubatch.token[i];
        for (uint32_t k = 1; k < hp.max_ngram; ++k) {
            window[k] = seq.recent_tokens.size() >= k
                ? seq.recent_tokens[seq.recent_tokens.size() - k]
                : llama_token(hp.pad_token_id);
        }

        toba_hash_one_position(hp, offsets, window, out, i);

        if (!seq.recent_tokens.empty()) {
            out.prev_bigram_mask[size_t(i)] = 1.0f;
            const llama_token prev_token      = seq.recent_tokens.back();
            const llama_token prev_prev_token = seq.recent_tokens.size() >= 2
                ? seq.recent_tokens[seq.recent_tokens.size() - 2]
                : llama_token(hp.pad_token_id);
            toba_hash_prev_bigram(hp, offsets, prev_token, prev_prev_token, out, i);
        }

        seq.initialized = true;
        seq.last_pos = pos;
        seq.recent_tokens.push_back(ubatch.token[i]);
        if (seq.recent_tokens.size() > hp.max_ngram) {
            seq.recent_tokens.erase(seq.recent_tokens.begin());
        }
    }

    return out;
}

void llama_toba_engram_state::reset() {
    seqs.clear();
}
