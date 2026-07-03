#pragma once

#include "llama-hparams.h"
#include "llama.h"

#include <cstdint>
#include <map>
#include <vector>

struct llama_ubatch;

struct llama_toba_engram_hash_result {
    // Head-major I32 layout for a GGML tensor with shape [n_tokens, total_heads].
    std::vector<int32_t> shifted_indices;
    // Head-major I32 layout for the previous timestep's bigram heads:
    // shape [n_tokens, n_heads].
    std::vector<int32_t> prev_bigram_shifted_indices;
    // F32 mask with shape [n_tokens], 1.0 when the previous bigram exists.
    std::vector<float> prev_bigram_mask;
    int64_t n_tokens = 0;
    int64_t total_heads = 0;
    int64_t n_bigram_heads = 0;
};

llama_toba_engram_hash_result llama_toba_engram_hash_tokens(
        const llama_hparams_toba_engram & hp,
        const llama_token * tokens,
        int64_t n_tokens);

class llama_toba_engram_state {
public:
    llama_toba_engram_hash_result hash_ubatch(
            const llama_hparams_toba_engram & hp,
            const llama_ubatch & ubatch);

    void reset();

private:
    struct seq_state {
        bool initialized = false;
        llama_pos last_pos = -1;
        std::vector<llama_token> recent_tokens;
    };

    std::map<llama_seq_id, seq_state> seqs;
};
