#include "models.h"

llm_build_toba_gpt2_engram::llm_build_toba_gpt2_engram(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(hparams.toba_engram.use_agglutinative);

    ggml_tensor * cur;
    ggml_tensor * pos;

    ggml_tensor * base_embedding = build_inp_embd(model.tok_embd);
    ggml_tensor * inpL = base_embedding;

    ggml_tensor * inp_pos = build_inp_pos();
    llm_graph_toba_engram_inputs inp_hash = build_inp_toba_engram_hashes();
    auto * inp_attn = build_attn_inp_kv();

    pos = ggml_get_rows(ctx0, model.pos_embd, inp_pos);
    cb(pos, "pos_embd", -1);

    inpL = ggml_add(ctx0, inpL, pos);
    cb(inpL, "inpL", -1);

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        cur = build_norm(inpL,
                model.layers[il].attn_norm,
                model.layers[il].attn_norm_b,
                LLM_NORM, il);
        cb(cur, "attn_norm", il);

        {
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, model.layers[il].wo_b, model.layers[il].wo_s,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur  = ggml_get_rows(ctx0,  cur, inp_out_ids);
            inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpL);
        cb(ffn_inp, "ffn_inp", il);

        {
            cur = build_norm(ffn_inp,
                    model.layers[il].ffn_norm,
                    model.layers[il].ffn_norm_b,
                    LLM_NORM, il);
            cb(cur, "ffn_norm", il);

            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   model.layers[il].ffn_up_b,   NULL,
                    NULL,                      NULL,                        NULL,
                    model.layers[il].ffn_down, model.layers[il].ffn_down_b, NULL,
                    NULL,
                    LLM_FFN_GELU, LLM_FFN_SEQ, il);
            cb(cur, "ffn_out", il);
        }

        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        if (uint32_t(il) == hparams.toba_engram.layer_index) {
            ggml_tensor * engram = build_toba_engram(
                    model,
                    cur,
                    base_embedding,
                    inp_hash.hashes,
                    inp_hash.prev_bigram_hashes,
                    inp_hash.prev_bigram_mask);
            cb(engram, "toba_engram_out", il);
            cur = ggml_add(ctx0, cur, engram);
            cb(cur, "toba_engram_residual", il);
        }

        inpL = cur;
    }

    cur = build_norm(inpL,
            model.output_norm,
            model.output_norm_b,
            LLM_NORM, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

ggml_tensor * llm_build_toba_gpt2_engram::build_toba_engram(
        const llama_model & model,
        ggml_tensor * hidden_states,
        ggml_tensor * base_embedding,
        ggml_tensor * hash_indices,
        ggml_tensor * prev_bigram_hash_indices,
        ggml_tensor * prev_bigram_mask) const {
    const auto & te = hparams.toba_engram;

    GGML_ASSERT(te.use_agglutinative);
    GGML_ASSERT(te.max_ngram == 3);
    GGML_ASSERT(te.n_heads >= 2);
    GGML_ASSERT(te.total_heads == 2 * te.n_heads);
    GGML_ASSERT(te.head_dim * te.n_heads == te.embed_dim);
    GGML_ASSERT(hidden_states->ne[0] == int64_t(hparams.n_embd));
    GGML_ASSERT(base_embedding->ne[0] == int64_t(hparams.n_embd));
    GGML_ASSERT(hash_indices->ne[0] == n_tokens);
    GGML_ASSERT(hash_indices->ne[1] == te.total_heads);
    GGML_ASSERT(prev_bigram_hash_indices->ne[0] == n_tokens);
    GGML_ASSERT(prev_bigram_hash_indices->ne[1] == te.n_heads);
    GGML_ASSERT(prev_bigram_mask->ne[0] == n_tokens);

    const int64_t n_embd       = hparams.n_embd;
    const int64_t embed_dim    = te.embed_dim;
    const int64_t head_dim     = te.head_dim;
    const int64_t heads_per_ng = te.n_heads;
    const int64_t half_heads   = heads_per_ng / 2;
    const int64_t imm_heads    = heads_per_ng - half_heads;

    auto linear = [&](ggml_tensor * w, ggml_tensor * b, ggml_tensor * x, const char * name) {
        ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
        cb(y, name, -1);
        if (b) {
            y = ggml_add(ctx0, y, b);
            cb(y, name, -1);
        }
        return y;
    };

    ggml_tensor * hash_flat = ggml_reshape_1d(ctx0, hash_indices, n_tokens * te.total_heads);
    cb(hash_flat, "toba_hash_flat", -1);

    ggml_tensor * embeddings = ggml_get_rows(ctx0, model.toba_engram_embd, hash_flat);
    embeddings = ggml_reshape_3d(ctx0, embeddings, head_dim, n_tokens, te.total_heads);
    cb(embeddings, "toba_embedding_lookup", -1);

    auto extract_heads = [&](ggml_tensor * source, int64_t head_start, int64_t head_count, const char * name) {
        ggml_tensor * heads = ggml_view_3d(ctx0,
                source,
                head_dim, n_tokens, head_count,
                source->nb[1], source->nb[2],
                size_t(head_start) * source->nb[2]);
        heads = ggml_permute(ctx0, heads, 0, 2, 1, 3);
        heads = ggml_cont_2d(ctx0, heads, head_dim * head_count, n_tokens);
        if (heads->ne[0] < embed_dim) {
            heads = ggml_pad(ctx0, heads, int(embed_dim - heads->ne[0]), 0, 0, 0);
        }
        cb(heads, name, -1);
        return heads;
    };

    ggml_tensor * bigram_h = extract_heads(embeddings, 0,                         half_heads, "toba_bigram_h");
    ggml_tensor * bigram_i = extract_heads(embeddings, half_heads,                imm_heads,  "toba_bigram_i");
    ggml_tensor * context_h = extract_heads(embeddings, heads_per_ng,             half_heads, "toba_context_h");
    ggml_tensor * context_i = extract_heads(embeddings, heads_per_ng + half_heads, imm_heads, "toba_context_i");

    ggml_tensor * prev_hash_flat = ggml_reshape_1d(ctx0, prev_bigram_hash_indices, n_tokens * te.n_heads);
    cb(prev_hash_flat, "toba_prev_bigram_hash_flat", -1);

    ggml_tensor * prev_embeddings = ggml_get_rows(ctx0, model.toba_engram_embd, prev_hash_flat);
    prev_embeddings = ggml_reshape_3d(ctx0, prev_embeddings, head_dim, n_tokens, te.n_heads);
    cb(prev_embeddings, "toba_prev_bigram_embedding_lookup", -1);

    ggml_tensor * bigram_h_prev = extract_heads(prev_embeddings, 0,          half_heads, "toba_bigram_h_prev_raw");
    ggml_tensor * bigram_i_prev = extract_heads(prev_embeddings, half_heads, imm_heads,  "toba_bigram_i_prev_raw");

    ggml_tensor * prev_mask = ggml_reshape_2d(ctx0, prev_bigram_mask, 1, n_tokens);
    cb(prev_mask, "toba_prev_bigram_mask", -1);

    bigram_h_prev = ggml_mul(ctx0, bigram_h_prev, ggml_repeat(ctx0, prev_mask, bigram_h_prev));
    bigram_i_prev = ggml_mul(ctx0, bigram_i_prev, ggml_repeat(ctx0, prev_mask, bigram_i_prev));
    cb(bigram_h_prev, "toba_bigram_h_prev", -1);
    cb(bigram_i_prev, "toba_bigram_i_prev", -1);

    auto compose_trigram = [&](ggml_tensor * b_prev, ggml_tensor * b_curr, ggml_tensor * ctx, const char * name) {
        ggml_tensor * x = ggml_concat(ctx0, b_prev, b_curr, 0);
        x = ggml_concat(ctx0, x, ctx, 0);
        x = ggml_concat(ctx0, x, ctx, 0);
        cb(x, name, -1);

        x = linear(model.toba_engram_trigram_fc0_w, model.toba_engram_trigram_fc0_b, x, "toba_trigram_fc0");
        x = ggml_silu(ctx0, x);
        cb(x, "toba_trigram_silu", -1);

        x = linear(model.toba_engram_trigram_fc3_w, model.toba_engram_trigram_fc3_b, x, "toba_trigram_fc3");
        return x;
    };

    ggml_tensor * trigram_h = compose_trigram(bigram_h_prev, bigram_h, context_h, "toba_trigram_h_input");
    cb(trigram_h, "toba_trigram_h", -1);

    ggml_tensor * trigram_i = compose_trigram(bigram_i_prev, bigram_i, context_i, "toba_trigram_i_input");
    cb(trigram_i, "toba_trigram_i", -1);
    GGML_UNUSED(trigram_i);

    ggml_tensor * trigram_repr = trigram_h;

    ggml_tensor * base_projected = linear(model.toba_engram_base_proj_w, nullptr, base_embedding, "toba_base_projected");

    ggml_tensor * logit_h = linear(model.toba_engram_gate_h_w, model.toba_engram_gate_h_b, trigram_repr, "toba_gate_h_logit");
    ggml_tensor * logit_i = linear(model.toba_engram_gate_i_w, model.toba_engram_gate_i_b, trigram_repr, "toba_gate_i_logit");

    if (te.gate_similarity_weight > 0.0f) {
        ggml_tensor * sim_h = ggml_sum_rows(ctx0, ggml_mul(ctx0, context_h, base_projected));
        ggml_tensor * sim_i = ggml_sum_rows(ctx0, ggml_mul(ctx0, context_i, base_projected));
        if (te.gate_similarity_weight != 1.0f) {
            sim_h = ggml_scale(ctx0, sim_h, te.gate_similarity_weight);
            sim_i = ggml_scale(ctx0, sim_i, te.gate_similarity_weight);
        }
        logit_h = ggml_add(ctx0, logit_h, sim_h);
        logit_i = ggml_add(ctx0, logit_i, sim_i);
        cb(logit_h, "toba_gate_h_logit_sim", -1);
        cb(logit_i, "toba_gate_i_logit_sim", -1);
    }

    ggml_tensor * gate_h_raw;
    ggml_tensor * gate_i_raw;
    if (te.use_softmax_competition) {
        ggml_tensor * gate_logits = ggml_concat(ctx0, logit_h, logit_i, 0);
        cb(gate_logits, "toba_gate_logits", -1);

        ggml_tensor * gate_probs = ggml_soft_max_ext(ctx0, gate_logits, nullptr, 1.0f, 0.0f);
        cb(gate_probs, "toba_gate_probs", -1);

        gate_h_raw = ggml_view_2d(ctx0, gate_probs, 1, n_tokens, gate_probs->nb[1], 0);
        gate_i_raw = ggml_view_2d(ctx0, gate_probs, 1, n_tokens, gate_probs->nb[1], ggml_element_size(gate_probs));
    } else {
        gate_h_raw = ggml_sigmoid(ctx0, logit_h);
        gate_i_raw = ggml_sigmoid(ctx0, logit_i);
    }
    cb(gate_h_raw, "toba_gate_h_raw", -1);
    cb(gate_i_raw, "toba_gate_i_raw", -1);

    ggml_tensor * scale_h = ggml_softplus(ctx0, model.toba_engram_gate_scale_h);
    ggml_tensor * scale_i = ggml_softplus(ctx0, model.toba_engram_gate_scale_i);

    ggml_tensor * gate_h = ggml_mul(ctx0, gate_h_raw, scale_h);
    ggml_tensor * gate_i = ggml_mul(ctx0, gate_i_raw, scale_i);
    cb(gate_h, "toba_gate_h", -1);
    cb(gate_i, "toba_gate_i", -1);

    ggml_tensor * value_h = linear(model.toba_engram_value_history_w, model.toba_engram_value_history_b, context_h, "toba_value_h");
    ggml_tensor * value_i = linear(model.toba_engram_value_immediate_w, model.toba_engram_value_immediate_b, context_i, "toba_value_i");

    ggml_tensor * gated_value = ggml_add(ctx0,
            ggml_mul(ctx0, value_h, gate_h),
            ggml_mul(ctx0, value_i, gate_i));
    cb(gated_value, "toba_gated_value", -1);

    ggml_tensor * conv_in = ggml_rms_norm(ctx0, gated_value, 1.0e-5f);
    conv_in = ggml_mul(ctx0, conv_in, model.toba_engram_shortconv_norm);
    cb(conv_in, "toba_shortconv_norm", -1);

    conv_in = ggml_cont(ctx0, ggml_transpose(ctx0, conv_in));
    cb(conv_in, "toba_shortconv_input", -1);

    ggml_tensor * conv = ggml_conv_1d_dw(ctx0,
            model.toba_engram_shortconv,
            conv_in,
            1,
            int((te.conv_kernel - 1) * te.max_ngram),
            int(te.max_ngram));
    cb(conv, "toba_shortconv_raw", -1);

    conv = ggml_view_2d(ctx0, conv, n_tokens, n_embd, conv->nb[1], 0);
    conv = ggml_cont(ctx0, ggml_transpose(ctx0, conv));
    conv = ggml_silu(ctx0, conv);
    cb(conv, "toba_shortconv_out", -1);

    ggml_tensor * out = ggml_add(ctx0, gated_value, conv);
    cb(out, "toba_engram_full_out", -1);

    GGML_UNUSED(hidden_states);
    return out;
}
