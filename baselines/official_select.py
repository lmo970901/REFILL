#!/usr/bin/env python3
"""
Scoring and selection code copied VERBATIM from the official repositories
(TASK_question_aware_baselines.md, user decision 2026-10-27). Each function
body below is the official code line for line; only a `def` wrapper is
added so our harnesses can call it, and the names the official code reads
from its surroundings (self.*, loop variables) become arguments with the
SAME names. Our harnesses only decide at which layer to call these and how
the KV cache is handled.

Sources (fetched 2026-10-27, copies under external/official/):
  FastV        github.com/pkunlp-icler/FastV  @ d1659729b5bf1be225e99ee15783deeea80f63b1
               src/transformers/src/transformers/models/llama/modeling_llama.py,
               LlamaModel.forward, lines 775-783 (attention-mask implementation;
               the inplace branch, lines 738-746, has the same five lines).
               No licence file in the repository.
  PyramidDrop  github.com/Cooperx521/PyramidDrop @ 6444f304aee4b7edcb022839fb9e8cd07859704a
               llava/model/modeling_llama_pdrop.py, LlamaModel.pdrop_rank_drop,
               lines 1306-1307 (stage sizes) and 1390-1407 (inference query row,
               attention, rank); stage setting llava/eval/model_vqa_loader.py
               lines 94-96 and scripts/v1_5/pdrop_eval/*.sh
               (--layer_list '[8,16,24]' --image_token_ratio_list "[0.5,0.25,0.125]",
               1.0 inserted in front). MIT licence.
  VisionZip    github.com/dvlab-research/VisionZip @ 8f86b55c6f000eb033e6912538af2dd7dcb30502
               visionzip/clip_encoder.py, CLIPVisionTower_VisionZip.forward,
               lines 49-83 (LLaVA / CLIP); Qwen2_5_VL/qwen2_5vl_visionzip.py,
               lines 1916-1943 and 1955-1959 (Qwen2.5-VL); visionzip/llava_arch.py lines 43-80
               (restore_image_features_sorted, LLaVA-NeXT anyres placement). Apache-2.0 licence.

Adaptations the official code needs on our models, done by the CALLER (not here):
  - grouped-query attention: the official PyramidDrop matmul assumes as many key
    heads as query heads (Llama-2); the caller passes keys after repeat_kv.
  - q_norm / k_norm (InternVL3.5's Qwen3 LLM) and the model's own rotary
    embedding are applied by the caller before the q/k states are passed in.
  - positions stay ORIGINAL in every model (user decision), so the rotary
    phases are those of the original positions, not PyramidDrop's renumbered ones.
"""
import math

import torch
import torch.nn as nn

# PyramidDrop official stage setting (model_vqa_loader.py 95-96 + pdrop_eval/*.sh)
PDROP_LAYER_LIST_32 = [8, 16, 24]
PDROP_RATIO_LIST = [1.0, 0.5, 0.25, 0.125]


def fastv_select(last_layer_attention, SYS_LENGTH, IMAGE_TOKEN_LENGTH, ATTENTION_RANK):
    """FastV: last_layer_attention = attention weights of layer AGG_LAYER-1
    ([batch, heads, q_len, kv_len]); returns top_attention_rank_index
    (absolute sequence indices, unsorted, as the official code leaves them)."""
    # --- verbatim, modeling_llama.py 777-783 ---
    last_layer_attention_avg = torch.mean(last_layer_attention, dim=1)[0]
    # generate new attention mask based on the average attention, sample the top ATTENTION_RANK tokens with highest attention
    last_layer_attention_avg_last_tok = last_layer_attention_avg[-1]
    # get the attention in image token
    last_layer_attention_avg_last_tok_image = last_layer_attention_avg_last_tok[SYS_LENGTH:SYS_LENGTH+IMAGE_TOKEN_LENGTH]
    # get the indexs of the top ATTENTION_RANK tokens
    top_attention_rank_index = last_layer_attention_avg_last_tok_image.topk(ATTENTION_RANK).indices + SYS_LENGTH
    # --- end verbatim ---
    return top_attention_rank_index


def pdrop_stage_sizes(image_token_ratio_list, cur_num, image_tokens_orig):
    """PyramidDrop: (image_tokens, keep_length) of stage cur_num. image_tokens_orig
    is the official self.image_tokens (the ORIGINAL image-token counts)."""
    # --- verbatim, modeling_llama_pdrop.py 1306-1307 (self.* -> arguments) ---
    image_tokens = [int(cur_image_token * image_token_ratio_list[cur_num]) for cur_image_token in image_tokens_orig]
    keep_length = [int(cur_image_token * image_token_ratio_list[cur_num + 1]) for cur_image_token in image_tokens_orig]
    # --- end verbatim ---
    return image_tokens, keep_length


def pdrop_select(query_states, cur_query_states, cur_key_states, cur_eager_attention_mask,
                 head_dim, prompt_len, image_tokens, keep_length, image_index, i=0):
    """PyramidDrop inference ranking for sample i. cur_query_states /
    cur_key_states: [heads, seq, head_dim] of the layer being entered, over the
    CURRENT (already reduced) sequence; cur_eager_attention_mask: [1, seq, seq]
    additive causal mask; prompt_len: the official self.prompt_len (text length);
    image_index: start of the image span. Returns top_rank_index (absolute,
    sorted)."""
    # --- verbatim, modeling_llama_pdrop.py 1390-1407 (self.prompt_len -> prompt_len) ---
    prompt_total_len = prompt_len[i] + image_tokens[i]
    text_query_states = cur_query_states[:,prompt_total_len-1,:].unsqueeze(1)
    text_eager_attention_mask = cur_eager_attention_mask[:,prompt_total_len-1,:].unsqueeze(1)

    # calculate attention map
    attn_weights = torch.matmul(text_query_states, cur_key_states.transpose(1, 2)) / math.sqrt(head_dim) #(num_head, text_token,seq_len)
    attn_weights = attn_weights + text_eager_attention_mask
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype) #(num_head, text_token,seq_len)

    attention_avg_head = torch.mean(attn_weights, dim=0) # ave across heads
    attention_avg_head = attention_avg_head[:,image_index:image_index+image_tokens[i]] # select image token as keys
    attention_avg_text = torch.mean(attention_avg_head, dim=0) # (576)


    # rank and drop by attention score
    top_rank_index = attention_avg_text.topk(keep_length[i]).indices
    top_rank_index = top_rank_index + image_index
    top_rank_index= top_rank_index.sort().values
    # --- end verbatim ---
    return top_rank_index


def visionzip_clip_select(attn_weights, hidden_states, metric, dominant_num, contextual_num):
    """VisionZip on a CLIP tower with a [CLS] token at index 0: attn_weights
    [B, heads, 1+N, 1+N] of the penultimate block, hidden_states [B, 1+N, D] its
    output, metric [B, 1+N, d] the block's keys averaged over heads.
    Returns (all_indices, target_indices, hidden_states_save): dominant indices
    (with the CLS index 0 first), contextual targets (indices into the
    non-dominant tokens) and the official output tokens."""
    # --- verbatim, clip_encoder.py 49-83 ---
    ## Dominant Visual Tokens
    cls_idx = 0
    cls_attention = attn_weights[:, :, cls_idx, cls_idx+1:]
    cls_attention_sum = cls_attention.sum(dim=1)
    topk_indices = cls_attention_sum.topk(dominant_num, dim=1).indices + 1
    all_indices = torch.cat([torch.zeros((hidden_states.shape[0], 1), dtype=topk_indices.dtype, device=topk_indices.device), topk_indices], dim=1)

    mask = torch.ones_like(hidden_states[:, :, 0], dtype=torch.bool, device=metric.device).scatter_(1, all_indices, False)
    dominant_tokens = hidden_states.masked_select(~mask.unsqueeze(-1)).view(hidden_states.shape[0], dominant_num + 1, hidden_states.shape[2])

    ### Filter
    metric_filtered = metric[mask].view(hidden_states.shape[0], hidden_states.shape[1] - (dominant_num + 1), metric.shape[2])

    hidden_states_filtered = hidden_states.masked_select(mask.unsqueeze(-1)).view(hidden_states.shape[0], hidden_states.shape[1] - (dominant_num +1), hidden_states.shape[2])

    metric_normalized = metric_filtered / metric_filtered.norm(dim=-1, keepdim=True)

    ## Contextual Visual Tokens
    step = max(1, metric_normalized.shape[1] // contextual_num)
    target_indices = torch.arange(0, metric_normalized.shape[1], step, device=metric_normalized.device)[:contextual_num]
    target_tokens = metric_normalized[:, target_indices, :]

    tokens_to_merge = metric_normalized[:, ~torch.isin(torch.arange(metric_normalized.shape[1], device=metric_normalized.device), target_indices), :]
    similarity = torch.bmm(tokens_to_merge, target_tokens.transpose(1, 2))
    assign_one_hot = torch.zeros(tokens_to_merge.shape[0], tokens_to_merge.shape[1], contextual_num, dtype=hidden_states_filtered.dtype, device=metric_normalized.device)
    assign_one_hot.scatter_(2, similarity.argmax(dim=2).unsqueeze(-1), 1)
    counts = assign_one_hot.sum(dim=1).clamp(min=1).unsqueeze(-1)
    hidden_to_merge = hidden_states_filtered[:, ~torch.isin(torch.arange(hidden_states_filtered.shape[1], device=hidden_states_filtered.device), target_indices), :]
    aggregated_hidden = torch.bmm(assign_one_hot.transpose(1, 2), hidden_to_merge) / counts
    target_hidden = hidden_states_filtered[:, target_indices, :]

    contextual_tokens = target_hidden + aggregated_hidden

    # Merge with target hidden states and concatenate
    hidden_states_save = torch.cat([dominant_tokens, contextual_tokens], dim=1)
    # --- end verbatim (the official appends .to(images.dtype)) ---
    return all_indices, target_indices, hidden_states_save


def visionzip_qwen_select(attn_logits, attn_key, image_span_embeds=None):
    """VisionZip on Qwen2.5-VL: attn_logits [N] received attention per merged
    token, attn_key [1, N, d]. Official budget: 65% dominant + 5% contextual.
    image_span_embeds [1, N, D] (the official inputs_embeds[:, first:last+1]):
    when given, also the contextual tokens (lines 1955-1959).
    Returns (topk_indices, select_mask, false_pos, target_indices, contextual_tokens)."""
    # --- verbatim, qwen2_5vl_visionzip.py 1916-1943 ---
    dominant_num = int(0.65 * attn_logits.size(0))
    contextual_num = max(int(0.05 * attn_logits.size(0)),1)
    topk_values, topk_indices = torch.topk(attn_logits, dominant_num)

    mask = torch.zeros_like(attn_logits, dtype=torch.bool)
    mask[topk_indices] = True
    contextual_mask = ~mask
    metric_filtered = attn_key[:,contextual_mask]
    metric_normalized = metric_filtered / metric_filtered.norm(dim=-1, keepdim=True)
    del attn_key, metric_filtered

    ## Contextual Visual Tokens
    step = max(1, metric_normalized.shape[1] // contextual_num)
    target_indices = torch.arange(0, metric_normalized.shape[1], step, device=metric_normalized.device)[:contextual_num]
    target_tokens = metric_normalized[:, target_indices, :]

    tokens_to_merge = metric_normalized[:, ~torch.isin(torch.arange(metric_normalized.shape[1], device=metric_normalized.device), target_indices), :]
    similarity = torch.bmm(tokens_to_merge, target_tokens.transpose(1, 2))
    assign_one_hot = torch.zeros(tokens_to_merge.shape[0], tokens_to_merge.shape[1], contextual_num, dtype=attn_logits.dtype, device=metric_normalized.device)
    assign_one_hot.scatter_(2, similarity.argmax(dim=2).unsqueeze(-1), 1)
    counts = assign_one_hot.sum(dim=1).clamp(min=1).unsqueeze(-1)

    select_mask = torch.zeros_like(attn_logits, dtype=torch.bool)
    select_mask[topk_indices] = True

    false_pos = (~select_mask).nonzero(as_tuple=True)[0]

    select_mask[false_pos[target_indices]] = True
    # --- end verbatim ---
    contextual_tokens = None
    if image_span_embeds is not None:
        # --- verbatim, qwen2_5vl_visionzip.py 1955-1959 (inputs_embeds[:, first:last+1] -> image_span_embeds) ---
        hidden_states_filtered = image_span_embeds[:,contextual_mask]
        hidden_to_merge = hidden_states_filtered[:, ~torch.isin(torch.arange(hidden_states_filtered.shape[1], device=hidden_states_filtered.device), target_indices), :]
        aggregated_hidden = torch.bmm(assign_one_hot.transpose(1, 2), hidden_to_merge) / counts
        target_hidden = hidden_states_filtered[:, target_indices, :]  
        
        contextual_tokens = target_hidden + aggregated_hidden
        # --- end verbatim ---
    return topk_indices, select_mask, false_pos, target_indices, contextual_tokens


class _ImageNewlineHolder:
    """stands in for `self` (the official method reads self.model.image_newline)"""

    def __init__(self, image_newline):
        self.model = type("M", (), {"image_newline": image_newline})()


def visionzip_llava_restore(image_newline, image_feature, cur_keep_idx, width, height):
    """VisionZip on LLaVA-NeXT (anyres, spatial_unpad): official placement of the grid crops' tokens.
    image_feature [crops, 1+dominant+contextual, D] (projector output of the selected tokens),
    cur_keep_idx [crops, 1+dominant] (CLS index 0 first). Returns the grid part of the image sequence:
    dominant tokens in canvas raster order (no unpad, no newline), then each crop's CLS, then the
    contextual tokens. The base image (crop 0) is prepended by the caller, as the official
    prepare_inputs_labels_for_multimodal_visionzip does."""
    self = _ImageNewlineHolder(image_newline)
    # --- verbatim, visionzip/llava_arch.py 43-80 (restore_image_features_sorted body) ---
   
    num_img, total_patches, feature_dim = image_feature.shape
    num_keep = cur_keep_idx.shape[1]  
    num_extra = total_patches - num_keep  


    cur_keep_idx_sorted, _ = cur_keep_idx.sort(dim=1)  # [num_img, num_keep]
    cur_keep_idx_sorted_restore = cur_keep_idx_sorted[:, 1:]-1

    restored_features = torch.zeros((num_img, 576, feature_dim), device=image_feature.device, dtype=image_feature.dtype)  # [num_img, total_patches, feature_dim]

    mask = torch.zeros(num_img, 576, dtype=torch.bool, device=image_feature.device)
    mask.scatter_(1, cur_keep_idx_sorted_restore, True)  

    kept_features = image_feature[:, 1:num_keep, :]  
    restored_features[mask] = kept_features.reshape(-1, feature_dim)  
    

    assert width * height == restored_features.shape[0], "width * height must equal num_img"
    restored_features = restored_features.view(height, width, 24, 24, feature_dim)  # [height, width, 24, 24, feature_dim]
    restored_features = restored_features.permute(0, 2, 1, 3, 4).contiguous()  # [height, 24, width, 24, feature_dim]
    restored_features = restored_features.view(height, 24, width * 24, feature_dim)  # [height, 24, width*24, feature_dim]
    restored_features = restored_features.view(height * 24, width * 24, feature_dim)  # [height*24, width*24, feature_dim]
    image_newline_expanded = self.model.image_newline.view(1, 1, feature_dim).expand(height * 24, 1, feature_dim).to(restored_features.device)  # [height*24, 1, feature_dim]
    grid_with_newline = restored_features

    mask = mask.view(height, width, 24, 24)  # [height, width, 24, 24]
    mask = mask.permute(0, 2, 1, 3).contiguous()  # [height, 24, width, 24]
    mask = mask.view(height * 24, width * 24)  # [height*24, width*24]

    mask_all = mask

    image_feature_select = grid_with_newline[mask_all]
    raw_img_feature_merge = image_feature[:,-num_extra:,].reshape(-1, feature_dim)
    cls_img_feature_merge = image_feature[:,0,]

    image_feature_select = torch.cat([image_feature_select, cls_img_feature_merge, raw_img_feature_merge])
    return image_feature_select
    # --- end verbatim ---

