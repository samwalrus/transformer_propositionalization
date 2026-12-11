"""SQRT: Sparse Subgroup-Query Relational Transformer over entity-indexed atomic witems."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from sqrt_sd.data.witemizer import (
    EDGE_FK_CHILD_TO_PARENT,
    EDGE_FK_PARENT_TO_CHILD,
    EDGE_OTHER,
    EDGE_SAME_ENTITY,
    EDGE_SAME_TABLE,
    EDGE_SELF,
    EDGE_TYPE_NAMES,
)
from sqrt_sd.models.sparse_attn import masked_sparse_normalize


@dataclass
class SQRTConfig:
    """Hyperparameters for the Sparse Subgroup-Query Relational Transformer."""

    vocab_size: int
    num_tables: int
    num_edge_types: int = len(EDGE_TYPE_NAMES)
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    num_subgroups: int = 1
    dropout: float = 0.1
    pooling_attn: str = "entmax15"  # "softmax" | "entmax15" | "sparsemax"
    pooling_agg: str = "existential"  # "existential" (exists/MAX) | "mean" (gated AVG) | "sum" (gated COUNT/SUM) | "hybrid"
    use_edge_bias: bool = True
    strict_schema_mask: bool = True  # Restrict self-attention strictly to schema-valid joins (self/same_entity/FK)
    use_table_emb: bool = True
    use_input_gate: bool = False  # Optional per-witem soft vocabulary gate for cost bias
    temperature: float = 1.0      # Cross-attention logit temperature


@dataclass
class SQRTOutput:
    """Forward pass outputs including soft subgroup memberships, value scores, and rollout."""

    logits: torch.Tensor             # (B, K) pre-sigmoid subgroup membership logits
    memberships: torch.Tensor        # (B, K) soft subgroup memberships s_k(x) in [0, 1]
    cross_attn: torch.Tensor         # (B, K, M) sparse cross-attention weights alpha_{k, i}
    rollout_attn: torch.Tensor       # (B, K, M) end-to-end attention rollout tilde{alpha}_{k, i}
    token_val_scores: torch.Tensor   # (B, K, M) per-token readout value score w_k^T v_i
    self_attn_layers: List[torch.Tensor]  # List[L] of (B, H, M, M) self-attention maps
    agg_weights: Optional[torch.Tensor] = None  # (K, 3) optional [existential, mean, sum] weights in hybrid mode


class RelationalSelfAttentionBlock(nn.Module):
    """Pre-LN dyadic relational self-attention block with learnable schema edge bias b(R_ij)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        num_edge_types: int,
        dropout: float = 0.1,
        use_edge_bias: bool = True,
        strict_schema_mask: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_edge_bias = use_edge_bias
        self.strict_schema_mask = strict_schema_mask

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        if use_edge_bias:
            # Learnable per-head scalar bias per relational edge type (soft Metagol metarule prior).
            # Initialized to favor valid schema joins (same_entity and direct FK links) so sparse
            # attention starts on schema-valid paths rather than averaging over distractor tokens.
            self.edge_bias = nn.Embedding(num_edge_types, n_heads)
            with torch.no_grad():
                self.edge_bias.weight.zero_()
                prior = {
                    EDGE_OTHER: -1.5,
                    EDGE_SELF: 0.5,
                    EDGE_SAME_ENTITY: 2.0,
                    EDGE_FK_PARENT_TO_CHILD: 2.0,
                    EDGE_FK_CHILD_TO_PARENT: 2.0,
                    EDGE_SAME_TABLE: -1.0,
                }
                for etype, val in prior.items():
                    if etype < num_edge_types:
                        self.edge_bias.weight[etype].fill_(val)
        else:
            self.edge_bias = None

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor,
        edge_matrix: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: (B, M, d) token representations
            attention_mask: (B, M) bool mask (True = valid token)
            edge_matrix: (B, M, M) long relational edge type IDs
        """
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # each (B, M, H, d_h)
        q = q.transpose(1, 2)        # (B, H, M, d_h)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, H, M, M)

        if self.use_edge_bias and self.edge_bias is not None and edge_matrix is not None:
            # edge_bias(edge_matrix): (B, M, M, H) -> (B, H, M, M)
            bias = self.edge_bias(edge_matrix).permute(0, 3, 1, 2)
            scores = scores + bias
            if self.strict_schema_mask:
                # Schema-valid Metarule restriction: tokens may only attend along self,
                # same_entity, or direct FK links (blocking unlinked register-token leakage).
                valid_edge = (
                    (edge_matrix == EDGE_SELF)
                    | (edge_matrix == EDGE_SAME_ENTITY)
                    | (edge_matrix == EDGE_FK_PARENT_TO_CHILD)
                    | (edge_matrix == EDGE_FK_CHILD_TO_PARENT)
                )  # (B, M, M)
                scores = scores.masked_fill(~valid_edge[:, None, :, :], -1e9)

        # Mask invalid key positions
        key_mask = attention_mask[:, None, None, :]  # (B, 1, 1, M)
        scores = scores.masked_fill(~key_mask, -1e9)
        attn = F.softmax(scores, dim=-1)
        # Zero out invalid query rows to keep rollout clean
        attn = attn * attention_mask[:, None, :, None].to(attn.dtype)
        attn_dropped = self.attn_drop(attn)

        ctx = torch.matmul(attn_dropped, v)  # (B, H, M, d_h)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.resid_drop(self.out_proj(ctx))
        x = x + self.ffn(self.norm2(x))
        # Zero padded token vectors
        x = x * attention_mask[:, :, None].to(x.dtype)
        return x, attn


class SQRTModel(nn.Module):
    """Sparse Subgroup-Query Relational Transformer (SQRT).

    Performs entity-indexed relational composition across L dyadic self-attention layers
    with schema edge biases R_ij, followed by sparse cross-attention pooling (alpha-Entmax /
    Sparsemax) with K learnable subgroup queries (differentiable existential quantification).
    """

    def __init__(self, config: SQRTConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model

        self.token_emb = nn.Embedding(config.vocab_size, d, padding_idx=0)
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.token_emb.weight[0].zero_()

        if config.use_table_emb:
            # +1 slot for padding/unknown table (-1 mapped to 0)
            self.table_emb = nn.Embedding(config.num_tables + 1, d, padding_idx=0)
            nn.init.normal_(self.table_emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.table_emb.weight[0].zero_()
        else:
            self.table_emb = None

        if config.use_input_gate:
            # Optional learnable per-witem vocabulary gate g(w) in (0, 1)
            self.vocab_gate_logits = nn.Parameter(torch.full((config.vocab_size,), 2.0))
        else:
            self.vocab_gate_logits = None

        self.in_norm = nn.LayerNorm(d)
        self.in_drop = nn.Dropout(config.dropout)

        self.layers = nn.ModuleList(
            [
                RelationalSelfAttentionBlock(
                    d_model=d,
                    n_heads=config.n_heads,
                    d_ff=config.d_ff,
                    num_edge_types=config.num_edge_types,
                    dropout=config.dropout,
                    use_edge_bias=config.use_edge_bias,
                    strict_schema_mask=config.strict_schema_mask,
                )
                for _ in range(config.n_layers)
            ]
        )

        self.out_norm = nn.LayerNorm(d)

        # Monotone sparse-max existential pooling over K learnable subgroup witness heads:
        #   z_{k,i} = MLP_witness(h_i)_k   (O(1) variance, nonlinear witness predicate)
        #   alpha_k = Entmax15(z_k / T)
        #   logit_k(x) = scale_k * sum_i alpha_{k,i} * z_{k,i} + c_k
        # Strictly monotone in max_i z_{k,i} (scale_k > 0), eliminating both zero-value
        # attention sinks and De Morgan universal-negation shortcuts by construction!
        self.witness_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, config.num_subgroups),
        )
        self.slot_log_scale = nn.Parameter(torch.zeros(config.num_subgroups))
        self.slot_bias = nn.Parameter(torch.zeros(config.num_subgroups))

        # Optional differentiable complex-aggregate heads (gated AVG and gated COUNT/SUM)
        if config.pooling_agg in ("mean", "sum", "hybrid"):
            self.agg_gate_head = nn.Sequential(
                nn.Linear(d, d // 2),
                nn.GELU(),
                nn.Linear(d // 2, config.num_subgroups),
            )
            self.agg_val_head = nn.Sequential(
                nn.Linear(d, d // 2),
                nn.GELU(),
                nn.Linear(d // 2, config.num_subgroups),
            )
            self.agg_mean_scale = nn.Parameter(torch.zeros(config.num_subgroups))
            self.agg_sum_scale = nn.Parameter(torch.zeros(config.num_subgroups))
            self.agg_mix_logits = nn.Parameter(torch.zeros(config.num_subgroups, 3))
        else:
            self.agg_gate_head = None
            self.agg_val_head = None
            self.agg_mean_scale = None
            self.agg_sum_scale = None
            self.agg_mix_logits = None

    def forward(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        edge_matrix: Optional[torch.Tensor] = None,
        table_ids: Optional[torch.Tensor] = None,
        compute_rollout: bool = True,
        pooling_attn_override: Optional[str] = None,
    ) -> SQRTOutput:
        """Forward pass over a mini-batch of entity-indexed atomic witem sets.

        Args:
            token_ids: (B, M) int64 atomic witem IDs (0 = <PAD>)
            attention_mask: (B, M) bool mask (True = valid token)
            edge_matrix: (B, M, M) int64 pairwise relational edge type matrix R_ij
            table_ids: (B, M) int64 originating table IDs (-1 = <PAD>)
        """
        bsz, seq_len = token_ids.shape
        x = self.token_emb(token_ids)

        if self.table_emb is not None and table_ids is not None:
            shifted_tbl = (table_ids + 1).clamp(min=0)
            x = x + self.table_emb(shifted_tbl)

        if self.vocab_gate_logits is not None:
            gates = torch.sigmoid(self.vocab_gate_logits[token_ids]).unsqueeze(-1)
            x = x * gates

        x = self.in_drop(self.in_norm(x))
        x = x * attention_mask[:, :, None].to(x.dtype)

        self_attn_layers: List[torch.Tensor] = []
        for layer in self.layers:
            x, attn = layer(x, attention_mask=attention_mask, edge_matrix=edge_matrix)
            self_attn_layers.append(attn)

        h = self.out_norm(x)  # (B, M, d)

        # Monotone sparse-max existential pooling from K subgroup witness heads over contextualized witems
        # Witness scores z_{k, i} in R: (B, M, K) -> (B, K, M)
        witness_scores = self.witness_head(h).transpose(1, 2)
        cross_logits = witness_scores / self.config.temperature
        cross_mask = attention_mask[:, None, :].expand(bsz, self.config.num_subgroups, seq_len)
        pool_mode = pooling_attn_override or self.config.pooling_attn
        cross_attn = masked_sparse_normalize(
            cross_logits,
            mask=cross_mask,
            mode=pool_mode,
            dim=-1,
        )  # (B, K, M)

        # Positive scale guarantees strict monotonicity (exists e: max_i z_{k, i} > -c_k / scale_k)
        scale = F.softplus(self.slot_log_scale) + 0.5  # (K,) > 0
        token_val_scores = scale[None, :, None] * witness_scores  # (B, K, M)
        ex_score = (cross_attn * token_val_scores).sum(dim=-1)  # (B, K)

        agg_weights: Optional[torch.Tensor] = None
        agg_mode = self.config.pooling_agg
        if agg_mode == "existential" or self.agg_gate_head is None:
            logits = ex_score + self.slot_bias[None, :]
        else:
            m_f = attention_mask[:, None, :].to(h.dtype)  # (B, 1, M)
            gate = torch.sigmoid(self.agg_gate_head(h).transpose(1, 2)) * m_f  # (B, K, M)
            v_agg = self.agg_val_head(h).transpose(1, 2)  # (B, K, M)

            # Gated conditional AVG over matching child tokens: sum(g * v) / (sum(g) + eps)
            g_sum = gate.sum(dim=-1).clamp(min=1e-4)  # (B, K)
            mean_raw = (gate * v_agg).sum(dim=-1) / g_sum
            mean_score = (F.softplus(self.agg_mean_scale) + 0.5)[None, :] * mean_raw

            # Gated conditional COUNT / SUM over matching child tokens: sum(g * softplus(v))
            sum_raw = (gate * F.softplus(v_agg)).sum(dim=-1)
            # Smooth sub-linear scaling keeps gradients well-conditioned across varying counts
            sum_score = (F.softplus(self.agg_sum_scale) + 0.5)[None, :] * torch.log1p(sum_raw)

            if agg_mode == "mean":
                logits = mean_score + self.slot_bias[None, :]
                cross_attn = gate / g_sum.unsqueeze(-1)
                token_val_scores = v_agg
            elif agg_mode == "sum":
                logits = sum_score + self.slot_bias[None, :]
                cross_attn = gate / g_sum.unsqueeze(-1)
                token_val_scores = F.softplus(v_agg)
            else:
                # Hybrid: learnable convex combination of [existential, gated AVG, gated COUNT/SUM]
                agg_weights = F.softmax(self.agg_mix_logits, dim=-1)  # (K, 3)
                stacked = torch.stack([ex_score, mean_score, sum_score], dim=-1)  # (B, K, 3)
                logits = (stacked * agg_weights[None, :, :]).sum(dim=-1) + self.slot_bias[None, :]
                # Blend token attributions so rollout & rule extraction reflect active aggregator
                gate_norm = gate / g_sum.unsqueeze(-1)
                cross_attn = (
                    agg_weights[None, :, 0:1] * cross_attn
                    + (agg_weights[None, :, 1:2] + agg_weights[None, :, 2:3]) * gate_norm
                )

        memberships = torch.sigmoid(logits)

        # Differentiable Attention Rollout: traces attribution from subgroup queries back
        # through all L self-attention layers to the originating atomic witems.
        rollout = cross_attn  # (B, K, M)
        if compute_rollout and self_attn_layers:
            eye = torch.eye(seq_len, device=h.device, dtype=h.dtype).unsqueeze(0)  # (1, M, M)
            for attn in reversed(self_attn_layers):
                # Average across heads: (B, M, M)
                a_bar = attn.mean(dim=1)
                # Account for residual connection (0.5 * I + 0.5 * A_bar), normalized over valid tokens
                joint = 0.5 * eye + 0.5 * a_bar
                joint = joint * attention_mask[:, :, None].to(h.dtype) * attention_mask[:, None, :].to(h.dtype)
                joint = joint / joint.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                rollout = torch.bmm(rollout, joint)

            # Normalize rollout strictly over valid tokens so each row sums to 1
            rollout = rollout * cross_mask.to(rollout.dtype)
            rollout = rollout / rollout.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        return SQRTOutput(
            logits=logits,
            memberships=memberships,
            cross_attn=cross_attn,
            rollout_attn=rollout,
            token_val_scores=token_val_scores,
            self_attn_layers=self_attn_layers,
            agg_weights=agg_weights,
        )
