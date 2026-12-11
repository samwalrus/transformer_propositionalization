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
    use_edge_bias: bool = True
    use_table_emb: bool = True
    use_input_gate: bool = False  # Optional per-witem soft vocabulary gate for cost bias
    temperature: float = 1.0      # Cross-attention logit temperature


@dataclass
class SQRTOutput:
    """Forward pass outputs including soft subgroup memberships and attention rollout."""

    logits: torch.Tensor             # (B, K) pre-sigmoid subgroup membership logits
    memberships: torch.Tensor        # (B, K) soft subgroup memberships s_k(x) in [0, 1]
    cross_attn: torch.Tensor         # (B, K, M) sparse cross-attention weights alpha_{k, i}
    rollout_attn: torch.Tensor       # (B, K, M) end-to-end attention rollout tilde{alpha}_{k, i}
    self_attn_layers: List[torch.Tensor]  # List[L] of (B, H, M, M) self-attention maps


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
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_edge_bias = use_edge_bias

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
                )
                for _ in range(config.n_layers)
            ]
        )

        self.out_norm = nn.LayerNorm(d)

        # K learnable subgroup query vectors Q_sub in R^{K x d}
        self.subgroup_queries = nn.Parameter(torch.randn(config.num_subgroups, d) * 0.05)
        self.sub_key_proj = nn.Linear(d, d, bias=False)
        self.sub_val_proj = nn.Linear(d, d, bias=False)

        # Per-slot linear readout w_k^T u_k(x) + c_k -> soft subgroup membership s_k(x)
        self.slot_weights = nn.Parameter(torch.randn(config.num_subgroups, d) * (1.0 / math.sqrt(d)))
        self.slot_bias = nn.Parameter(torch.zeros(config.num_subgroups))

    def forward(
        self,
        token_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        edge_matrix: Optional[torch.Tensor] = None,
        table_ids: Optional[torch.Tensor] = None,
        compute_rollout: bool = True,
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

        # Sparse cross-attention from K subgroup queries to contextualized witems
        k_sub = self.sub_key_proj(h)  # (B, M, d)
        v_sub = self.sub_val_proj(h)  # (B, M, d)

        # (B, K, M)
        cross_logits = torch.einsum("kd,bmd->bkm", self.subgroup_queries, k_sub) / (
            math.sqrt(self.config.d_model) * self.config.temperature
        )
        cross_mask = attention_mask[:, None, :].expand(bsz, self.config.num_subgroups, seq_len)
        cross_attn = masked_sparse_normalize(
            cross_logits,
            mask=cross_mask,
            mode=self.config.pooling_attn,
            dim=-1,
        )  # (B, K, M)

        # Pooled existential representation u_k(x) = sum_i alpha_{k, i} v_i
        pooled = torch.einsum("bkm,bmd->bkd", cross_attn, v_sub)  # (B, K, d)
        logits = torch.einsum("bkd,kd->bk", pooled, self.slot_weights) + self.slot_bias[None, :]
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
            self_attn_layers=self_attn_layers,
        )
