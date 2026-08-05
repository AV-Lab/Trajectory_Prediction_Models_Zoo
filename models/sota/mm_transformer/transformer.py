"""Transformer blocks used by mmTransformer."""

import torch
import torch.nn as nn


class TransformerEncoder(nn.Module):
    """Pre-norm self-attention stack with padding-mask support."""

    def __init__(self, model_dim, num_heads, feedforward_dim, num_layers, dropout):
        """Initialize the encoder from YAML-resolved dimensions."""
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=int(model_dim),
            nhead=int(num_heads),
            dim_feedforward=int(feedforward_dim),
            dropout=float(dropout),
            batch_first=True,
            norm_first=True,
            activation="relu",
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=int(num_layers),
            norm=nn.LayerNorm(int(model_dim)),
            enable_nested_tensor=False,
        )

    def forward(self, tokens, mask):
        """Encode ``tokens [B,S,D]`` and return tensors with the same shape."""
        if tokens.size(1) == 0:
            return tokens
        valid = mask.to(dtype=torch.bool)
        safe_valid = valid.clone()
        empty = ~safe_valid.any(dim=-1)
        if empty.any():
            safe_valid[empty, 0] = True
            tokens = tokens.clone()
            tokens[empty] = 0.0
        output = self.encoder(tokens, src_key_padding_mask=~safe_valid)
        return output * valid.unsqueeze(-1).to(dtype=output.dtype)


class TransformerDecoder(nn.Module):
    """Cross-attention decoder that can expose every layer output."""

    def __init__(self, model_dim, num_heads, feedforward_dim, num_layers, dropout):
        """Initialize independent decoder layers."""
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(
                model_dim, num_heads, feedforward_dim, dropout
            )
            for _ in range(int(num_layers))
        ])
        self.norm = nn.LayerNorm(int(model_dim))

    def forward(
        self,
        query,
        memory,
        memory_mask,
        query_position=None,
        skip_first_self_attention=False,
    ):
        """Decode queries and return final plus non-final layer outputs."""
        valid = memory_mask.to(dtype=torch.bool)
        safe_valid = valid.clone()
        empty = ~safe_valid.any(dim=-1)
        if empty.any():
            safe_valid[empty, 0] = True
            memory = memory.clone()
            memory[empty] = 0.0
        output = query
        intermediate = []
        for layer_index, layer in enumerate(self.layers):
            output = layer(
                output,
                memory,
                memory_key_padding_mask=~safe_valid,
                query_position=query_position,
                skip_self_attention=bool(skip_first_self_attention and layer_index == 0),
            )
            intermediate.append(self.norm(output))
        return self.norm(output), intermediate[:-1]


class TransformerDecoderLayer(nn.Module):
    """Pre-norm decoder layer with persistent learned proposal positions."""

    def __init__(self, model_dim, num_heads, feedforward_dim, dropout):
        """Initialize self-attention, cross-attention, and feed-forward blocks."""
        super().__init__()
        width = int(model_dim)
        probability = float(dropout)
        self.self_attention = nn.MultiheadAttention(
            width, int(num_heads), dropout=probability, batch_first=True
        )
        self.cross_attention = nn.MultiheadAttention(
            width, int(num_heads), dropout=probability, batch_first=True
        )
        self.linear1 = nn.Linear(width, int(feedforward_dim))
        self.linear2 = nn.Linear(int(feedforward_dim), width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.norm3 = nn.LayerNorm(width)
        self.dropout1 = nn.Dropout(probability)
        self.dropout2 = nn.Dropout(probability)
        self.dropout3 = nn.Dropout(probability)
        self.activation = nn.ReLU()

    def forward(
        self,
        query,
        memory,
        memory_key_padding_mask,
        query_position=None,
        skip_self_attention=False,
    ):
        """Refine proposal tokens while adding proposal positions to queries/keys."""
        position = 0.0 if query_position is None else query_position
        if not skip_self_attention:
            normalized = self.norm1(query)
            attended, _ = self.self_attention(
                normalized + position,
                normalized + position,
                normalized,
                need_weights=False,
            )
            query = query + self.dropout1(attended)
        normalized = self.norm2(query)
        attended, _ = self.cross_attention(
            normalized + position,
            memory,
            memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=False,
        )
        query = query + self.dropout2(attended)
        normalized = self.norm3(query)
        feedforward = self.linear2(self.dropout3(self.activation(self.linear1(normalized))))
        return query + self.dropout3(feedforward)
