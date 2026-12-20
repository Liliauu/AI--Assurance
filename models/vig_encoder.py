from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import MessagePassing, global_mean_pool, global_max_pool
except Exception as exc:  # pragma: no cover - dependency guard
    MessagePassing = None
    global_mean_pool = None
    global_max_pool = None
    _PYG_IMPORT_ERROR = exc
else:
    _PYG_IMPORT_ERROR = None

_MessagePassingBase = MessagePassing if MessagePassing is not None else nn.Module


@dataclass
class ViGConfig:
    in_dim: int = 256
    hidden_dim: int = 256
    num_classes: int = 7
    depth: int = 4
    dropout: float = 0.1
    num_edge_types: int = 2
    # False drops the graph convolution from every block, leaving each node to be
    # processed independently by the block's feed-forward branch before the same
    # mean/max pooling and head. Depth, normalisation, pooling and head are
    # unchanged, so the comparison against the default isolates *message passing*
    # -- whether nodes exchange information at all -- rather than confounding it
    # with depth or capacity. Defaults to True, so checkpoints saved before this
    # field existed reconstruct with the original behaviour.
    use_graph_conv: bool = True
    # Edge-family gate applied to the relative neighbour feature.
    #   "sigmoid"  -- gate = sigmoid(embedding). With default initialisation the
    #                 embedding is ~N(0,1), so the gate starts near 0.5 and is
    #                 randomly channel-dependent: relative neighbour information
    #                 is halved and unevenly distorted before any learning.
    #   "residual" -- gate = 1 + tanh(embedding) with the embedding initialised
    #                 to zero, so the gate is exactly 1 at step 0 and the block
    #                 starts as an ungated max-relative convolution. The gate
    #                 can still learn to suppress (towards 0) or amplify
    #                 (towards 2) either edge family.
    # Legacy default so pre-existing checkpoints reconstruct identically; the
    # CLI defaults to "residual".
    edge_gate: str = "sigmoid"


def _require_pyg() -> None:
    if MessagePassing is None:
        raise ImportError("torch_geometric is required for ViGEncoder.") from _PYG_IMPORT_ERROR


class MaxRelativeGraphConv(_MessagePassingBase):
    """Max-relative graph convolution: aggregate relative neighbor messages, then update."""

    def __init__(self, channels: int, dropout: float = 0.1, num_edge_types: int = 2,
                 edge_gate: str = "sigmoid") -> None:
        _require_pyg()
        super().__init__(aggr="max")
        if edge_gate not in {"sigmoid", "residual"}:
            raise ValueError("edge_gate must be 'sigmoid' or 'residual'")
        self.edge_gate = edge_gate
        self.edge_type_gate = nn.Embedding(num_edge_types, channels)
        if edge_gate == "residual":
            nn.init.zeros_(self.edge_type_gate.weight)
        self.message_mlp = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels, channels),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels, channels),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        aggregated = self.propagate(edge_index, x=x, edge_type=edge_type)
        return self.update_mlp(torch.cat([x, aggregated], dim=-1))

    def message(
        self,
        x_i: torch.Tensor,
        x_j: torch.Tensor,
        edge_type: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        relative = x_j - x_i
        if edge_type is not None:
            raw = self.edge_type_gate(edge_type.long())
            gate = (1.0 + torch.tanh(raw)) if self.edge_gate == "residual" else torch.sigmoid(raw)
            relative = relative * gate
        return self.message_mlp(torch.cat([x_i, relative], dim=-1))


class FeedForward(nn.Module):
    def __init__(self, channels: int, expansion: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        hidden = channels * expansion
        self.net = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, channels),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ViGBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        dropout: float = 0.1,
        num_edge_types: int = 2,
        use_graph_conv: bool = True,
        edge_gate: str = "sigmoid",
    ) -> None:
        super().__init__()
        self.use_graph_conv = use_graph_conv
        self.norm1 = nn.LayerNorm(channels) if use_graph_conv else None
        self.graph_conv = (
            MaxRelativeGraphConv(channels, dropout, num_edge_types, edge_gate)
            if use_graph_conv else None
        )
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = FeedForward(channels, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.use_graph_conv:
            x = x + self.graph_conv(self.norm1(x), edge_index, edge_type)
        x = x + self.ffn(self.norm2(x))
        return x


class ViGEncoder(nn.Module):
    """Visual graph encoder for graph-level skin lesion classification."""

    def __init__(self, config: ViGConfig) -> None:
        super().__init__()
        _require_pyg()
        self.config = config
        self.input_proj = nn.Sequential(
            nn.Linear(config.in_dim, config.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(config.hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [
                ViGBlock(config.hidden_dim, config.dropout, config.num_edge_types,
                         config.use_graph_conv, config.edge_gate)
                for _ in range(config.depth)
            ]
        )
        self.norm = nn.LayerNorm(config.hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.num_classes),
        )
        self.register_buffer("channel_mask", torch.ones(config.hidden_dim))

    def set_pruned_channels(self, channel_indices: torch.Tensor) -> None:
        mask = self.channel_mask.clone()
        mask[channel_indices.to(mask.device).long()] = 0.0
        self.channel_mask.copy_(mask)

    def reset_pruning(self) -> None:
        self.channel_mask.fill_(1.0)

    def forward(self, data) -> Dict[str, torch.Tensor]:
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_type = getattr(data, "edge_type", None)
        x = self.input_proj(x)
        x = x * self.channel_mask.view(1, -1)
        for block in self.blocks:
            x = block(x, edge_index, edge_type)
            x = x * self.channel_mask.view(1, -1)

        node_embeddings = self.norm(x)
        mean_pool = global_mean_pool(node_embeddings, batch)
        max_pool = global_max_pool(node_embeddings, batch)
        classifier_embedding = torch.cat([mean_pool, max_pool], dim=-1)
        logits = self.head(classifier_embedding)
        return {
            "logits": logits,
            "node_embeddings": node_embeddings,
            # What the classification head actually sees: 2 * hidden_dim.
            # Representation-level analyses should use this, so that what is
            # probed is what the decision is made from.
            "classifier_embedding": classifier_embedding,
            # Mean-pooled node state: hidden_dim, and therefore the only one of
            # the two that is commensurate with the hidden_dim-wide
            # channel_mask. Channel-level scoring and pruning must use this.
            "channel_embedding": mean_pool,
            # Backward-compatible alias. It has always been the mean-pooled
            # vector, and the pruning code depends on that width, so it aliases
            # channel_embedding rather than the classifier input. New code
            # should name whichever of the two it means.
            "graph_embedding": mean_pool,
            "batch": batch,
        }

    def predict_proba(self, data) -> torch.Tensor:
        return F.softmax(self.forward(data)["logits"], dim=-1)
