from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F

try:
    from torch_geometric.utils import to_dense_batch
except Exception as exc:  # pragma: no cover - dependency guard
    to_dense_batch = None
    _PYG_IMPORT_ERROR = exc
else:
    _PYG_IMPORT_ERROR = None


EUDERMIC_LABEL = "Eudermic"


def build_label_texts(class_names: Sequence[str], include_eudermic: bool = True) -> List[str]:
    texts = [f"Clinical dermoscopy concept for {name}" for name in class_names]
    if include_eudermic and EUDERMIC_LABEL not in class_names:
        texts.append("Clinical dermoscopy concept for Eudermic healthy skin")
    return texts


def embed_texts_with_openai(
    texts: Sequence[str],
    model: str = "text-embedding-3-large",
    api_key: Optional[str] = None,
) -> torch.Tensor:
    """Online helper for precomputing label embeddings; call once and cache the tensor."""
    from openai import OpenAI  # type: ignore

    client = OpenAI(api_key=api_key)
    response = client.embeddings.create(model=model, input=list(texts))
    vectors = [item.embedding for item in response.data]
    return torch.tensor(vectors, dtype=torch.float32)


def sinkhorn(
    cost: torch.Tensor,
    source_marginal: torch.Tensor,
    target_marginal: torch.Tensor,
    epsilon: float = 0.07,
    iterations: int = 40,
) -> torch.Tensor:
    kernel = torch.exp(-cost / epsilon).clamp_min(1e-12)
    u = torch.ones_like(source_marginal)
    v = torch.ones_like(target_marginal)

    for _ in range(iterations):
        u = source_marginal / (torch.bmm(kernel, v.unsqueeze(-1)).squeeze(-1) + 1e-8)
        v = target_marginal / (torch.bmm(kernel.transpose(1, 2), u.unsqueeze(-1)).squeeze(-1) + 1e-8)

    return u.unsqueeze(-1) * kernel * v.unsqueeze(1)


class PatchMaskLayer(nn.Module):
    def __init__(self, node_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(node_dim),
            nn.Linear(node_dim, node_dim // 2),
            nn.GELU(),
            nn.Linear(node_dim // 2, 1),
        )

    def forward(self, nodes: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        weights = torch.sigmoid(self.net(nodes)).squeeze(-1)
        if valid_mask is not None:
            weights = weights * valid_mask.float()
        return weights


class MGOTAligner(nn.Module):
    """Masked graph optimal transport alignment between visual graph nodes and text prototypes."""

    def __init__(
        self,
        node_dim: int,
        text_dim: int,
        proj_dim: int = 512,
        epsilon: float = 0.07,
        sinkhorn_iterations: int = 40,
        eudermic_index: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.node_projector = nn.Sequential(
            nn.LayerNorm(node_dim),
            nn.Linear(node_dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.text_projector = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, proj_dim),
        )
        self.mask_layer = PatchMaskLayer(node_dim)
        self.epsilon = epsilon
        self.sinkhorn_iterations = sinkhorn_iterations
        self.eudermic_index = eudermic_index

    def _select_text_embeddings(
        self,
        text_embeddings: torch.Tensor,
        labels: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if labels is None:
            return text_embeddings.unsqueeze(0)

        selected = text_embeddings[labels.long()]
        if self.eudermic_index is not None:
            healthy = text_embeddings[self.eudermic_index].view(1, -1).expand(selected.size(0), -1)
            return torch.stack([selected, healthy], dim=1)
        return selected.unsqueeze(1)

    def forward(
        self,
        node_embeddings: torch.Tensor,
        text_embeddings: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if batch is not None:
            if to_dense_batch is None:
                raise ImportError("torch_geometric is required for batched MGOT alignment.") from _PYG_IMPORT_ERROR
            dense_nodes, valid_mask = to_dense_batch(node_embeddings, batch)
        else:
            dense_nodes = node_embeddings
            valid_mask = torch.ones(dense_nodes.shape[:2], dtype=torch.bool, device=dense_nodes.device)

        image_mask = self.mask_layer(dense_nodes, valid_mask)
        source = image_mask / (image_mask.sum(dim=-1, keepdim=True) + 1e-8)

        selected_text = self._select_text_embeddings(text_embeddings.to(dense_nodes.device), labels)
        if selected_text.size(0) == 1 and dense_nodes.size(0) > 1:
            selected_text = selected_text.expand(dense_nodes.size(0), -1, -1)

        node_proj = F.normalize(self.node_projector(dense_nodes), dim=-1)
        text_proj = F.normalize(self.text_projector(selected_text), dim=-1)

        cost = 1.0 - torch.bmm(node_proj, text_proj.transpose(1, 2))
        target = torch.ones(
            cost.size(0),
            cost.size(2),
            dtype=cost.dtype,
            device=cost.device,
        )
        target = target / target.size(1)

        plan = sinkhorn(cost, source, target, self.epsilon, self.sinkhorn_iterations)
        loss = (plan * cost).sum(dim=(1, 2)).mean()
        return loss, image_mask
