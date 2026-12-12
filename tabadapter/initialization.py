"""PCA initialization of the column heads."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.decomposition import PCA

from .model import ColumnAdapter

_CHUNK = 1024


@torch.no_grad()
def pca_initialize_heads(model: ColumnAdapter, pca: PCA, embeddings: np.ndarray, ridge: float = 1e-3,
                         scale: float = 0.1) -> None:
    """Make head ``k`` approximate the ``k``-th PCA score of the embedding, then rescale it.

    For every head the weights are the ridge-regression solution that maps the
    (randomly initialized) torso features to the PCA scores, rescaled to norm
    ``scale``. The bias is set to zero. Heads beyond the number of fitted
    principal components keep their random initialization.
    """
    n_init = min(model.n_columns, pca.components_.shape[0])
    was_training = model.training
    model.eval()
    try:
        hidden = torch.cat([model.torso(model.pre_norm(chunk))
                            for chunk in torch.from_numpy(embeddings).split(_CHUNK)]).numpy()
    finally:
        model.train(was_training)

    scores = embeddings - embeddings.mean(axis=0, keepdims=True)
    gram = (hidden.T @ hidden).astype(np.float64) + ridge * np.eye(hidden.shape[1])
    for k in range(n_init):
        target = scores @ pca.components_[k]
        weight = np.linalg.solve(gram, hidden.T @ target)
        weight = weight / (np.linalg.norm(weight) + 1e-8) * scale
        model.column_heads[k].weight.copy_(torch.from_numpy(np.asarray(weight, dtype=np.float32)).view(1, -1))
        model.column_heads[k].bias.zero_()
