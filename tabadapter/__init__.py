"""TabAdapter: unsupervised column compression of modality embeddings for tabular foundation models.

TabAdapter maps pre-trained text or image embeddings to a small set of scalar
columns that can be appended to a table. It is trained without labels from
the embeddings alone.

::

    from tabadapter import TabAdapter

    adapter = TabAdapter().fit(train_embeddings)
    table = np.hstack([train_tabular, adapter.transform(train_embeddings)])
"""

from .adapter import PROTOCOLS, TabAdapter
from .config import TabAdapterConfig
from .fusion import FUSION_MODES, fuse_embeddings
from .model import ColumnAdapter, ReconstructionDecoder
from .selection import ColumnSelection, choose_column_count

__version__ = "1.0.0"

__all__ = [
    "TabAdapter",
    "TabAdapterConfig",
    "ColumnAdapter",
    "ReconstructionDecoder",
    "ColumnSelection",
    "choose_column_count",
    "fuse_embeddings",
    "FUSION_MODES",
    "PROTOCOLS",
    "__version__",
]
