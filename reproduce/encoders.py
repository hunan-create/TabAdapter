"""Encoders and projection used to build the benchmark embedding caches.

The caches behind the tables of the paper encode each text with the
``[CLS]`` token of ELECTRA-base and each image with the pooled features of a
ResNet-50, and then map the vectors to 192-d with untrained linear layers.
The layers of the paper were not seeded; ``paper_projections.npz`` holds the
ones recovered from its caches, and ``random_projection`` draws new ones.

Two details of that pipeline are kept as options because they influence the
embeddings: the texts were encoded without an attention mask, and DINOv2 can
be used instead of ResNet-50.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if (ROOT / "tabadapter" / "__init__.py").exists() and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tabadapter.utils import resolve_device, seeded_rng  # noqa: E402

TEXT_ENCODER = "google/electra-base-discriminator"
IMAGE_ENCODERS = ("resnet50", "dinov2")
IMAGE_ENCODER = "resnet50"  # the encoder behind the caches of the paper
IMAGE_SIZE = 224


class TextEncoder:
    """``[CLS]`` embedding of a Hugging Face transformer (ELECTRA-base in the paper)."""

    def __init__(self, model_name: str = TEXT_ENCODER, device: str = "cuda", cache_dir: Optional[Path] = None) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = resolve_device(device)
        options = {"cache_dir": str(cache_dir)} if cache_dir else {}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, **options)
        self.model = AutoModel.from_pretrained(model_name, **options).to(self.device).eval()

    @torch.no_grad()
    def encode(self, texts: Sequence[str], batch_size: int = 64, max_length: int = 512,
               mask_padding: bool = True) -> np.ndarray:
        """Embed ``texts`` in batches.

        With ``mask_padding=False`` the padding of each batch is attended to,
        as in the pipeline of the paper; the embedding of a text then also
        depends on the lengths of the other texts of its batch.
        """
        chunks = []
        for start in range(0, len(texts), batch_size):
            tokenized = self.tokenizer(list(texts[start:start + batch_size]), padding=True, truncation=True,
                                       max_length=max_length, return_tensors="pt").to(self.device)
            if not mask_padding:
                del tokenized["attention_mask"]
            hidden = self.model(**tokenized).last_hidden_state
            chunks.append(hidden[:, 0, :].float().cpu())
        return torch.cat(chunks).numpy().astype(np.float32)

    @property
    def output_dim(self) -> int:
        return int(self.model.config.hidden_size)


def build_image_transform(raw_dataset):
    """Resize to 224 x 224 and normalize as in the pipeline of the paper."""
    from torchvision import transforms

    operations = []
    if raw_dataset.image_mode == "L":  # mammograms are replicated to three channels
        operations.append(transforms.Grayscale(num_output_channels=3))
    operations += [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(),
                   transforms.Normalize(mean=list(raw_dataset.image_mean), std=list(raw_dataset.image_std))]
    return transforms.Compose(operations)


class ImageEncoder:
    """Image features of ``resnet50`` (pooled, 2048-d) or of ``dinov2`` (``[CLS]`` token, 768-d), both at 224 x 224."""

    def __init__(self, model_name: str = IMAGE_ENCODER, device: str = "cuda") -> None:
        if model_name not in IMAGE_ENCODERS:
            raise ValueError("unknown image encoder %r; choose from %s" % (model_name, ", ".join(IMAGE_ENCODERS)))
        self.model_name = model_name
        self.device = resolve_device(device)
        if model_name == "resnet50":
            import torchvision.models
            self.model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
            self.model.fc = nn.Identity()
            self._forward = self.model
            self.output_dim = 2048
        else:
            import timm
            self.model = timm.create_model("vit_base_patch14_dinov2", pretrained=True, num_classes=0, img_size=IMAGE_SIZE)
            self._forward = lambda images: self.model.forward_features(images)[:, 0, :]
            self.output_dim = 768
        self.model = self.model.to(self.device).eval()

    @torch.no_grad()
    def encode_paths(self, paths: Sequence[Optional[Path]], transform, image_mode: str = "RGB",
                     batch_size: int = 32) -> np.ndarray:
        """Embed one image per path; missing or unreadable images give a zero image (a constant embedding)."""
        from PIL import Image

        chunks: List[torch.Tensor] = []
        for start in range(0, len(paths), batch_size):
            tensors = []
            for path in paths[start:start + batch_size]:
                if path is None:
                    tensors.append(torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE))
                    continue
                try:
                    with Image.open(path) as image:
                        tensors.append(transform(image.convert(image_mode)))
                except Exception:
                    tensors.append(torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE))
            chunks.append(self._forward(torch.stack(tensors).to(self.device)).float().cpu())
        return torch.cat(chunks).numpy().astype(np.float32)


def random_projection(input_dim: int, output_dim: int, seed: int = 42) -> nn.Linear:
    """Untrained linear layer with PyTorch's default initialization, drawn with a fixed seed."""
    with seeded_rng(seed):
        layer = nn.Linear(int(input_dim), int(output_dim))
    for parameter in layer.parameters():
        parameter.requires_grad_(False)
    return layer.eval()


PAPER_PROJECTIONS = Path(__file__).resolve().parent / "paper_projections.npz"


def paper_projection(dataset: str, modality: str, output_dim: int, path: Path = PAPER_PROJECTIONS) -> Optional[nn.Linear]:
    """The untrained linear layer behind the caches of the paper, or ``None`` if it is not available.

    The layers of the paper were drawn from an unseeded generator.
    ``paper_projections.npz`` holds the weights and biases recovered from the
    caches of the paper by linear regression; with them the rebuilt caches
    match the ones of the paper up to floating-point error.
    """
    if not path.exists():
        return None
    prefix = "%s__%s__" % (dataset, modality)
    with np.load(path) as arrays:
        if prefix + "weight" not in arrays.files:
            return None
        weight = arrays[prefix + "weight"]
        bias = arrays[prefix + "bias"]
    if weight.shape[0] != int(output_dim):
        return None
    layer = nn.Linear(weight.shape[1], weight.shape[0])
    layer.load_state_dict({"weight": torch.from_numpy(weight.copy()), "bias": torch.from_numpy(bias.copy())})
    for parameter in layer.parameters():
        parameter.requires_grad_(False)
    return layer.eval()


@torch.no_grad()
def project(embeddings: np.ndarray, layer: Optional[nn.Linear]) -> np.ndarray:
    """Apply ``layer`` to the embeddings (or return them unchanged when it is ``None``)."""
    if layer is None:
        return embeddings
    chunks = []
    for start in range(0, len(embeddings), 65_536):
        chunks.append(layer(torch.from_numpy(embeddings[start:start + 65_536])))
    return torch.cat(chunks).numpy().astype(np.float32)
