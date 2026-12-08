"""ImageNet encoders and the additive angular margin head for eye identities."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _encoder(backbone: str, pretrained: bool, in_chans: int) -> nn.Module:
    import timm

    return timm.create_model(backbone, pretrained=pretrained, num_classes=0,
                             global_pool="avg", in_chans=in_chans)


def _pooled_dim(encoder: nn.Module) -> int:
    # MobileNetV3 projects 960 spatial channels to 1280 features after pooling.
    return getattr(encoder, "head_hidden_size", encoder.num_features)


class IrisClassifierNet(nn.Module):
    """Globally pooled CNN followed by dropout and a closed-set classifier."""

    def __init__(self, num_classes: int, backbone: str = "resnet18", *, in_chans: int = 3,
                 dropout: float = 0.2, pretrained: bool = True) -> None:
        super().__init__()
        self.encoder = _encoder(backbone, pretrained, in_chans)
        self.classifier = nn.Sequential(nn.Dropout(dropout),
                                        nn.Linear(_pooled_dim(self.encoder), num_classes))

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self.encoder(x))


class ArcFaceHead(nn.Module):
    """Apply a monotonic angular margin to the true class only, in float32."""

    def __init__(self, embedding_dim: int, num_classes: int, scale: float = 30.0,
                 margin: float = 0.50, easy_margin: bool = False) -> None:
        super().__init__()
        if not 0 <= margin < math.pi / 2 or scale <= 0:
            raise ValueError("Expected positive scale and 0 <= margin < pi/2.")
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale, self.easy_margin = scale, easy_margin
        self.cos_m, self.sin_m = math.cos(margin), math.sin(margin)
        self.th, self.mm = math.cos(math.pi - margin), math.sin(math.pi - margin) * margin

    def forward(self, embeddings: Tensor, labels: Tensor) -> Tensor:
        with torch.amp.autocast(embeddings.device.type, enabled=False):
            cosine = F.linear(F.normalize(embeddings.float()), F.normalize(self.weight.float()))
            cosine = cosine.clamp(-1.0, 1.0)
            indices = labels.long().view(-1, 1)
            target = cosine.gather(1, indices)
            sine = (1 - target.square()).clamp_min(1e-7).sqrt()
            phi = target * self.cos_m - sine * self.sin_m
            if self.easy_margin:
                phi = torch.where(target > 0, phi, target)
            else:
                phi = torch.where(target > self.th, phi, target - self.mm)
            return cosine.scatter(1, indices, phi) * self.scale


class IrisArcFaceNet(nn.Module):
    """Emit unit embeddings at inference and (embeddings, margin logits) in training."""

    def __init__(self, num_classes: int, backbone: str = "resnet18", *, in_chans: int = 3,
                 embedding_dim: int = 256, scale: float = 30.0, margin: float = 0.50,
                 pretrained: bool = True) -> None:
        super().__init__()
        self.encoder = _encoder(backbone, pretrained, in_chans)
        self.projection = nn.Sequential(nn.Linear(_pooled_dim(self.encoder), embedding_dim, bias=False),
                                        nn.BatchNorm1d(embedding_dim))
        self.head = ArcFaceHead(embedding_dim, num_classes, scale, margin)

    def forward(self, x: Tensor, labels: Tensor | None = None) -> Tensor | tuple[Tensor, Tensor]:
        embedding = F.normalize(self.projection(self.encoder(x)).float(), dim=1)
        return embedding if labels is None else (embedding, self.head(embedding, labels))
