"""DQM ML PyTorch package for deep learning-based data quality metrics.

This package provides metric processors that use PyTorch models for
computing image and text embeddings and domain gap metrics.

Classes:
    ImageEmbeddingProcessor: Extracts image embeddings using pre-trained CNNs.
    TextEmbeddingProcessor: Embeds texts with a built-in sentence-transformers model.
    DomainGapProcessor: Computes statistical distances between datasets.
"""

from dqm_ml_pytorch.domain_gap import DomainGapProcessor
from dqm_ml_pytorch.image_embedding import ImageEmbeddingProcessor
from dqm_ml_pytorch.text_embedding import TextEmbeddingProcessor

__all__ = ["DomainGapProcessor", "ImageEmbeddingProcessor", "TextEmbeddingProcessor"]
