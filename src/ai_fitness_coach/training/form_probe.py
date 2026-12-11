"""Small form-only head over a frozen temporal encoder's video statistics."""
import torch
from torch import nn


class FrozenFormHead(nn.Module):
    def __init__(self, statistics_dim=144, embedding_dim=8, hidden_dim=32, dropout=.25):
        super().__init__()
        if statistics_dim < 3 or statistics_dim % 3 or embedding_dim < 1:
            raise ValueError('Invalid statistics/embedding dimensions')
        self.statistics_dim, self.embedding_dim = statistics_dim, embedding_dim
        self.head = nn.Sequential(nn.Linear(statistics_dim+embedding_dim, hidden_dim),
                                  nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 2))

    def forward(self, statistics, embeddings):
        if (statistics.ndim != 2 or statistics.shape[1] != self.statistics_dim
                or embeddings.shape != (len(statistics), self.embedding_dim)):
            raise ValueError('Expected one statistics vector and known-exercise embedding per video')
        return self.head(torch.cat((statistics, embeddings), dim=1))
