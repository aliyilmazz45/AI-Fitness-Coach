"""Exercise-conditioned form CNN, separate from the recognition model."""
import torch
from torch import nn


class FormOnlyBagCNN(nn.Module):
    def __init__(self,feature_dim,projection_dim=48,hidden_dim=48,dropout=.25):
        super().__init__()
        if feature_dim not in {88,314}:raise ValueError('Expected raw or invariant form features')
        self.feature_dim=feature_dim
        self.project=nn.Sequential(nn.Linear(feature_dim,projection_dim),nn.LayerNorm(projection_dim),nn.SiLU(),nn.Dropout(dropout))
        self.temporal=nn.Sequential(nn.Conv1d(projection_dim,hidden_dim,5,padding=2),nn.SiLU(),nn.Dropout(dropout),nn.Conv1d(hidden_dim,hidden_dim,3,padding=2,dilation=2),nn.SiLU(),nn.AdaptiveAvgPool1d(1))
        self.embedding=nn.Embedding(13,8);self.head=nn.Sequential(nn.Linear(hidden_dim+8,32),nn.SiLU(),nn.Dropout(dropout),nn.Linear(32,2))

    def forward_bags(self,x,owners,exercise_ids):
        if (x.ndim!=3 or x.shape[-1]!=self.feature_dim or not len(x) or owners.shape!=(len(x),)
                or owners.dtype!=torch.long or exercise_ids.ndim!=1 or not len(exercise_ids)
                or owners.min()<0 or owners.max()>=len(exercise_ids)):
            raise ValueError('Invalid form bag batch')
        counts=torch.bincount(owners,minlength=len(exercise_ids))
        if (counts==0).any():raise ValueError('Missing bags must stay unknown')
        latent=self.temporal(self.project(x).transpose(1,2)).squeeze(-1)
        pooled=latent.new_zeros((len(exercise_ids),latent.shape[1])).index_add(0,owners,latent)/counts[:,None]
        return self.head(torch.cat([pooled,self.embedding(exercise_ids)],dim=1))
