"""Compact 13-output temporal models with exercise-conditioned form heads."""
import torch
from torch import nn


class TemporalExerciseNet(nn.Module):
    def __init__(self,architecture='gru',feature_dim=314,num_classes=13,projection_dim=48,hidden_dim=48,dropout=.25):
        super().__init__()
        if architecture not in {'gru','cnn'} or feature_dim!=314 or num_classes!=13:
            raise ValueError('Expected GRU/CNN with the exact 314-feature / 13-class contract')
        self.architecture=architecture
        self.project=nn.Sequential(nn.Linear(feature_dim,projection_dim),nn.LayerNorm(projection_dim),nn.SiLU(),nn.Dropout(dropout))
        if architecture=='gru':self.temporal=nn.GRU(projection_dim,hidden_dim,batch_first=True)
        else:self.temporal=nn.Sequential(nn.Conv1d(projection_dim,hidden_dim,5,padding=2),nn.SiLU(),
            nn.Dropout(dropout),nn.Conv1d(hidden_dim,hidden_dim,3,padding=2,dilation=2),nn.SiLU(),nn.AdaptiveAvgPool1d(1))
        self.dropout=nn.Dropout(dropout)
        self.exercise_head=nn.Linear(hidden_dim,num_classes)
        self.exercise_embedding=nn.Embedding(num_classes,8)
        self.form_head=nn.Sequential(nn.Linear(hidden_dim+8,32),nn.SiLU(),nn.Dropout(dropout),nn.Linear(32,2))

    def encode(self,x):
        if x.ndim!=3 or x.shape[-1]!=314:raise ValueError('Expected batch x time x 314')
        projected=self.project(x)
        if self.architecture=='gru':_,hidden=self.temporal(projected);latent=hidden[-1]
        else:latent=self.temporal(projected.transpose(1,2)).squeeze(-1)
        return self.dropout(latent)

    def heads(self,latent,exercise_ids=None):
        logits=self.exercise_head(latent)
        selected=logits.argmax(dim=1) if exercise_ids is None else exercise_ids
        return logits,self.form_head(torch.cat((latent,self.exercise_embedding(selected)),dim=1))

    def forward(self,x,exercise_ids=None):return self.heads(self.encode(x),exercise_ids)
