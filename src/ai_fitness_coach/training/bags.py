"""Mean latent pooling and a single loss per labeled video/repetition view."""
import torch
from torch import nn
from ai_fitness_coach.training.models import TemporalExerciseNet


class TemporalBagNet(TemporalExerciseNet):
    def forward_bags(self, windows, owners, bag_count, exercise_ids=None, *, chunk_size=None):
        if (windows.ndim!=3 or windows.shape[-1]!=314 or owners.shape!=(len(windows),)
                or bag_count<1 or not len(windows) or owners.dtype!=torch.long
                or owners.min()<0 or owners.max()>=bag_count):raise ValueError('Invalid packed bag batch')
        step=len(windows) if chunk_size is None else chunk_size
        if step<1:raise ValueError('Invalid encoding chunk size')
        latent=torch.cat([self.encode(windows[a:a+step]) for a in range(0,len(windows),step)])
        counts=torch.bincount(owners,minlength=bag_count)
        if (counts==0).any():raise ValueError('Empty bags must be evaluated as unknown, not forwarded')
        pooled=latent.new_zeros((bag_count,latent.shape[1])).index_add(0,owners,latent)
        pooled=pooled/counts[:,None]
        return self.heads(pooled,exercise_ids)


def supervised_bag_loss(logits,form_logits,classes,forms, *, form_weight=.5, class_weights=None, form_weights=None):
    """Each bag is one observation regardless of video duration/window count."""
    loss=nn.functional.cross_entropy(logits,classes,weight=class_weights)
    valid=forms>=0
    if valid.any():loss=loss+form_weight*nn.functional.cross_entropy(form_logits[valid],forms[valid],weight=form_weights)
    return loss
