"""Recognition and observed-form pooling, with a single source-video target."""
import torch
from torch import nn
from ai_fitness_coach.training.bags import TemporalBagNet,supervised_bag_loss


class ObservedFormBagNet(TemporalBagNet):
    def forward_observed(self,windows,owners,bag_count,window_masks,exercise_ids=None,*,chunk_size=None):
        if window_masks is None:
            logits,forms=super().forward_bags(windows,owners,bag_count,exercise_ids,chunk_size=chunk_size)
            return logits,forms,torch.ones(bag_count,dtype=torch.bool,device=windows.device)
        if (windows.ndim!=3 or windows.shape[-1]!=314 or owners.shape!=(len(windows),)
                or owners.dtype!=torch.long or not len(windows) or bag_count<1
                or owners.min()<0 or owners.max()>=bag_count
                or window_masks.shape!=(len(windows),13) or window_masks.dtype!=torch.bool):
            raise ValueError('Invalid packed source bags or exercise observation masks')
        step=len(windows) if chunk_size is None else chunk_size
        if step<1:raise ValueError('Invalid encoding chunk')
        latent=torch.cat([self.encode(windows[a:a+step]) for a in range(0,len(windows),step)])
        count=torch.bincount(owners,minlength=bag_count)
        if (count==0).any():raise ValueError('Empty source bags must remain unknown')
        pooled=latent.new_zeros((bag_count,latent.shape[1])).index_add(0,owners,latent)/count[:,None]
        logits=self.exercise_head(pooled)
        selected=logits.argmax(1) if exercise_ids is None else exercise_ids
        if selected.shape!=(bag_count,) or selected.dtype!=torch.long or selected.min()<0 or selected.max()>=13:
            raise ValueError('Invalid known exercise indices')
        eligible=window_masks[torch.arange(len(windows),device=owners.device),selected[owners]]
        form_count=torch.zeros(bag_count,dtype=torch.long,device=owners.device).index_add(0,owners,eligible.long())
        form_pooled=latent.new_zeros((bag_count,latent.shape[1])).index_add(0,owners,latent*eligible[:,None])
        form_pooled=form_pooled/form_count.clamp_min(1)[:,None]
        forms=self.form_head(torch.cat((form_pooled,self.exercise_embedding(selected)),dim=1))
        return logits,forms,form_count>0


def observed_bag_loss(logits,form_logits,classes,source_forms,form_available,*,form_weight=.5,
                      class_weights=None,form_weights=None):
    if form_available.shape!=source_forms.shape or form_available.dtype!=torch.bool:
        raise ValueError('Expected explicit per-video form availability')
    # Source targets stay intact; unobserved video form contributes no form loss.
    masked=source_forms.clone();masked[~form_available]=-1
    return supervised_bag_loss(logits,form_logits,classes,masked,form_weight=form_weight,
                               class_weights=class_weights,form_weights=form_weights)
