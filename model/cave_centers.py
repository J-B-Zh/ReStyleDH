import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

SCHEMA = 'restyledh-cave-centers-v2'


def mean_cave_features(features):
    if features.ndim != 2 or features.shape[1] not in (100, 2048) or not len(features):
        raise ValueError('Expected a nonempty matrix of style descriptors')
    if not torch.isfinite(features).all():
        raise ValueError('Non-finite cave features')
    return (features.double().sum(0) / len(features)).float()


@torch.no_grad()
def cluster_cave_features(features, clusters=4, seed=2026, n_init=8, max_iter=100):
    mean_cave_features(features)
    if clusters<1 or n_init<1 or max_iter<1 or len(features)<clusters:
        raise ValueError('Need at least K samples and positive clustering options')
    original=features.detach().float().cpu()
    if (original.norm(dim=1)==0).any():raise ValueError('Cosine clustering rejects zero vectors')
    unit=F.normalize(original,dim=1)
    best=None
    for restart in range(n_init):
        generator=torch.Generator().manual_seed(seed+restart)
        chosen=[int(torch.randint(len(unit),(1,),generator=generator))]
        for _ in range(1,clusters):
            distance=(1-(unit@unit[chosen].T).max(1).values).clamp_min(0)
            distance[chosen]=0
            if distance.sum()>1e-10:
                chosen.append(int(torch.multinomial(distance,1,generator=generator)))
            else:
                chosen.append(next(i for i in range(len(unit)) if i not in chosen))
        directions=unit[chosen].clone()
        previous=None;converged=False
        for iteration in range(1,max_iter+1):
            similarity=unit@directions.T
            confidence,labels=similarity.max(1)
            counts=torch.bincount(labels,minlength=clusters)
            for empty in (counts==0).nonzero(as_tuple=True)[0].tolist():
                eligible=counts[labels]>1
                candidate=int(confidence.masked_fill(~eligible,float('inf')).argmin())
                donor=int(labels[candidate]);labels[candidate]=empty
                counts[donor]-=1;counts[empty]+=1
            if previous is not None and torch.equal(labels,previous):
                converged=True;break
            sums=unit.new_zeros(clusters,unit.shape[1]).index_add_(0,labels,unit)
            if (sums.norm(dim=1)==0).any():
                for index in (sums.norm(dim=1)==0).nonzero(as_tuple=True)[0].tolist():
                    sums[index]=unit[(labels==index).nonzero(as_tuple=True)[0][0]]
            directions=F.normalize(sums,dim=1)
            previous=labels.clone()
        objective=float((unit*directions[labels]).sum(1).mean())
        if best is None or objective>best['mean_cosine']:
            raw_centers=torch.stack([mean_cave_features(original[labels==index]) for index in range(clusters)])
            best=dict(centers=raw_centers,labels=labels.clone(),direction_centers=directions.clone(),
                      counts=torch.bincount(labels,minlength=clusters),mean_cosine=objective,
                      iterations=iteration,converged=converged,restart=restart)
    return best


class CaveStyleCenters(nn.Module):
    def __init__(self, payload, encoder_signature=None, aggregation_divisor=None):
        super().__init__()
        if isinstance(payload, (str, Path)):
            payload = torch.load(payload, map_location='cpu', weights_only=True)
        if payload.get('schema') != SCHEMA:
            raise ValueError('Invalid cave center schema')
        if encoder_signature is not None and payload['encoder_signature'] != encoder_signature:
            raise ValueError('Style center bank uses a different encoder')
        centers = payload['centers'].detach().float().clone()
        self.caves = list(payload['caves'])
        width = 100 if payload['encoder_signature'].get('encoder') == 'jackson_style_predictor' else 2048
        if centers.ndim!=3 or centers.shape[0]!=len(self.caves) or centers.shape[2]!=width or centers.shape[1]<1 or not self.caves or len(set(self.caves)) != len(self.caves):
            raise ValueError('Invalid cave center names/shapes')
        if not torch.isfinite(centers).all() or (centers.norm(dim=2) == 0).any():
            raise ValueError('Invalid/zero cave centers')
        if tuple(payload['counts'].shape)!=tuple(centers.shape[:2]) or (payload['counts']<1).any():
            raise ValueError('Every cave cluster must have members')
        self.clusters_per_cave=centers.shape[1]
        self.center_names=[f'{cave}/cluster_{index+1}' for cave in self.caves for index in range(self.clusters_per_cave)]
        self.register_buffer('centers',centers)
        self.metadata = {key:value for key,value in payload.items() if key != 'centers'}
        self.aggregation_divisor = float(payload.get('aggregation_divisor', 1.)
                                         if aggregation_divisor is None else aggregation_divisor)
        if not math.isfinite(self.aggregation_divisor) or self.aggregation_divisor <= 0:
            raise ValueError('Center aggregation divisor must be finite and positive')
        self.requires_grad_(False)

    def export(self):
        payload = dict(self.metadata, centers=self.centers.detach().cpu())
        if self.aggregation_divisor != 1. or 'aggregation_divisor' in payload:
            payload['aggregation_divisor'] = self.aggregation_divisor
        return payload

    def cave_weights(self,weights):
        if weights.ndim!=2 or weights.shape[1]!=len(self.center_names):
            raise ValueError('Weights must cover every cave/cluster center')
        return weights.reshape(len(weights),len(self.caves),self.clusters_per_cave).sum(-1)

    def forward(self, query, temperature=.07):
        if not math.isfinite(temperature) or temperature <= 0 or query.ndim != 2 or query.shape[1] != self.centers.size(-1):
            raise ValueError('Style query width must match the bank and temperature must be positive')
        if not torch.isfinite(query).all():
            raise ValueError('Non-finite style query')
        centers=self.centers.flatten(0,1)
        similarity = F.normalize(query.float(),dim=1) @ F.normalize(centers,dim=1).T
        weights = (similarity / temperature).softmax(dim=1)
        style = ((weights[:,:,None] * centers[None,:,:])
                 * (1. / self.aggregation_divisor)).sum(dim=1)
        return style[:,:,None,None], weights
