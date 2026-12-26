import torch
from torch import nn
from torch.nn import functional as F

from .frequency_kd import HaarDWT


def inverse_haar(bands, padding):
    x = bands[f'L{len(padding)}_LL']
    for level in range(len(padding), 0, -1):
        lh, hl, hh = [bands[f'L{level}_{name}'] for name in ('LH', 'HL', 'HH')]
        values = torch.stack((x + lh + hl + hh, x - lh + hl - hh,
                              x + lh - hl - hh, x - lh - hl + hh), 2) * .5
        h, w = padding[level - 1]['input']
        x = F.pixel_shuffle(values.flatten(1, 2), 2)[..., :h, :w]
    return x


def soft_overlap(response):
    x = response.flatten(2)
    n = x.size(1)
    i, j = torch.triu_indices(n, n, offset=1, device=x.device)
    intersection = (x[:, i] * x[:, j]).sum(-1)
    mass = x.sum(-1)
    return (intersection / (mass[:, i] + mass[:, j] - intersection + 1e-8)).mean()


class WaveletPrompt(nn.Module):
    def __init__(self, channels, levels=2, prompts=2):
        super().__init__()
        if prompts < 2 or levels < 1:
            raise ValueError('Overlap needs at least two prompts and one level')
        self.dwt = HaarDWT(levels, min_coarse_size=1)
        self.levels = levels
        names = [f'L{i}_{s}' for i in range(1, levels + 1) for s in ('LH', 'HL', 'HH')]
        names.append(f'L{levels}_LL')
        self.vectors = nn.ParameterDict({name: nn.Parameter(torch.randn(prompts, channels) * .02)
                                         for name in names})

    def responses(self, features):
        bands, padding = self.dwt(features.float())
        if len(padding) != self.levels:
            raise ValueError('Teacher feature grid too small')
        masks = {k: torch.einsum('jc,nchw->njhw', self.vectors[k], u).sigmoid() for k, u in bands.items()}
        return bands, masks, padding

    def forward(self, features):
        bands, masks, padding = self.responses(features)
        selected = {k: u * masks[k].mean(1, keepdim=True) for k, u in bands.items()}
        overlap = torch.stack([soft_overlap(w) for w in masks.values()]).mean()
        return inverse_haar(selected, padding), overlap

    def structural_loss(self, aligned, teacher):
        with torch.no_grad():
            targets, masks, _ = self.responses(teacher)
        source, _ = self.dwt(aligned.float())
        return sum(((source[k] - target).abs() * masks[k].mean(1, keepdim=True)).flatten(1).sum(1).mean()
                   for k, target in targets.items())


def prompt_losses(teacher, prompt, truth, valid):
    features = teacher.forward_ffc(truth, valid)
    filtered, overlap = prompt(features)
    layers = teacher.generator.model
    index = teacher.ffc_indices[-1] + 1
    from saicinpainting.training.modules.ffc import ConcatTupleLayer
    if not isinstance(layers[index], ConcatTupleLayer):
        raise ValueError('Select the last LaMa FFC residual block before the decoder')
    prediction = layers[index + 1:](filtered)
    hole = (1 - valid[:, :1]).expand_as(truth)
    error = (prediction - (truth + 1) * .5).abs() * hole
    aux = (error.flatten(1).sum(1) / (hole.flatten(1).sum(1) + 1e-8)).mean()
    return aux, overlap


class StructureProjection(nn.Module):
    def __init__(self, source_channels, target_channels):
        super().__init__()
        self.project = nn.Conv2d(source_channels, target_channels, 1)

    def forward(self, features, teacher):
        return F.interpolate(self.project(features), size=teacher.shape[-2:], mode='bilinear', align_corners=False)
