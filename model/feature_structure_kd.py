from pathlib import Path
import hashlib
import sys
import torch
from torch import nn
from torch.nn import functional as F


def normalized_feature(x, size, eps=1e-5):
    x = F.adaptive_avg_pool2d(x.float(), size)
    mean = x.mean((-2, -1), keepdim=True)
    var = x.var((-2, -1), correction=0, keepdim=True)
    x = (x - mean) / (var + eps).sqrt()
    return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode='replicate'), 3, stride=1)


def gradients(x):
    y = F.pad(x, (1, 1, 1, 1), mode='replicate')
    return (y[..., 1:-1, 2:] - y[..., 1:-1, :-2]) * .5, (y[..., 2:, 1:-1] - y[..., :-2, 1:-1]) * .5


def structure_descriptor(feature, size):
    descriptions = []
    for factor in (1, 2):
        scale_size = tuple(max(2, n // factor) for n in size)
        gx, gy = gradients(normalized_feature(feature, scale_size))
        xx, yy = gx.square().mean(1, keepdim=True), gy.square().mean(1, keepdim=True)
        xy = (gx * gy).mean(1, keepdim=True)
        energy = (xx + yy).mean((-2, -1), keepdim=True).clamp_min(1e-5)
        desc = torch.cat((xx, yy, xy), 1) / energy
        descriptions.append(F.interpolate(desc, size=size, mode='bilinear', align_corners=False))
    return torch.cat(descriptions, 1)


def feature_relations(feature, grid):
    affinities = []
    for factor in (1, 2):
        size = tuple(max(g, n // factor) for g, n in zip(grid, feature.shape[-2:]))
        z = normalized_feature(feature, size)
        gx, gy = gradients(z)
        nodes = torch.cat([F.adaptive_avg_pool2d(v, grid) for v in (z, gx.abs(), gy.abs())], 1)
        nodes = F.normalize(nodes.flatten(2).transpose(1, 2), dim=-1, eps=1e-6)
        affinities.append(nodes @ nodes.transpose(1, 2))
    return torch.stack(affinities).mean(0)


class LamaFeatureTeacher(nn.Module):
    def __init__(self, root, ffc_blocks=(5, 11, 17), decoder_stages=(0, 1)):
        super().__init__()
        for parent in Path(__file__).resolve().parents:
            if (parent / 'saicinpainting').is_dir():
                sys.path.insert(0, str(parent))
                break
        from saicinpainting.training.mural_distillation import load_teacher
        from saicinpainting.training.modules.ffc import FFCResnetBlock
        self.generator, _ = load_teacher(root, 'best.ckpt')
        layers = list(self.generator.model)
        blocks = [i for i, m in enumerate(layers) if isinstance(m, FFCResnetBlock)]
        up = [i for i, m in enumerate(layers) if isinstance(m, nn.ConvTranspose2d)]
        if not blocks or len(up) < 2:
            raise ValueError('Unsupported LaMa layout: FFC residual blocks and decoder upsampling required')
        if tuple(ffc_blocks) == (-1,):
            ffc_blocks = (len(blocks) - 1,)
        if not ffc_blocks or any(i < 0 or i >= len(blocks) for i in ffc_blocks):
            raise ValueError(f'ffc_blocks must index the {len(blocks)} actual residual blocks')
        if not decoder_stages or any(i < 0 or i >= len(up)-1 for i in decoder_stages):
            raise ValueError('Select only intermediate, non-final LaMa decoder stages')
        self.ffc_indices = [blocks[i] for i in ffc_blocks]
        self.ffc_block_numbers = tuple(ffc_blocks)
        self.decoder_indices = []
        for i in decoder_stages:
            index = up[i]
            if not isinstance(layers[index+1], nn.BatchNorm2d) or not isinstance(layers[index+2], nn.ReLU):
                raise ValueError('Expected ConvTranspose2d -> BatchNorm2d -> ReLU; inspect new teacher first')
            self.decoder_indices.append(index+2)
        self.signature = dict(checkpoint_sha256=hashlib.sha256((Path(root)/'models/best.ckpt').read_bytes()).hexdigest(),
                              ffc_indices=self.ffc_indices, decoder_indices=self.decoder_indices)
        self.requires_grad_(False).eval()

    @property
    def ffc_channels(self):
        layer = self.generator.model[self.ffc_indices[-1]].conv2
        return sum(getattr(norm, 'num_features', 0) for norm in (layer.bn_l, layer.bn_g))

    @torch.no_grad()
    def forward_ffc_layers(self, truth, valid):
        with torch.autocast(device_type=truth.device.type, enabled=False):
            hole = 1 - valid[:, :1].float()
            x = torch.cat((((truth.detach().float()+1)*.5)*(1-hole),hole),1)
            captured = {}
            selected = set(self.ffc_indices)
            for index, layer in enumerate(self.generator.model):
                x = layer(x)
                if index in selected:
                    value = torch.cat([v for v in x if torch.is_tensor(v)],1) if isinstance(x,tuple) else x
                    captured[index] = value.detach()
                if index == max(selected):
                    return [captured[i] for i in self.ffc_indices]
        raise RuntimeError('Multi-layer FFC capture did not complete')

    @torch.no_grad()
    def forward_ffc(self, truth, valid):
        with torch.autocast(device_type=truth.device.type, enabled=False):
            return self._forward_ffc_float(truth.float(), valid.float())

    def _forward_ffc_float(self, truth, valid):
        if len(self.ffc_indices) != 1:
            raise ValueError('Frequency KD requires exactly one selected FFC block')
        hole = 1 - valid[:, :1]
        x = torch.cat((((truth + 1) / 2) * (1-hole), hole), 1)
        for index, layer in enumerate(self.generator.model):
            x = layer(x)
            if index == self.ffc_indices[0]:
                result = torch.cat([v for v in x if torch.is_tensor(v)], 1) if isinstance(x, tuple) else x
                if result.shape[1] != self.ffc_channels:
                    raise ValueError('Actual FFC channels differ from inspected normalization layers')
                return result.detach()
        raise RuntimeError('FFC capture was not executed')

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def inpaint_rgb(self, truth, valid):
        with torch.autocast(device_type=truth.device.type, enabled=False):
            truth = truth.detach().float()
            valid = valid[:, :1].detach().float()
            hole = 1 - valid
            prediction = self.generator(torch.cat((((truth + 1) * .5) * valid, hole), 1))
            if prediction.shape != truth.shape or not torch.isfinite(prediction).all():
                raise FloatingPointError('Invalid LaMa visualization prediction')
            return truth * valid + (prediction * 2 - 1) * hole

    @torch.no_grad()
    def forward(self, truth, valid, grid=None, decoder_sizes=()):
        if grid is None and not decoder_sizes:
            raise ValueError('At least one distillation branch must be enabled')
        if decoder_sizes and len(decoder_sizes) != len(self.decoder_indices):
            raise ValueError('Teacher/student decoder stage counts must match')
        hole = 1 - valid[:, :1]
        x = torch.cat((((truth + 1) * .5) * (1-hole), hole), 1)
        ffc = set(self.ffc_indices) if grid is not None else set()
        dec = dict(zip(self.decoder_indices, decoder_sizes))
        last = max(ffc | set(dec))
        relations, descriptors = [], {}
        for i, layer in enumerate(self.generator.model):
            x = layer(x)
            if i in ffc:
                tensor = torch.cat([v for v in x if torch.is_tensor(v)], 1) if isinstance(x, tuple) else x
                relations.append(feature_relations(tensor, grid))
            if i in dec:
                descriptors[i] = structure_descriptor(x, dec[i])
            if i == last:
                break
        return {'relations': torch.stack(relations).mean(0) if relations else None,
                'decoder': [descriptors[i] for i in self.decoder_indices] if dec else []}


def relation_loss(records, teacher, anchor, teacher_temperature=.1, student_temperature=1.):
    if min(teacher_temperature, student_temperature) <= 0:
        raise ValueError('Temperatures must be positive')
    total, rows = anchor.sum() * 0., 0
    teacher = teacher.detach()
    for b, chunks in enumerate(records):
        for item in chunks:
            logits = item['logits']
            if logits.shape[-1] < 2:
                continue
            targets = teacher[b][item['query_ids'][:, None], item['context_ids']]
            p = (targets / teacher_temperature).softmax(-1)
            logq = (logits.float() / student_temperature).log_softmax(-1)
            total = total + F.kl_div(logq, p, reduction='sum') * student_temperature**2
            rows += len(logits)
    return total / max(rows, 1), rows


def decoder_loss(student, teacher, valid, boundary=5):
    if len(student) != len(teacher) or not student:
        raise ValueError('Decoder scales must be nonempty and aligned')
    if boundary < 0:
        raise ValueError('boundary must be nonnegative')
    support = F.max_pool2d(1-valid[:, :1], 2*boundary+1, stride=1, padding=boundary)
    losses = []
    for s, t in zip(student, teacher):
        if s.shape != t.shape:
            raise ValueError('Structure descriptors must have matching shapes')
        weight = F.adaptive_avg_pool2d(support, s.shape[-2:])
        error = F.smooth_l1_loss(s.float(), t.detach().float(), reduction='none').mean(1, keepdim=True)
        losses.append(((error*weight).sum((1,2,3)) / weight.sum((1,2,3)).clamp_min(1e-6)).mean())
    return torch.stack(losses).mean()
