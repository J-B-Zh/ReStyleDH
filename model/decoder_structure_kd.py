import math

import torch
from torch import nn
from torch.nn import functional as F

from .feature_structure_kd import structure_descriptor, feature_relations


class DecoderFFCStructureKD(nn.Module):

    def __init__(self, boundary=32, relation_grid=16, temperature=.1):
        super().__init__()
        if isinstance(boundary, bool) or not isinstance(boundary, int) or boundary < 0:
            raise ValueError('Decoder structure boundary must be a nonnegative pixel radius')
        if isinstance(relation_grid, bool) or not isinstance(relation_grid, int) or relation_grid < 1:
            raise ValueError('Decoder relation grid must be a positive integer')
        if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
                or not math.isfinite(temperature) or temperature <= 0):
            raise ValueError('Decoder relation temperature must be finite and positive')
        self.boundary = boundary
        self.relation_grid = relation_grid
        self.temperature = float(temperature)
        self.last_stats = {}
        self.last_shapes = {}

    def _support(self, valid):
        hole = (1 - valid[:, :1].detach().float()).clamp(0, 1)
        if self.boundary:
            kernel = 2 * self.boundary + 1
            support = F.max_pool2d(hole, (1, kernel), stride=1, padding=(0, self.boundary))
            support = F.max_pool2d(support, (kernel, 1), stride=1, padding=(self.boundary, 0))
        else:
            support = hole
        return hole, support

    @staticmethod
    def _structure_loss(student, teacher, support, size):
        prediction = structure_descriptor(student, size)
        target = structure_descriptor(teacher, size)
        weight = F.adaptive_avg_pool2d(support, size)
        error = F.smooth_l1_loss(prediction, target, reduction='none').mean(1, keepdim=True)
        return ((error * weight).sum((1, 2, 3)) /
                weight.sum((1, 2, 3)).clamp_min(1e-6)).mean()

    def _relation_loss(self, student, teacher, hole, support, grid):
        predicted = feature_relations(student, grid)
        target = feature_relations(teacher, grid).detach()
        query_weights = F.adaptive_avg_pool2d(support, grid).flatten(1)
        context = F.adaptive_max_pool2d(hole, grid).flatten(1) == 0
        nodes = grid[0] * grid[1]
        different_nodes = ~torch.eye(nodes, dtype=torch.bool, device=student.device)
        weighted_sum = student.sum() * 0.
        weight_sum = student.new_zeros(())
        valid_queries = 0
        for index in range(len(student)):
            candidates = context[index].unsqueeze(0) & different_nodes
            rows = (query_weights[index] > 0) & (candidates.sum(-1) >= 2)
            if not bool(rows.any()):
                continue
            selected = candidates[rows]
            teacher_logits = (target[index, rows] / self.temperature).masked_fill(~selected, float('-inf'))
            student_logits = (predicted[index, rows] / self.temperature).masked_fill(~selected, float('-inf'))
            probabilities = teacher_logits.softmax(-1)
            log_prediction = student_logits.log_softmax(-1).masked_fill(~selected, 0.)
            divergence = F.kl_div(log_prediction, probabilities, reduction='none').sum(-1)
            weights = query_weights[index, rows]
            weighted_sum = weighted_sum + (divergence * weights).sum()
            weight_sum = weight_sum + weights.sum()
            valid_queries += int(rows.sum().item())
        return weighted_sum / weight_sum.clamp_min(1e-6), valid_queries

    def forward(self, student_features, teacher_features, valid):
        if len(student_features) != 2 or len(teacher_features) != 2:
            raise ValueError('Decoder structure KD requires two student and two teacher FFCs')
        if valid.ndim != 4 or valid.shape[1] < 1:
            raise ValueError('Expected BCHW valid-region mask')
        with torch.autocast(device_type=valid.device.type, enabled=False):
            hole, support = self._support(valid)
            structure_terms, relation_terms = [], []
            stats, shapes = {}, {}
            for index, (source, target) in enumerate(zip(student_features, teacher_features), 1):
                if (source.ndim != 4 or target.ndim != 4 or source.shape[0] != target.shape[0]
                        or source.shape[0] != valid.shape[0] or min(source.shape[-2:]) < 2):
                    raise ValueError('Decoder FFCs must be spatial BCHW maps with matching image batches')
                if source.device != target.device or source.device != valid.device:
                    raise ValueError('Decoder FFCs and valid mask must be on the same device')
                student = source.float()
                size = tuple(student.shape[-2:])
                teacher = F.adaptive_avg_pool2d(target.detach().float(), size)
                grid = tuple(min(self.relation_grid, dimension) for dimension in size)
                structure = self._structure_loss(student, teacher, support, size)
                relation, queries = self._relation_loss(student, teacher, hole, support, grid)
                structure_terms.append(structure)
                relation_terms.append(relation)
                stats[f'decoder/structure_{index}'] = float(structure.detach())
                stats[f'decoder/relation_{index}'] = float(relation.detach())
                stats[f'decoder/valid_queries_{index}'] = queries
                shapes[f'decoder_{index}'] = dict(student=list(source.shape), teacher=list(target.shape),
                                                 aligned_teacher=list(teacher.shape), grid=list(grid))
            losses = dict(dec_structure=torch.stack(structure_terms).mean(),
                          dec_relation=torch.stack(relation_terms).mean())
            stats.update({name: float(value.detach()) for name, value in losses.items()})
            self.last_stats, self.last_shapes = stats, shapes
            return losses
