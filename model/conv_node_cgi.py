import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .base_function import get_norm_layer, get_nonlinearity_layer, ResBlock, ResBlockDecoder


class ProjectedNodeAggregation(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.head_proj = nn.Linear(channels, channels)
        self.tail_proj = nn.Linear(channels, channels)
        self.linear1 = nn.Linear(channels, channels)
        self.activation = nn.LeakyReLU()
        self.alpha_proj = nn.Linear(channels, channels)
        self.beta_proj = nn.Linear(channels, channels)

    def forward(self, nodes, queries, candidates, neighbors):
        head = self.head_proj(nodes[queries])
        tail = self.tail_proj(nodes[candidates].detach())
        similarity = F.cosine_similarity(head[:, None], tail[None], dim=-1)
        logits, indices = similarity.topk(neighbors, dim=-1)
        probability = logits.softmax(dim=1).unsqueeze(-1)
        edges = (1 - probability) * head[:, None] + probability * tail[indices]
        expanded = head[:, None].expand(-1, neighbors, -1)
        normalized = ((expanded - expanded.mean(-1, keepdim=True)) /
                      (expanded.var(-1, keepdim=True) + 1e-5).sqrt())
        alpha, beta = self.alpha_proj(edges), self.beta_proj(edges)
        updated = (alpha * normalized).sum(1) + beta.sum(1)
        return self.activation(self.linear1(updated)), logits, indices


class ConvolutionalNodeCGI(nn.Module):
    def __init__(self, channels=768, topk=8, context_candidates='all', neighbor_ratio=.5):
        super().__init__()
        if channels < 2 or context_candidates not in ('all', 'intact'):
            raise ValueError('Invalid convolutional-node channels/context policy')
        if topk < 1 or (neighbor_ratio is not None and (
                not math.isfinite(neighbor_ratio) or not 0 < neighbor_ratio <= 1)):
            raise ValueError('Invalid convolutional-node neighbour policy')
        self.channels = channels
        self.topk = topk
        self.context_candidates = context_candidates
        self.neighbor_ratio = neighbor_ratio
        self.node_size = 8
        self.node_representation = 'conv_node'
        norm = get_norm_layer(norm_type='none')
        activation = get_nonlinearity_layer(activation_type='LeakyReLU')
        self.layers_down = nn.ModuleList([
            ResBlock(channels, channels, channels, norm, activation, 'down', True, False)
            for _ in range(3)])
        self.layers_up = nn.ModuleList([
            ResBlockDecoder(channels, channels, channels, norm, activation, True, False)
            for _ in range(3)])
        self.soft_gr = ProjectedNodeAggregation(channels)

    def forward(self, features, valid_mask, return_relations=False):
        height, width = features.shape[-2:]
        if features.shape[1] != self.channels or height % 8 or width % 8:
            raise ValueError('Convolutional CGI requires C channels and spatial multiples of 8')
        compressed = features
        self.last_compression_shapes = [tuple(compressed.shape)]
        for layer in self.layers_down:
            compressed = layer(compressed)
            self.last_compression_shapes.append(tuple(compressed.shape))
        grid = tuple(compressed.shape[-2:])
        self.last_grid = grid
        self.last_node_shape = (self.channels, 1, 1)
        self.last_descriptor_dim = self.channels
        self.last_node_counts, self.last_neighbor_counts = [], []
        damage = F.adaptive_max_pool2d(1 - valid_mask[:, :1], grid) > 0
        outputs, records = [], []
        for nodes, damaged in zip(compressed.flatten(2).transpose(1, 2), damage.flatten(1)):
            queries = damaged.nonzero(as_tuple=True)[0]
            intact = (~damaged).nonzero(as_tuple=True)[0]
            candidates = (torch.arange(len(nodes), device=nodes.device)
                          if self.context_candidates == 'all' else intact)
            requested = max(1, int(self.neighbor_ratio * len(nodes))) if self.neighbor_ratio is not None else self.topk
            neighbors = min(requested, len(candidates))
            self.last_node_counts.append(dict(damaged=len(queries), context=len(intact)))
            self.last_neighbor_counts.append(dict(candidates=len(candidates), selected=neighbors))
            relation = []
            if len(queries) and neighbors:
                update, logits, indices = self.soft_gr(nodes, queries, candidates, neighbors)
                nodes = nodes.index_copy(0, queries, update)
                if return_relations:
                    relation.append(dict(query_ids=queries, context_ids=candidates[indices], logits=logits))
            outputs.append(nodes)
            records.append(relation)
        restored = torch.stack(outputs).transpose(1, 2).reshape_as(compressed)
        self.last_upsample_shapes = [tuple(restored.shape)]
        for layer in self.layers_up:
            restored = layer(restored)
            self.last_upsample_shapes.append(tuple(restored.shape))
        assert restored.shape == features.shape
        feature_damage = damage.repeat_interleave(8, -2).repeat_interleave(8, -1)
        if return_relations:
            return restored, feature_damage, records, grid
        return restored, feature_damage

    @torch.no_grad()
    def initialize_from_original(self, checkpoint):
        checkpoint = Path(checkpoint).resolve(strict=True)
        raw = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
        source = {}
        for name, value in raw.items():
            name = name.removeprefix('module.')
            if name.startswith(('gr.layers_down.', 'gr.layers_up.', 'gr.soft_gr.')):
                source[name.removeprefix('gr.')] = value
        target = self.state_dict()
        if target.keys() != source.keys():
            raise ValueError(f'Original CGI key mismatch: missing={target.keys()-source.keys()}, extra={source.keys()-target.keys()}')
        if any(value.shape != source[name].shape or value.dtype != source[name].dtype
               for name, value in target.items()):
            raise ValueError('Original CGI tensor shape/dtype mismatch')
        self.load_state_dict(source, strict=True)
        assert all(torch.equal(value.cpu(), source[name]) for name, value in self.state_dict().items())
        digest = hashlib.sha256()
        with checkpoint.open('rb') as stream:
            for block in iter(lambda: stream.read(4*1024*1024), b''):
                digest.update(block)
        return dict(checkpoint=str(checkpoint), sha256=digest.hexdigest(), tensors=len(source),
                    loaded_scopes=['gr.layers_down', 'gr.soft_gr', 'gr.layers_up'],
                    exact_copy_verified=True, unrelated_style_graph_loaded=False)
