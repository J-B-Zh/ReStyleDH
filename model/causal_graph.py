import math
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class CausalGraphInference(nn.Module):

    def __init__(self, channels=768, topk=8, node_size=1, query_chunk_size=128,
                 context_candidates='intact', neighbor_ratio=None, node_representation='vector'):
        super().__init__()
        if min(topk, node_size, query_chunk_size) < 1:
            raise ValueError("Graph sizes and topk must be positive")
        if context_candidates not in ('intact', 'all'):
            raise ValueError("CGI context_candidates must be 'intact' or 'all'")
        if node_representation not in ('vector', 'spatial_patch'):
            raise ValueError("CGI node_representation must be 'vector' or 'spatial_patch'")
        if neighbor_ratio is not None and (
                isinstance(neighbor_ratio, bool) or not isinstance(neighbor_ratio, (int, float))
                or not math.isfinite(neighbor_ratio) or not 0 < neighbor_ratio <= 1):
            raise ValueError('CGI neighbor_ratio must be finite and in (0, 1]')
        self.topk = topk
        self.node_size = node_size
        self.query_chunk_size = query_chunk_size
        self.context_candidates = context_candidates
        self.neighbor_ratio = neighbor_ratio
        self.node_representation = node_representation
        self.edge_affine = nn.Conv1d(channels, 2 * channels, 1)
        self.norm = nn.LayerNorm(channels, elementwise_affine=False)
        self.output = nn.Sequential(nn.Linear(channels, channels), nn.GELU())

    def _aggregate(self, query, context, neighbors):
        logits, indices = (query @ context.T).topk(neighbors, dim=1)
        weights = logits.new_zeros(len(query), len(context)).scatter(1, indices, logits.softmax(dim=1))
        edge_sum = (neighbors - 1) * query + weights @ context
        affine = F.linear(edge_sum, self.edge_affine.weight.squeeze(-1), neighbors * self.edge_affine.bias)
        alpha, beta = affine.chunk(2, -1)
        updated = self.output(alpha * self.norm(query) + beta)
        return updated, logits, indices

    @staticmethod
    def _patch_nodes(features, size):
        batch, channels, height, width = features.shape
        rows, columns = height // size, width // size
        return (features.reshape(batch, channels, rows, size, columns, size)
                .permute(0, 2, 4, 1, 3, 5).reshape(batch, rows * columns, channels, size, size))

    @staticmethod
    def _assemble_patches(nodes, grid):
        batch, _, channels, height, width = nodes.shape
        rows, columns = grid
        return (nodes.reshape(batch, rows, columns, channels, height, width)
                .permute(0, 3, 1, 4, 2, 5).reshape(batch, channels, rows * height, columns * width))

    def _aggregate_patches(self, query, context, neighbors):
        descriptors = F.normalize(query.flatten(1), dim=1, eps=1e-6)
        context_descriptors = F.normalize(context.flatten(1), dim=1, eps=1e-6)
        logits, indices = (descriptors @ context_descriptors.T).topk(neighbors, dim=1)
        probability = logits.softmax(dim=1)[..., None, None, None]
        edges = ((1 - probability) * query[:, None]
                 + probability * context[indices])
        count, _, channels, height, width = edges.shape
        affine = self.edge_affine(edges.permute(0, 2, 1, 3, 4).reshape(count, channels, -1))
        affine = affine.reshape(count, 2 * channels, neighbors, height, width).permute(0, 2, 1, 3, 4)
        alpha, beta = affine.chunk(2, dim=2)
        normalized = self.norm(query.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        aggregate = (alpha * normalized[:, None] + beta).sum(1)
        updated = self.output(aggregate.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return updated, logits, indices

    def _forward_spatial_patches(self, features, valid_mask, return_relations):
        height, width = features.shape[-2:]
        grid = (height // self.node_size, width // self.node_size)
        self.last_grid = grid
        self.last_node_shape = (features.shape[1], self.node_size, self.node_size)
        self.last_descriptor_dim = math.prod(self.last_node_shape)
        self.last_node_counts, self.last_neighbor_counts = [], []
        nodes_by_image = self._patch_nodes(features, self.node_size)
        damage = F.adaptive_max_pool2d(1 - valid_mask[:, :1], grid) > 0
        outputs, records = [], []
        for nodes, damaged in zip(nodes_by_image, damage.flatten(1)):
            bad = damaged.nonzero(as_tuple=True)[0]
            good = (~damaged).nonzero(as_tuple=True)[0]
            candidates = (torch.arange(len(nodes), device=nodes.device)
                          if self.context_candidates == 'all' else good)
            requested = (max(1, int(self.neighbor_ratio * len(nodes)))
                         if self.neighbor_ratio is not None else self.topk)
            neighbors = min(requested, len(candidates))
            self.last_node_counts.append(dict(damaged=int(bad.numel()), context=int(good.numel())))
            self.last_neighbor_counts.append(dict(candidates=len(candidates), selected=neighbors))
            chunks = []; records.append(chunks)
            if not bad.numel() or not neighbors:
                outputs.append(nodes)
                continue
            context = nodes[candidates]
            chunk_size = min(self.query_chunk_size,
                             max(1, 16384 // (neighbors * self.node_size ** 2)))
            aggregate = partial(self._aggregate_patches, neighbors=neighbors)
            updates = []
            for query_ids in bad.split(chunk_size):
                query = nodes[query_ids]
                if self.training and torch.is_grad_enabled():
                    updated, logits, indices = checkpoint(aggregate, query, context, use_reentrant=False)
                else:
                    updated, logits, indices = aggregate(query, context)
                updates.append(updated)
                if return_relations:
                    chunks.append(dict(query_ids=query_ids, context_ids=candidates[indices], logits=logits))
            outputs.append(nodes.index_copy(0, bad, torch.cat(updates)))
        semantic = self._assemble_patches(torch.stack(outputs), grid)
        feature_damage = damage.repeat_interleave(self.node_size, -2).repeat_interleave(self.node_size, -1)
        if return_relations:
            return semantic, feature_damage, records, grid
        return semantic, feature_damage

    def forward(self, features, valid_mask, return_relations=False):
        height, width = features.shape[-2:]
        if height % self.node_size or width % self.node_size:
            raise ValueError("Feature dimensions must be divisible by graph node_size")
        if self.node_representation == 'spatial_patch':
            return self._forward_spatial_patches(features, valid_mask, return_relations)
        pooled = features if self.node_size==1 else F.avg_pool2d(features,self.node_size)
        self.last_grid=tuple(pooled.shape[-2:])
        self.last_node_counts=[]
        self.last_neighbor_counts=[]
        damage = F.adaptive_max_pool2d(1 - valid_mask[:, :1], pooled.shape[-2:]) > 0
        outputs = []
        records = []
        for nodes, damaged in zip(pooled.flatten(2).transpose(1, 2), damage.flatten(1)):
            chunks = []
            records.append(chunks)
            bad = damaged.nonzero(as_tuple=True)[0]
            good = (~damaged).nonzero(as_tuple=True)[0]
            candidate_ids = (torch.arange(len(nodes), device=nodes.device)
                             if self.context_candidates == 'all' else good)
            requested = (max(1, int(self.neighbor_ratio * len(nodes)))
                         if self.neighbor_ratio is not None else self.topk)
            neighbors = min(requested, len(candidate_ids))
            self.last_node_counts.append(dict(damaged=int(bad.numel()),context=int(good.numel())))
            self.last_neighbor_counts.append(dict(candidates=len(candidate_ids), selected=neighbors))
            if not bad.numel() or not neighbors:
                outputs.append(nodes)
                continue
            context = nodes[candidate_ids]
            updates = []
            chunk_size = self.query_chunk_size
            if self.neighbor_ratio is not None:
                chunk_size = min(chunk_size, max(1, 16384 // neighbors))
            aggregate = partial(self._aggregate, neighbors=neighbors)
            for query_ids in bad.split(chunk_size):
                query = nodes[query_ids]
                if self.neighbor_ratio is not None and self.training and torch.is_grad_enabled():
                    update, logits, indices = checkpoint(aggregate, query, context, use_reentrant=False)
                else:
                    update, logits, indices = aggregate(query, context)
                if return_relations:
                    chunks.append(dict(query_ids=query_ids, context_ids=candidate_ids[indices], logits=logits))
                updates.append(update)
            outputs.append(nodes.index_copy(0, bad, torch.cat(updates)))
        updated = torch.stack(outputs).transpose(1, 2).reshape_as(pooled)
        if self.node_size==1:
            if return_relations:return updated,damage,records,pooled.shape[-2:]
            return updated,damage
        semantic = features + F.interpolate(updated - pooled, size=(height, width), mode="nearest")
        damage = F.interpolate(damage.float(), size=(height, width), mode="nearest").bool()
        if return_relations:
            return semantic, damage, records, pooled.shape[-2:]
        return semantic, damage


class StyleIntervention(nn.Module):

    def __init__(self, channels=768, style_channels=2048, eps=1e-5, style_mode='reference'):
        super().__init__()
        if style_mode not in ('reference','cave_center_global'):raise ValueError('Invalid SI mode')
        self.style_mode = style_mode
        self.style_channels = style_channels
        self.style_projection = nn.Conv2d(style_channels, channels, 1)
        self.gate = nn.Conv2d(2 * channels, 1, 1)
        self.eps = eps
        if style_mode == 'cave_center_global':
            self.style_scale_projection = nn.Conv2d(style_channels, channels, 1)
            nn.init.zeros_(self.style_scale_projection.weight)
            nn.init.zeros_(self.style_scale_projection.bias)

    @staticmethod
    def moments(features, eps):
        mean = features.mean(dim=(-2, -1), keepdim=True)
        std = (features.var(dim=(-2, -1), correction=0, keepdim=True) + eps).sqrt()
        return mean, std

    def forward(self, semantic, reference_style, damaged):
        if self.style_mode == 'cave_center_global':
            if reference_style.shape[1:] != (self.style_channels,1,1):
                raise ValueError('Global center SI expects [B,2048,1,1] aggregated centers')
            center = F.layer_norm(reference_style.flatten(1),(self.style_channels,))[:,:,None,None]
            style_mean = self.style_projection(center)
            style_std = self.style_scale_projection(center).tanh().exp()
            mean,std = self.moments(semantic,self.eps)
            modulated = (semantic-mean)/std*style_std+style_mean
            beta = self.gate(torch.cat((semantic,modulated),dim=1)).sigmoid()
            return beta*modulated+(1-beta)*semantic
        style = self.style_projection(reference_style)
        mean, std = self.moments(semantic, self.eps)
        style_mean, style_std = self.moments(style, self.eps)
        modulated = (semantic - mean) / std * style_std + style_mean
        beta = self.gate(torch.cat((semantic, modulated), dim=1)).sigmoid()
        mixed = beta * modulated + (1 - beta) * semantic
        return torch.where(damaged, mixed, semantic)
