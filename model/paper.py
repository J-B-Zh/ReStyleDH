import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .causal_graph import CausalGraphInference
from .network import SwinDecoder
from .swin_encoder import SwinEncoder


class PrototypeAdaIN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.mean = nn.Linear(100, channels)
        self.std = nn.Linear(100, channels)
        nn.init.ones_(self.std.bias)

    def forward(self, semantic, style):
        style = style.flatten(1)
        mean = self.mean(style)[:, :, None, None]
        std = self.std(style).clamp_min(1e-6)[:, :, None, None]
        var, mu = torch.var_mean(semantic, dim=(-2, -1), correction=0, keepdim=True)
        return (semantic - mu) * torch.rsqrt(var + 1e-5) * std + mean


class PaperGenerator(nn.Module):
    def __init__(self, base_channels=96, depths=(2, 2, 2, 2), micro_batch=1):
        super().__init__()
        if micro_batch < 1 or base_channels % 24 or len(depths) != 4:
            raise ValueError('Invalid Swin configuration')
        self.micro_batch = micro_batch
        self.encoder = SwinEncoder(in_dim=base_channels, depths=depths)
        self.channels = base_channels * 8
        self.cgi = CausalGraphInference(self.channels, context_candidates='all', neighbor_ratio=.5)
        self.si = PrototypeAdaIN(self.channels)
        self.decoder = SwinDecoder(64, in_dim=base_channels, depths=depths)

    def run(self, fn, *args):
        if self.training and torch.is_grad_enabled():
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def transform(self, blocks, x):
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        for block in blocks:
            tokens = self.run(block, tokens, (h, w))
        return tokens.transpose(1, 2).reshape(b, c, h, w)

    def encode(self, image, valid):
        x = self.encoder.patch_embed(image).transpose(1, 2)
        x = x.reshape(len(image), -1, image.size(-2) // 4, image.size(-1) // 4)
        skips = []
        for layer in self.encoder.layers_down:
            x = self.transform(layer.blocks, x)
            skips.append(x)
            if layer.downsample is not None:
                down = layer.downsample
                x = self.run(down.merge, self.run(down.nor, x, valid))
        return skips

    def decode(self, x, skips):
        for layer, skip in zip(self.decoder.layers_up, reversed(skips)):
            x = self.transform(layer.blocks, torch.cat([x, skip], 1))
            x = self.run(layer.upsample.expand, x)
        return self.decoder.output(self.run(self.decoder.up_x2.expand, x))

    def forward(self, image, valid, style):
        if image.size(-2) % 256 or image.size(-1) % 256:
            raise ValueError('Pad the whole input to multiples of 256')
        encoded = [self.encode(x, m) for x, m in zip(image.split(self.micro_batch), valid.split(self.micro_batch))]
        semantic, _ = self.cgi(torch.cat([skips[-1] for skips in encoded]), valid)
        styled = self.si(semantic, style)
        outputs = [self.decode(z, skips) for z, skips in zip(styled.split(self.micro_batch), encoded)]
        return torch.cat(outputs), semantic
