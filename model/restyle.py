import torch
from functools import partial
from torch import nn
from torch.utils.checkpoint import checkpoint
from einops import rearrange

from .causal_graph import CausalGraphInference, StyleIntervention
from .swin_encoder import SwinEncoder


class ReStyleGenerator(nn.Module):
    def __init__(self, base_channels=96, depths=(2, 2, 2, 2), graph_topk=8,
                 graph_node_size=256, teacher_channels=384, tile_batch_size=16,
                 activation_checkpointing=True, graph_layout="tiles256_v2", global_conv=False,
                 dual_ffc=False, ffc_bridge_dim=128, style_mode='reference',
                 encoder_stage_ffc=False, encoder_stage_ffc_dims=(32, 64, 64, 128),
                 graph_context_candidates='intact', graph_neighbor_ratio=None,
                 graph_node_representation='vector', io_architecture='patchify', remove_encoder_ffc=False,
                 cgi_si_skip=False, remove_si=False, ffc_pair_skip=False):
        super().__init__()
        from .network import SwinDecoder
        if io_architecture not in ('patchify', 'lama_conv', 'original'):
            raise ValueError('Unsupported encoder/decoder IO architecture')
        if io_architecture == 'lama_conv' and not global_conv:
            raise ValueError('LaMa convolutional IO requires whole-image convolutions')
        if remove_encoder_ffc and encoder_stage_ffc:
            raise ValueError('Remove encoder FFC requires encoder_stage_ffc=False')
        if remove_si != (style_mode == 'none'):
            raise ValueError('Removed SI requires style_mode=none, and vice versa')
        if remove_si and cgi_si_skip:
            raise ValueError('CGI-to-SI skip cannot remain enabled when SI is removed')
        if ffc_pair_skip and (not dual_ffc or remove_encoder_ffc):
            raise ValueError('Paired FFC skips require both encoder and decoder FFC bridges')

        if graph_node_representation not in ('vector', 'spatial_patch', 'conv_node'):
            raise ValueError('Unsupported CGI node representation')
        if graph_node_representation in ('spatial_patch', 'conv_node') and graph_node_size != 256:
            raise ValueError('Spatial-patch CGI requires graph_node_size=256')
        expected_layout = ('tiles256_conv1_v1' if graph_node_representation == 'conv_node'
                           else 'tiles256_spatial_v1' if graph_node_representation == 'spatial_patch'
                           else 'feature_grid_v1' if graph_node_size == 32 else 'tiles256_v2')
        if graph_layout != expected_layout:
            raise ValueError("Unsupported graph layout")
        if base_channels % 24 or graph_node_size not in (32,256):
            raise ValueError("base_channels must be divisible by 24; graph node footprint must be 32 or 256 pixels")
        if encoder_stage_ffc:
            if not global_conv:
                raise ValueError('Encoder stage FFC requires global_conv so it sees complete images')
            if len(encoder_stage_ffc_dims) != 4 or len(depths) != 4 or any(
                    not isinstance(dim, int) or dim < 8 or dim % 8
                    for dim in encoder_stage_ffc_dims):
                raise ValueError('Encoder stage FFC needs four widths, each a positive multiple of 8')
        self.tile_size = 256
        self.tile_batch_size = tile_batch_size
        self.activation_checkpointing = activation_checkpointing
        self.global_conv = global_conv
        self.dual_ffc = dual_ffc
        self.style_mode = style_mode
        self.encoder_stage_ffc = encoder_stage_ffc
        self.io_architecture = io_architecture
        self.remove_encoder_ffc = remove_encoder_ffc
        self.freeze_encoder_decoder = False
        self.decoder_trainable = False
        self.cgi_si_skip = cgi_si_skip
        self.remove_si = remove_si
        self.ffc_pair_skip = ffc_pair_skip
        channels = base_channels * 8
        self.encoder = SwinEncoder(in_dim=base_channels, depths=depths)
        if io_architecture == 'lama_conv':
            from .lama_conv_io import LamaConvStem
            self.encoder.patch_embed = LamaConvStem(base_channels)
        if graph_node_representation == 'conv_node':
            from .conv_node_cgi import ConvolutionalNodeCGI
            self.cgi = ConvolutionalNodeCGI(channels, graph_topk,
                context_candidates=graph_context_candidates, neighbor_ratio=graph_neighbor_ratio)
        else:
            self.cgi = CausalGraphInference(channels, graph_topk, graph_node_size // 32,
                context_candidates=graph_context_candidates, neighbor_ratio=graph_neighbor_ratio,
                node_representation=graph_node_representation)
        if not remove_si:
            self.si = StyleIntervention(channels, 2048, style_mode=style_mode)
        self.semantic_projection = nn.Conv2d(channels, teacher_channels, 1)
        self.decoder = SwinDecoder(64, in_dim=base_channels, depths=depths, io_architecture=io_architecture)
        if dual_ffc:
            from .ffc_bridge import FFCBridge
            if not remove_encoder_ffc:
                self.encoder_ffc_bridge = FFCBridge(channels, ffc_bridge_dim)
            self.decoder_ffc_bridge = FFCBridge(channels, ffc_bridge_dim)
        if encoder_stage_ffc:
            from .ffc_bridge import FFCBridge
            self.encoder_stage_ffc_bridges = nn.ModuleList([
                FFCBridge(base_channels * 2 ** index, dim=width, num_blocks=1)
                for index, width in enumerate(encoder_stage_ffc_dims)
            ])

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder_decoder:
            self.encoder.eval()
            if not self.decoder_trainable:
                self.decoder.eval()
            self.semantic_projection.eval()
        return self

    @staticmethod
    def split_tiles(image, rows, columns):
        return rearrange(image, 'b c (r h) (s w) -> (b r s) c h w', r=rows, s=columns)

    @staticmethod
    def join_tiles(tiles, rows, columns):
        return rearrange(tiles, '(b r s) c h w -> b c (r h) (s w)', r=rows, s=columns)

    def _encode(self, image, mask):
        return tuple(self.encoder(image, 1, 1, mask)[1])

    def _decode(self, deep, *skips):
        return self.decoder(deep, list(skips), 1, 1, None)

    def _decode_features(self, stages, deep, *skips):
        return self.decoder(deep, list(skips), 1, 1, None, feature_stages=stages)

    def _run(self, function, *inputs):
        if self.training and torch.is_grad_enabled() and self.activation_checkpointing:
            return checkpoint(function, *inputs, use_reentrant=False)
        return function(*inputs)

    @staticmethod
    def _blocks(blocks, tokens):
        for block in blocks:
            tokens = block(tokens)
        return tokens

    def _tile_blocks(self, blocks, tokens):
        return torch.cat([self._run(partial(self._blocks, blocks), chunk)
                          for chunk in tokens.split(self.tile_batch_size)])

    def _encode_global(self, tiles, valid_mask, rows, columns, full_image=None):
        if self.io_architecture == 'lama_conv':
            feature = self.encoder.patch_embed(full_image, valid_mask)
            tokens = rearrange(self.split_tiles(feature, rows, columns), 'b c h w -> b (h w) c')
        else:
            tokens = torch.cat([self._run(self.encoder.patch_embed, chunk)
                                for chunk in tiles.split(self.tile_batch_size)])
        skips = []
        for index, layer in enumerate(self.encoder.layers_down):
            tokens = self._tile_blocks(layer.blocks, tokens)
            h, w = layer.input_resolution
            feature = rearrange(tokens, 'b (h w) c -> b c h w', h=h, w=w)
            if self.encoder_stage_ffc:
                full_feature = self.join_tiles(feature, rows, columns)
                full_feature, _ = self.encoder_stage_ffc_bridges[index](full_feature)
                feature = self.split_tiles(full_feature, rows, columns)
                tokens = rearrange(feature, 'b c h w -> b (h w) c')
            skips.append(feature)
            if layer.downsample is not None:
                tokens = self._run(layer.downsample, tokens, rows, columns, valid_mask)
        return skips

    def _decode_global(self, styled_tiles, skips, rows, columns, stages):
        tokens = rearrange(styled_tiles, 'b c h w -> b (h w) c')
        features = []
        for index, layer in enumerate(self.decoder.layers_up):
            skip = rearrange(skips[-1-index], 'b c h w -> b (h w) c')
            tokens = self._tile_blocks(layer.blocks, torch.cat((tokens, skip), dim=-1))
            if layer.upsample is not None:
                tokens = self._run(layer.upsample, tokens, rows, columns, None)
            if index in stages:
                h, w = (n * 2 for n in layer.input_resolution)
                feature = rearrange(tokens, 'b (h w) c -> b c h w', h=h, w=w)
                features.append(self.join_tiles(feature, rows, columns))
        if self.io_architecture == 'lama_conv':
            height, width = self.decoder.layers_up[-1].input_resolution
            feature = rearrange(tokens, 'b (h w) c -> b c h w', h=height, w=width)
            return self.decoder.output(self.join_tiles(feature, rows, columns)), features
        tokens = self._run(self.decoder.up_x2, tokens, rows, columns, None)
        tiles = rearrange(tokens, 'b (h w) c -> b c h w', h=self.tile_size, w=self.tile_size)
        prediction = self._run(self.decoder.output, self.join_tiles(tiles, rows, columns))
        return prediction, features

    def forward(self, image, valid_mask, reference_style=None, return_relations=False, decoder_stages=(), return_cgi_features=False,
                return_ffc_features=False):
        if tuple(sorted(set(decoder_stages))) != tuple(decoder_stages) or any(i not in (0, 1, 2) for i in decoder_stages):
            raise ValueError("Select sorted, unique intermediate decoder stages 0/1/2")
        h, w = image.shape[-2:]
        if h % 256 or w % 256:
            raise ValueError("Input height and width must be multiples of 256")
        rows, columns = h // 256, w // 256
        tiles = self.split_tiles(image, rows, columns) if self.io_architecture != 'lama_conv' else None
        if self.global_conv:
            skips = self._encode_global(tiles, valid_mask, rows, columns, full_image=image)
        else:
            masks = self.split_tiles(valid_mask, rows, columns)
            encoded = [self._run(self._encode, x, m) for x, m in
                       zip(tiles.split(self.tile_batch_size), masks.split(self.tile_batch_size))]
            skips = [torch.cat([group[level] for group in encoded]) for level in range(4)]
        deep = self.join_tiles(skips[-1], rows, columns)
        encoder_ffc, decoder_ffc = [], []
        if self.dual_ffc and not self.remove_encoder_ffc:
            deep, encoder_ffc = self.encoder_ffc_bridge(deep)
        records, grid = None, None
        if return_relations:
            semantic, damaged, records, grid = self.cgi(deep, valid_mask, return_relations=True)
        else:
            semantic, damaged = self.cgi(deep, valid_mask)
        projected_semantic = self.semantic_projection(semantic)
        if self.remove_si:
            styled_tiles = self.split_tiles(semantic, rows, columns)
        elif self.style_mode == 'cave_center_global':
            styled = self.si(semantic, reference_style, damaged)
            if self.cgi_si_skip:
                styled = semantic + styled
            styled_tiles = self.split_tiles(styled, rows, columns)
        else:
            semantic_tiles = self.split_tiles(semantic, rows, columns)
            damaged_tiles = self.split_tiles(damaged, rows, columns)
            reference_tiles = reference_style.repeat_interleave(rows * columns, dim=0)
            styled_tiles = self.si(semantic_tiles, reference_tiles, damaged_tiles)
            if self.cgi_si_skip:
                styled_tiles = semantic_tiles + styled_tiles
        if self.dual_ffc:
            paired_skips=list(reversed(encoder_ffc)) if self.ffc_pair_skip else None
            styled, decoder_ffc = self.decoder_ffc_bridge(
                self.join_tiles(styled_tiles, rows, columns),skip_features=paired_skips)
            styled_tiles = self.split_tiles(styled, rows, columns)
        if self.global_conv:
            prediction, full_features = self._decode_global(styled_tiles, skips, rows, columns, decoder_stages)
        else:
            decoded = []
            feature_groups = []
            for start in range(0, len(tiles), self.tile_batch_size):
                end = start + self.tile_batch_size
                if decoder_stages:
                    result = self._run(partial(self._decode_features, tuple(decoder_stages)),
                                       styled_tiles[start:end], *(skip[start:end] for skip in skips))
                    decoded.append(result[0])
                    feature_groups.append(result[1:])
                else:
                    decoded.append(self._run(self._decode, styled_tiles[start:end],
                                             *(skip[start:end] for skip in skips)))
            prediction = self.join_tiles(torch.cat(decoded), rows, columns)
            full_features = [self.join_tiles(torch.cat([g[level] for g in feature_groups]), rows, columns)
                             for level in range(len(decoder_stages))]
        if return_relations or decoder_stages or return_cgi_features or return_ffc_features:
            from .feature_structure_kd import structure_descriptor
            descriptions = [structure_descriptor(feature, feature.shape[-2:]) for feature in full_features]
            return prediction, projected_semantic, dict(relations=records, grid=grid, decoder=descriptions,
                cgi=semantic if return_cgi_features else None,
                **(dict(encoder_ffc=encoder_ffc, decoder_ffc=decoder_ffc) if return_ffc_features else {}))
        return prediction, projected_semantic
