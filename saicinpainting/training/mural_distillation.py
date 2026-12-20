import hashlib
import json
import math
import os
import random
from collections import defaultdict
from typing import Any
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from omegaconf import DictConfig, ListConfig
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from saicinpainting.training.data.masks import MixedMaskGenerator
from saicinpainting.training.modules.ffc import FFCResNetGenerator


IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


class _LegacyCheckpointMetadata:
    pass


_LegacyCheckpointMetadata.__module__ = 'pytorch_lightning.callbacks.model_checkpoint'
_LegacyCheckpointMetadata.__name__ = 'ModelCheckpoint'
_LegacyCheckpointMetadata.__qualname__ = 'ModelCheckpoint'


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def make_split(data_dir, fraction, seed):
    root = Path(data_dir).resolve()
    groups = defaultdict(list)
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            groups[str(path.parent.relative_to(root))].append(str(path.relative_to(root)))
    if not 0 < fraction < 1:
        raise ValueError('val_fraction must be between 0 and 1')
    train, val = [], []
    rng = random.Random(seed)
    for paths in groups.values():
        rng.shuffle(paths)
        count = min(len(paths) - 1, max(1, round(len(paths) * fraction)))
        val.extend(paths[:count])
        train.extend(paths[count:])
    if not train or not val:
        raise ValueError('Need enough source images for nonempty train and validation splits')
    return dict(data_dir=str(root), seed=seed, train=sorted(train), val=sorted(val))


@contextmanager
def mask_seed(seed):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class MuralDataset(Dataset):
    def __init__(self, root, paths, crop_size, mask_kwargs, seed, training):
        self.root, self.paths = Path(root), list(paths)
        self.crop_size, self.seed = crop_size, seed
        self.training, self.epoch = training, 0
        self.mask_generator = MixedMaskGenerator(**mask_kwargs)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        epoch = self.epoch if self.training else 0
        seed = (self.seed + epoch * 1000003 + index * 9176) % (2 ** 32)
        rng = random.Random(seed)
        path = self.root / self.paths[index]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
            width, height = image.size
            if min(width, height) < self.crop_size:
                scale = self.crop_size / min(width, height)
                image = image.resize((math.ceil(width * scale), math.ceil(height * scale)),
                                     Image.Resampling.BICUBIC)
                width, height = image.size
            x = rng.randint(0, width - self.crop_size)
            y = rng.randint(0, height - self.crop_size)
            image = image.crop((x, y, x + self.crop_size, y + self.crop_size))
            array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1).copy() / 255.0
        with mask_seed(seed):
            mask = self.mask_generator(array, iter_i=epoch * len(self) + index)
        if not 0 < float(mask.mean()) < 1:
            raise ValueError(f'Empty/full mask for {path}; check mask settings')
        return {'image': torch.from_numpy(array),
                'mask': torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32)),
                'path': self.paths[index]}


def load_legacy_checkpoint(path):
    with torch.serialization.safe_globals([
        _LegacyCheckpointMetadata, DictConfig, ListConfig, ContainerMetadata,
        Metadata, AnyNode, Any, dict, list, int, defaultdict,
    ]):
        return torch.load(path, map_location='cpu', weights_only=True)


def load_teacher(teacher_dir, checkpoint):
    config = OmegaConf.load(Path(teacher_dir) / 'config.yaml')
    generator_config = OmegaConf.to_container(config.generator, resolve=True)
    kind = generator_config.pop('kind')
    if kind != 'ffc_resnet':
        raise ValueError(f'This entry point expects ffc_resnet, got {kind}')
    model = FFCResNetGenerator(**generator_config)
    state = load_legacy_checkpoint(Path(teacher_dir) / 'models' / checkpoint)
    weights = {key.removeprefix('generator.'): value
               for key, value in state['state_dict'].items() if key.startswith('generator.')}
    model.load_state_dict(weights, strict=True)
    model.requires_grad_(False).eval()
    return model, config


def region_l1(prediction, target, region):
    numerator = ((prediction - target).abs() * region).sum(dim=(1, 2, 3))
    denominator = (region.sum(dim=(1, 2, 3)) * prediction.shape[1]).clamp_min(1)
    return (numerator / denominator).mean()


def distillation_loss(student, teacher, image, mask, weights):
    losses = {'hole': region_l1(student, image, mask),
              'known': region_l1(student, image, 1 - mask),
              'distill': region_l1(student, teacher.detach(), mask)}
    total = sum(weights[name] * value for name, value in losses.items())
    return total, losses


def masked_input(image, mask):
    return torch.cat([image * (1 - mask), mask], dim=1)


def composite(prediction, image, mask):
    return prediction * mask + image * (1 - mask)


def train_mode(model, freeze_bn_stats):
    model.train()
    if freeze_bn_stats:
        for layer in model.modules():
            if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                layer.eval()


def init_worker(worker_id):
    cv2.setNumThreads(0)
    torch.set_num_threads(1)


def atomic_save(state, destination):
    destination = Path(destination)
    temporary = destination.with_suffix(destination.suffix + '.tmp')
    torch.save(state, temporary)
    os.replace(temporary, destination)


def write_json(data, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    os.replace(temporary, path)


def save_preview(image, mask, teacher, student, path):
    panels = [image, image * (1 - mask), composite(teacher, image, mask),
              composite(student, image, mask)]
    grid = torch.cat(panels, dim=-1)[0].detach().cpu().clamp(0, 1)
    Image.fromarray((grid.permute(1, 2, 0).numpy() * 255).round().astype('uint8')).save(path)
