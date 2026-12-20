import hashlib
from pathlib import Path
import warnings

import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from torchvision.models import inception_v3
from torchvision.transforms.functional import to_tensor

from dataloader.image_folder import make_dataset


def image_key(path):
    path = Path(path)
    return path.parent.name, path.name


def read_reference(path, size=None):
    with Image.open(path) as source:
        image = source.convert('RGB')
        if size is None:
            w, h = image.size
            size = (max(96, round(w / 32) * 32), max(96, round(h / 32) * 32))
        image = image.resize(size, Image.Resampling.BICUBIC)
        return to_tensor(image) * 2 - 1


def _resolve_inception_weights(weights_root):
    root = Path(weights_root)
    if root.is_file():
        return root
    candidates = (
        root / 'inception_v3' / 'inception_v3_google.pth',
        root / 'inception_v3' / 'inception_v3_google-0cc3c7bd.pth',
        root / 'inception_v3_google.pth',
        root / 'inception_v3_google-0cc3c7bd.pth',
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Style encoder weights missing: expected {candidates[0]} (or {candidates[1].name})"
    )


class FrozenStyleEncoder(nn.Module):

    def __init__(self, weights_root):
        super().__init__()
        path = _resolve_inception_weights(weights_root)
        self.encoder = inception_v3(
            weights=None,
            aux_logits=False,
            transform_input=False,
            init_weights=False,
        )
        self.encoder.fc = nn.Identity()
        state = torch.load(path, map_location='cpu', weights_only=True)
        if isinstance(state, dict) and 'state_dict' in state and isinstance(state['state_dict'], dict):
            state = state['state_dict']
        state = {
            key.removeprefix('module.'): value
            for key, value in state.items()
            if not key.removeprefix('module.').startswith(('AuxLogits.', 'fc.'))
        }
        self.encoder.load_state_dict(state, strict=True)
        self.requires_grad_(False)
        self.eval()
        self.signature = {
            'encoder': 'inception_v3',
            'weights_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'preprocess': 'rgb_bicubic_round32_minus1_1',
            'pool': 'adaptive_avg',
        }

    def train(self, mode=True):
        return super().train(False)

    def forward(self, image):
        enc = self.encoder
        x = enc.Conv2d_1a_3x3(image)
        x = enc.Conv2d_2a_3x3(x)
        x = enc.Conv2d_2b_3x3(x)
        x = enc.maxpool1(x)
        x = enc.Conv2d_3b_1x1(x)
        x = enc.Conv2d_4a_3x3(x)
        feat1 = x
        x = enc.maxpool2(x)
        x = enc.Mixed_5b(x)
        x = enc.Mixed_5c(x)
        x = enc.Mixed_5d(x)
        feat2 = x
        x = enc.Mixed_6a(x)
        x = enc.Mixed_6b(x)
        x = enc.Mixed_6c(x)
        x = enc.Mixed_6d(x)
        x = enc.Mixed_6e(x)
        feat3 = x
        x = enc.Mixed_7a(x)
        x = enc.Mixed_7b(x)
        x = enc.Mixed_7c(x)
        feat4 = x
        return [feat1, feat2, feat3, feat4]

    @torch.no_grad()
    def global_features(self, image):
        return F.adaptive_avg_pool2d(self(image)[-1], 1).flatten(1)


class CaveReferenceRetriever:

    def __init__(self, encoder, feature_root, image_root, exclude_file=None):
        self.encoder = encoder
        self.feature_root = Path(feature_root)
        self.image_root = Path(image_root)
        self.excluded = set()
        if exclude_file:
            self.excluded = {image_key(p) for p in make_dataset(exclude_file)[0]}
        self.cache = {}

    @torch.no_grad()
    def _database(self, cave, device):
        if cave not in self.cache:
            path = self.feature_root / f'{cave}_features.pt'
            database = torch.load(path, map_location='cpu', weights_only=True)
            features, names = database['features'].float(), database['names']
            if features.ndim != 2 or features.shape != (len(names), 2048) or not len(names):
                raise ValueError(f"Malformed cave feature database: {path}")
            if not torch.isfinite(features).all() or (features.norm(dim=1) == 0).any():
                raise ValueError(f"Invalid feature vectors: {path}")
            if database.get('signature') is not None:
                if database['signature'] != self.encoder.signature:
                    raise ValueError(f"Style encoder/index signature mismatch: rebuild {path}")
            else:
                reference = read_reference(self.image_root / cave / names[0]).unsqueeze(0).to(device)
                observed = self.encoder.global_features(reference).cpu()
                similarity = F.cosine_similarity(observed, features[:1]).item()
                if similarity < .999:
                    raise ValueError(f"Legacy feature bank {path} fails encoder verification "
                                     f"(cosine={similarity:.6f}); rebuild with tools/build_features.py")
                warnings.warn(f"Legacy index {path}: one vector verified; rebuild to record encoder metadata")
            keep = [i for i, name in enumerate(names) if (cave, name) not in self.excluded]
            self.cache[cave] = (F.normalize(features[keep], dim=1), [names[i] for i in keep])
        return self.cache[cave]

    @torch.no_grad()
    def __call__(self, masked_images, image_paths):
        queries = F.normalize(self.encoder.global_features(masked_images).float(), dim=1).cpu()
        references, selected = [], []
        for query, path in zip(queries, image_paths):
            cave, own_name = image_key(path)
            features, names = self._database(cave, masked_images.device)
            eligible = torch.tensor([name != own_name for name in names], dtype=torch.bool)
            if not eligible.any():
                raise ValueError(f"No intact reference remains for {path}; self/held-out images are excluded")
            similarity = features @ query
            similarity[~eligible] = -torch.inf
            reference_path = self.image_root / cave / names[similarity.argmax().item()]
            references.append(read_reference(reference_path, (256, 256)))
            selected.append(str(reference_path))
        return torch.stack(references).to(masked_images.device), selected


def gram_style_loss(predicted_features, target_features):
    loss = predicted_features[0].new_zeros(())
    for predicted, target in zip(predicted_features, target_features):
        def gram(value):
            b, c, h, w = value.shape
            flat = value.reshape(b, c, h * w)
            return flat @ flat.transpose(1, 2) / (c * h * w)
        difference = gram(predicted) - gram(target.detach())
        loss = loss + torch.linalg.vector_norm(difference.flatten(1), dim=1).mean()
    return loss
