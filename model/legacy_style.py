from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50


class ADEStyleEncoder(nn.Module):
    def __init__(self, root):
        super().__init__()
        root = Path(root)
        folder = 'ade20k-resnet50dilated-ppm_deepsup'
        candidates = [root, root / 'encoder_epoch_20.pth', root / folder / 'encoder_epoch_20.pth',
                      root / 'ade20k' / folder / 'encoder_epoch_20.pth']
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise FileNotFoundError('This checkpoint requires ADE20K encoder_epoch_20.pth. Pass --weights PATH.')
        self.signature = dict(encoder='ade20k-resnet50dilated', weights_sha256=sha256(path.read_bytes()).hexdigest(),
                              preprocess='rgb_bicubic_round32_imagenet', pool='adaptive_max')
        base = resnet50(weights=None, replace_stride_with_dilation=[False, True, True])
        self.conv1 = nn.Conv2d(3, 64, 3, 2, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, 1, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(128)
        self.layer1, self.layer2 = base.layer1, base.layer2
        self.layer3, self.layer4 = base.layer3, base.layer4
        self.layer1[0].conv1 = nn.Conv2d(128, 64, 1, bias=False)
        self.layer1[0].downsample[0] = nn.Conv2d(128, 256, 1, bias=False)
        state = torch.load(path, map_location='cpu', weights_only=True)
        self.load_state_dict({k: v for k, v in state.items() if '._tmp_running_' not in k}, strict=True)
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def global_features(self, image):
        x = ((image + 1) * .5 - self.mean) / self.std
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 3, 2, 1)
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return F.adaptive_max_pool2d(x, 1).flatten(1)
