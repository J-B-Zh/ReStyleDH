from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class DinoV2Teacher(nn.Module):
    def __init__(self, repo_path, weights_path, architecture='dinov2_vits14'):
        super().__init__()
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"DINO-v2 weights required for training: {path}")
        if 'dinov2' not in architecture:
            raise ValueError("The paper requires a DINO-v2 teacher")
        repo = Path(repo_path)
        if not repo_path or not (repo / 'hubconf.py').is_file():
            raise FileNotFoundError("Set --dino_repo to your local DINO-v2 source directory (with hubconf.py)")
        self.encoder = torch.hub.load(str(repo), architecture, source='local', pretrained=False)
        state = torch.load(path, map_location='cpu', weights_only=True)
        self.encoder.load_state_dict(state, strict=True)
        self.channels = self.encoder.embed_dim
        self.requires_grad_(False)
        self.eval()
        self.register_buffer('mean', torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer('std', torch.tensor([.229, .224, .225])[None, :, None, None])

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, truth):
        size = tuple(max(14, round(n / 14) * 14) for n in truth.shape[-2:])
        image = F.interpolate((truth + 1) / 2, size=size, mode='bicubic', align_corners=False)
        tokens = self.encoder.forward_features((image - self.mean) / self.std)['x_norm_patchtokens']
        return tokens.transpose(1, 2).reshape(len(truth), self.channels, size[0] // 14, size[1] // 14)


def semantic_distillation(student, teacher, temperature=1.0):
    if temperature <= 0:
        raise ValueError("Distillation temperature must be positive")
    if student.shape[:2] != teacher.shape[:2]:
        raise ValueError("Teacher and projected student batch/channels must match")
    teacher = F.interpolate(teacher.detach().float(), student.shape[-2:],
                            mode='bilinear', align_corners=False)
    student_logp = (student.float().flatten(2) / temperature).log_softmax(-1)
    teacher_p = (teacher.flatten(2) / temperature).softmax(-1)
    return F.kl_div(student_logp, teacher_p, reduction='none').sum(-1).mean()
