import os
from pathlib import Path
import random

import numpy as np
import torch


SCHEMA = 'restyledh-v1'


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def random_state(device):
    state = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state()}
    if device.type == 'cuda':
        state['cuda'] = torch.cuda.get_rng_state(device)
    return state


def restore_random_state(state, device):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if device.type == 'cuda' and 'cuda' in state:
        torch.cuda.set_rng_state(state['cuda'].cpu(), device)


def atomic_save(state, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_bundle(path, *, mmap=False):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Full ReStyleDH checkpoint not found: {path}. '
                                'Old partially matching *_net_G.pth files cannot resume this architecture.')
    state = torch.load(path, map_location='cpu', weights_only=False, mmap=mmap)
    if not isinstance(state, dict) or state.get('schema') != SCHEMA:
        raise ValueError('Not a compatible ReStyleDH training checkpoint; partial loading is disabled')
    return state
