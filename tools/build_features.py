import argparse
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from dataloader.image_folder import make_dataset
from model.style_reference import FrozenStyleEncoder, image_key, read_reference
from util.checkpoint import atomic_save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', required=True, help='Directory or path-list .txt')
    parser.add_argument('--output', required=True)
    parser.add_argument('--weights_path', required=True)
    parser.add_argument('--exclude', default='', help='Held-out image directory or list')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    excluded = {image_key(p) for p in make_dataset(args.exclude)[0]} if args.exclude else set()
    caves = defaultdict(list)
    for path in make_dataset(args.images)[0]:
        if image_key(path) not in excluded:
            caves[Path(path).parent.name].append(path)
    if not caves:
        raise ValueError('No training reference images remain')
    encoder = FrozenStyleEncoder(args.weights_path).to(args.device)
    for cave, paths in sorted(caves.items()):
        if len(paths) < 2:
            raise ValueError(f'{cave} needs at least two references to exclude self')
        features = []
        with torch.no_grad():
            for index, path in enumerate(paths):
                image = read_reference(path).unsqueeze(0).to(args.device)
                features.append(encoder.global_features(image).squeeze(0).cpu())
                print(f'{cave}: {index + 1}/{len(paths)}', flush=True)
        atomic_save({'cave': cave, 'features': torch.stack(features),
                     'names': [Path(p).name for p in paths], 'signature': encoder.signature},
                    Path(args.output) / f'{cave}_features.pt')


if __name__ == '__main__':
    main()
