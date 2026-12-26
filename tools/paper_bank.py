import argparse
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataloader.image_folder import make_dataset
from model.cave_centers import SCHEMA, cluster_cave_features
from model.paper_style import PaperStyleEncoder
from model.style_reference import image_key, read_reference
from util.checkpoint import atomic_save


def reference_paths(images, exclude):
    blocked = make_dataset(str(exclude))[0]
    excluded = {image_key(p) for p in blocked}
    hashes = {hashlib.sha256(Path(p).read_bytes()).digest() for p in blocked}
    paths = [p for p in make_dataset(str(images))[0] if image_key(p) not in excluded
             and hashlib.sha256(Path(p).read_bytes()).digest() not in hashes]
    if not paths or len(set(map(image_key, paths))) != len(paths):
        raise ValueError('Need unique non-test images within each cave')
    return paths


@torch.no_grad()
def build_bank(encoder, paths, device, clusters, pooled, seed):
    groups = defaultdict(list)
    for path in paths:
        groups['pooled' if pooled else Path(path).parent.name].append(path)
    centers, counts, sources = [], [], []
    for i, (name, group) in enumerate(sorted(groups.items())):
        features = [encoder.global_features(read_reference(p)[None].to(device)).cpu() for p in group]
        result = cluster_cave_features(torch.cat(features), clusters, seed + i * 1009)
        centers.append(result['direction_centers'])
        counts.append(result['counts'])
        sources.extend(image_key(p) for p in group)
    return dict(schema=SCHEMA, encoder_signature=encoder.signature, centers=torch.stack(centers),
                counts=torch.stack(counts), caves=sorted(groups), prototype_type='spherical',
                aggregation_divisor=1., pooled=pooled, sources=sources, seed=seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--images', required=True)
    parser.add_argument('--exclude', required=True)
    parser.add_argument('--weights', default='./external/weights')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--pooled', action='store_true')
    parser.add_argument('--clusters', type=int, default=4)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    paths = reference_paths(args.images, args.exclude)
    encoder = PaperStyleEncoder(args.weights).to(args.device)
    bank = build_bank(encoder, paths, args.device, args.clusters, args.pooled, args.seed)
    atomic_save(bank, args.output)
    print(f"Saved {len(bank['caves']) * args.clusters} prototypes from {len(paths)} references")


if __name__ == '__main__':
    main()
