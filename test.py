import json
from pathlib import Path

import torch

from options.test_options import TestOptions
from dataloader.data_loader import dataloader
from model import create_model
from util.checkpoint import seed_everything


def main():
    opt = TestOptions().parse()
    seed_everything(opt.seed)
    dataset = dataloader(opt)
    model = create_model(opt)
    model.eval()
    seen, records = 0, []
    with torch.no_grad():
        for data in dataset:
            if opt.how_many > 0:
                remaining = opt.how_many - seen
                if remaining <= 0:
                    break
                data = {key: value[:remaining] for key, value in data.items()}
            model.set_input(data)
            model.test()
            records.extend({'image': image, 'mask': mask, 'reference': reference}
                           for image, mask, reference in zip(data['img_path'], data['mask_path'], model.reference_paths))
            seen += len(data['img'])
    output = Path(opt.results_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'pairs.json').write_text(json.dumps(records, indent=2))
    print(f'Tested {seen} images; outputs: {output}')


if __name__ == '__main__':
    main()
