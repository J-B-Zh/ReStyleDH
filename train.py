import hashlib
import json
from pathlib import Path
import time

from dataloader.data_loader import dataloader
from model import create_model
from options.train_options import TrainOptions
from util.checkpoint import seed_everything
from util.visualizer import Visualizer


def dataset_fingerprint(dataset):
    digest = hashlib.sha256()
    for path in dataset.img_paths + dataset.mask_paths:
        info = Path(path).stat()
        digest.update(f'{Path(path).resolve()}\0{info.st_size}\0{info.st_mtime_ns}\n'.encode())
    return digest.hexdigest()


def main():
    opt = TrainOptions().parse()
    seed_everything(opt.seed)
    initial_loader = dataloader(opt)
    if initial_loader.dataset.mask_filter_config is not None:
        print(f'Training mask filter: {len(initial_loader.dataset.training_mask_paths)}/'
              f'{len(initial_loader.dataset.mask_paths)} masks; '
              f'policy={initial_loader.dataset.mask_filter_config["policy"]}', flush=True)
    fingerprint = dataset_fingerprint(initial_loader.dataset)
    print(f'Training images: {len(initial_loader.dataset)}; effective batch: {opt.batchSize}')
    model = create_model(opt)
    if model.data_fingerprint is not None and model.data_fingerprint != fingerprint:
        raise ValueError('Dataset or mask files changed since checkpoint; exact resume is not possible')
    model.data_fingerprint = fingerprint
    if opt.fresh_start:
        from util.selective_initialization import record_fresh_initialization
        record_fresh_initialization(model, opt)
        model.save_networks('initial')
        model.save_networks('latest')
    if opt.init_from or opt.warm_start:
        model.save_networks('latest')
        print(f'Saved migrated initial checkpoint at step {model.global_step}',flush=True)
    visualizer = Visualizer(opt)
    if opt.max_steps and model.global_step >= opt.max_steps:
        print('Checkpoint already reached max_steps')
        return
    stop = False
    for epoch in range(model.start_epoch, opt.epochs):
        loader = dataloader(opt, epoch=epoch, start_index=model.sample_offset)
        dataset_size = len(loader.dataset)
        if not 0 <= model.sample_offset < dataset_size:
            raise ValueError('Invalid checkpoint sample cursor')
        print(f'Epoch {epoch + 1}/{opt.epochs}, resume sample {model.sample_offset}')
        for data in loader:
            start = time.perf_counter()
            model.set_input(data)
            model.optimize_parameters()
            model.global_step += 1
            model.sample_offset += len(data['img'])
            epoch_complete = model.sample_offset == dataset_size
            if epoch_complete:
                model.update_learning_rate()
                model.start_epoch, model.sample_offset = epoch + 1, 0
            else:
                model.start_epoch = epoch
            step = model.global_step
            if model.frequency_enabled:
                with (Path(model.save_dir)/model.kd_metrics_filename).open('a') as stream:
                    stream.write(json.dumps(dict(step=step, epoch=epoch+1, **model.frequency_stats))+'\n')
            if opt.print_freq > 0 and step % opt.print_freq == 0:
                losses = model.get_current_errors()
                visualizer.print_current_errors(epoch + 1, step, losses,
                                                 (time.perf_counter() - start) / len(data['img']))
                if model.feature_kd:
                    print(f"LaMa feature KD: valid relation queries={model.kd_valid_queries}")
                if opt.display_id > 0:
                    visualizer.plot_current_errors(step, losses)
                    if model.frequency_enabled:
                        if model.feature_only_kd:
                            visualizer.plot_feature_metrics(step, model.frequency_stats)
                        else:
                            visualizer.plot_frequency_metrics(step, model.frequency_stats)
            if opt.display_freq > 0 and step % opt.display_freq == 0:
                visualizer.display_current_results(model.get_current_visuals(), epoch + 1, step=step,
                                                   metadata=model.visualization_metadata())
            if opt.save_latest_freq > 0 and step % opt.save_latest_freq == 0:
                model.save_networks('latest')
            if epoch_complete and opt.save_epoch_freq > 0 and (epoch + 1) % opt.save_epoch_freq == 0:
                model.save_networks(f'epoch_{epoch + 1:03d}')
            if opt.max_steps > 0 and step >= opt.max_steps:
                stop = True
                break
        model.save_networks('latest')
        if stop:
            break
    print(f'Training finished at step {model.global_step}; checkpoint: {model.save_dir}/latest_training.pth')
    return model


if __name__ == '__main__':
    main()
