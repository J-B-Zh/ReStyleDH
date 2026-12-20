import argparse
import os
import sys
from pathlib import Path

import torch
import model


class BaseOptions:
    def __init__(self):
        self.parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    def initialize(self, parser):
        parser.add_argument('--name', default='restyledh')
        parser.add_argument('--model', default='attention', choices=['attention'])
        parser.add_argument('--mask_type', type=int, nargs='+', choices=range(4), default=[3])
        parser.add_argument('--checkpoints_dir', default='./checkpoints')
        parser.add_argument('--which_iter', default='latest')
        parser.add_argument('--gpu_ids', default='0', help='One GPU ID, or -1 for CPU')
        parser.add_argument('--img_file', default='./data/images', help='Image directory or path-list .txt')
        parser.add_argument('--mask_file', default='./data/masks', help='Mask directory or path-list .txt')
        parser.add_argument('--mask_filter_manifest', default='',
                            help='Optional verified external-mask whitelist; used only for training')
        parser.add_argument('--exclude_img_file', default='', help='Training exclusions: directory or path list')
        parser.add_argument('--reference_exclude_file', default='', help='Held-out images excluded from retrieval')
        parser.add_argument('--mask_pairing', choices=['cycle', 'strict'], default='cycle')
        parser.add_argument('--loadSize', type=int, nargs=2, default=[286, 286], metavar=('H', 'W'))
        parser.add_argument('--fineSize', type=int, nargs=2, default=[1024, 1024], metavar=('H', 'W'))
        parser.add_argument('--resize_or_crop', choices=['resize', 'resize_and_crop', 'crop'], default='crop')
        parser.add_argument('--no_flip', action='store_true')
        parser.add_argument('--no_rotation', action='store_true')
        parser.add_argument('--no_augment', action='store_true', help='Disable all training augmentation')
        parser.add_argument('--batchSize', type=int, default=1)
        parser.add_argument('--nThreads', type=int, default=4)
        parser.add_argument('--no_shuffle', action='store_true')
        parser.add_argument('--seed', type=int, default=2026)
        parser.add_argument('--display_winsize', type=int, default=256)
        parser.add_argument('--display_id', type=int, default=0, help='Positive to enable optional Visdom')
        parser.add_argument('--display_port', type=int, default=8097)
        parser.add_argument('--display_server', default='http://127.0.0.1')
        parser.add_argument('--display_env', default='', help='Visdom environment; defaults to experiment name')
        parser.add_argument('--display_single_pane_ncols', type=int, default=0)
        parser.add_argument('--feature_file', default='./external/features')
        parser.add_argument('--cave_file', default='./data/images')
        parser.add_argument('--weights_path', default='./external/weights', help='Frozen style encoder root')
        return parser

    def gather_options(self, args=None):
        parser = self.initialize(self.parser)
        arguments = sys.argv[1:] if args is None else args
        known, _ = parser.parse_known_args([arg for arg in arguments if arg not in ('--help', '-h')])
        parser = model.get_option_setter(known.model)(parser, self.isTrain)
        return parser.parse_args(args)

    def parse(self, args=None):
        opt = self.gather_options(args)
        opt.isTrain = self.isTrain
        if opt.isTrain and opt.train_decoder and not opt.freeze_encoder_decoder:
            self.parser.error('--train_decoder requires the original IO freeze policy')
        if opt.isTrain and opt.migrate_decoder_no_rec:
            if not opt.continue_train or not opt.train_decoder or opt.lambda_rec!=0:
                self.parser.error('--migrate_decoder_no_rec requires resume, train_decoder and lambda_rec=0')
        if opt.isTrain and opt.cgi_init:
            if not opt.fresh_start or opt.continue_train or opt.graph_node_representation != 'conv_node':
                self.parser.error('--cgi_init requires a fresh convolutional-node experiment; never reinitialize during resume')
        if opt.isTrain and opt.encoder_decoder_init:
            if (not opt.fresh_start or opt.continue_train or opt.resume_from or opt.warm_start
                    or opt.init_from or opt.swin_init):
                self.parser.error('--encoder_decoder_init requires fresh training and no other initialization/resume')
            if opt.io_architecture != 'original' or not opt.freeze_encoder_decoder:
                self.parser.error('Complete original initialization requires original IO and frozen encoder/decoder')
        if opt.isTrain and opt.freeze_encoder_decoder:
            if opt.io_architecture != 'original' or not opt.global_conv or not opt.dual_ffc or opt.encoder_stage_ffc:
                self.parser.error('Frozen original IO requires original architecture, global_conv, dual_ffc and no stage FFCs')
        if opt.isTrain and opt.swin_init:
            if not opt.fresh_start or opt.continue_train or opt.resume_from or opt.warm_start or opt.init_from:
                self.parser.error('--swin_init requires --fresh_start and forbids resume/warm-start')
            if opt.io_architecture != 'lama_conv':
                self.parser.error('--swin_init in this experiment requires --io_architecture lama_conv')
        if opt.isTrain and opt.fresh_start:
            if (opt.continue_train or opt.resume_from or opt.warm_start or opt.init_from or opt.drop_decoder_kd
                    or opt.migrate_dense_cgi or opt.migrate_cgi_policy or opt.migrate_spatial_cgi or opt.migrate_lama_conv):
                self.parser.error('--fresh_start forbids full-state checkpoint loading and migrations')
            folder=Path(opt.checkpoints_dir)/opt.name
            if (folder/'latest_training.pth').exists() or (folder/'initial_training.pth').exists():
                self.parser.error('--fresh_start requires a new run directory without model checkpoints')
        if opt.isTrain and opt.warm_start and (opt.init_from or opt.continue_train or opt.resume_from):
            self.parser.error('--warm_start cannot be combined with resume/init_from')
        if opt.isTrain and opt.drop_decoder_kd and not opt.continue_train:
            self.parser.error('--drop_decoder_kd requires --continue_train')
        if opt.isTrain and opt.migrate_dense_cgi and not opt.continue_train:
            self.parser.error('--migrate_dense_cgi requires --continue_train')
        if opt.isTrain and opt.init_from and opt.continue_train:
            self.parser.error('--init_from and --continue_train are mutually exclusive')
        if opt.isTrain and opt.resume_from and not opt.continue_train:
            self.parser.error('--resume_from requires --continue_train')
        if opt.batchSize < 1 or opt.nThreads < 0 or any(n < 256 or n % 256 for n in opt.fineSize):
            self.parser.error('batchSize must be positive; fineSize must be multiples of 256; nThreads >= 0')
        if opt.isTrain and (opt.max_steps < 0 or min(opt.display_freq, opt.print_freq,
                                                    opt.save_latest_freq, opt.save_epoch_freq) < 0):
            self.parser.error('Step limits and reporting frequencies must be nonnegative')
        opt.gpu_ids = [int(value) for value in opt.gpu_ids.split(',') if int(value) >= 0]
        if len(opt.gpu_ids) > 1:
            self.parser.error('Single-process training uses one GPU; use train_ddp.py for multi-GPU or micro_batch_size for memory')
        if opt.gpu_ids:
            if not torch.cuda.is_available():
                self.parser.error('CUDA unavailable; use --gpu_ids -1 for CPU')
            torch.cuda.set_device(opt.gpu_ids[0])
        self.print_options(opt)
        return opt

    @staticmethod
    def print_options(opt):
        if int(os.environ.get('RANK','0')) != 0:
            return
        text = '\n'.join(f'{key}: {value}' for key, value in sorted(vars(opt).items()))
        print(text)
        directory = Path(opt.checkpoints_dir) / opt.name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / ('train_opt.txt' if opt.isTrain else 'test_opt.txt')).write_text(text + '\n')
