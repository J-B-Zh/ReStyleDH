from .base_options import BaseOptions


class TrainOptions(BaseOptions):
    def initialize(self, parser):
        parser = super().initialize(parser)
        self.isTrain = True
        parser.set_defaults(batchSize=1, fineSize=[1024, 1024], resize_or_crop='resize')
        parser.add_argument('--verify_ddp', action='store_true', help='Validation: compare complete trainable state hashes across ranks each step')
        parser.add_argument('--epochs', type=int, default=300)
        parser.add_argument('--lr', type=float, default=2e-4)
        parser.add_argument('--weight_decay', type=float, default=0.01, help='AdamW weight decay')
        parser.add_argument('--continue_train', action='store_true', help='Restore full state, not just weights')
        parser.add_argument('--fresh_start',action='store_true',help='Require new training state; save immutable step-zero checkpoint; allow explicit --swin_init')
        parser.add_argument('--swin_init', default='',
                            help='Fresh run only: initialize strictly matching encoder/decoder Swin blocks from original G weights')
        parser.add_argument('--encoder_decoder_init', default='',
                            help='Fresh run: strictly load complete original encoder/decoder including convolutions')
        parser.add_argument('--freeze_encoder_decoder', action='store_true',
                            help='Freeze original IO; --train_decoder overrides the decoder freeze')
        parser.add_argument('--train_decoder', action='store_true',
                            help='Keep the encoder frozen and train the complete original decoder')
        parser.add_argument('--migrate_decoder_no_rec', action='store_true',
                            help='One-time exact resume: unfreeze decoder, remove pixel reconstruction, retain all existing moments')
        parser.add_argument('--cgi_init', default='',
                            help='Fresh training only: load original gr.layers_down/soft_gr/layers_up weights')
        parser.add_argument('--no_distillation', action='store_true',
                            help='Disable every KD branch and auxiliary; retain only reconstruction/style/GAN training')
        parser.add_argument('--init_from', default='', help='Migrate an old student checkpoint into the new dual-FFC architecture')
        parser.add_argument('--warm_start', default='', help='Initialize center/global SI experiment from G/D/KD weights; reset optimizers and epoch')
        parser.add_argument('--drop_decoder_kd', action='store_true',help='One-time exact-state resume migration from feature KD to encoder-only KD')
        parser.add_argument('--migrate_dense_cgi',action='store_true',help='Explicitly resume a tile-node checkpoint with one CGI node per 32-pixel feature cell')
        parser.add_argument('--migrate_cgi_policy', action='store_true',
                            help='Explicitly change only CGI candidates/neighbour ratio while preserving full resume state')
        parser.add_argument('--migrate_spatial_cgi', action='store_true',
                            help='Explicitly resume dense CGI as 256-image-block nodes retaining Cx8x8 features')
        parser.add_argument('--migrate_lama_conv', action='store_true',
                            help='Explicit migration to whole-image convolutional IO with encoder FFC removed')
        parser.add_argument('--save_visuals', action='store_true',help='Archive the exact displayed PNG panels under the checkpoint run directory')
        parser.add_argument('--resume_from', default='',
                            help='Full checkpoint path with --continue_train; save new checkpoints under checkpoints_dir/name')
        parser.add_argument('--micro_batch_size', type=int, default=1,
                            help='Accumulate gradients to batchSize without retaining all activations')
        parser.add_argument('--max_steps', type=int, default=0, help='0: full training; positive: bounded smoke run')
        parser.add_argument('--display_freq', type=int, default=100)
        parser.add_argument('--display_lama', action='store_true',
                            help='Add frozen LaMa RGB composite to display panels; requires an active LaMa feature teacher')
        parser.add_argument('--print_freq', type=int, default=100)
        parser.add_argument('--save_latest_freq', type=int, default=1000, help='0 disables periodic saves')
        parser.add_argument('--save_epoch_freq', type=int, default=10)
        parser.add_argument('--no_html', action='store_true')
        return parser
