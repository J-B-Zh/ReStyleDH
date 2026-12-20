from .base_options import BaseOptions


class TestOptions(BaseOptions):
    __test__ = False

    def initialize(self, parser):
        parser = super().initialize(parser)
        self.isTrain = False
        parser.add_argument('--results_dir', default='./results/restyledh')
        parser.add_argument('--how_many', type=int, default=0, help='0 tests all images')
        return parser
