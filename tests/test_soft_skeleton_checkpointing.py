from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from src.losses.factory import build_loss
from src.metrics.segmentation import soft_skeletonize, soft_cldice_scores_from_probabilities
from src.utils.config import DEFAULT_CONFIG, load_config, config_for_persistence
from src.utils.experiment_runner import config_hash


class SoftSkeletonCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_skeleton_outputs_and_gradients(self):
        torch.manual_seed(123)
        masks = torch.rand(5, 1, 16, 16)
        masks[0].zero_()
        masks[1].fill_(1)
        masks[2].zero_(); masks[2, :, 8, 2:14] = 1
        masks[3].zero_(); masks[3, :, 3:13, 3:13] = 1
        for iterations, chunk in [(0, 10), (3, 10), (10, 10), (20, 10), (23, 10), (8, 3)]:
            with self.subTest(iterations=iterations, chunk=chunk):
                values = []
                for enabled in (False, True):
                    x = masks.clone().requires_grad_()
                    y = soft_skeletonize(x, iterations, soft_skeleton_checkpointing={
                        'enabled': enabled, 'iterations_per_checkpoint': chunk})
                    grad, = torch.autograd.grad(y.square().sum(), x)
                    values.append((y, grad))
                for ordinary, checkpointed in zip(*values):
                    torch.testing.assert_close(ordinary, checkpointed, rtol=1e-6, atol=1e-7)

    def test_all_loss_families_and_optimizer_update(self):
        names = ['cldice', 'soft_cldice', 'bce_dice_cldice', 'tversky_soft_cldice',
                 'multiclass_ce_dice_loci_cldice', 'multiclass_geometry_ce_dice_loci_cldice',
                 'multiclass_adaptive_patch_ce_dice_loci_cldice']
        for name in names:
            multi = name.startswith('multiclass')
            torch.manual_seed(8)
            original = torch.randn(4, 3 if multi else 1, 12, 12)
            target = torch.randint(0, 3, (4, 12, 12)) if multi else torch.randint(0, 2, original.shape).float()
            target[0].zero_(); target[1].fill_(1)
            results = []
            for enabled in (False, True):
                loss = build_loss({**deepcopy(load_config('multiclass-config-segformer.yaml')['loss']), 'name': name, 'iterations': 13,
                                  'soft_skeleton_checkpointing': {'enabled': enabled, 'iterations_per_checkpoint': 5}})
                logits = torch.nn.Parameter(original.clone())
                optimizer = torch.optim.SGD([logits], lr=.1)
                kwargs = {'geometry_weights': torch.ones_like(target).float()} if 'geometry' in name else {}
                value = loss(logits, target, soft_cldice_iterations=torch.tensor([0, 5, 11, 13]), **kwargs)
                value.backward()
                gradient = logits.grad.clone()
                optimizer.step()
                results.append((value, gradient, logits.clone()))
            with self.subTest(name=name):
                for ordinary, checkpointed in zip(*results):
                    torch.testing.assert_close(ordinary, checkpointed, rtol=1e-6, atol=1e-7)

    def test_no_checkpoint_without_grad_and_zero_weight_skip(self):
        with patch('src.metrics.segmentation.checkpoint') as checkpoint:
            soft_skeletonize(torch.rand(1, 1, 8, 8), 12, soft_skeleton_checkpointing={'enabled': True})
            with torch.no_grad():
                soft_skeletonize(torch.rand(1, 1, 8, 8, requires_grad=True), 12,
                                 soft_skeleton_checkpointing={'enabled': True})
            loss = build_loss({**deepcopy(load_config('multiclass-config-segformer.yaml')['loss']), 'name': 'multiclass_adaptive_patch_ce_dice_loci_cldice',
                              'weighting': 'fixed', 'fixed_weights': {'cross_entropy': 1, 'dice_loci': 0, 'dice_inoculum': 0, 'loci_cldice': 0, 'focal': 0, 'tversky_loci': 0},
                              'soft_skeleton_checkpointing': {'enabled': True}})
            loss(torch.randn(2, 3, 8, 8, requires_grad=True), torch.ones(2, 8, 8, dtype=torch.long)).backward()
            checkpoint.assert_not_called()

    def test_retained_storage_reduction(self):
        storage = []
        for enabled in (False, True):
            retained = {}
            def pack(tensor):
                retained[tensor.untyped_storage().data_ptr()] = tensor.untyped_storage().nbytes()
                return tensor
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
                x = torch.rand(2, 1, 32, 32, requires_grad=True)
                soft_skeletonize(x, 30, soft_skeleton_checkpointing={
                    'enabled': enabled, 'iterations_per_checkpoint': 10})
            storage.append(sum(retained.values()))
        self.assertLess(storage[1], storage[0] / 2, storage)

    def test_validation_persistence_and_hash_compatibility(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.yaml'
            path.write_text('{}')
            baseline = load_config(path)
            legacy = deepcopy(baseline)
            legacy['loss'].pop('soft_skeleton_checkpointing')
            self.assertEqual(config_hash(baseline), config_hash(legacy))
            for settings in [None, [], 'yes', {'enabled': 1}, {'enabled': 'false'},
                             {'iterations_per_checkpoint': 0}, {'iterations_per_checkpoint': True},
                             {'iterations_per_checkpoint': 1.5}]:
                path.write_text(yaml.safe_dump({'loss': {'soft_skeleton_checkpointing': settings}}))
                with self.subTest(settings=settings), self.assertRaises(ValueError):
                    load_config(path)
            enabled = deepcopy(baseline)
            enabled['loss']['soft_skeleton_checkpointing']['enabled'] = True
            self.assertNotEqual(config_hash(enabled), config_hash(legacy))
            self.assertTrue(config_for_persistence(enabled)['loss']['soft_skeleton_checkpointing']['enabled'])
            baseline['loss']['soft_skeleton_checkpointing']['iterations_per_checkpoint'] = 99
            self.assertEqual(config_hash(baseline), config_hash(legacy))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is unavailable')
    def test_cuda_amp(self):
        torch.manual_seed(12)
        original = torch.randn(3, 1, 16, 16, device='cuda')
        target = torch.randint(0, 2, original.shape, device='cuda').float()
        results = []
        for enabled in (False, True):
            x = original.clone().requires_grad_()
            with torch.autocast('cuda', dtype=torch.float16):
                loss = 1 - soft_cldice_scores_from_probabilities(x.sigmoid(), target, [0, 11, 23],
                    soft_skeleton_checkpointing={'enabled': enabled, 'iterations_per_checkpoint': 10}).mean()
            results.append((loss, torch.autograd.grad(loss, x)[0]))
        for a, b in zip(*results):
            torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-5)
