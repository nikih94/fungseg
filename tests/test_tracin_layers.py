from __future__ import annotations

import tempfile
import csv
import json
from contextlib import ExitStack
from types import SimpleNamespace
import yaml
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.analysis.tracin_layers import (
    batch_layer_gradients, checkpoint_rates, compute_layer_influence,
    layer_catalog, normalize_layers, resolve_layers,
)
from src.analysis.tracin import analysis_signature, load_tracin_config, run_analysis, TracinPatch, main, build_analysis_model
from src.utils.checkpoint import make_tracin_checkpoint_load_func


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(1, 2, 1)
        self.decoder = nn.Conv2d(2, 2, 1)
        self.segmentation_head = nn.Linear(2, 1)

    def forward(self, x):
        x = self.decoder(torch.tanh(self.encoder(x))).mean((2, 3))
        return self.segmentation_head(x)


class PatchLoss(nn.Module):
    reduction = 'mean'

    def forward(self, outputs, targets):
        return ((outputs - targets) ** 2).flatten(1).mean(1).mean()


class TracinLayerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.model = TinyModel().eval()
        self.layers = ['encoder', 'decoder', 'segmentation_head']
        self.loss = PatchLoss()
        self.x = torch.randn(3, 1, 2, 2)
        self.y = torch.randn(3, 1)

    def test_selection_scopes_and_legacy(self):
        self.assertEqual(resolve_layers(self.model), ['segmentation_head'])
        self.assertEqual(resolve_layers(self.model, ['encoder']), ['encoder'])
        for scope, expected in [('all', 'segmentation_head'), ('encoder', 'encoder'),
                                ('decoder', 'decoder'), ('head', 'segmentation_head')]:
            self.assertEqual(resolve_layers(self.model, {'mode': 'last_n', 'scope': scope, 'count': 1}), [expected])
        self.assertEqual(resolve_layers(self.model, {'mode': 'last_n', 'count': 2}), self.layers[-2:])
        rows = layer_catalog(self.model, {'encoder_lr': 0.1})
        self.assertEqual([r['optimizer_group'] for r in rows], ['encoder', 'decoder', 'decoder'])
        self.assertEqual([r['eligible_order'] for r in rows], [1, 2, 3])

    def test_unsupported_and_invalid_selections(self):
        for value in [[], ['encoder', 'encoder'], {'mode': 'last_n', 'count': True},
                      {'mode': 'last_n', 'count': 1.5}, {'mode': 'names', 'names': [3]}]:
            with self.assertRaises(ValueError):
                normalize_layers(value)
        for value in [['missing'], {'mode': 'last_n', 'count': 4}]:
            with self.assertRaises(ValueError):
                resolve_layers(self.model, value)
        self.model.depthwise = nn.Conv2d(2, 2, 3, groups=2)
        self.model.same = nn.Conv2d(2, 2, 3, padding='same')
        self.model.reflect = nn.Conv2d(2, 2, 3, padding=1, padding_mode='reflect')
        self.model.norm = nn.LayerNorm(2)
        for name in ['depthwise', 'same', 'reflect', 'norm']:
            with self.assertRaisesRegex(ValueError, 'Unsupported'):
                resolve_layers(self.model, [name])
        self.assertEqual(resolve_layers(self.model, {'mode': 'last_n', 'count': 1}), ['segmentation_head'])

    def test_shared_gradients_match_individual_autograd(self):
        actual = batch_layer_gradients(self.model, self.layers, self.x, self.y, self.loss)
        for index in range(len(self.x)):
            value = self.loss(self.model(self.x[index:index+1]), self.y[index:index+1])
            expected = torch.autograd.grad(value, tuple(self.model.parameters()))
            offset = 0
            for name in self.layers:
                for grad in actual[name]:
                    torch.testing.assert_close(grad[index], expected[offset].flatten())
                    offset += 1
        self.assertTrue(all(not hasattr(p, 'sample_grad') for p in self.model.parameters()))
        self.assertTrue(all(not m._forward_hooks and not m._backward_hooks for m in self.model.modules()))

    def test_scores_rates_and_backward_reuse(self):
        loader = DataLoader(TensorDataset(self.x, self.y), batch_size=2)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoints = []
            expected = {name: torch.zeros(3, 3, dtype=torch.float64) for name in self.layers}
            for epoch in (1, 2):
                rates = {'encoder': 0.05 * epoch, 'decoder': 0.2 * epoch}
                path = Path(tmp) / f'epoch_{epoch:03d}.pt'
                torch.save({'model_state_dict': self.model.state_dict(), 'learning_rate_metadata': {
                    'tracin_learning_rates': {'timing': 'used_during_epoch', 'values_by_group': rates}}}, path)
                checkpoints.append((epoch, path))
                gradients = batch_layer_gradients(self.model, self.layers, self.x, self.y, self.loss)
                for name in self.layers:
                    group = 'encoder' if name == 'encoder' else 'decoder'
                    expected[name] += sum(g @ g.T for g in gradients[name]).double() * rates[group]
            groups = {'encoder': 'encoder', 'decoder': 'decoder', 'segmentation_head': 'decoder'}
            with patch('src.analysis.tracin_layers.batch_layer_gradients', wraps=batch_layer_gradients) as calls:
                combined, per_layer = compute_layer_influence(self.model, self.layers, groups, checkpoints, loader, loader, self.loss)
                self.assertEqual(calls.call_count, 8)
            for name in self.layers:
                torch.testing.assert_close(per_layer[name], expected[name], rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(combined, sum(per_layer.values()), rtol=0, atol=0)
            with patch('src.analysis.tracin_layers.batch_layer_gradients', wraps=batch_layer_gradients) as calls:
                only, diagnostics = compute_layer_influence(self.model, self.layers, groups, checkpoints, loader, loader, self.loss, write_layer_scores=False)
                self.assertEqual(calls.call_count, 8)
            self.assertEqual(diagnostics, {})
            torch.testing.assert_close(only, combined)

    def test_final_head_matches_captum(self):
        from captum.influence import TracInCP
        loader = DataLoader(TensorDataset(self.x, self.y), batch_size=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'epoch.pt'
            torch.save({'model_state_dict': self.model.state_dict(), 'learning_rate_metadata': {
                'tracin_learning_rates': {'timing': 'used_during_epoch', 'values_by_group': {'decoder': 0.3}}}}, path)
            actual, _ = compute_layer_influence(self.model, ['segmentation_head'], {'segmentation_head': 'decoder'}, [(1, path)], loader, loader, self.loss)
            captum = TracInCP(self.model, loader, [str(path)],
                             checkpoints_load_func=make_tracin_checkpoint_load_func('decoder'),
                             layers=['segmentation_head'], loss_fn=self.loss, batch_size=2,
                             sample_wise_grads_per_batch=True)
            expected = captum.influence(loader, show_progress=False)
            torch.testing.assert_close(actual, expected.double(), rtol=1e-5, atol=1e-7)

    def test_listing_does_not_load_data_or_analyze(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / 'config.yaml'
            config_path.write_text(Path('multiclass-config-segformer.yaml').read_text())
            args = SimpleNamespace(run_dir=tmp, list_layers=True)
            with patch('src.analysis.tracin.parse_args', return_value=args), \
                 patch('src.analysis.tracin.build_analysis_model', return_value=self.model), \
                 patch('src.analysis.tracin.run_analysis', side_effect=AssertionError('no analysis')), \
                 patch('builtins.print') as output:
                main()
            self.assertTrue(any('segmentation_head' in str(call) for call in output.call_args_list))
        config = {'model': {'name': 'fixture', 'encoder_weights': 'imagenet'}}
        with patch('src.analysis.tracin.build_model', return_value=self.model) as build:
            build_analysis_model(config)
        self.assertIsNone(build.call_args.args[0]['encoder_weights'])
        self.assertEqual(config['model']['encoder_weights'], 'imagenet')

    def test_workflow_reports_reuse_and_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / 'run'
            fold = run / 'fold_0'
            fold.mkdir(parents=True)
            from src.utils.config import DEFAULT_CONFIG
            from copy import deepcopy
            training = deepcopy(DEFAULT_CONFIG)
            training['segmentation']['mode'] = 'multiclass'
            fixture_loss = {
                'name': 'multiclass_adaptive_patch_ce_dice_loci_cldice',
                'patch_type_weights': {}, 'iterations': 4, 'iterations_csv': None,
                'static_patch_iterations': {'enabled': True, 'margin_iterations': 0, 'round_up_to': 1},
                'smooth': 1e-6, 'cldice_smooth': 1.0,
            }
            training['loss'] = deepcopy(fixture_loss)
            training['optimizer'] = {'name': 'adamw', 'encoder_lr': 0.1, 'decoder_lr': 0.3}
            training['checkpointing']['tracin_learning_rate']['group_name'] = 'decoder'
            (run / 'config.yaml').write_text(yaml.safe_dump(training))
            (run / 'split_manifest.csv').write_text('fold,split,source_id\n0,train,train\n0,val,val\n')
            torch.save({'model_state_dict': self.model.state_dict(), 'learning_rate_metadata': {
                'tracin_learning_rates': {'timing': 'used_during_epoch', 'values_by_group': {'encoder': 0.1, 'decoder': 0.3}}}}, fold / 'epoch_001.pt')
            analysis = yaml.safe_load(Path('tracin-config.yaml').read_text())
            analysis['loss'] = deepcopy(fixture_loss)
            analysis['layers'] = {'mode': 'names', 'names': self.layers}
            analysis['checkpoints']['epochs'] = [1]
            analysis['cache']['enabled'] = False
            analysis['device'] = 'cpu'
            analysis['show_progress'] = False
            config_path = root / 'analysis.yaml'
            config_path.write_text(yaml.safe_dump(analysis))
            patches = [TracinPatch(name, name, root / name, {}, 0, 0, 2, 'loci_only', 1, index)
                       for index, name in enumerate(['train', 'val'])]
            with ExitStack() as stack:
                stack.enter_context(patch('src.analysis.tracin.build_analysis_model', side_effect=lambda _: TinyModel()))
                stack.enter_context(patch('src.analysis.tracin._discover_records', return_value=[SimpleNamespace(source_id=n) for n in ['train', 'val']]))
                stack.enter_context(patch('src.analysis.tracin.build_patch_manifest', return_value=(patches, [])))
                stack.enter_context(patch('src.analysis.tracin.manifest_rows', return_value=[]))
                stack.enter_context(patch('src.analysis.tracin._manifest_fingerprint', return_value='fixture'))
                stack.enter_context(patch('src.analysis.tracin.TracinPatchDataset', side_effect=lambda *a, **k: TensorDataset(self.x[:1], self.y[:1])))
                stack.enter_context(patch('src.analysis.tracin.build_loss', return_value=self.loss))
                stack.enter_context(patch('src.analysis.tracin.TracinAdaptiveLoss', side_effect=lambda loss, **k: loss))
                output = run_analysis(config_path, run)
                def score(path):
                    with path.open() as handle:
                        return float(next(csv.DictReader(handle))['mean_influence'])
                combined = score(output / 'image_influence_summary.csv')
                self.assertAlmostEqual(combined, sum(score(output / 'layers' / n / 'image_influence_summary.csv') for n in self.layers))
                for name in self.layers:
                    self.assertTrue((output / 'fold_0' / 'layers' / name / 'patch_pair_influence.csv').exists())
                with patch('src.analysis.tracin.compute_layer_influence', side_effect=AssertionError('must reuse')):
                    run_analysis(config_path, run)
                before = {p: p.read_bytes() for p in output.rglob('*') if p.is_file()}
                checkpoint = fold / 'epoch_001.pt'
                original_bytes = checkpoint.read_bytes()
                payload = torch.load(checkpoint, weights_only=False)
                payload['model_state_dict']['segmentation_head.bias'] += 1
                torch.save(payload, checkpoint)
                with self.assertRaisesRegex(ValueError, 'different run/data/checkpoint'):
                    run_analysis(config_path, run)
                self.assertEqual(before, {p: p.read_bytes() for p in output.rglob('*') if p.is_file()})
                checkpoint.write_bytes(original_bytes)
                original_config = (run / 'config.yaml').read_bytes()
                training['augmentations']['normalize']['mean'][0] += 0.1
                (run / 'config.yaml').write_text(yaml.safe_dump(training))
                with self.assertRaisesRegex(ValueError, 'different run/data/checkpoint'):
                    run_analysis(config_path, run)
                self.assertEqual(before, {p: p.read_bytes() for p in output.rglob('*') if p.is_file()})
                (run / 'config.yaml').write_bytes(original_config)
                split_file = run / 'split_manifest.csv'
                original_splits = split_file.read_bytes()
                split_file.write_text('fold,split,source_id\n0,train,val\n0,val,train\n')
                with self.assertRaisesRegex(ValueError, 'different run/data/checkpoint'):
                    run_analysis(config_path, run)
                self.assertEqual(before, {p: p.read_bytes() for p in output.rglob('*') if p.is_file()})
                split_file.write_bytes(original_splits)
                analysis['sampling']['mode'] = 'all'
                config_path.write_text(yaml.safe_dump(analysis))
                with self.assertRaisesRegex(ValueError, 'different analysis settings'):
                    run_analysis(config_path, run)
                self.assertEqual(before, {p: p.read_bytes() for p in output.rglob('*') if p.is_file()})
                analysis['layers']['names'] = ['segmentation_head']
                config_path.write_text(yaml.safe_dump(analysis))
                with self.assertRaisesRegex(ValueError, 'different analysis settings'):
                    run_analysis(config_path, run)
                run_analysis(config_path, run, force=True)
                self.assertFalse((output / 'layers' / 'encoder').exists())
                self.assertFalse((output / 'fold_0' / 'layers' / 'encoder').exists())
                summary = json.loads((output / 'fold_0' / 'summary.json').read_text())
                self.assertEqual(summary['layers'], ['segmentation_head'])

    def test_missing_rates_and_signature(self):
        with self.assertRaises(ValueError):
            checkpoint_rates({}, ['encoder'])
        payload = {'learning_rate_metadata': {'tracin_learning_rates': {
            'timing': 'used_during_epoch', 'values_by_group': {'default': 0.1}}}}
        self.assertEqual(checkpoint_rates(payload, ['default']), {'default': 0.1})
        with self.assertRaises(ValueError):
            checkpoint_rates(payload, ['encoder'])
        config = load_tracin_config('tracin-config.yaml')
        original = analysis_signature(config)
        config['layers'] = ['encoder']
        self.assertNotEqual(original, analysis_signature(config))
        config['layers'] = original['layers']
        config['checkpoints'] = {**config['checkpoints'], 'learning_rate_group': 'decoder'}
        self.assertNotEqual(original, analysis_signature(config))


    def test_hrnet_classifier_is_head_without_duplicate_state_keys(self):
        from src.models.hrnet import MMSegHRNetV2W32
        model = MMSegHRNetV2W32.__new__(MMSegHRNetV2W32)
        nn.Module.__init__(model)
        model.encoder = nn.Conv2d(3, 4, 1)
        model.decoder = nn.Module()
        model.decoder.conv_seg = nn.Conv2d(4, 3, 1)
        self.assertEqual(resolve_layers(model), ['decoder.conv_seg'])
        self.assertFalse(any(name.startswith('segmentation_head') for name in model.state_dict()))

    def test_input_signatures_hash_content_and_all_effective_inputs(self):
        import copy
        import os
        from src.analysis.tracin import fold_input_signature, _manifest_fingerprint
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('image', 'loci', 'inoculum', 'checkpoint'):
                (root / name).write_bytes(b'first')
            patches = [TracinPatch('p', 's', root / 'image', {'loci': root / 'loci', 'inoculum': root / 'inoculum'}, 0, 0, 2, 'loci_only', 1, 0)]
            checkpoints = [(1, root / 'checkpoint')]
            config = {'augmentations': {'normalize': {'mean': [0, 0, 0]}}}
            splits = {'train': ['s'], 'val': ['v']}
            baseline = fold_input_signature(root, config, patches, splits, checkpoints)
            for name in ('image', 'loci', 'inoculum', 'checkpoint'):
                path = root / name
                stat = path.stat()
                path.write_bytes(b'other')
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                self.assertNotEqual(baseline, fold_input_signature(root, config, patches, splits, checkpoints))
                path.write_bytes(b'first')
            changed = copy.deepcopy(config)
            changed['augmentations']['normalize']['mean'][0] = 0.5
            self.assertNotEqual(baseline, fold_input_signature(root, changed, patches, splits, checkpoints))
            self.assertNotEqual(baseline, fold_input_signature(root / 'other', config, patches, splits, checkpoints))
            self.assertNotEqual(baseline, fold_input_signature(root, config, patches, {'train': ['v'], 'val': ['s']}, checkpoints))


if __name__ == '__main__':
    unittest.main()
