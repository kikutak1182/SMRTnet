import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from rna_model_runtime.runtime import _ProjectionHead

from retrieval.dataset import InteractionIndex, prepare_interaction_dataset
from retrieval.cv1_baseline import validation_relevance
from retrieval.compare_epochs import evaluate_embeddings, project_features
from retrieval.cv1_step4 import train_condition
from retrieval.test_cv1_baseline import toy_data
from retrieval.terminal_encoders import (BRANCHES, CHECKPOINT_FORMAT, TerminalEncoder,
    TerminalBiEncoder, capture_terminal_inputs, terminal_loss_step, load_terminal_checkpoint)


def toy_backbone():
    backbone = nn.Module()
    for pairs in BRANCHES.values():
        for index, (linear, norm) in enumerate(pairs):
            setattr(backbone, linear, nn.Linear(3 + index, 128))
            setattr(backbone, norm, nn.LayerNorm(128, eps=1e-4))
    return backbone


class TerminalEncoderTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.backbone = toy_backbone().requires_grad_(False).eval()
        self.rna = TerminalEncoder.from_backbone(self.backbone, 'rna')
        self.compound = TerminalEncoder.from_backbone(self.backbone, 'compound')

    def test_genuine_pretrained_layers_are_copied_and_specifications_round_trip(self):
        values = torch.randn(4, 7)
        reference = torch.cat([self.backbone.LN1(self.backbone.mlp_l4(values[:, :3])),
                               self.backbone.LN3(self.backbone.fct(values[:, 3:]))], dim=1)
        torch.testing.assert_close(self.rna(values), reference)
        recovered = TerminalEncoder.from_specification(self.rna.specification())
        recovered.load_state_dict(self.rna.state_dict(), strict=True)
        torch.testing.assert_close(recovered(values), reference)
        with torch.no_grad():
            self.rna.layers['mlp_l4'].weight.add_(1.)
        self.assertFalse(torch.equal(self.rna.layers['mlp_l4'].weight, self.backbone.mlp_l4.weight))
        with self.assertRaises(ValueError):
            self.rna(torch.zeros(4, 8))

    def test_loss_updates_all_terminal_branches_without_updating_upstream_or_cache(self):
        self.rna.requires_grad_(True)
        self.compound.requires_grad_(True)
        model = TerminalBiEncoder(self.rna, self.compound,
            _ProjectionHead(256, 32, 8), _ProjectionHead(256, 32, 8), .07)
        train = prepare_interaction_dataset(toy_data())
        inputs = torch.randn(2, 7)
        compounds = torch.randn(3, 7)
        saved_inputs = inputs.clone()
        original_backbone = copy.deepcopy(self.backbone.state_dict())
        original = copy.deepcopy(model.state_dict())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        loss = terminal_loss_step(model, train, list(range(6)), inputs, compounds,
            torch.arange(3), InteractionIndex(train))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                            for parameter in model.parameters()))
        optimizer.step()
        for name in ('rna_terminal', 'compound_terminal'):
            self.assertTrue(any(not torch.equal(value, original[f'{name}.{key}'])
                                for key, value in getattr(model, name).state_dict().items()))
        self.assertTrue(all(torch.equal(value, original_backbone[key]) for key, value in self.backbone.state_dict().items()))
        self.assertIsNone(inputs.grad)
        torch.testing.assert_close(inputs, saved_inputs)

    def test_capture_uses_runtime_input_order_and_removes_hooks_after_error(self):
        items = [torch.randn(1, 7) for _ in range(3)]
        def encode(batch):
            for row in batch:
                self.backbone.mlp_l4(row[:, :3])
                self.backbone.fct(row[:, 3:])
        values = capture_terminal_inputs(self.backbone, 'rna', encode, items, batch_size=2)
        np.testing.assert_array_equal(values, torch.cat(items).numpy())
        def fail(batch):
            encode(batch[:1])
            raise RuntimeError('input error')
        with self.assertRaisesRegex(RuntimeError, 'input error'):
            capture_terminal_inputs(self.backbone, 'rna', fail, items)
        self.assertFalse(self.backbone.mlp_l4._forward_pre_hooks)
        self.assertFalse(self.backbone.fct._forward_pre_hooks)

    def test_complete_checkpoint_reloads_learned_layers_and_rejects_projection_only(self):
        model = TerminalBiEncoder(self.rna, self.compound,
            _ProjectionHead(256, 32, 8), _ProjectionHead(256, 32, 8), .07).eval()
        with torch.no_grad():
            model.rna_terminal.layers['mlp_l4'].weight.add_(.1)
        payload = dict(checkpoint_format=CHECKPOINT_FORMAT, projection_hidden_dim=32, projection_dim=8,
            terminal_specifications={name: getattr(model, f'{name}_terminal').specification() for name in ('rna','compound')},
            logit_scale=model.logit_scale.detach(),
            **{name: getattr(model, name).state_dict() for name in ('rna_terminal','compound_terminal','rna_projection','compound_projection')})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'weights.pt'
            torch.save(payload, path)
            restored, _ = load_terminal_checkpoint(path)
            inputs = torch.randn(3, 7)
            torch.testing.assert_close(restored.rna_pipeline()(inputs), model.rna_pipeline()(inputs))
            torch.testing.assert_close(restored.compound_pipeline()(inputs), model.compound_pipeline()(inputs))
            torch.save(dict(rna_projection=payload['rna_projection']), path)
            with self.assertRaisesRegex(ValueError, 'projection-only'):
                load_terminal_checkpoint(path)

    def test_installation_reproduces_learned_terminal_features_in_full_runtime_layers(self):
        self.rna.requires_grad_(True)
        with torch.no_grad():
            self.rna.layers['fct'].weight.mul_(.5)
        self.rna.install_on(self.backbone)
        values = torch.randn(2, 7)
        expected = torch.cat([self.backbone.LN1(self.backbone.mlp_l4(values[:, :3])),
                              self.backbone.LN3(self.backbone.fct(values[:, 3:]))],dim=1)
        torch.testing.assert_close(self.rna(values), expected)

    def test_warm_continuation_preserves_start_and_freezes_only_the_control(self):
        model = TerminalBiEncoder(copy.deepcopy(self.rna),copy.deepcopy(self.compound),
            _ProjectionHead(256,256,128),_ProjectionHead(256,256,128),.07).eval()
        prepared = prepare_interaction_dataset(toy_data())
        train = prepared[prepared.CompoundID < 2].reset_index(drop=True)
        _,labels = validation_relevance(prepared[prepared.CompoundID == 2])
        inputs = [torch.randn(2,7).numpy(),torch.randn(3,7).numpy()]
        ids = ['rna_000000','rna_000001']
        metrics,_ = evaluate_embeddings(project_features(model.rna_pipeline(),inputs[0],128),
            project_features(model.compound_pipeline(),inputs[1][[2]],128),ids,labels)
        warm = dict(epoch=20,validation_metrics=metrics,logit_scale=model.logit_scale.detach(),
            **{name:getattr(model,name).state_dict() for name in ('rna_projection','compound_projection')})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            warm_path = root/'warm.pt'
            torch.save(warm,warm_path)
            np.savez(root/'upstream_inputs.npz',rna=inputs[0],compound=inputs[1])
            args = SimpleNamespace(output_dir=root,epochs=1,device='cpu')
            context = (train,[self.rna,self.compound],inputs,torch.arange(3),labels,[2],ids,{'hyperparameters':{}})
            for name,freeze,lr in [('control',True,0.),('learned',False,1e-6)]:
                run = root/name
                train_condition(args,run,42,lr,context,warm_start=warm_path,projection_lr=1e-4,freeze_terminal=freeze)
                loaded,payload = load_terminal_checkpoint(run/'checkpoints/terminal_epoch0.pt')
                for key,value in model.rna_projection.state_dict().items():
                    torch.testing.assert_close(loaded.rna_projection.state_dict()[key],value)
                self.assertEqual(payload['validation_metrics'],metrics)
                # Tiny catalog: Recall@100 is already perfect, so epoch 0 is
                # legitimately kept while training still updates the model.
                _,best = load_terminal_checkpoint(run/'checkpoints/terminal_best.pt')
                self.assertEqual(best['epoch'],0)
                import json
                deltas = json.loads((run/'training_parameter_deltas.json').read_text())
                changes = [value for values in deltas.values() for value in values.values()]
                self.assertEqual(all(value==0 for value in changes),freeze)


if __name__ == '__main__':
    unittest.main()
