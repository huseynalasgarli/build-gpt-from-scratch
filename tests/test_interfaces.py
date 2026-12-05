import math
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from generate import _filter_top_k, _filter_top_p, generate
from model import GPT, GPTConfig
from train import get_lr


def formula(V, T, L, d):
    return V * d + T * d + L * (12 * d * d + 4 * d) + 2 * d


def small(**kw):
    cfg = dict(vocab_size=64, block_size=32, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    cfg.update(kw)
    return GPT(GPTConfig(**cfg)).eval()


class ModelTests(unittest.TestCase):

    def test_param_formula(self):
        for V, T, L, H, d in [(1024, 128, 4, 4, 128), (1024, 128, 2, 2, 64), (1024, 128, 6, 6, 192)]:
            model = GPT(GPTConfig(vocab_size=V, block_size=T, n_layer=L, n_head=H, n_embd=d))
            self.assertEqual(model.num_params(), formula(V, T, L, d))
        self.assertEqual(GPT(GPTConfig()).num_params(), 936192)

    def test_shapes_and_loss(self):
        model = GPT(GPTConfig()).eval()
        idx = torch.randint(0, 1024, (3, 17))
        logits, loss = model(idx)
        self.assertEqual(tuple(logits.shape), (3, 17, 1024))
        self.assertIsNone(loss)
        logits, loss = model(idx, idx)
        self.assertEqual(tuple(logits.shape), (3, 17, 1024))
        self.assertAlmostEqual(loss.item(), math.log(1024), delta=0.15)

    def test_causality(self):
        model = small()
        idx = torch.randint(0, 64, (2, 20))
        base, _ = model(idx)
        t = 9
        changed = idx.clone()
        changed[:, t] = (changed[:, t] + 1) % 64
        new, _ = model(changed)
        self.assertTrue(torch.allclose(base[:, :t], new[:, :t], atol=1e-6))
        self.assertFalse(torch.allclose(base[:, t:], new[:, t:], atol=1e-6))

    def test_weight_tying(self):
        model = small()
        self.assertIs(model.lm_head.weight, model.token_embedding.weight)

    def test_ablation_switches(self):
        self.assertEqual(small(use_position_embedding=False).num_params(),
                         small().num_params() - 32 * 32)
        logits, _ = small(pre_layer_norm=False)(torch.randint(0, 64, (1, 5)))
        self.assertEqual(tuple(logits.shape), (1, 5, 64))


class GenerateTests(unittest.TestCase):

    def test_cache_equals_no_cache_greedy(self):
        model = small(block_size=64)
        prompt = [1, 2, 3, 4]
        a = generate(model, prompt, 40, temperature=0, use_cache=True)
        b = generate(model, prompt, 40, temperature=0, use_cache=False)
        self.assertEqual(a, b)
        self.assertEqual(a[:4], prompt)
        self.assertEqual(len(a), 44)

    def test_seed_reproducible(self):
        model = small(block_size=64)
        a = generate(model, [1, 2], 30, temperature=1.0, top_k=10, top_p=0.9, seed=7)
        b = generate(model, [1, 2], 30, temperature=1.0, top_k=10, top_p=0.9, seed=7)
        self.assertEqual(a, b)

    def test_too_long_raises(self):
        with self.assertRaises(ValueError):
            generate(small(), [1] * 30, 10)

    def test_top_k(self):
        logits = torch.tensor([1.0, 5.0, 3.0, 4.0, 2.0])
        out = _filter_top_k(logits, 2)
        self.assertEqual(torch.isfinite(out).sum().item(), 2)
        self.assertTrue(torch.isfinite(out[1]) and torch.isfinite(out[3]))

    def test_top_p(self):
        probs = torch.tensor([0.5, 0.3, 0.1, 0.06, 0.04])
        logits = probs.log()
        kept = lambda p: torch.isfinite(_filter_top_p(logits, p)).sum().item()
        self.assertEqual(kept(0.4), 1)      # at least one token; 0.5 already >= 0.4
        self.assertEqual(kept(0.55), 2)
        self.assertEqual(kept(0.75), 2)
        self.assertEqual(kept(0.85), 3)
        self.assertEqual(kept(1.0), 5)

    def test_top_k_then_top_p_only_samples_allowed_tokens(self):
        model = small(block_size=64)
        ids = generate(model, [1], 30, temperature=1.0, top_k=1, top_p=0.5, seed=0)
        ref = generate(model, [1], 30, temperature=0)
        self.assertEqual(ids, ref)          # top_k = 1 behaves like greedy


class ScheduleTests(unittest.TestCase):

    def test_lr_schedule(self):
        self.assertEqual(get_lr(0, 1e-3, 3000), 0.0)
        self.assertAlmostEqual(get_lr(137, 1e-3, 3000), 1e-3)
        self.assertAlmostEqual(get_lr(3000, 1e-3, 3000), 1e-4)
        self.assertTrue(1e-4 < get_lr(1500, 1e-3, 3000) < 1e-3)


if __name__ == "__main__":
    unittest.main()