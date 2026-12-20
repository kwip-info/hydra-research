import json
import unittest
import torch
from model import HydraModel, scan
from experiment import examples, train
from walkthrough import ROOT, notebook


class HydraTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(4)

    def test_scan_and_gradients(self):
        for n in (1, 7, 16, 17):
            gain = torch.rand(2, n, 5, requires_grad=True)
            values = torch.randn(2, n, 5, requires_grad=True)
            initial = torch.randn(2, 5, requires_grad=True)
            state, history = initial, []
            for i in range(n):
                state = gain[:, i] * state + values[:, i]
                history.append(state)
            expected = torch.stack(history, 1)
            actual = scan(gain, values, initial)
            torch.testing.assert_close(actual, expected)
            inputs = gain, values, initial
            for a, b in zip(torch.autograd.grad(actual.square().sum(), inputs),
                            torch.autograd.grad(expected.square().sum(), inputs)):
                torch.testing.assert_close(a, b)

    def test_carry(self):
        g = torch.rand(2, 13, 5)
        v = torch.randn_like(g)
        first = scan(g[:, :6], v[:, :6])
        rest = scan(g[:, 6:], v[:, 6:], first[:, -1])
        torch.testing.assert_close(torch.cat((first, rest), dim=1), scan(g, v))

    def test_no_future_leak(self):
        model = HydraModel()
        x = torch.randint(9, (2, 16))
        y = x.clone()
        y[:, 9:] = (y[:, 9:] + 1) % 9
        torch.testing.assert_close(model(x)[:, :9], model(y)[:, :9])

    def test_routing(self):
        model = HydraModel()
        x = torch.randint(9, (2, 16))
        scores, routes = model(x, trace=True)
        self.assertEqual(routes.shape, (3, 2, 16, 2, 3))
        torch.testing.assert_close(routes, torch.full_like(routes, 1/3))
        torch.testing.assert_close(scores, model(x, disable="router"))
        scores.square().mean().backward()
        for router in model.routers:
            self.assertGreater(router.logit.weight.grad.abs().sum().item(), 0)

    def test_ablation(self):
        model = HydraModel()
        x = torch.randint(9, (2, 16))
        base = model(x)
        for name in (*model.paths, "mix"):
            changed = model(x, disable=name)
            self.assertFalse(torch.allclose(base, changed))
            torch.testing.assert_close(base, model(x))

    def test_task(self):
        rng = torch.Generator().manual_seed(6)
        x, y = examples(64, rng)
        torch.testing.assert_close(x[:, :8], y)
        self.assertTrue((x[:, 8] == 8).all())
        torch.testing.assert_close(x[:, 9:], y[:, :-1])
        held = set(map(tuple, y.tolist()))
        _, fresh = examples(64, torch.Generator().manual_seed(6), held)
        self.assertTrue(held.isdisjoint(map(tuple, fresh.tolist())))

    def test_training_replay(self):
        a, (x, _) = train(2)
        b, _ = train(2)
        logits, routes = a(x[:3], trace=True)
        torch.testing.assert_close(logits, b(x[:3]))
        torch.testing.assert_close(routes.sum(-1), torch.ones_like(routes[..., 0]))
        self.assertGreater(routes.std().item(), 0)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            HydraModel(n_factors=3)
        with self.assertRaises(ValueError):
            HydraModel()(torch.zeros(1, 17, dtype=torch.long))
        with self.assertRaises(ValueError):
            HydraModel()(torch.zeros(1, 5, dtype=torch.long), disable="unknown")

    def test_notebook_tracks_source(self):
        self.assertEqual(json.loads((ROOT / "Hydra.ipynb").read_text()), notebook())
