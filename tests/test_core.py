import torch, unittest
from gb.contrast import objective, batches
from gb.data import split
from gb.prototypes import build, prototype_loss


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_partition(self):
        ids = split("cpu")
        self.assertEqual(tuple(ids.shape), (100, 500))
        self.assertTrue(torch.equal(ids.flatten().sort().values, torch.arange(50000)))
        b = batches(ids[:, :450])
        self.assertTrue(
            torch.equal(b.flatten().sort().values, ids[:, :450].flatten().sort().values)
        )

    def test_gradients(self):
        z = torch.nn.functional.normalize(torch.randn(200, 320), dim=1).requires_grad_()
        loss, n = objective(z, None, "ball")
        stop, _ = objective(z, None, "stop")
        torch.testing.assert_close(loss, stop)
        self.assertTrue(10 <= n <= 20)
        g = torch.autograd.grad(loss, z)[0]
        self.assertTrue(torch.isfinite(g).all())
        self.assertGreater((g - torch.autograd.grad(stop, z)[0]).norm().item(), 0)

    def test_unsplit(self):
        loss, n = objective(torch.ones(200, 16), None, "ball")
        self.assertEqual(n.item(), 10)
        self.assertTrue(torch.isfinite(loss))

    def test_prototypes(self):
        bank = build(
            torch.nn.functional.normalize(torch.randn(100, 60, 12), dim=2), "ball"
        )
        z = torch.randn(10, 12, requires_grad=True)
        loss = prototype_loss(z, torch.arange(10), bank, "ball")
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_m1(self):
        from third_party.efficientvim.models import EfficientViM_M1

        model = EfficientViM_M1(num_classes=100).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 5811858)
        out = model(torch.randn(2, 3, 224, 224))
        self.assertEqual(tuple(out.shape), (2, 100))
        out.mean().backward()
        self.assertIsNotNone(model.heads[3].weight.grad)
