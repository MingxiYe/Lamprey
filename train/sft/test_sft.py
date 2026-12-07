"""CPU tests of the SFT loss and data path (no Megatron, no GPU):  python3 -m unittest sft.test_sft  (from train/)."""
import json
import random
import tempfile
import unittest
from pathlib import Path

from sft.rollout import MASK_SCALE, encode_mask, load_sample

try:
    import torch
    import torch.nn.functional as F
    from sft.compact_loss import build_rows, chunked_weighted_nll, step_loss
    import sft.compact_loss as _cl
    HAVE_TORCH = _cl.MASK_SCALE == MASK_SCALE
except ImportError:
    HAVE_TORCH = False


class MaskEncoding(unittest.TestCase):
    def test_span_sums_exact_and_int32_safe(self):
        spans = [[10, 13, 1.0, "a"], [20, 21, 2.5, "b"], [30, 95, 4.0, "c"], [100, 107, 0.0, "skipped"]]
        m = encode_mask(120, spans, 10)
        self.assertEqual(len(m), 110)
        for a, b, w, _ in spans:
            seg = m[a - 10:b - 10]
            self.assertEqual(sum(seg), round(MASK_SCALE * w))
            if w > 0:
                self.assertLessEqual(max(seg) - min(seg), 1)
        self.assertLess(max(m), 2 ** 31)
        self.assertEqual(sum(x > 0 for x in m), 3 + 1 + 65)    # the zero-weight span stays unsupervised
        self.assertEqual(sum(m[100 - 10:107 - 10]), 0)

    def test_span_too_long(self):
        with self.assertRaises(ValueError):
            encode_mask(MASK_SCALE + 10, [[1, MASK_SCALE + 5, 1.0, "x"]], 1)

    def test_load_sample(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.json"
            p.write_text(json.dumps({"input_ids": list(range(30)),
                                     "spans": [[5, 9, 1.0, "u"], [12, 20, 3.0, "v"], [22, 25, 0, "w"]]}))
            ids, mask, plen = load_sample(p)
            self.assertEqual((len(ids), plen, len(mask)), (30, 5, 25))
            self.assertEqual(sum(mask), round(MASK_SCALE * 1.0) + round(MASK_SCALE * 3.0))
            p.write_text(json.dumps({"input_ids": [1, 2, 3], "spans": [[1, 2, 0, "w"]]}))
            with self.assertRaises(ValueError):
                load_sample(p)


@unittest.skipUnless(HAVE_TORCH, "torch not available")
class TorchParts(unittest.TestCase):
    @staticmethod
    def plain_logits(weight):
        return lambda h: h @ weight.t()

    @staticmethod
    def plain_nll(logits, t):
        return F.cross_entropy(logits.view(-1, logits.size(-1)), t.view(-1), reduction="none").view(-1, 1)

    def test_rows_targets_weights(self):
        t0, t1 = torch.arange(100, 110), torch.arange(200, 206)
        m0 = torch.tensor([0, 7, 7, 0, 0, 9]); m1 = torch.tensor([0, 0, 4])
        lay = build_rows([t0, t1], [10, 6], [6, 3], [m0, m1], [0, 10], "cpu")
        self.assertEqual(lay.rows.tolist(), [4, 5, 8, 10 + 4])
        self.assertEqual(lay.targets.tolist(), [105, 106, 109, 205])
        self.assertEqual(lay.weights.tolist(), [7.0, 7.0, 9.0, 4.0])

    def test_chunked_matches_full_logits(self):
        torch.manual_seed(0)
        n, h, v = 37, 16, 50
        hid = torch.randn(n, 1, h, dtype=torch.float64, requires_grad=True)
        w = torch.randn(v, h, dtype=torch.float64, requires_grad=True)
        tgt, wt = torch.randint(0, v, (n,)), torch.rand(n, dtype=torch.float64)
        full = (self.plain_nll((hid @ w.t()).float(), tgt.view(-1, 1)).view(-1).double() * wt).sum()
        g_full = torch.autograd.grad(full, (hid, w))
        for chunk in (1, 5, 37, 100):
            out = chunked_weighted_nll(hid, tgt, wt, self.plain_logits(w), self.plain_nll, chunk=chunk)
            g = torch.autograd.grad(out, (hid, w))
            self.assertAlmostEqual(float(out), float(full), places=4)
            for a, b in zip(g, g_full):
                self.assertTrue(torch.allclose(a, b, atol=1e-4), f"chunk {chunk}")

    def run_case(self, micro_batches, gbs, dp=1):
        """Spans of several weights in two samples, split into micro-batches; slime's scaling (loss * num_mb / step_gbs
        * dp) and Megatron's averaging (/ num_mb, mean over dp) must give sum_s w_s * meanNLL_s / sum_s w_s."""
        torch.manual_seed(1); random.seed(1)
        h, v = 8, 30
        w = torch.randn(v, h, dtype=torch.float64, requires_grad=True)
        spans, pos = [], 4
        for k in range(50):
            n = random.randint(2, 9)
            spans.append([pos, pos + n, 3.0 if k == 49 else 1.0, "s"]); pos += n + 3
        samples = [(pos, spans), (40, [[25, 37, 2.0, "s"]])]
        hid, tgts, masks = [], [], []
        for total, sp in samples:
            hid.append(torch.randn(total, 1, h, dtype=torch.float64))
            tgts.append(torch.randint(0, v, (total,)))
            masks.append(encode_mask(total, sp, min(a for a, *_ in sp)))
        num, den = 0.0, 0.0
        for hs, tok, (_, sp) in zip(hid, tgts, samples):
            for a, b, wt, _ in sp:
                lg = (hs[a - 1:b - 1] @ w.t()).view(-1, v)
                num = num + wt * F.cross_entropy(lg, tok[a:b], reduction="mean"); den += wt
        ref = num / den
        g_ref = torch.autograd.grad(ref, w)[0]
        rms = float(sum(sum(m) for m in masks))
        self.assertEqual(rms, MASK_SCALE * den)
        num_mb = len(micro_batches); objective = 0
        for mb in micro_batches:
            total = 0
            for si in mb:
                total_len, sp = samples[si]
                p = min(a for a, *_ in sp)
                lay = build_rows([tgts[si]], [total_len], [total_len - p], [torch.tensor(masks[si])], [0], "cpu")
                total = total + chunked_weighted_nll(hid[si].index_select(0, lay.rows), lay.targets,
                                                     lay.weights.double(), self.plain_logits(w), self.plain_nll, chunk=7)
            loss_mb = step_loss(total, [torch.tensor(rms)] * len(mb), gbs).double()
            objective = objective + loss_mb * num_mb / gbs * dp / num_mb / dp
        g = torch.autograd.grad(objective, w)[0]
        self.assertAlmostEqual(float(objective), float(ref), places=5)
        self.assertTrue(torch.allclose(g, g_ref, atol=1e-6, rtol=1e-5))

    def test_one_micro_batch(self):
        self.run_case([[0, 1]], gbs=2)

    def test_split_micro_batches(self):
        self.run_case([[0], [1]], gbs=1)

    def test_rejects_mixed_denominators(self):
        with self.assertRaises(ValueError):
            step_loss(torch.tensor(1.0), [torch.tensor(4.0), torch.tensor(5.0)], 2)
        with self.assertRaises(ValueError):
            step_loss(torch.tensor(1.0), [torch.tensor(0.0)], 2)


class Planner(unittest.TestCase):
    def test_interleave_and_peak(self):
        from sft.plan_steps import interleave, step_peak
        step = [{"tokens": t} for t in (10, 200, 50, 120, 5, 80)]
        order = [s["tokens"] for s in interleave(step)]
        self.assertEqual(order, [200, 5, 120, 10, 80, 50])
        self.assertGreater(step_peak(step), step_peak([{"tokens": 10}]))


if __name__ == "__main__":
    unittest.main()
