import unittest

import torch

from apexdet.models.apex_ray.criterion import ApexRayCriterion
from apexdet.models.geometry.matcher import WholeInstanceMatcher


def targets(flags):
    count = len(flags)
    return [dict(labels=torch.zeros(count, dtype=torch.long),
                 apex=torch.tensor([[0.23, 0.21], [0.77, 0.76]])[:count],
                 rays=torch.eye(2).repeat(count, 1, 1),
                 ray_valid=torch.tensor(flags, dtype=torch.bool))]


def queries():
    return dict(pred_logits=torch.ones(1, 2, 1, requires_grad=True),
                pred_apex=torch.tensor([[[0.21, 0.22], [0.72, 0.73]]], requires_grad=True),
                pred_rays=torch.tensor([[2., 1.], [1., 2.]]).repeat(1, 2, 1, 1).requires_grad_())


class SupervisionTests(unittest.TestCase):
    def setUp(self):
        self.loss = ApexRayCriterion(WholeInstanceMatcher({}, apex_ray=True))

    def test_hull_only_matching(self):
        t = targets([False])
        out = queries()
        # Correct location wins even when the other query has perfect directions.
        out["pred_apex"] = torch.tensor([[[0.23, 0.21], [0.24, 0.21]]])
        out["pred_rays"] = torch.stack([-torch.eye(2), torch.eye(2)])[None]
        for sign in [1, -1]:
            t[0]["rays"] *= sign
            indices = self.loss.matcher(out, t)["indices"]
            self.assertEqual(indices[0][0].tolist(), [0])

    def test_main_and_auxiliary_gradients(self):
        for suffix in ["", "_aux_0"]:
            out = queries()
            t = targets([True, False])
            losses = self.loss._v_losses(out, t, suffix=suffix)
            sum(losses.values()).backward()
            self.assertGreater(out["pred_apex"].grad[0, 1].abs().sum().item(), 0)
            self.assertGreater(out["pred_rays"].grad[0, 0].abs().sum().item(), 0)
            self.assertEqual(out["pred_rays"].grad[0, 1].abs().sum().item(), 0)

    def test_dense_gradients(self):
        out = {name: torch.ones(1, channels, 16, 16, requires_grad=True)
               for name, channels in [("pred_heatmap", 1), ("pred_offset", 2), ("pred_rays", 4)]}
        # Avoid a tie between the direct and swapped assignments.
        out["pred_rays"] = torch.tensor([2., 1., 1., 2.]).view(1, 4, 1, 1).repeat(1, 1, 16, 16).requires_grad_()
        losses = self.loss.dense_criterion(out, targets([True, False]))
        sum(losses.values()).backward()
        self.assertEqual(int((out["pred_rays"].grad.abs().sum(1) > 0).sum()), 1)
        self.assertEqual(int((out["pred_offset"].grad.abs().sum(1) > 0).sum()), 2)

    def test_hull_only_does_not_dilute_ray_loss(self):
        out = queries()
        one = self.loss._v_losses(out, targets([True]))["loss_arm"]
        two = self.loss._v_losses(out, targets([True, False]))["loss_arm"]
        self.assertGreater(one.item(), 0)
        torch.testing.assert_close(one, two)

    def test_empty_and_hull_only(self):
        for flags in ([], [False, False]):
            out = queries()
            values = self.loss._v_losses(out, targets(flags))
            values["loss_arm"].backward()
            self.assertEqual(values["loss_arm"].item(), 0)
            self.assertEqual(out["pred_rays"].grad.abs().sum().item(), 0)

    def test_ignore_does_not_suppress_a_match(self):
        t = targets([False])
        t[0].update(v_affine=torch.eye(3), size=torch.tensor([100, 100]),
                    ignore_polygons_original=torch.tensor([[[0, 0], [100, 0], [100, 100], [0, 100]]]))
        out = queries()
        indices = self.loss.matcher(out, t)["indices"]
        self.loss._classification_loss(out, t, indices).backward()
        self.assertNotEqual(out["pred_logits"].grad[0, 0].item(), 0)
        self.assertEqual(out["pred_logits"].grad[0, 1].item(), 0)
