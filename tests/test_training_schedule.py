import unittest

import torch
from omegaconf import OmegaConf
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from utils.amortized_train import build_scheduler


class TrainingScheduleTest(unittest.TestCase):
    def test_scheduler_uses_warm_restarts(self) -> None:
        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        optimizer = AdamW([parameter], lr=0.1)
        cfg = OmegaConf.create(
            {
                "train": {
                    "min_lr": 0.01,
                    "scheduler": {
                        "t_0": 3,
                        "t_mult": 1,
                    },
                }
            }
        )

        scheduler = build_scheduler(optimizer, cfg)

        self.assertIsInstance(scheduler, CosineAnnealingWarmRestarts)
        self.assertEqual(scheduler.T_0, 3)
        self.assertEqual(scheduler.T_mult, 1)

        observed_lrs = []
        for _ in range(3):
            optimizer.step()
            scheduler.step()
            observed_lrs.append(scheduler.get_last_lr()[0])

        self.assertLess(observed_lrs[0], 0.1)
        self.assertLess(observed_lrs[1], observed_lrs[0])
        self.assertAlmostEqual(observed_lrs[2], 0.1)


if __name__ == "__main__":
    unittest.main()
