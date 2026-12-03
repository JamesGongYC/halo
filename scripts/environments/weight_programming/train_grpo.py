#!/usr/bin/env python
"""Environmental GRPO with the ``weight_programming`` environment registered: the stock script, launched the same way.
torchrun --nproc_per_node=N scripts/environments/weight_programming/train_grpo.py <config.yaml>"""

import scripts.environments.weight_programming.environment  # noqa: F401  (registers weight_programming)
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    with_distributed_teardown(main)()
