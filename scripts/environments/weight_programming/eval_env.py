#!/usr/bin/env python
"""The stock environment evaluator with ``weight_programming`` registered; takes the same flags, for example
    python scripts/environments/weight_programming/eval_env.py --env_type weight_programming \
        --dataset <splits>/test-ood.jsonl --split train --answer_field task --group_by axis \
        --env_kwargs '{"fresh_eval_images": false}' --base_url http://localhost:8000/v1 --model <served-model>"""

import scripts.environments.weight_programming.environment  # noqa: F401  (registers weight_programming)
from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    main()
