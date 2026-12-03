#!/usr/bin/env python
"""The weight_programming environment grades an episode by the accuracy of the weights it ends with, on fresh hidden
images by default or the task's own eval images when frozen; the test tool scores only the visible examples."""

import json
import sys

import numpy as np
import pytest

from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.registry import build_environment
from scripts.environments.weight_programming.environment import ENVIRONMENT_TYPE, WeightProgrammingEnvironment
from scripts.environments.weight_programming.splits import sample_task
from scripts.environments.weight_programming.tasks import build_oracle_weights, build_prompt

pytestmark = pytest.mark.cpu


def _task(n_examples: int | None = None):
    rng = np.random.default_rng(0)
    while True:
        spec = sample_task(rng, "train")
        if n_examples is None or spec.n_examples == n_examples:
            return spec


def _answer(spec) -> str:
    return "The filter must match the pattern.\n```json\n" + json.dumps(build_oracle_weights(spec)) + "\n```"


def _episode(env, spec, reply, **step_context):
    ids, _ = env.reset([build_prompt(spec)], [{"answer": spec.to_json()}])
    return env.step(ids, [reply], [step_context])[0]


def test_registered_and_built_from_config():
    env = build_environment(ENVIRONMENT_TYPE, EnvironmentConfig(environment_type=ENVIRONMENT_TYPE).to_env_config())
    assert isinstance(env, WeightProgrammingEnvironment)


def test_oracle_answer_earns_full_reward_and_a_bad_one_none():
    spec = _task()
    env = WeightProgrammingEnvironment(eval_images=128)
    good = _episode(env, spec, _answer(spec))
    assert good.done and good.trajectory.total_reward == pytest.approx(1.0)
    bad = _episode(env, spec, "I am not sure.")
    assert bad.done and bad.trajectory.total_reward == pytest.approx(0.0)
    metrics = env.rollout_metrics(bad.trajectory)
    assert metrics["outcome/parse_failure"] == 1.0


def test_fresh_and_frozen_eval_seeds():
    spec = _task()
    fresh = WeightProgrammingEnvironment(eval_images=32)
    seeds = {_episode(fresh, spec, _answer(spec)).trajectory.info["eval_seed"] for _ in range(3)}
    assert len(seeds) == 3
    frozen = WeightProgrammingEnvironment(eval_images=32, fresh_eval_images=False)
    assert _episode(frozen, spec, _answer(spec)).trajectory.info["eval_seed"] == spec.eval_seed


def test_slices_name_family_and_axis():
    spec = _task()
    step = _episode(WeightProgrammingEnvironment(eval_images=32), spec, _answer(spec))
    assert step.trajectory.info["slices"] == {"family": spec.family, "axis": spec.axis}


def test_answer_column_must_hold_the_task_json():
    env = WeightProgrammingEnvironment()
    with pytest.raises(Exception, match="answer_field"):
        env.reset(["prompt"], [{"answer": {"family": "line"}}])


def test_test_tool_scores_visible_examples_only():
    spec = _task(n_examples=8)
    env = WeightProgrammingEnvironment(test_tool=True, eval_images=32)
    assert [t["function"]["name"] for t in env.get_tools_schema()] == ["test_weights"]
    ids, _ = env.reset([build_prompt(spec)], [{"answer": spec.to_json()}])
    weights = json.dumps({"weights": json.dumps(build_oracle_weights(spec))})
    call = {"id": "c1", "function": {"name": "test_weights", "arguments": weights}}
    step = env.step(ids, [""], [{"tool_calls": [call]}])[0]
    assert not step.done
    assert "Accuracy on the 8 labeled examples: 1.000" in step.trajectory.messages[-1].content
    final = env.step(ids, [_answer(spec)], [{}])[0]
    assert final.done and final.trajectory.info["weights_accuracy"] == 1.0


def test_unknown_options_are_refused():
    with pytest.raises(TypeError):
        WeightProgrammingEnvironment(test_tool="yes")
    with pytest.raises(ValueError):
        WeightProgrammingEnvironment(eval_images=1)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
