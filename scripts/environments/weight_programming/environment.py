"""The ``weight_programming`` GRPO environment: the model reads a TinyCNN task and answers with weights, graded by
the accuracy of the written network on hidden images. Importing this module registers it; launch training through
``train_grpo.py``, which imports it before the stock environmental GRPO script. ``test_tool: true`` needs a rollout
server launched with its family's tool parser (the vLLM compose default; agent-docs Rollout Servers lists each)."""

import json
import secrets
from typing import Any

import numpy as np

from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY, EPISODE_SLICES_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
from scripts.environments.weight_programming.tasks import EVAL_IMAGES, TaskSpec, sample_images, score_response
from scripts.environments.weight_programming.tiny_cnn import (
    WeightFormatError,
    accuracy,
    find_weights_json,
    validate_weights,
)

ENVIRONMENT_TYPE = "weight_programming"
SYSTEM_PROMPT = (
    "You program small neural networks by writing their weights by hand. Work out what each weight must be, then "
    "give the final weights as one JSON object in a ```json block at the end of your answer."
)
TEST_TOOL_PROMPT = (
    " You may call test_weights with a candidate JSON object to see its accuracy on the labeled examples before "
    "you answer; it does not train anything."
)


def _test_weights(weights: str) -> str:
    trajectory = NativeToolUseEnvironment.active_trajectory()
    if trajectory is None:
        raise RuntimeError("test_weights runs only inside a weight_programming episode")
    spec = TaskSpec.from_json(trajectory.info["task"])
    if not spec.n_examples:
        return "This task shows no labeled examples, so there is nothing to test against."
    raw = find_weights_json(weights) if isinstance(weights, str) else weights
    try:
        tensors = validate_weights(raw, spec.arch)
    except WeightFormatError as err:
        return f"Invalid weights: {err}"
    images, labels = sample_images(spec, spec.n_examples, np.random.default_rng([spec.visible_seed, 0]))
    value = accuracy(tensors, spec.arch, images, labels)
    return f"Accuracy on the {spec.n_examples} labeled examples: {value:.3f}"


def build_test_tool_registry() -> NativeToolRegistry:
    """The ``test_weights`` tool: a candidate's accuracy on the prompt's visible examples, never the hidden ones."""
    return NativeToolRegistry().register(
        NativeTool(
            name="test_weights",
            description="Accuracy of candidate TinyCNN weights on the task's labeled examples. Trains nothing.",
            parameters=[
                ToolParameter(name="weights", type="string", description="The weights as one JSON object"),
            ],
            handler=_test_weights,
        )
    )


class WeightProgrammingEnvironment(NativeToolUseEnvironment):
    """One TinyCNN task per episode, its spec in ``context["answer"]``; the grade is ``score_response``'s reward."""

    DEFAULT_MAX_TURNS = 6
    requires_answer = True

    def __init__(
        self,
        test_tool: bool = False,
        fresh_eval_images: bool = True,
        eval_images: int = EVAL_IMAGES,
        system_prompt: str | None = None,
        **kwargs,
    ):
        """``fresh_eval_images`` draws new hidden images every episode, so training never fits one eval set; turn it
        off to grade on each task's own ``eval_seed`` (the frozen evaluation)."""
        if not isinstance(test_tool, bool) or not isinstance(fresh_eval_images, bool):
            raise TypeError("test_tool and fresh_eval_images take YAML true or false")
        if not isinstance(eval_images, int) or eval_images < 2:
            raise ValueError(f"eval_images must be an integer of at least 2, got {eval_images!r}")
        self.fresh_eval_images = fresh_eval_images
        self.eval_images = eval_images
        default_prompt = SYSTEM_PROMPT + (TEST_TOOL_PROMPT if test_tool else "")
        super().__init__(
            tool_registry=build_test_tool_registry() if test_tool else NativeToolRegistry(),
            system_prompt=system_prompt or default_prompt,
            **kwargs,
        )

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        trajectory = super()._reset_single(prompt, context)
        task = (context or {}).get(ANSWER_KEY)
        if not isinstance(task, str):
            raise ValueError(
                f"{ENVIRONMENT_TYPE} reads the task spec as a JSON string from the answer column; got "
                f"{type(task).__name__}. Point answer_field at the splits' 'task' column."
            )
        spec = TaskSpec.from_json(task)
        trajectory.info["task"] = task
        trajectory.info["eval_seed"] = secrets.randbits(31) if self.fresh_eval_images else spec.eval_seed
        trajectory.info[EPISODE_SLICES_KEY] = {"family": spec.family, "axis": spec.axis}
        return trajectory

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        if not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0)
        spec = TaskSpec.from_json(trajectory.info["task"])
        result = score_response(
            spec, trajectory.info.get("final_response", ""), n=self.eval_images, seed=trajectory.info["eval_seed"]
        )
        trajectory.info["weights_accuracy"] = result["accuracy"]
        trajectory.info["weights_error"] = result["error"]
        return EpisodeGrade(result["reward"])

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        value = trajectory.info.get("weights_accuracy")
        metrics["outcome/parse_failure"] = 1.0 if value is None else 0.0
        if value is not None:
            metrics["outcome/accuracy"] = float(value)
        return metrics


register_environment(ENVIRONMENT_TYPE, lambda env_config: WeightProgrammingEnvironment(**env_config))


def main() -> None:
    """Print the environment's system prompt and tools as JSON, to check what a run would send."""
    env = WeightProgrammingEnvironment(test_tool=True)
    print(json.dumps({"system_prompt": env.system_prompt, "tools": env.get_tools_schema()}, indent=2))


if __name__ == "__main__":
    main()
