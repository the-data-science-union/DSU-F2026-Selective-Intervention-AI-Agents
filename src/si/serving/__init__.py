"""Serving an open-source model to the agent.

The agent never loads a model itself. It speaks HTTP to an OpenAI-compatible endpoint, and
anything that answers on that endpoint will do: vLLM on a rented GPU, vLLM in a Colab notebook,
or a mock in CI. That indirection is what makes the project's compute portable, and it is why
nobody being on Colab Pro is an inconvenience rather than a blocker.

See `plan.py` for the GPU sizing arithmetic and `guide/compute.md` for the runbook.
"""

from si.serving.plan import (
    MODEL_CHOICES,
    ModelChoice,
    ServingPlan,
    estimate_tokens,
    plan_for,
    vllm_command,
)

__all__ = [
    "MODEL_CHOICES",
    "ModelChoice",
    "ServingPlan",
    "estimate_tokens",
    "plan_for",
    "vllm_command",
]
