"""Choose a model, size the GPU, and print the exact command that serves it.

The problem this solves
-----------------------
Neither pod has Colab Pro, and a free Colab T4 has 16 GB of VRAM with a session that can be
reclaimed at any time. So the question is not "which model is best" but "which model fits, on
hardware we can actually get, for the number of tokens the studies need".

The answer this module encodes: **serve one model once, on one rented GPU, and let both pods
point at it over HTTP.** A single A10G or L4 at roughly $0.50-0.75/hour serves the whole team.
That costs less than two Colab Pro subscriptions and removes the per-member setup entirely:
members install nothing, download nothing, and need one line in `.env`.

Why the agent never loads a model locally
-----------------------------------------
`si.agent.llm_client` speaks the OpenAI chat-completions protocol over HTTP. vLLM serves exactly
that protocol. So the agent cannot tell the difference between a model on a rented GPU, a model
in someone's Colab notebook, or the mock used in CI -- which means study code is written and
tested on a laptop in `mock` mode and runs unchanged against a real GPU later.

Token arithmetic behind the sizing
----------------------------------
Measured in intro week: `medium` episodes run to the step cap, around 300 steps at the budget
this project is calibrating toward, and the action space averages ~8 admissible commands per
step. A ReAct-style prompt carrying the objective, recent history and the admissible list was
measured at ~1,100 prompt tokens and 60 completion tokens per step (see the constants below).

Sizes come from `configs/study/*.yaml`, which are deliberately smaller than the original
proposal because this is a club project on a ~$100 total budget, not the full-scale study:

    Study A: 100 tasks x 2 branch points x 3 arms          =    600 continuations
             x ~150 steps per continuation (branch to end) =     90,000 steps
    Study B: 120 runs x ~250 steps                         =     30,000 steps
             ground-truth subset, 25 states x 3 x 4 seeds  =    300 continuations

At the original proposal scale (500 tasks, 600 runs, 70 ground-truth states) the same arithmetic
gives roughly $150-310 of L4 time, which is more than this project has. The config sizes land
near $30 expected and under $100 pessimistic. Raise them if the pilot shows fast throughput and
budget is left over; collection is resumable, so scaling up is additive.

The dominant term is Study A. Prefix caching changes its picture substantially: every
continuation from one branch point shares the same prefix, so vLLM's prefix cache serves the
shared part from KV cache rather than recomputing it. `estimate_tokens` reports both numbers,
because the cached one is what sets the GPU hours and the uncached one is what a naive estimate
would wrongly budget for. Study B shares nothing, so caching saves it nothing.

Owner: the lead, with P3. Gate: a served endpoint by Week 4.
"""

from __future__ import annotations

from dataclasses import dataclass

# Per-step token sizes, MEASURED from the provider's own usage accounting over 6,063 cached
# replies from `mistralai/Mistral-Small-24B-Instruct-2501` (2026-11-19). These are the real
# numbers reported by the endpoint, not an estimate built by counting characters.
#
#   prompt_tokens      mean 600   median 579   p90 737   p99 881   max 1119
#   completion_tokens  mean  23   median  21                       max  160
#
# History of this constant, because it has been wrong in both directions and the errors were
# expensive to reason about:
#   700   assumed, no measurement        -- under-estimated cost ~15%
#   1100  built prompts by hand, chars/3.6 -- OVER-estimated cost ~83%
#   600   measured from provider usage   -- current
#
# The hand-built 1,100 was too high because it assumed every step carries a full 8-entry history
# and the whole admissible list; in a real run most prompts are shorter than that worst case.
# Note 737 is the *p90*, not the mean -- an earlier note recorded it as "~740 average", which is
# why some cost figures in older docs are ~23% high. Use the mean for expected spend and the p90
# when sizing a context window or a worst case.
PROMPT_TOKENS_PER_STEP = 600
COMPLETION_TOKENS_PER_STEP = 23
MEAN_ADMISSIBLE_COMMANDS = 8.1  # measured, intro notebook 01


@dataclass(frozen=True)
class ModelChoice:
    """One candidate backbone.

    Attributes:
        model_id: the Hugging Face repo id, used verbatim by vLLM and in `.env`.
        params_b: parameter count in billions.
        license: the licence, which has to permit research use and redistribution.
        min_vram_gb: VRAM needed to serve it at bf16 with a usable context, including KV cache.
        gated: whether Hugging Face requires accepting terms before downloading. A gated model
            needs `HF_TOKEN` set and the terms accepted in a browser first, which is a setup
            step per person and therefore a reason to prefer an ungated model.
        notes: why this is or is not the default.
    """

    model_id: str
    params_b: float
    license: str
    min_vram_gb: int
    gated: bool
    notes: str


# Ordered: the default first. Every entry is open-weight and permits research use.
MODEL_CHOICES: tuple[ModelChoice, ...] = (
    ModelChoice(
        model_id="Qwen/Qwen2.5-7B-Instruct",
        params_b=7.6,
        license="Apache-2.0",
        min_vram_gb=20,
        gated=False,
        notes=(
            "The default. Apache-2.0, ungated (no token, no terms to accept), strong at "
            "instruction following and tool-style output, and fits one A10G/L4 at bf16. "
            "Serving one of these for the whole team is the recommended setup."
        ),
    ),
    ModelChoice(
        model_id="Qwen/Qwen3.5-9B",
        params_b=9.0,
        license="Apache-2.0",
        min_vram_gb=26,
        gated=False,
        notes=(
            "A candidate the lead has not selected. Verified "
            "on Hugging Face "
            "2026-11-10: Apache-2.0 and ungated, so it is a legitimate option. But its "
            "pipeline tag is image-text-to-text -- it is MULTIMODAL. The agent sends only "
            "text, so the vision tower is VRAM and load time bought for nothing, and it "
            "needs ~26 GB rather than the 7B's 20 GB, which pushes it off a 24 GB L4 at a "
            "comfortable context. Pilot it against the 7B in Week 3 and keep whichever "
            "clears the 40% floor more cheaply; do not assume it wins because it is newer."
        ),
    ),
    ModelChoice(
        model_id="Qwen/Qwen2.5-14B-Instruct",
        params_b=14.8,
        license="Apache-2.0",
        min_vram_gb=36,
        gated=False,
        notes=(
            "Fallback if the 7B is too weak to clear the 40% success floor. Needs an A100 40GB "
            "or two A10Gs, so roughly triple the hourly cost. Only move here if the Week 3 "
            "pilot shows the 7B cannot reach the target window."
        ),
    ),
    ModelChoice(
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        params_b=8.0,
        license="Llama-3.1-Community",
        min_vram_gb=22,
        gated=True,
        notes=(
            "Comparable quality, but gated: every person needs an approved HF request before "
            "they can download it. Kept as a second opinion for the pilot, not as the default, "
            "because the gate is a per-person setup step that will block somebody."
        ),
    ),
    ModelChoice(
        model_id="mistralai/Mistral-7B-Instruct-v0.3",
        params_b=7.2,
        license="Apache-2.0",
        min_vram_gb=20,
        gated=True,
        notes="Apache-2.0 but gated on HF. A third pilot option, not the default.",
    ),
)

DEFAULT_MODEL = MODEL_CHOICES[0]


@dataclass(frozen=True)
class ServingPlan:
    """A concrete, costed way to serve one model.

    Attributes:
        model: the chosen backbone.
        gpu: the GPU this plan assumes.
        vram_gb: that GPU's VRAM.
        usd_per_hour: representative on-demand price. Indicative, not a quote.
        max_model_len: context length to serve with.
        gpu_memory_utilization: fraction of VRAM vLLM may claim.
        enable_prefix_caching: whether to turn on prefix caching. Study A branches many
            continuations from one prefix, so this is the single most valuable flag available.
        fits: whether the model fits this GPU at all.
    """

    model: ModelChoice
    gpu: str
    vram_gb: int
    usd_per_hour: float
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.90
    enable_prefix_caching: bool = True

    @property
    def fits(self) -> bool:
        """Whether the model fits in this GPU's VRAM.

        Compared against total VRAM, not against `vram_gb * gpu_memory_utilization`:
        `min_vram_gb` already budgets for weights plus a usable KV cache, and
        `gpu_memory_utilization` is the share of the card vLLM is allowed to claim for exactly
        that total. Multiplying the two would double-count the headroom and reject models that
        in fact fit -- it sent Llama-3.1-8B (22 GB) to an A100 instead of a 24 GB L4.
        """
        return self.model.min_vram_gb <= self.vram_gb


# Representative options, cheapest workable first. Prices are indicative (late 2026, on-demand).
GPU_OPTIONS: tuple[tuple[str, int, float], ...] = (
    ("free Colab T4", 16, 0.00),
    ("L4", 24, 0.55),
    ("A10G", 24, 0.75),
    ("A100 40GB", 40, 1.80),
    ("H100 80GB", 80, 3.50),
)


def plan_for(model: ModelChoice | None = None, gpu: str | None = None) -> ServingPlan:
    """Build a serving plan, defaulting to the cheapest GPU the model fits on.

    Args:
        model: the backbone. Defaults to `DEFAULT_MODEL` (Qwen2.5-7B-Instruct).
        gpu: force a GPU by name, as it appears in `GPU_OPTIONS`. Defaults to the cheapest
            that fits, which for the 7B is an L4.

    Returns:
        The plan, with `fits` already computed.

    Raises:
        ValueError: if `gpu` is not a known name, or no GPU fits the model.

    Example:
        >>> plan_for().gpu
        'L4'
        >>> plan_for().model.model_id
        'Qwen/Qwen2.5-7B-Instruct'
    """
    model = model or DEFAULT_MODEL

    if gpu is not None:
        match = [g for g in GPU_OPTIONS if g[0] == gpu]
        if not match:
            names = ", ".join(g[0] for g in GPU_OPTIONS)
            raise ValueError(f"unknown gpu {gpu!r}; known options are: {names}")
        name, vram, price = match[0]
        return ServingPlan(model=model, gpu=name, vram_gb=vram, usd_per_hour=price)

    for name, vram, price in GPU_OPTIONS:
        candidate = ServingPlan(model=model, gpu=name, vram_gb=vram, usd_per_hour=price)
        if candidate.fits:
            return candidate

    raise ValueError(
        f"{model.model_id} needs {model.min_vram_gb} GB and no listed GPU is large enough. "
        f"Pick a smaller model or add a larger GPU to GPU_OPTIONS."
    )


def vllm_command(plan: ServingPlan, port: int = 8000, api_key: str = "$LLM_API_KEY") -> str:
    """The exact shell command that serves `plan`.

    Copy-pasteable on purpose: a command a member has to assemble from flags is a command
    somebody gets wrong.

    Args:
        plan: the serving plan.
        port: port to listen on.
        api_key: the key clients must present. Left as a shell variable so a real key is
            never written into a file or printed.

    Returns:
        A single-line command.

    Example:
        >>> "--enable-prefix-caching" in vllm_command(plan_for())
        True
    """
    parts = [
        "vllm serve",
        plan.model.model_id,
        f"--port {port}",
        f"--max-model-len {plan.max_model_len}",
        f"--gpu-memory-utilization {plan.gpu_memory_utilization}",
        "--dtype bfloat16",
    ]
    if plan.enable_prefix_caching:
        # Study A replays a shared prefix for every arm at a branch point, so the prefix cache
        # removes most of the prompt cost rather than a little of it.
        parts.append("--enable-prefix-caching")
    parts.append(f"--api-key {api_key}")
    return " \\\n  ".join(parts)


def estimate_tokens(
    n_continuations: int,
    mean_steps: int,
    shared_prefix_steps: int = 0,
    arms: int = 3,
) -> dict[str, int]:
    """Estimate token usage for a collection, with and without prefix caching.

    Both numbers are reported because the difference is what justifies the prefix-caching flag.
    In Study A every arm at a branch point replays the identical prefix, so the cached estimate
    is the one that should drive the GPU budget.

    Args:
        n_continuations: how many continuations or runs will be generated.
        mean_steps: average steps per continuation.
        shared_prefix_steps: steps shared across arms at one branch point. Pass the branch
            depth for Study A; 0 for Study B, which shares nothing.
        arms: arms sharing each prefix.

    Returns:
        Keys: `prompt_tokens_uncached`, `prompt_tokens_cached`, `completion_tokens`,
        `total_uncached`, `total_cached`, `saved_by_caching`.

    Raises:
        ValueError: on a negative or zero count, or `arms` below 1.

    Example:
        >>> e = estimate_tokens(3000, 150, shared_prefix_steps=20, arms=3)
        >>> e["total_cached"] < e["total_uncached"]
        True
    """
    if n_continuations <= 0:
        raise ValueError(f"n_continuations must be positive, got {n_continuations}")
    if mean_steps <= 0:
        raise ValueError(f"mean_steps must be positive, got {mean_steps}")
    if arms < 1:
        raise ValueError(f"arms must be at least 1, got {arms}")
    if shared_prefix_steps < 0:
        raise ValueError(f"shared_prefix_steps cannot be negative, got {shared_prefix_steps}")

    total_steps = n_continuations * mean_steps
    prompt_uncached = total_steps * PROMPT_TOKENS_PER_STEP
    completion = total_steps * COMPLETION_TOKENS_PER_STEP

    # With prefix caching the shared prefix is computed once per branch point instead of once
    # per arm, so (arms - 1) copies of it are served from cache.
    n_branch_points = n_continuations / arms if arms > 1 else n_continuations
    redundant_steps = int(n_branch_points * shared_prefix_steps * (arms - 1))
    prompt_cached = max(0, prompt_uncached - redundant_steps * PROMPT_TOKENS_PER_STEP)

    return {
        "prompt_tokens_uncached": prompt_uncached,
        "prompt_tokens_cached": prompt_cached,
        "completion_tokens": completion,
        "total_uncached": prompt_uncached + completion,
        "total_cached": prompt_cached + completion,
        "saved_by_caching": (prompt_uncached - prompt_cached),
    }
