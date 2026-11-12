"""Tests for model choice and GPU sizing.

All implemented code, so all live tests. The point of these is that the compute plan in
`guide/compute.md` stays true: if someone changes a VRAM number or a price, the assertions
about what fits where either still hold or fail loudly.
"""

import pytest

from si.serving.plan import (
    COMPLETION_TOKENS_PER_STEP,
    DEFAULT_MODEL,
    GPU_OPTIONS,
    MODEL_CHOICES,
    PROMPT_TOKENS_PER_STEP,
    estimate_tokens,
    plan_for,
    vllm_command,
)

# --------------------------------------------------------------------------------------
# Model choice
# --------------------------------------------------------------------------------------


def test_the_default_model_is_open_and_ungated():
    """Gated models need a per-person approved request, which will block somebody."""
    assert DEFAULT_MODEL.license == "Apache-2.0"
    assert DEFAULT_MODEL.gated is False


def test_every_candidate_has_a_research_permissive_licence():
    for m in MODEL_CHOICES:
        assert m.license in {"Apache-2.0", "Llama-3.1-Community", "MIT"}, m.model_id


def test_every_candidate_explains_itself():
    """A model list without reasons gets picked from by vibes."""
    for m in MODEL_CHOICES:
        assert len(m.notes) > 40, m.model_id


def test_the_gated_models_are_marked_gated():
    """Llama and Mistral both require accepting terms on Hugging Face first."""
    by_id = {m.model_id: m for m in MODEL_CHOICES}
    assert by_id["meta-llama/Llama-3.1-8B-Instruct"].gated is True
    assert by_id["mistralai/Mistral-7B-Instruct-v0.3"].gated is True


def test_the_config_named_model_is_listed():
    """Qwen3.5-9B is a known candidate, so the catalog must list it with its tradeoffs.

    No model is preset in the repo: the lead sets LLM_MODEL in .env. This catalog exists to
    size a GPU, not to select a model.

    It is real, Apache-2.0 and ungated (checked against the HF API), but it is multimodal,
    which is why it is not the default for a text-only agent.
    """
    by_id = {m.model_id: m for m in MODEL_CHOICES}
    assert "Qwen/Qwen3.5-9B" in by_id
    entry = by_id["Qwen/Qwen3.5-9B"]
    assert entry.gated is False
    assert entry.license == "Apache-2.0"
    assert "multimodal" in entry.notes.lower()


# --------------------------------------------------------------------------------------
# GPU sizing -- the facts the compute plan rests on
# --------------------------------------------------------------------------------------


def test_a_free_colab_t4_cannot_serve_the_default_model():
    """The fact that makes rented compute necessary.

    Nobody on either pod has Colab Pro. A free T4 has 16 GB, and the 7B needs ~20 GB at
    bf16 with a usable context. So the plan cannot be "everyone serves their own model".
    """
    assert plan_for(gpu="free Colab T4").fits is False


def test_the_default_model_fits_the_cheapest_real_gpu():
    """A single L4 serves the whole team, which is the recommendation."""
    plan = plan_for()
    assert plan.gpu == "L4"
    assert plan.fits is True
    assert plan.usd_per_hour < 1.00


def test_fits_compares_against_total_vram():
    """22 GB on a 24 GB card fits.

    Regression test: multiplying VRAM by gpu_memory_utilization double-counted the headroom
    and wrongly sent a 22 GB model to an A100.
    """
    by_id = {m.model_id: m for m in MODEL_CHOICES}
    llama = by_id["meta-llama/Llama-3.1-8B-Instruct"]
    assert llama.min_vram_gb == 22
    assert plan_for(llama).gpu == "L4"


def test_plan_for_picks_the_cheapest_gpu_that_fits():
    prices = {name: price for name, _, price in GPU_OPTIONS}
    for m in MODEL_CHOICES:
        chosen = plan_for(m)
        cheaper_that_fit = [
            name
            for name, vram, price in GPU_OPTIONS
            if price < chosen.usd_per_hour and m.min_vram_gb <= vram
        ]
        assert not cheaper_that_fit, f"{m.model_id}: {cheaper_that_fit} is cheaper and fits"
        assert prices[chosen.gpu] == chosen.usd_per_hour


def test_a_14b_needs_more_than_an_l4():
    by_id = {m.model_id: m for m in MODEL_CHOICES}
    assert plan_for(by_id["Qwen/Qwen2.5-14B-Instruct"]).gpu == "A100 40GB"


def test_an_unknown_gpu_raises_and_lists_the_options():
    with pytest.raises(ValueError, match="unknown gpu"):
        plan_for(gpu="RTX 9090")


# --------------------------------------------------------------------------------------
# The serve command
# --------------------------------------------------------------------------------------


def test_the_command_enables_prefix_caching():
    """Study A branches many arms from one shared prefix; this flag is worth the most."""
    assert "--enable-prefix-caching" in vllm_command(plan_for())


def test_the_command_names_the_model_and_is_copy_pasteable():
    cmd = vllm_command(plan_for())
    assert cmd.startswith("vllm serve")
    assert DEFAULT_MODEL.model_id in cmd
    assert "--dtype bfloat16" in cmd


def test_the_command_never_contains_a_literal_key():
    """The key stays a shell variable so it is never written to a file or printed."""
    cmd = vllm_command(plan_for())
    assert "$LLM_API_KEY" in cmd
    assert "sk-" not in cmd


def test_the_port_is_configurable():
    assert "--port 9001" in vllm_command(plan_for(), port=9001)


# --------------------------------------------------------------------------------------
# Token arithmetic
# --------------------------------------------------------------------------------------


def test_prefix_caching_reduces_prompt_tokens():
    """Study A's shape: 3,000 continuations, branching at depth 20, 3 arms per point."""
    e = estimate_tokens(3000, 150, shared_prefix_steps=20, arms=3)
    assert e["total_cached"] < e["total_uncached"]
    assert e["saved_by_caching"] > 0


def test_no_shared_prefix_means_no_saving():
    """Study B shares nothing between runs, so caching buys it nothing. Say so honestly."""
    e = estimate_tokens(600, 300, shared_prefix_steps=0)
    assert e["saved_by_caching"] == 0
    assert e["total_cached"] == e["total_uncached"]


def test_the_estimate_uses_the_documented_per_step_rates():
    e = estimate_tokens(10, 10, shared_prefix_steps=0, arms=1)
    assert e["prompt_tokens_uncached"] == 100 * PROMPT_TOKENS_PER_STEP
    assert e["completion_tokens"] == 100 * COMPLETION_TOKENS_PER_STEP


def test_cached_prompt_tokens_never_go_negative():
    """A big shared prefix must not produce a nonsense negative estimate."""
    e = estimate_tokens(30, 5, shared_prefix_steps=500, arms=3)
    assert e["prompt_tokens_cached"] >= 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_continuations": 0, "mean_steps": 10},
        {"n_continuations": 10, "mean_steps": 0},
        {"n_continuations": 10, "mean_steps": 10, "arms": 0},
        {"n_continuations": 10, "mean_steps": 10, "shared_prefix_steps": -1},
    ],
)
def test_nonsense_inputs_raise(kwargs):
    with pytest.raises(ValueError):
        estimate_tokens(**kwargs)
