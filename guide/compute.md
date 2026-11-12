# Compute — how the model gets served, and how you reach it

**Short version: you do not run a model. One GPU is rented, one person serves the model on it,
and everyone points at it with one line in `.env`.**

If you only need to get working, read [Part 1](#part-1--what-every-member-does). Everything
after it is for whoever is on serving duty.

## Why it works this way

Nobody on either pod has Colab Pro. That sounds like a problem and isn't, because of a decision
already baked into the code: **the agent never loads a model.** It speaks HTTP to an
OpenAI-compatible endpoint (`src/si/agent/llm_client.py`).

Anything that answers on that endpoint works — vLLM on a rented GPU, vLLM in a Colab notebook,
or the mock used in CI. So:

- Study code is written and tested **on your laptop** in `mock` mode, with no GPU and no model.
- When a real endpoint exists, the same code runs against it with **no changes** — one `.env`
  line differs.
- Only **one** machine ever needs a GPU.

A free Colab T4 has 16 GB of VRAM. The 7B model needs about 20 GB at bf16 with a usable context
window, so it does **not** fit, and `tests/test_serving.py` asserts that so nobody loses an
afternoon to it:

```python
def test_a_free_colab_t4_cannot_serve_the_default_model():
    assert plan_for(gpu="free Colab T4").fits is False
```

That is the fact that makes rented compute necessary. It is also why "everyone serves their own
model" was never an option.

---

## Part 1 — What every member does

Three lines in `.env`. That is the whole setup.

```bash
LLM_BASE_URL=<the lead shares this>
LLM_API_KEY=<the lead shares this>
LLM_MODEL=Qwen/Qwen2.5-7B-Instruct
LLM_MODE=record
```

Check it:

```bash
make settings     # secrets are masked; confirms the URL and model are picked up
```

**Until the endpoint exists**, work in mock mode — which is the default, so there is nothing
to do:

```bash
LLM_MODE=mock
```

Every study function, every test and both pod notebooks run in mock mode. Nothing in Task Set 2
is blocked on the GPU. If you are waiting on compute to start your task, you have the wrong
task — check your issue.

### The three modes

| mode | what it does | when |
|---|---|---|
| `mock` | a scripted canned reply, no network | writing code, running tests, CI. **The default.** |
| `record` | calls the server, saves every response to `llm_cache/` | real collection runs |
| `replay` | serves from `llm_cache/`, never touches the network | re-running a finished experiment exactly |

`replay` is how a result stays reproducible after the GPU is released. A recorded run re-runs
on a laptop, byte for byte, with no server. (`record` and `replay` are task **P1** and are not
implemented yet; `mock` is.)

**Never** put a URL or key in a config file, a notebook, or a commit. They live in `.env`,
which is gitignored. `src/si/settings.py` masks the key everywhere it is displayed.

---

## What is already built, and what waits on the lead

Everything not gated by cost or auth is done and tested:

| Piece | Status |
|---|---|
| ReAct agent (`si.agent.react`) | **built**, 31 tests |
| T0/T1/T2 executor (`si.agent.executor`) | **built**, 12 tests; T2 verified against real TextWorld |
| Prompts, with T1 frozen (`si.agent.prompts`) | **built**, 29 tests |
| `record` / `replay` cache | **built**, 32 tests, no network needed |
| `make check-llm` | **built** |
| `[serve]` extra for vLLM | **declared** |
| Hugging Face token | **waits on the lead** (not needed for the ungated default) |
| Rented GPU + endpoint | **waits on the lead** |

So `agent: llm` works today with `LLM_MODE=mock`. **No pod task is blocked on compute.**

To download the weights on the GPU machine (ungated, so no token and no terms to accept):

```bash
uv pip install -e ".[serve]"
hf download Qwen/Qwen2.5-7B-Instruct    # ~15 GB, once
```

Set `HF_HOME` to persistent storage or it re-downloads on every restart.

## Part 2 — Which model, and why

```python
from si.serving import plan_for, vllm_command

plan = plan_for()
print(plan.model.model_id, plan.gpu, plan.usd_per_hour)
print(vllm_command(plan))
```

| model | params | licence | VRAM | gated? | verdict |
|---|---|---|---|---|---|
| Qwen/Qwen2.5-7B-Instruct | 7.6B | Apache-2.0 | ~20 GB | no | ungated, text-only, fits a 24 GB L4 |
| Qwen/Qwen3.5-9B | 9B | Apache-2.0 | ~26 GB | no | **multimodal** — see below; does not fit a 24 GB L4 |
| Qwen/Qwen2.5-14B-Instruct | 14.8B | Apache-2.0 | ~36 GB | no | fallback if the 7B can't clear 40% |
| meta-llama/Llama-3.1-8B-Instruct | 8B | Llama-3.1-Community | ~22 GB | **yes** | pilot comparison only |
| mistralai/Mistral-7B-Instruct-v0.3 | 7.2B | Apache-2.0 | ~20 GB | **yes** | pilot comparison only |

**No model is preset in this repo.** The lead chooses the backbone and sets `LLM_MODEL` in
`.env`; nothing in the codebase hardcodes one. The table above exists to size the GPU, not to
make the choice. A 7B-class text-only model is the cheapest thing that fits a 24 GB L4.

**Ungated matters more than it sounds.** A gated model needs every single person to file a
request on Hugging Face and wait for approval. That is a per-person setup step that will block
somebody on a Sunday. Both gated models above stay as pilot comparisons for that reason.

**About `Qwen/Qwen3.5-9B`.** It is real, Apache-2.0 and ungated — all three checked against the
Hugging Face API on 2026-11-10. But its pipeline tag is
`image-text-to-text`: it is **multimodal**. Our agent sends only text, so the vision tower is
VRAM and load time bought for nothing, and ~26 GB pushes it off a 24 GB L4. Pilot it against the
7B in Week 3 and keep whichever clears the floor more cheaply. **Do not assume it wins because
the version number is higher.**

### GPU options

| GPU | VRAM | ~$/hr | serves the 7B? |
|---|---|---|---|
| free Colab T4 | 16 GB | $0 | **no** — too small |
| L4 | 24 GB | ~$0.55 | **yes — the recommendation** |
| A10G | 24 GB | ~$0.75 | yes |
| A100 40GB | 40 GB | ~$1.80 | yes; needed for the 14B |
| H100 80GB | 80 GB | ~$3.50 | overkill |

Prices are indicative, not quotes. Available from Lambda, RunPod, Vast.ai, Modal and others.

**One L4 serves the whole team and costs less than two Colab Pro subscriptions.** It is also
strictly better: a shared endpoint means one setup, one model version, one cache, and no
per-member GPU debugging.

---

## Part 3 — Serving it (serving duty only)

On a machine with the GPU:

```bash
pip install vllm
export LLM_API_KEY=<pick a long random string>

vllm serve Qwen/Qwen2.5-7B-Instruct \
  --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --dtype bfloat16 \
  --enable-prefix-caching \
  --api-key $LLM_API_KEY
```

`si.serving.vllm_command()` prints this, so it does not have to be retyped.

**`--enable-prefix-caching` is the flag that matters most.** Study A replays the identical
prefix for every arm at a branch point. With the prefix cache, that shared part is served from
KV cache instead of recomputed per arm.

The first run downloads ~15 GB of weights. Set `HF_TOKEN` in `.env` if you hit a rate limit;
the default model is ungated, so no terms need accepting.

Check it before sharing the URL:

```bash
curl -s $LLM_BASE_URL/models -H "Authorization: Bearer $LLM_API_KEY" | head
```

Then share `LLM_BASE_URL` and `LLM_API_KEY` **privately** — Slack DM or a secret manager. Never
in a commit, an issue, or a channel.

### Token budget

```python
from si.serving import estimate_tokens

estimate_tokens(3000, 150, shared_prefix_steps=20, arms=3)
```

Per-step rates (~700 prompt, ~60 completion) are assumptions until the real agent exists;
`MEAN_ADMISSIBLE_COMMANDS = 8.1` is measured from intro notebook 01. Study A dominates the
budget; Study B shares no prefix, so caching buys it nothing and the estimator says so.

**Re-run this with real numbers after the Week 3 pilot, before renting anything by the day.**

### Keeping costs down

- **Serve on demand.** Start the GPU for a collection window, stop it after. An idle GPU bills
  the same as a busy one.
- **Record once, replay forever.** Once `record` works (P1), analysis and re-runs need no GPU.
- **Dry-run at 10% first.** Week 4 runs ~10% of each study to catch bugs before the full spend.
- **Clear the calibration gate first.** The most expensive possible mistake is a full
  collection at an operating point where every effect is zero. See
  [`guide/studies/calibration.md`](studies/calibration.md).

---

## Troubleshooting

| symptom | cause | fix |
|---|---|---|
| `Connection refused` | server not running, or wrong port | check the vLLM process; `curl $LLM_BASE_URL/models` |
| `401 Unauthorized` | `LLM_API_KEY` doesn't match the server's | compare both; don't paste the key anywhere |
| `CUDA out of memory` | model too big, or context too long | lower `--max-model-len`, or use a smaller model |
| model downloads every start | no HF cache on the machine | set `HF_HOME` to persistent storage |
| works for one person, not another | `.env` not loaded | `make settings` — if the URL shows `<not set>`, `.env` is missing or misnamed |
| Colab session dies mid-run | free tier reclaims the VM | don't serve from free Colab; use a rented GPU |
