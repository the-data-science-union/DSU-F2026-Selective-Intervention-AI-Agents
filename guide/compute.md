# Compute — how the model gets served, and how you reach it

**Short version: nobody rents a GPU and nobody serves a model. The model is a per-token API.
You need one key and three lines in `.env`, and you are done.**

If you are collecting data, [Part 1](#part-1--what-every-member-does) is the whole of it.
Everything from Part 3 on is a fallback the project is **not** using — it is kept only in case
we ever need to self-host a model nobody offers.

> **Decided 2026-11-14.** Per-token serverless inference (DeepInfra) instead of a rented GPU.
> Billing is per token, so there is no idle burn — an endpoint you forget to shut down costs
> nothing. `LLMClient` was already OpenAI-compatible, so this needed zero code change.
> Measured cost of all development and rehearsal to date: **$0.23**. Worst case for both
> studies at committed scale: **~$24**, against a $25 provider cap.

## Why it works this way

The agent **never loads a model.** It speaks HTTP to an OpenAI-compatible endpoint
(`src/si/agent/llm_client.py`). Anything that answers on that protocol works — a hosted API, a
vLLM server, or the mock used in CI. So:

- Study code is written and tested **on your laptop** in `mock` mode, with no key and no model.
- Against the real endpoint the same code runs unchanged — only `.env` differs.
- Nobody needs a GPU, a Hugging Face token, or Colab Pro.

---

## Part 1 — What every member does

Three values in `.env`, plus the key the lead gives you.

```bash
LLM_API_KEY=<already in your collection notebook's setup cell>
LLM_BASE_URL=https://api.deepinfra.com/v1/openai
LLM_MODEL=mistralai/Mistral-Small-24B-Instruct-2501
LLM_MODE=record
```

`cp .env.example .env` already contains everything but the key. **If you are running a
collection notebook you do not need any of this** — the shared key is in its setup cell. A
`.env` is only for `make` targets on a laptop (`make check-llm`, `make run`), and it overrides
the notebook's default if present.

**On Colab there is no `.env`** — put the same names in the **Secrets** panel (the key icon in
the left sidebar) and switch each one on. You also need `GH_TOKEN` there to clone the private
repo.

Check it:

```bash
make check-llm     # five checks, ending with: All checks passed
make settings      # secrets masked; confirms the URL and model are picked up
```

One account and one key are shared by all six members. That is deliberate: everyone runs under
identical conditions, so no result differs because of whose endpoint it came from.

### The three modes

| mode | what it does | when |
|---|---|---|
| `mock` | canned replies, no network, no key | writing code, running tests, CI |
| `record` | calls the endpoint, caches every reply to `llm_cache/` | **real collection — what you want** |
| `replay` | serves only from `llm_cache/`, never calls out | re-running finished work for free |

All three are implemented and tested. `replay` raises `CacheMiss` rather than silently calling
out, so a "free" re-run cannot quietly spend money. Re-running a task you have already
collected costs nothing.

**Never** put a key in a config file, a notebook or a commit. Keys live in `.env`, which is
gitignored, and `src/si/settings.py` masks them everywhere they are displayed.

### What it costs

Measured from 6,063 real calls: **~600 prompt tokens and ~23 completion tokens per step**
(p90 prompt 737). That is **under a cent per task**, roughly **$0.30 for a 67-task set**.

You cannot meaningfully overspend by re-running a task. Collect, and if something looks wrong,
collect it again.

---

## Part 2 — Troubleshooting

| symptom | cause | fix |
|---|---|---|
| `401 Unauthorized` | wrong or missing `LLM_API_KEY` | re-copy it from the pod channel; never paste it anywhere shared |
| `CacheMiss` | `LLM_MODE=replay` on a task never collected | set `LLM_MODE=record` |
| `model not found` | `LLM_MODEL` edited | it must be exactly `mistralai/Mistral-Small-24B-Instruct-2501` |
| works for one person, not another | `.env` not loaded | `make settings` — if the URL shows `<not set>`, `.env` is missing or misnamed |
| everything runs but replies look canned | still in `mock` | `make settings` should show `llm_mode record` |
| Colab lost my results | the runtime was reclaimed | Part 7 of your notebook downloads your two files — do that before closing the tab |

---

## Part 3 — Self-hosting (NOT in use; fallback only)

**Nothing below is part of the current setup.** It is retained for one scenario: a model we
want that no provider hosts. If you are collecting data, stop here.

`si.serving` encodes the GPU sizing arithmetic for that case, and `tests/test_serving.py` keeps
its numbers honest. It is not imported by any experiment.

```python
from si.serving import plan_for, vllm_command

plan = plan_for()
print(plan.model.model_id, plan.gpu, plan.usd_per_hour)
print(vllm_command(plan))
```

A free Colab T4 (16 GB) cannot serve a 7B at bf16 with a usable context; `test_serving.py`
asserts that so nobody loses an afternoon to it. A 24 GB L4 at roughly $0.55/hr can.

```bash
pip install vllm
export LLM_API_KEY=<a long random string>

vllm serve <model-id> \
  --port 8000 --max-model-len 8192 \
  --gpu-memory-utilization 0.90 --dtype bfloat16 \
  --enable-prefix-caching --api-key $LLM_API_KEY
```

`--enable-prefix-caching` is the flag that would matter most: Study A replays the identical
prefix for every arm at a branch point, so the shared part is served from KV cache instead of
being recomputed per arm. Measured on this project's token mix, prefix caching would save about
**26%** of total tokens — which, at per-token pricing, is worth a few dollars against $61–121
of GPU rental. That arithmetic is why the project does not rent a GPU.

Then check it before sharing the URL, and share it privately — never in a commit or a channel:

```bash
curl -s $LLM_BASE_URL/models -H "Authorization: Bearer $LLM_API_KEY" | head
```

### Model sizing notes, if this path is ever taken

| model | params | licence | VRAM | gated? | note |
|---|---|---|---|---|---|
| Qwen/Qwen2.5-7B-Instruct | 7.6B | Apache-2.0 | ~20 GB | no | text-only, fits a 24 GB L4 |
| Qwen/Qwen3.5-9B | 9B | Apache-2.0 | ~26 GB | no | **multimodal** — vision tower is VRAM bought for nothing on a text-only agent, and it does not fit a 24 GB L4 |
| Qwen/Qwen2.5-14B-Instruct | 14.8B | Apache-2.0 | ~36 GB | no | needs an A100 40 GB |
| meta-llama/Llama-3.1-8B-Instruct | 8B | Llama-3.1-Community | ~22 GB | **yes** | gated: per-person approval wait |
| mistralai/Mistral-7B-Instruct-v0.3 | 7.2B | Apache-2.0 | ~20 GB | **yes** | gated |

Prices and VRAM figures are indicative, not quotes. **Ungated matters more than it sounds:** a
gated model needs every person to file a Hugging Face request and wait, which will block
somebody on a Sunday.
