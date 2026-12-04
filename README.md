# Selective Intervention for AI Agents

**Does stepping in on a struggling AI agent actually help?**

AI agents now run for hundreds of steps, far more than a person can review. The standard answer
is a **supervisor**: software that watches the agent and interrupts it — asking it to reflect, or
rolling it back a few steps — when the run looks like it is going badly.

Almost every supervisor decides *when* to interrupt by predicting **failure**. That conflates two
different questions. A run can be failing and unsaveable, or look shaky and succeed if left
alone. [The Intervention Paradox](https://arxiv.org/abs/2602.03338) reports a supervisor that
predicted failure well and still cut an agent's success rate by 26 percentage points.

So the question is not *"can we tell when an agent is going wrong?"* but **"does stepping in
help, and can we learn where?"** — which is causal, not predictive:

| | Succeeds if left alone | Fails if left alone |
|---|---|---|
| **Succeeds if we intervene** | Sure thing — intervening wastes compute | **Saveable — intervene** |
| **Fails if we intervene** | **Sleeping dog — intervening breaks it** | Lost cause — wasted compute |

A failure-predicting supervisor cannot separate *saveable* from *lost cause*, and it disturbs
*sleeping dogs*. Telling them apart means observing both branches from the **same** agent state,
which is what this project was built to do: exact checkpoint-and-replay restores any earlier
state byte-identically, so several intervention arms can start from one identical state.

## What we found

**Predicting failure and knowing when to intervene are different problems.** A model trained to
predict which runs fail does it well (AUC **0.828**). The correlation between that risk score and
the measured benefit of intervening is **−0.032** — approximately zero. Being good at the first
does not make a model good at the second.

**Intervening does not help on average.** Reflect changed success by **−2.5 pts** (95% CI
[−6.5, +1.5]), rollback by **−3.0 pts** ([−7.2, +1.1]). Neither is distinguishable from zero.

**The average hides two opposite effects that nearly cancel.** Across 396 cloned states,
intervening **rescued 39** runs that would have failed and **broke 56** that would have succeeded.
That is the argument for a *selective* supervisor rather than a blanket one.

**Whether a model can learn to pick the saveable moments remains open.** Four models tried; none
beat chance. The design's minimum detectable effect is ~4 pts against true effects of 2.5–3 pts,
so this is a power limit, not a refutation.

Measured over 1,588 outcomes and 208,523 agent steps, for $6.85 of inference. Outcomes are
decided by the environment only — never by an LLM or a person. A held-out replay slice (40 states
× 3 arms × 5 seeds) independently reproduces both effects in sign and magnitude.

→ **Full write-up: [results/FINAL_REPORT.md](results/FINAL_REPORT.md)** · Results table:
[results/RESULTS.md](results/RESULTS.md)

## Reading the work

The two study designs and the modelling are meant to be read through the notebooks that ran them:

- **[`pods/study-a/`](pods/study-a/)** — paired branching: clone an agent state, run all three
  intervention arms from it. Collection, then three models trained on the result.
- **[`pods/study-b/`](pods/study-b/)** — micro-randomized trial: randomize the arm *within* a run
  at known probabilities. Collection, then three models.
- **[`notebooks/intro/`](notebooks/intro/)** — five standalone walkthroughs of the mechanics:
  environment, replay, stall detection, trace schema, effect estimation.

Setup and conventions: [SETUP.md](SETUP.md) · [CONTRIBUTING.md](CONTRIBUTING.md)

## Stack

Python 3.11 · [TextWorld](https://github.com/microsoft/TextWorld) ·
[ReAct](https://arxiv.org/abs/2210.03629) agent over
[Mistral-Small-24B-Instruct-2501](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501)
served per-token by [DeepInfra](https://deepinfra.com) · [EconML](https://github.com/py-why/EconML)
· [statsmodels](https://github.com/statsmodels/statsmodels) ·
[PyTorch](https://github.com/pytorch/pytorch) ·
[LightGBM](https://github.com/microsoft/LightGBM) ·
[scikit-learn](https://github.com/scikit-learn/scikit-learn) ·
[Hydra](https://hydra.cc) · [Weights & Biases](https://github.com/wandb/wandb)

## Acknowledgements

This project builds on the work below. Naming a project here does not imply affiliation with or
endorsement by its authors.

- [TextWorld](https://github.com/microsoft/TextWorld) (Microsoft, MIT): the text-game environment we generate tasks from. Paper: [Côté et al., 2018](https://arxiv.org/abs/1806.11532).
- [ALFWorld](https://github.com/alfworld/alfworld) (MIT): fallback environment. Paper: [Shridhar et al., 2020](https://arxiv.org/abs/2010.03768).
- [ReAct](https://arxiv.org/abs/2210.03629) (Yao et al., 2022; [code](https://github.com/ysymyth/ReAct), MIT): the agent design we follow.
- [Mistral-Small-24B-Instruct-2501](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501) (Mistral AI, Apache-2.0): the agent's backbone model.
- [DeepInfra](https://deepinfra.com): per-token model serving through an OpenAI-compatible API, so no GPU was rented.
- [EconML](https://github.com/py-why/EconML) (PyWhy, MIT): causal effect estimators.
- [statsmodels](https://github.com/statsmodels/statsmodels) (BSD-3-Clause): excursion-effect regression and clustered standard errors.
- [PyTorch](https://github.com/pytorch/pytorch) (BSD-style license): neural models.
- [LightGBM](https://github.com/microsoft/LightGBM) (MIT) and [scikit-learn](https://github.com/scikit-learn/scikit-learn) (BSD-3-Clause): classical models.
- [LangGraph](https://github.com/langchain-ai/langgraph) (MIT): the planned target for a packaged supervisor (not built this quarter).
- [Weights & Biases](https://github.com/wandb/wandb) (MIT): experiment tracking.
