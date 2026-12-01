# Selective Intervention for AI Agents

AI agents work through long, multi-step tasks, and they are often watched by a "supervisor" that steps in when something looks wrong. But stepping in doesn't always help, and sometimes it makes the agent fail. This project builds a smarter supervisor that knows when to step in and when to leave the agent alone, using randomized experiments run inside the agent's loop.

**What we found:** [results/FINAL_REPORT.md](results/FINAL_REPORT.md) · Live results table: [results/RESULTS.md](results/RESULTS.md)

Start here: [SETUP.md](SETUP.md) · How the team works: [guide/team-guide.md](guide/team-guide.md) · Day to day: [guide/working-model.md](guide/working-model.md) · Tracking results: [guide/wandb.md](guide/wandb.md) · Rules: [CONTRIBUTING.md](CONTRIBUTING.md) · Details: [guide/project-overview.md](guide/project-overview.md)

## Acknowledgements

This project builds on the work below. Naming a project here does not imply affiliation with or endorsement by its authors.

- [TextWorld](https://github.com/microsoft/TextWorld) (Microsoft, MIT): the text-game environment we generate tasks from. Paper: [Côté et al., 2018](https://arxiv.org/abs/1806.11532).
- [ALFWorld](https://github.com/alfworld/alfworld) (MIT): fallback environment. Paper: [Shridhar et al., 2020](https://arxiv.org/abs/2010.03768).
- [ReAct](https://arxiv.org/abs/2210.03629) (Yao et al., 2022; [code](https://github.com/ysymyth/ReAct), MIT): the agent design we follow.
- [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (Alibaba Qwen team, Apache-2.0): candidate backbone model.
- [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0): model serving.
- [EconML](https://github.com/py-why/EconML) (PyWhy, MIT): causal effect estimators.
- [PyTorch](https://github.com/pytorch/pytorch) (BSD-style license): neural models.
- [LightGBM](https://github.com/microsoft/LightGBM) (MIT) and [scikit-learn](https://github.com/scikit-learn/scikit-learn) (BSD-3-Clause): classical models.
- [LangGraph](https://github.com/langchain-ai/langgraph) (MIT): the supervisor package targets it.
- [Weights & Biases](https://github.com/wandb/wandb) (MIT): experiment tracking.
