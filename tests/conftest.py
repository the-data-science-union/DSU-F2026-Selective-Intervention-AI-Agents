"""Keep the test suite offline: no W&B network calls, no live model server."""

import os

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("LLM_MODE", "mock")
