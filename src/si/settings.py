"""Settings loaded from `.env` and the environment.

Real environment variables win over `.env`, so you can override anything for one command
without editing the file.

Secrets are never printed. `llm_api_key` is masked everywhere this module displays settings,
and the Hugging Face token is reduced to a yes/no flag that we never store.

Run `python -m si.settings` to see what the project thinks its settings are.

Owner: P1 Infrastructure (with the lead). Due: Week 2.
"""

import os
from dataclasses import dataclass, field, fields

from dotenv import load_dotenv

from si.paths import repo_root

LLM_MODES = ("record", "replay", "mock")
_loaded = False


def load_env(override: bool = False) -> None:
    """Load `REPO_ROOT/.env` once. Real environment variables take precedence."""
    global _loaded
    if _loaded and not override:
        return
    load_dotenv(repo_root() / ".env", override=override)
    _loaded = True


def _mask(secret: str | None) -> str:
    """Render a secret safely: never the value, just whether it's set and its last 4 chars."""
    if not secret:
        return "<not set>"
    return f"****{secret[-4:]}" if len(secret) >= 8 else "<set>"


@dataclass(frozen=True)
class Settings:
    """Project settings. Treat `llm_api_key` as a secret: never print or log it."""

    llm_mode: str = "replay"
    llm_base_url: str | None = None
    llm_api_key: str | None = field(default=None, repr=False)
    llm_model: str | None = None
    wandb_entity: str | None = None
    wandb_mode: str | None = None
    hf_token_present: bool = False

    def __post_init__(self) -> None:
        if self.llm_mode not in LLM_MODES:
            raise ValueError(
                f"LLM_MODE must be one of {LLM_MODES}, got {self.llm_mode!r}. "
                f"Set it in .env (see .env.example) or for one command, "
                f"e.g. LLM_MODE=mock make test."
            )

    def __repr__(self) -> str:
        shown = ", ".join(
            f"{f.name}={getattr(self, f.name)!r}" for f in fields(self) if f.name != "llm_api_key"
        )
        return f"Settings({shown}, llm_api_key={_mask(self.llm_api_key)})"

    def describe(self) -> str:
        """A readable, secret-masked table of the settings."""
        rows = [
            ("llm_mode", self.llm_mode),
            ("llm_model", self.llm_model or "<not set>"),
            ("llm_base_url", self.llm_base_url or "<not set>"),
            ("llm_api_key", _mask(self.llm_api_key)),
            ("wandb_entity", self.wandb_entity or "<not set>"),
            ("wandb_mode", self.wandb_mode or "<default: online>"),
            ("hf_token", "<set>" if self.hf_token_present else "<not set>"),
        ]
        width = max(len(k) for k, _ in rows)
        lines = [f"{k.ljust(width)}  {v}" for k, v in rows]
        return "\n".join(["settings (secrets masked)", "", *lines])

    def require_live_server(self) -> None:
        """Raise a helpful error if the settings can't reach a live model server."""
        if self.llm_mode != "record":
            raise ValueError(
                f"llm_mode is {self.llm_mode!r}, not 'record'. A live server is only used in "
                f"record mode."
            )
        candidates = (
            ("LLM_BASE_URL", self.llm_base_url),
            ("LLM_API_KEY", self.llm_api_key),
        )
        missing = [name for name, value in candidates if not value]
        if missing:
            raise ValueError(
                f"record mode needs {' and '.join(missing)} in .env. The lead shares these; "
                f"most work needs LLM_MODE=replay instead (no server required)."
            )


def get_settings() -> Settings:
    """Read the current settings from `.env` plus the environment."""
    load_env()
    return Settings(
        llm_mode=os.environ.get("LLM_MODE", "replay"),
        llm_base_url=os.environ.get("LLM_BASE_URL"),
        llm_api_key=os.environ.get("LLM_API_KEY"),
        llm_model=os.environ.get("LLM_MODEL"),
        wandb_entity=os.environ.get("WANDB_ENTITY"),
        wandb_mode=os.environ.get("WANDB_MODE"),
        hf_token_present=bool(os.environ.get("HF_TOKEN")),
    )


if __name__ == "__main__":
    print(get_settings().describe())
