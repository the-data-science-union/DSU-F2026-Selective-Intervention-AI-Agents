"""Check that the model endpoint works, before spending GPU hours inside a collection run.

    make check-llm

Runs five checks in order, stopping at the first failure, and never prints the API key:

1. `.env` is readable and `LLM_BASE_URL` / `LLM_MODEL` are set.
2. The server answers `GET /models`.
3. The model named in `LLM_MODEL` is actually served.
4. A real chat completion comes back.
5. The ReAct agent can parse that reply into an admissible command.

Check 5 is the one that matters most. A server that answers but whose replies the agent cannot
parse produces a run where every step falls back to a random command -- which looks like a
working collection and is worthless. Catching that here costs a second; catching it after a
3,000-continuation run costs the run.

Owner: the lead. Part of task S1.
"""

from __future__ import annotations

import sys

from si.agent.prompts import SYSTEM_PROMPT
from si.agent.react import parse_reply
from si.settings import get_settings, load_env

# A tiny fake room, so the check needs no game files.
DEMO_COMMANDS = ["go east", "go north", "look", "take brass key", "open wooden door"]
DEMO_USER = """Objective: Find the brass key and open the wooden door.

You are in a dusty study. There is a wooden door to the east.

Available commands:
- go east
- go north
- look
- take brass key
- open wooden door

Reply with Thought and Action."""


def _fail(message: str, hint: str = "") -> int:
    print(f"  FAIL  {message}")
    if hint:
        print(f"        {hint}")
    return 1


def main() -> int:
    load_env()
    settings = get_settings()

    print("Checking the model endpoint")
    print()

    # 1. Settings
    print("1. Settings")
    if settings.llm_mode == "mock":
        print("  mock mode: no server needed. Nothing to check.")
        print("  Set LLM_MODE=record in .env once you have an endpoint.")
        return 0
    if not settings.llm_base_url:
        return _fail(
            "LLM_BASE_URL is not set",
            "Add it to .env (see .env.example). The lead shares the address.",
        )
    if not settings.llm_model:
        return _fail("LLM_MODEL is not set", "e.g. LLM_MODEL=Qwen/Qwen2.5-7B-Instruct")
    print(f"  base_url : {settings.llm_base_url}")
    print(f"  model    : {settings.llm_model}")
    print(f"  mode     : {settings.llm_mode}")
    print(f"  api_key  : {'set' if settings.llm_api_key else 'NOT SET'}")

    try:
        import httpx
    except ImportError:
        return _fail("httpx is not installed", "Run: uv pip install httpx")

    base = settings.llm_base_url.rstrip("/")
    headers = {}
    if settings.llm_api_key:
        headers["Authorization"] = f"Bearer {settings.llm_api_key}"

    # 2. Reachable
    print()
    print("2. Server reachable")
    try:
        response = httpx.get(f"{base}/models", headers=headers, timeout=30.0)
    except Exception as exc:  # noqa: BLE001 - reported to the user, not re-raised
        return _fail(
            f"cannot reach {base}: {type(exc).__name__}",
            "Is vLLM running? Is the address right? See guide/compute.md.",
        )
    if response.status_code == 401:
        return _fail("401 Unauthorized", "LLM_API_KEY does not match the server's --api-key.")
    if response.status_code >= 400:
        return _fail(f"GET /models returned {response.status_code}")
    print(f"  OK  {base} answered")

    # 3. The model is served
    print()
    print("3. Model is served")
    try:
        served = [m["id"] for m in response.json().get("data", [])]
    except Exception:  # noqa: BLE001
        served = []
    if served:
        print(f"  served: {', '.join(served)}")
    if served and settings.llm_model not in served:
        return _fail(
            f"{settings.llm_model!r} is not served",
            f"Set LLM_MODEL to one of: {', '.join(served)}",
        )
    print("  OK  the configured model is available")

    # 4. A real completion
    print()
    print("4. Chat completion")
    body = {
        "model": settings.llm_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": DEMO_USER},
        ],
        "temperature": 0.7,
        "max_tokens": 160,
        "seed": 0,
    }
    try:
        completion = httpx.post(
            f"{base}/chat/completions", json=body, headers=headers, timeout=120.0
        )
        completion.raise_for_status()
        data = completion.json()
        reply = data["choices"][0]["message"]["content"]
    except Exception as exc:  # noqa: BLE001
        return _fail(f"the completion failed: {type(exc).__name__}: {exc}")

    usage = data.get("usage", {})
    print(f"  OK  {usage.get('prompt_tokens', '?')} prompt / "
          f"{usage.get('completion_tokens', '?')} completion tokens")  # fmt: skip
    print("  reply:")
    for line in reply.strip().splitlines()[:6]:
        print(f"    | {line}")

    # 5. The agent can use it
    print()
    print("5. The ReAct agent can parse the reply")
    thought, action, how, _proposed = parse_reply(reply, DEMO_COMMANDS)
    if how == "exact":
        print(f"  OK  parsed exactly -> {action!r}")
    elif how == "recovered":
        print(f"  WARN  needed loose recovery -> {action!r}")
        print("        The model is not following the Thought/Action format cleanly.")
        print("        Check the parse_failure_rate in the pilot before collecting.")
    else:
        return _fail(
            "the agent could not get an action out of the reply",
            "Every step would fall back to a random command, so the run would be "
            "worthless. Try a different model, or check SYSTEM_PROMPT.",
        )
    if thought:
        print(f"  thought: {thought[:70]}")

    print()
    print("All checks passed. The endpoint is ready.")
    print("Next: make run EXP=lead/pilot ARGS='agent=llm'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
