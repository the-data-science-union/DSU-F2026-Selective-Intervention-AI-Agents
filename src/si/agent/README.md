# `si.agent` — the agent and the intervention arms

The agent that acts in the environment, and the code that applies an intervention to a run in
progress. Both studies use this; neither pod owns it (the lead does).

Everything here runs with **no GPU, no model and no API key** when `LLM_MODE=mock`, which is why
study code can be written and tested on a laptop.

| File | What it is |
|---|---|
| `base.py` | The `Agent` interface: `act(observation, history) -> command`. |
| `random_agent.py` | Picks a uniformly random admissible command. The baseline a real agent is read against, and the agent every pod task is built with. |
| `react.py` | The ReAct agent: Thought/Action over an OpenAI-compatible endpoint, plus a defensive reply parser. |
| `prompts.py` | The system prompt and the **frozen T1 reflect message**. Read the warning below. |
| `executor.py` | Applies T0/T1/T2 to a live run. The only place that does. |
| `interventions.py` | The arm codes (`T0_CONTINUE=0` … `T3_RESTART=3`) stored in the `arm` column. |
| `llm_client.py` | `mock` / `record` / `replay` modes over the chat-completions protocol. |
| `registry.py` | `make_agent("random"\|"llm")`, so the choice lives in a config. |

## Three things here are experimental design, not implementation

**1. `prompts.REFLECT_MESSAGE` *is* the T1 arm.** It may refer to "the goal" and "recent
progress" because those are properties of any run. It must **never** name an object, a room, a
direction or a subgoal — that would hand the agent information the T0 control never receives, so
the measured T1 effect would be the information rather than the reflection. It is frozen at
preregistration; changing it changes what T1 means. `tests/test_prompts.py` enforces this.

**2. The parse fallback is random, not fixed.** When a model reply cannot be parsed,
`react.py` falls back to a *seeded random* admissible command. A fixed fallback would emit
`look` repeatedly and manufacture a fake stall, which would poison **H3** (interventions help
more after looping or stalling). Every fallback is counted:
`ReactAgent.stats.parse_failure_rate` above ~0.05 means the run is not a clean observation of
the agent and should be investigated, not analysed.

**3. `prompts.format_observation(show_admissible=...)` is a preregistered decision.** Showing
the admissible-command list means the agent cannot emit an invalid command, so `valid_action` is
always true and `invalid_action_rate` carries no signal — removing one of the six stall signals
S4 depends on. Set in `configs/config.yaml` under `react:`, recorded per run, and not to be
changed mid-collection.

## Why `executor.py` is shared

If each pod wrote its own rollback, "T2" would mean something slightly different in Study A and
Study B, and the pooled analysis would compare two different treatments while appearing to
compare one. T2 rewinds the environment by replay **and** truncates the agent's memory to match,
or the agent would act on a history that no longer happened.

## Running it

```bash
make check-llm                                  # verify a real endpoint, end to end
make run EXP=lead/pilot ARGS='agent=llm'        # the calibration gate with the real agent
LLM_MODE=mock python -m pytest tests/test_react.py tests/test_executor.py
```

See [`guide/compute.md`](../../../guide/compute.md) for serving, and
[`guide/studies/calibration.md`](../../../guide/studies/calibration.md) for the gate.
