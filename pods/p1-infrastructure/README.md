# P1 · Infrastructure

## What this pod owns
The branch and micro-randomization schedulers, batched data collection, cost logging, and the
LangGraph supervisor package.

## Mini-study
*What does intervening cost?* Tokens per intervention, with prefix caching.

## Promotes into
`src/si/studies/`, `src/si/agent/` (with the lead), `src/si/integrations/`

## Where it runs
Laptop (TextWorld) plus SSH to the GPU box via the lead. Data rungs 2-4 and the replay cache
(see [SETUP.md](../../SETUP.md)).

## Reading path
ReAct → TextWorld → TALES → Ctrl-Z (links in [guide/project-overview.md](../../guide/project-overview.md)).

## First-week tasks
- Finish setup and the smoke tests.
- Run the agent on a few tasks and look at what it does.
