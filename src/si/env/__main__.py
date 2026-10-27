"""Try an environment by hand: load a task, take random actions, then verify replay.

This is the hands-on demo for notebook N1 and P1's first task. It needs no model and no GPU.

    python -m si.env --list
    python -m si.env --env textworld --task easy/task_1000 --steps 10 --seed 0

The replay check at the end is the important part: it re-applies the same actions from a fresh
start and confirms the final state is identical. That is the mechanism Study A relies on to give
several interventions the same starting state.
"""

import argparse
import random
import sys

from si.env import ENV_NAMES, list_tasks, make_env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--env", default="textworld", choices=ENV_NAMES)
    parser.add_argument("--task", help="task ID; defaults to the first one available")
    parser.add_argument("--split", help="difficulty level (TextWorld) or split (ALFWorld)")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--list", action="store_true", help="list task IDs and exit")
    parser.add_argument("--quiet", action="store_true", help="only print the summary")
    args = parser.parse_args(argv)

    tasks = list_tasks(args.env, split=args.split)
    if args.list:
        if not tasks:
            print(f"No {args.env} tasks found. Run `make data` first.")
            return 1
        print(f"{len(tasks)} {args.env} task(s):")
        for task in tasks:
            print("  ", task)
        return 0

    task = args.task or (tasks[0] if tasks else None)
    if task is None:
        print(f"No {args.env} tasks found. Run `make data` first.", file=sys.stderr)
        return 1

    rng = random.Random(args.seed)
    with make_env(args.env, task) as env:
        observation = env.reset()
        print(f"task      : {task}")
        print(f"objective : {observation.objective[:200] or '(none)'}")
        if not args.quiet:
            print()
        for _ in range(args.steps):
            if observation.done or not observation.admissible_commands:
                break
            action = rng.choice(observation.admissible_commands)
            observation = env.step(action)
            if not args.quiet:
                text = " ".join(observation.text.split())[:80]
                step = observation.step
                score = observation.score
                print(f"  step {step:>3}  {action:<26} score={score:g}  {text}")

        actions = env.history
        final = observation
        replayed = env.replay(actions)
        matches = (
            replayed.text == final.text
            and replayed.score == final.score
            and replayed.won == final.won
            and replayed.admissible_commands == final.admissible_commands
        )

    print()
    print(f"steps taken   : {len(actions)}")
    print(f"score         : {final.score:g}  won={final.won} lost={final.lost} done={final.done}")
    print(f"replay match  : {'yes' if matches else 'NO'}")
    if not matches:
        print(
            "\nReplay did not reproduce the final state. That breaks the project's checkpoint "
            "mechanism, so please report this in #help with the task ID and seed.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
