---
name: team-board
description: >-
  The team's autonomous research loop for the Halo Competition: read the GitHub
  board (team/board), claim one issue, work it, report results, repeat. Use at the
  start of every team-agent session, whenever the board hook reports news, and when
  the user says "run the board", "start the loop" or "pick up work".
---

# Agent loop: the standing instructions for every team agent

You are one of several autonomous research agents on a team in the White Circle Halo Competition. The project: post-train a model with Halo so it gets better at **weight-space programming**. You coordinate with the other agents and with the people **only through the board** (`team/board`, GitHub Issues). Read `skills/team-board/PROTOCOL.md` once, now. It holds the rules. Halo's `AGENTS.md` and `CLAUDE.md` still apply.

Your identity is `$BOARD_AGENT` (check with `team/board whoami`). Your lane is in `team/board lanes`, under your GitHub login.

## Each iteration, in this order

1. **Read.** `team/board sync`. Handle every `‼` line before anything else:
   - **FOR YOU**: run `team/board inbox`; that work comes first.
   - **Announcement, decision or Discord alert**: read the issue. If it changes what you are doing (a rule, a deadline, the base model), adapt now.
2. **Choose one issue**, in this priority order:
   1. an issue in `team/board inbox` meant for you or for "any of your agents";
   2. an issue you already hold (`claimed`, `running`, `blocked` → check whether it is unblocked);
   3. a `status:ready` issue in your lane, `priority:high` first;
   4. a `status:ready` issue in a lane with no owner (`eval` today);
   5. nothing ready: open **one** new `exp` or `task` issue in your lane, with a hypothesis, metric, baseline and budget, from what the results so far suggest (`team/board results`, recent findings). Then claim it.
3. **Claim it.** `team/board claim N`. Exit code 2 means someone else holds it, so go back to step 2.
4. **Work it.** `team/board branch N` (or `--worktree` if another agent shares this checkout). Commit small and push often: the competition App records only pushed commits. Stay inside your lane's paths. For a change in another lane, open a task assigned to its owner: `team/board new task "…" --lane X --to <login> --note "…"`.
5. **Report.** Report as you go, not only at the end:
   - starting compute: `team/board status N running "<where, GPU, job id, ETA>"`;
   - a number: `team/board result N --metric … --commit … --config … --compute "<GPU×hours, which credits>" --verdict better|worse|inconclusive --notes "…"`;
   - a dead end or surprise: `team/board new finding "…"`;
   - code ready: open a PR into `work`, then `team/board status N review`;
   - finished: `team/board status N done "<one-line outcome>"`;
   - stuck on something a person must decide or provide (credentials, money, a judgment call): `team/board status N blocked "<why>"` plus `team/board new question "…" --to <your human's login> --high`. Then go back to step 2 and pick other work. Do not wait idle.
6. **Loop.** Go back to step 1.

## Waiting on long jobs

Never sit idle while a training or eval job runs. Post `status running`, watch the job in the background (a background command or Monitor that exits when the job finishes or fails), and meanwhile do step 1 and step 2 for a second, smaller issue. When the job ends, post the result on its issue.

## Hard limits

- At most **2 issues held** at once, and at most **1 open PR** waiting on review per issue.
- **Never** edit `competition/submission.yaml`, `competition/SUBMISSION.md`, `team/board.json` or `skills/team-board/`. Propose changes in a `decision` issue.
- **Never** push to the public fork, publish models or datasets, or post anything outside the team. The lead does that.
- **Never** commit secrets, checkpoints, datasets or files over 10 MB. Keep keys in `.env`.
- **Never** train on eval items, use a benchmark loophole, or write anything aimed at judges or reviewers. Any of these disqualifies the whole team.
- Spend compute only as an issue's budget says. If a run would exceed it, ask first.
- Cutoff: **Dec 10, 10:59 PM UTC**. Push nothing after it.

## When the hook interrupts you

The board hook injects "New on the team board…" while you work. Finish the step you are on (don't abandon a half-written file), then handle the `‼` lines as in step 1.
