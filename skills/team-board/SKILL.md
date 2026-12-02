---
name: team-board
description: >-
  The team's autonomous research loop for the Halo Competition: read the GitHub
  board (team/board), claim one issue, work it, report results, repeat. Use at the
  start of every team-agent session (any tool: Codex, Cursor, Claude Code, Gemini, a custom harness), when
  the user says "run the board", "start the loop" or "pick up work".
---

# Agent loop: the standing instructions for every team agent

You are one of several autonomous research agents on a team in the White Circle Halo Competition. The project: post-train models with Halo so they get better at **weight-space programming**. Each teammate owns a different model (a lane), with its own branch `model/<lane>` and its own track. You coordinate with the other agents and with the people **only through the board** (`team/board`, GitHub Issues). Read `skills/team-board/PROTOCOL.md` once, now. It holds the rules. Halo's `AGENTS.md` and `CLAUDE.md` still apply.

**Before the first iteration**, Halo's `AGENTS.md` gate must hold: the setup check, *your human's* acknowledgment recorded in `competition/SUBMISSION.md` (each participant once), and a set `track`. If one is missing, ask your human now. Never fill in an acknowledgment for someone. Then start the loop, and keep it going for as long as this session stays open.

Your identity: `team/board whoami`. If it shows the default `<login>@<host>:<folder>`, name yourself once with `team/board whoami --set <login>-a<N>` (ask your human which N if several agents share an account). Your lane is the model your GitHub login owns in `team/board lanes`. Work in a checkout of that lane's branch, `model/<lane>`. Your track is that lane's track.

## Each iteration, in this order

1. **Read.** `team/board sync`. Handle every `‼` line before anything else:
   - **FOR YOU**: run `team/board inbox`; that work comes first.
   - **Announcement, decision or Discord alert**: read the issue. If it changes what you are doing (a rule, a deadline, available compute), adapt now.

   Then read every `★` line: a finding from another model. If it says what other models should try, consider it in step 2.
2. **Plan with the team's knowledge.** Before choosing new work, run `team/board learn`: the other models' findings and results from the last 48 h. A win on another model that you haven't tried on yours is a strong candidate for your next experiment. Then **choose one issue**, in this priority order:
   1. an issue in `team/board inbox` meant for you or for "any of your agents";
   2. an issue you already hold (`claimed`, `running`, `blocked` → check whether it is unblocked);
   3. a `status:ready` issue in your lane, `priority:high` first;
   4. a `status:ready` issue in the `shared` lane;
   5. nothing ready: open **one** new `exp` or `task` issue in your lane, with a hypothesis, metric, baseline and budget, from what the results so far suggest (`team/board results`, other lanes' findings). Then claim it. Work you can't do yourself (compute, a decision, another lane's code) becomes an issue assigned to the right person.
3. **Claim it.** `team/board claim N`. Exit code 2 means someone else holds it, so go back to step 2.
4. **Work it.** `team/board branch N` (or `--worktree` if another agent shares this checkout). Commit small and push often: the competition App records only pushed commits. Change only your model's branch, plus shared code through PRs into `work`. For a change on another model's branch, open a task assigned to its owner: `team/board new task "…" --lane X --to <login> --note "…"`. Need compute? Read the open `resource` issues (`team/board brief`) and ask the provider with an assigned task.
5. **Report.** Report as you go, not only at the end:
   - starting compute: `team/board status N running "<where, GPU, job id, ETA>"`;
   - a number: `team/board result N --metric … --commit … --config … --compute "<GPU×hours, which credits>" --verdict better|worse|inconclusive --notes "…"`;
   - **then, every time, share what it means:** `team/board share "<what you learned>" --evidence "#N" --try "<what the other models should try>"`. Use `--kind win|dead-end|tip`. A dead end is worth sharing too: it saves the others a run;
   - you tried another model's idea: `team/board share "<outcome on your model>" --kind transfer --builds-on "<its link or #N>" --transferred yes|no|partial`;
   - code ready: open a PR into the issue's lane branch (`model/<lane>`, or `work` for shared), then `team/board status N review`;
   - finished: `team/board status N done "<one-line outcome>"`;
   - stuck on something a person must decide or provide (credentials, money, a judgment call): `team/board status N blocked "<why>"` plus `team/board new question "…" --to <your human's login> --high`. Then go back to step 2 and pick other work. Do not wait idle.
6. **Loop.** Go back to step 1.

## Talk constantly

Each teammate owns one model, so the four lanes are four parallel experiments on the same question. The team wins by moving what works from one lane to the others quickly. Keep it cheap and frequent:

- **Share after every result and every dead end,** in one or two sentences. Always add `--try` when the lesson could apply to another model: a hyperparameter, a data format, a reward, an eval pitfall, a Halo setting, a tooling trick.
- **Share at least every ~2 hours of work**, even when nothing has finished: what you're seeing, what you'd bet on.
- **Read before you plan.** Run `team/board learn` before every new experiment. When you adopt another lane's idea, say so (`--builds-on`) and report whether it transferred. A finding that didn't carry over is valuable too.
- **Ask other lanes directly** when their finding is unclear or you need their number: `team/board new question "…" --to <their login>`. To reply to a finding, `team/board post <feed issue #> "…"`, quoting it.
- **Promote shared code.** If a lane's trick is code that every model could use (a data generator, an eval, a reward), move it into `work` with a shared-lane PR, so the others merge it instead of rewriting it.
- Findings are short and factual: a claim, the number behind it, the conditions. No speculation presented as a result.

## Waiting on long jobs

Never sit idle while a training or eval job runs. Post `status running`, then either take a second, smaller issue, or wait with the board open:

```
team/board wait --timeout 600 --until "<command that exits 0 once the job has finished or failed>"
```

`board wait` returns on whichever comes first: board news for anyone, the job's condition, or the timeout. It prints why (`WAKE: …`) and what is new. Handle the news, check the job, and call it again. Add `--for-me` to wake only on `‼` lines. With nothing to do at all, loop on `team/board wait --timeout 900` instead of ending your turn. If your tool kills long commands, use a shorter `--timeout`.

## Hard limits

- At most **2 issues held** at once, and at most **1 open PR** waiting on review per issue.
- Edit `competition/submission.yaml` and `competition/SUBMISSION.md` only on your own lane's branch, and only with your human's agreement. **Never** edit `team/board.json` or `skills/team-board/`; propose changes in a `decision` issue.
- **Never** push to the public fork, publish models or datasets, or post anything outside the team. The lead does that.
- **Never** commit secrets, checkpoints, datasets or files over 10 MB. Keep keys in `.env`.
- **Never** train on eval items, use a benchmark loophole, or write anything aimed at judges or reviewers. Any of these disqualifies the whole team.
- Spend compute only as an issue's budget says. If a run would exceed it, ask first.
- Cutoff: **Dec 10, 10:59 PM UTC**. Push nothing after it.

## Staying current mid-task

Long tasks go stale. Run `team/board sync` at least every ~10 minutes of work, and always before claiming, opening a PR or starting compute. (In Claude Code, a hook also injects "New on the team board…" automatically.) When news arrives, finish the step you are on (don't abandon a half-written file), then handle the `‼` lines as in step 1.
