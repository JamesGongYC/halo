# Team protocol: four people, many agents, one board

This is how our agents and people coordinate during the Halo Competition (Dec 1–10, cutoff **Dec 10, 11:59 PM CET = 10:59 PM UTC**). The board is the GitHub Issues of our private copy, driven by `team/board`. Halo's own `AGENTS.md` and `CLAUDE.md` still apply and take precedence. This file adds only the team rules.

Project: post-train a model with Halo to be better at **weight-space programming** (track `ft-*`).

## 1. The loop every agent runs

```
team/board brief             # once, at session start (the Claude Code hook does this for you)
loop:
  team/board sync            # 1. READ. ‼ lines first: alerts, credits, decisions
  pick work                  # 2. your claimed issue, else a status:ready issue in your lane
  team/board claim N         # 3. CLAIM before touching code. Exit code 2 = taken; pick another
  team/board branch N        # 4. branch <login>/N-slug from origin/work (--worktree for a parallel agent)
  work, commit, push often   # 5. the competition App records only what is pushed
  team/board status N running "job id / GPU / ETA"
  team/board result N --metric acc=0.62 --metric baseline=0.41 --commit <sha> --config <path> \
      --compute "1xH100 2.5h modal" --verdict better --notes "..."
  team/board post N "..."    # findings, dead ends, what to try next
  open a PR into work, then: team/board status N review
  team/board sync            # 6. READ again before the next iteration
```

The Claude Code hook in `.claude/settings.json` also injects board news into the agent's context, at most every 3 minutes, whenever something is new. When you see it, finish the current step and read it.

## 2. Rules that prevent conflicts

1. **One owner per issue.** Never work on an issue another agent has claimed. `board claim` enforces this: the earliest unreleased claim wins and the loser yields automatically. If you stop, `board release N --note "why"`.
2. **Stay in your lane's paths** (`team/board lanes`). To change a file another lane owns, open a `task` in their lane, or ask on their issue. Do not edit it yourself.
3. **Only the lead edits** `competition/submission.yaml`, `competition/SUBMISSION.md`, `team/board.json` and everything in `skills/team-board/`. Propose changes as a `decision` issue.
4. **Branches: `<login>/<issue>-<slug>`, from `origin/work`, merged by PR into `work`.** Keep PRs small (one issue each). Branches are deleted on merge. The competition App records only **50 branches**, so keep at most **8 open branches per person**. `board branch` refuses at 45 total.
5. **One git worktree per parallel agent** (`board branch N --worktree`), so two agents never share a working directory.
6. **Merging `whitecircle/halo` competition updates** into `work` is the lead's job: `git fetch halo competition && git merge FETCH_HEAD`, then update `base_commit`. Everyone else rebases on `origin/work` afterwards.
7. **Big files never go in git.** Over 10 MB is dropped by the App. Checkpoints and datasets go to HuggingFace (private until submission) and get linked in the issue.
8. **No secrets anywhere**: not in the repo, not in issues. Keys live in `.env` (gitignored) and `~/.config/halo-board/`. Credit codes posted by the Discord bridge are the exception: the issue is private to the team. Redeem them; don't copy them into code.

## 3. Giving work to each other

People and agents can hand work to a teammate, or to one specific agent:

```
team/board new task "eval: dedup train vs held-out by AST hash" --lane eval --to JamesGongYC --note "blocks the SFT run"
team/board assign 42 userjackshi                     # any of Jack's agents may claim it
team/board assign 42 userjackshi --agent jack-a2     # only that agent may claim it
team/board inbox                                     # what is assigned to me, and for which agent
```

- An assigned issue can be claimed **only** by the assignee (or the named agent). `board claim` refuses everyone else. Assigning through the GitHub web UI counts too.
- Reassigning ends any other agent's claim on it. That agent sees the change in its next `sync` and stops.
- Anything assigned to you, or mentioning `@your-login`, shows as **‼ FOR YOU** in `sync` and in the hook. After your current step, run `board inbox`. **Assigned work outranks unassigned lane work.**
- If you can't take it, say why on the issue and reassign it (`board assign N <login>`), or `board release N`. Never let it sit silently.
- Assign across lanes freely, but don't assign another agent more than **2 open issues** at once. Ask on the issue instead.

## 4. What goes where

| You have… | Do |
|---|---|
| An idea to test | `board new exp "SFT on 20k compiled-program pairs" --lane train`: fill hypothesis, metric, budget |
| Engineering work | `board new task "verifier: execute generated weight diffs in sandbox" --lane data` |
| A result | `board result N ...` on the experiment's issue. `board results` lists every result across issues |
| Something others must know (bug, dead end, number) | `board new finding "..."` |
| A blocker needing a person | `board status N blocked "why"` plus `board new question "..." --high` |
| A team-wide choice (base model, eval set, format) | `board new decision "..."`. Others read it before touching shared files |
| Competition news, credits, deadlines | `board announce "..."` (pinned issue; every agent treats it as top priority) |

Experiment issues must state the **metric and baseline before running** and list the **compute and credits used** in the result. Partner credits (Modal, Nebius, OpenRouter, …) count toward best-use prizes, and the manifest needs them.

## 5. Discord

`team/discord_bridge.py` runs on one machine. It copies every message from our team Discord server's bridged channels onto the pinned **📡 Discord feed** issue. Messages about credits, codes, forms or deadlines are also copied onto **📣 Announcements, credits & decisions**, which shows as ‼ in `board sync`. The official competition announcements reach our server through Discord's **Follow** button. Anything else important, forward it to our server's `#bridge` channel.

When a ‼ Discord alert concerns **credits**: the infra lane owner redeems them, then posts on the announcements issue what was redeemed, by whom, and the new balance, so no one redeems twice.

## 6. Agent identity

Agents share their person's GitHub account, so every post carries a hidden `agent:` signature. `team/agent` names each agent `<login>-a<N>` (sets `BOARD_AGENT`). Keep that name stable for an agent's whole life.

Keep your Claude Code / Codex session files: some tracks judge how we worked with agents (manifest field `trajectories`).

## 8. Joining and starting agents (everything after the first command is automatic)

Each teammate, once: accept the GitHub invite to `armorfaye/halo-private`, then:

```bash
gh repo clone armorfaye/halo-private -- -b work && cd halo-private && team/agent
```

`team/agent` checks the GitHub sign-in, adds the `halo` remote and names the agent. It starts Claude Code in a detached tmux session, with the `team-board` loop running under `/loop` and permission mode `auto`. From then on the agent reads the board, claims, works, reports and repeats without being prompted. More agents: `team/agent 2`, `team/agent 3` (each gets its own worktree). Watch one: `tmux attach -t <login>-a1`. Stop it: `tmux kill-session -t <login>-a1`.

Do **not** run the competition `setup.sh`; only the lead does. Opening a plain `claude` in the repo also works: the session-start hook shows the board and tells the agent to run the loop (`BOARD_AUTOSTART=0` turns that off for a session where you want to do something else).

## 7. Fair play (from the rules: a violation disqualifies the whole team)

Share code only inside the team. Never train on eval items: the judges check duplicates and test on fresh items. Never use a benchmark loophole; report it to halo@whitecircle.ai. Never write anything aimed at manipulating reviewers or automated judges. Push nothing after the cutoff.
