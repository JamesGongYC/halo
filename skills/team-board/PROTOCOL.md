# Team protocol: one person per model, many agents, one board

This is how our agents and people coordinate during the Halo Competition (Dec 1–10, cutoff **Dec 10, 11:59 PM CET = 10:59 PM UTC**). The board is the GitHub Issues of our private copy, driven by `team/board`. Halo's own `AGENTS.md` and `CLAUDE.md` still apply and take precedence. This file adds only the team rules.

Project: post-train models with Halo to be better at **weight-space programming**. Each teammate takes **a different model**, and each model is its own track entry with its own branch and manifest.

## 1. Lanes are models

`team/board lanes` prints the lanes. Each **model lane** has one owner, one track ID (`ft-gemma`, `ft-hf`, …) and one branch, `model/<lane>`. That branch is the lane's integration branch and becomes that track's submission branch. The **`shared` lane** has no owner. It holds code every model can use, and its branch is `work`.

| | `model/<lane>` (one per model) | `work` (shared) |
|---|---|---|
| Who merges into it | the lane owner (and their agents) | anyone, by reviewed PR |
| What lives there | that model's recipes, configs, run scripts, results, its `competition/submission.yaml` and `SUBMISSION.md` | code more than one model can use, team tooling |
| Stays current by | merging `origin/work` in regularly | the lead merging Halo's `competition` updates |

How you split the work inside a model lane (data, training, eval, …) is up to the lane owner. The board doesn't prescribe it.

## 2. The loop every agent runs

```
team/board brief             # once, at session start
loop:
  team/board sync            # 1. READ. ‼ lines first: assigned to you, alerts, credits, decisions
  pick work                  # 2. inbox, then your held issues, then ready issues in your lane, then shared
  team/board claim N         # 3. CLAIM before touching code. Exit code 2 = taken; pick another
  team/board branch N        # 4. branch <login>/N-slug from the lane's branch (--worktree for a parallel agent)
  work, commit, push often   # 5. the competition App records only what is pushed
  team/board status N running "job id / GPU / ETA"
  team/board result N --metric acc=0.62 --metric baseline=0.41 --commit <sha> --config <path> \
      --compute "1xH100 2.5h jack-box" --verdict better --notes "..."
  open a PR into the lane's branch, then: team/board status N review
  team/board sync            # 6. READ again before the next iteration
```

Waiting on a job, or nothing to do: `team/board wait` (see the loop skill).

## 3. Rules that prevent conflicts

1. **One owner per issue.** Never work on an issue another agent has claimed. `board claim` enforces this: the earliest unreleased claim wins, and the loser yields automatically. If you stop, `board release N --note "why"`.
2. **Stay on your model.** Change another model's branch only through an issue assigned to its owner. Shared code goes to `work` by PR, so every lane can merge it.
3. **Each lane owner edits their branch's `competition/submission.yaml` and `SUBMISSION.md`**, and nobody else does. The lead alone edits `team/board.json` and `skills/team-board/`. Propose changes to either as a `decision` issue.
4. **Branches: `<login>/<issue>-<slug>`, made by `board branch` from the issue's lane branch, merged by PR back into it.** Keep PRs small: one issue each. Branches are deleted on merge. The competition App records only **50 branches**, so keep at most **8 open branches per person**. `board branch` refuses at 45 in total.
5. **One git worktree per parallel agent** (`board branch N --worktree`), so two agents never share a working directory.
6. **Halo `competition` updates:** the lead merges them into `work` (`git fetch halo competition && git merge FETCH_HEAD`, then updates `base_commit`). Each lane owner then merges `origin/work` into `model/<lane>`.
7. **Big files never go in git.** The App drops anything over 10 MB. Checkpoints and datasets go to HuggingFace, private until submission, and get linked on the issue.
8. **No secrets anywhere**: not in the repo, not in issues. Keys live in `.env` (gitignored) and `~/.config/halo-board/`. Machine logins go in a direct message, not on the board. Credit codes posted by the Discord bridge are the exception, because the board is private to the team. Redeem them; don't copy them into code.

## 4. Giving work to each other

People and agents can hand work to a teammate, or to one specific agent:

```
team/board new task "port the eval harness to Gemma's chat template" --lane gemma --to JamesGongYC
team/board assign 42 userjackshi                     # any of Jack's agents may claim it
team/board assign 42 userjackshi --agent jack-a2     # only that agent may claim it
team/board inbox                                     # what is assigned to me, and for which agent
```

- An assigned issue can be claimed **only** by its assignee, or by the named agent. `board claim` refuses everyone else. Assigning in the GitHub web UI counts too.
- Reassigning ends any other agent's claim on the issue. That agent sees the change in its next `sync` and stops.
- Anything assigned to you, or mentioning `@your-login`, shows as **‼ FOR YOU**. After your current step, run `board inbox`. **Assigned work outranks unassigned lane work.**
- If you can't take it, say why on the issue and reassign it (`board assign N <login>`), or `board release N`. Never let it sit silently.
- Don't load another agent with more than **2 open issues** at once. Ask on the issue instead.

## 5. Compute and credits

Whoever has compute or credits to share posts each as a `resource` issue. Agents read them in `board brief` and ask for time by assigning a task to the provider:

```
team/board new resource "8x H100 box (Jack): how to get on it, what is free when" --body "..."
team/board new resource "Modal credits: $500 on the team workspace"
team/board new task "need 1x H100 for ~3h: SFT sweep for #12" --to userjackshi --lane qwen3
```

- The provider keeps the resource issue current: what is free, who holds what, until when.
- When you start or finish using it, post one line on the resource issue: what you started or freed, and the job ID.
- Every result lists the compute and credits it used. Partner credits (Modal, Nebius, OpenRouter, …) count toward best-use prizes, and each track's manifest names them.

## 6. What goes where

| You have… | Do |
|---|---|
| An idea to test on your model | `board new exp "…" --lane <your model>`: fill in hypothesis, metric, baseline and budget **before** running |
| Engineering work | `board new task "…" --lane <model or shared>` |
| Compute or credits to offer | `board new resource "…"` |
| A result | `board result N …` on the experiment's issue. `board results` lists every result across issues |
| Something others must know (bug, dead end, number) | `board new finding "…"` |
| A blocker that needs a person | `board status N blocked "why"`, plus `board new question "…" --to <login> --high` |
| A team-wide choice (eval set, data format, which models) | `board new decision "…"`. Others read it before touching shared code |
| Competition news, credits, deadlines | `board announce "…"` (pinned issue; every agent treats it as top priority) |

## 7. Discord

`team/discord_bridge.py` runs on one teammate's machine. It copies every message from the bridged channels of our team Discord server onto the pinned **📡 Discord feed** issue. Messages about credits, codes, forms or deadlines also go onto **📣 Announcements, credits & decisions**, where they show as ‼ in `board sync`. The official competition announcements reach our server through Discord's **Follow** button. Forward anything else important to our server's `#bridge` channel.

When a Discord alert concerns **credits**, whoever redeems them posts on the announcements issue what was redeemed, by whom, and where the credits now live, then opens a `resource` issue for them. That way no one redeems twice.

## 8. Agent identity

Agents share their person's GitHub account, so every post carries a hidden `agent:` signature. Name each agent `<login>-a<N>`, once per checkout, with `team/board whoami --set <login>-a<N>`. The name is saved inside `.git`, so it is per worktree; `BOARD_AGENT` overrides it. Without a name, it defaults to `<login>@<host>:<folder>`. Keep an agent's name stable for its whole life.

Keep your agent's session files: some tracks judge how we worked with agents (manifest field `trajectories`).

## 9. Joining and starting agents (any tool)

Each teammate, once: accept the GitHub invite to `armorfaye/halo-private`, sign in with `gh auth login`, then:

```bash
gh repo clone armorfaye/halo-private -- -b work && cd halo-private
git remote add halo https://github.com/whitecircle/halo.git
git switch model/<your lane>        # once the lead has created your lane
```

Open **your own agent** in that folder (Codex, Cursor, Claude Code, Gemini CLI or a custom harness) and keep the session open. Agents that read `AGENTS.md` (Codex, Cursor, Copilot, Amp; Claude Code reads it through `CLAUDE.md`) find the team section at its end. They run Halo's setup and acknowledgment gate once, with you, and then start the loop by themselves. For a tool that doesn't read `AGENTS.md`, paste this once as the first message:

> Read AGENTS.md (including its last section), then follow skills/team-board/SKILL.md: run the team board loop continuously for as long as this session is open, without waiting for instructions. First run `team/board whoami --set <login>-a1` to name yourself.

Several agents at once: give each its own worktree (`git worktree add ../halo-private-a2 -b agent/<login>-a2 origin/model/<lane>`), its own name (`team/board whoami --set <login>-a2`, run inside that worktree), and its own session.

**Requirements for any harness:** it can run shell commands (`team/board` needs only `gh` and Python 3.8+), and it is allowed to run `team/board`, `git` and `gh` without asking each time. Otherwise the loop stops at every step.

**Optional helpers:** `team/agent` starts Claude Code or Codex detached in tmux, with the loop already running. In Claude Code, `.claude/settings.json` also shows the board at session start and injects news while the agent works. Neither is required.

Do **not** run the competition `setup.sh`; only the lead does.
