# team/: how we coordinate

Read `PROTOCOL.md` first. That file is the rulebook for people and agents.

| File | What it is |
|---|---|
| `board` | CLI over GitHub Issues: `sync`, `brief`, `claim`, `branch`, `status`, `result`, `post`, `new`, `announce`, `lanes` |
| `board.json` | which repo, which lanes and owners, which issues are pinned (lead edits only) |
| `discord_bridge.py` | copies our team Discord server's messages onto the board; runs on one machine |
| `../.claude/settings.json` | Claude Code hooks: board brief at session start, board news during work |

## Joining (each teammate, once)

```bash
gh auth login                                  # needs repo scope; `gh auth refresh -s project` for the kanban
git clone -b work https://github.com/armorfaye/halo-private
cd halo-private
git remote add halo https://github.com/whitecircle/halo.git
export BOARD_AGENT=<yourname>-a1               # one name per agent; put it in the agent's shell
team/board brief
```

Do **not** run the competition `setup.sh`; only the lead does. Committing to the private copy is what makes you count as a team member.

## Several agents on one machine

```bash
team/board claim 42 && team/board branch 42 --worktree      # creates ../halo-private-42 on its own branch
cd ../halo-private-42 && BOARD_AGENT=jack-a2 claude
```

## Lanes (edit with `team/board setup --lane name=login`)

| Lane | Owner | Paths | About |
|---|---|---|---|
| infra | armorfaye (lead) | `competition/`, `team/`, `wsp/infra/` | compute & credits, manifest, writeup, Discord bridge |
| data | userjackshi | `wsp/data/` | task generators, verifiers that execute produced weights, train sets |
| train | JamesGongYC | `wsp/train/`, `examples/wsp/` | Halo SFT / GRPO recipes, reward functions, runs |
| eval | open | `wsp/eval/` | held-out benchmark, baselines, train/eval dedup |
