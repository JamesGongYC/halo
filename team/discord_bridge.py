#!/usr/bin/env python3
"""Discord → GitHub board bridge.

Polls the text channels a bot can read in YOUR team Discord server and, for every
new message:
  * posts it on the pinned "📡 Discord feed" issue,
  * if it mentions credits / codes / redeeming / deadlines, also posts it on the
    pinned "📣 Announcements, credits & decisions" issue (which every agent treats as
    top priority) and prints an ALERT line,
  * prints one line to stdout, so a watching Claude session (Monitor) is notified.

Messages from the official competition server reach your team server through
Discord's "Follow" on announcement channels (they arrive as webhook posts, which
this bridge reads) or by teammates forwarding them.

The bot token is read from $DISCORD_BOT_TOKEN or ~/.config/halo-board/discord.env
(DISCORD_BOT_TOKEN=...). Never put it in the repository.

  python3 team/discord_bridge.py --list               # show servers/channels the bot sees
  python3 team/discord_bridge.py --once               # one poll, then exit
  python3 team/discord_bridge.py                      # poll forever (every 60 s)
  python3 team/discord_bridge.py --channels 123,456   # only these channel IDs
"""
# ruff: noqa: T201  -- stdout is the bridge's output: a watching session gets one event per printed line.

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

API = "https://discord.com/api/v10"
CONF_DIR = pathlib.Path.home() / ".config" / "halo-board"
STATE = CONF_DIR / "discord_state.json"
HERE = pathlib.Path(__file__).resolve().parent
ALERT_RE = re.compile(
    r"\bcredits?\b|\bredeem|\bcoupons?\b|\bvouchers?\b|\b(promo|redeem|coupon|voucher|access|invite|credit)[ -]?codes?\b|"
    r"\bclaim|\bapi[ -]?keys?\b|\bgpu[ -]?hours\b|\$\s?\d|\bdeadlines?\b|\bcutoff\b|\bextended\b|\bextension\b|"
    r"\b(google |typeform |tally )?forms?\b|\bsign[ -]?up\b|\bexpir|\bquota\b|\brules? (change|update)|@everyone|@here",
    re.I,
)
TEXT_TYPES = {0, 5, 10, 11, 12}  # text, announcement, threads


def token():
    t = os.environ.get("DISCORD_BOT_TOKEN")
    env = CONF_DIR / "discord.env"
    if not t and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("DISCORD_BOT_TOKEN="):
                t = line.split("=", 1)[1].strip().strip('"')
    if not t:
        sys.exit(f"discord_bridge: no token. Put DISCORD_BOT_TOKEN=... in {env} (chmod 600).")
    return t


def dget(path, tok):
    req = urllib.request.Request(
        API + path,
        headers={
            "Authorization": "Bot " + tok,
            "User-Agent": "DiscordBot (https://discord.com/developers, 1.0)",
        },
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = float(json.loads(e.read().decode() or "{}").get("retry_after", 2))
                time.sleep(wait + 0.5)
                continue
            if e.code in (401, 403, 404):
                raise
            time.sleep(2 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("Discord API unreachable for " + path)


def board_cfg():
    p = HERE / "board.json"
    return json.loads(p.read_text()) if p.exists() else {}


def gh_comment(repo, num, body):
    subprocess.run(
        ["gh", "api", f"repos/{repo}/issues/{num}/comments", "-X", "POST", "--input", "-"],
        input=json.dumps({"body": body}),
        capture_output=True,
        text=True,
        check=True,
    )


def readable_channels(tok, only):
    chans = []
    for g in dget("/users/@me/guilds", tok):
        for c in dget("/guilds/{}/channels".format(g["id"]), tok):
            if c.get("type") in TEXT_TYPES and (not only or c["id"] in only):
                chans.append({"guild": g["name"], "id": c["id"], "name": c["name"], "last": c.get("last_message_id")})
        try:
            for t in dget("/guilds/{}/threads/active".format(g["id"]), tok).get("threads", []):
                if not only or t["id"] in only or t.get("parent_id") in only:
                    chans.append(
                        {"guild": g["name"], "id": t["id"], "name": t["name"], "last": t.get("last_message_id")}
                    )
        except urllib.error.HTTPError:
            pass
    return chans


def render(m):
    parts = [m.get("content") or ""]
    for e in m.get("embeds", []):
        parts += [e.get("title") or "", e.get("description") or "", e.get("url") or ""]
        parts += ["{}: {}".format(f.get("name"), f.get("value")) for f in e.get("fields", [])]
    ref = (m.get("message_snapshots") or [{}])[0].get("message") or {}
    if ref.get("content"):  # a forwarded message
        parts.append("[forwarded] " + ref["content"])
    parts += [a.get("url", "") for a in m.get("attachments", [])]
    return "\n".join(p for p in parts if p).strip()


def poll(tok, only, st, cfg, quiet_first):
    repo, pinned = cfg.get("repo"), cfg.get("pinned", {})
    for ch in readable_channels(tok, only):
        last = st.get(ch["id"])
        if last is None:  # first sight of a channel: start from now, don't replay history
            st[ch["id"]] = ch["last"] or "0"
            if not quiet_first:
                print("watching #{} in {}".format(ch["name"], ch["guild"]), flush=True)
            continue
        if ch["last"] and int(ch["last"]) <= int(last):
            continue
        try:
            msgs = dget("/channels/{}/messages?after={}&limit=100".format(ch["id"], last), tok)
        except urllib.error.HTTPError as e:
            print(
                "cannot read #{} ({}); give the bot Read Message History there".format(ch["name"], e.code), flush=True
            )
            continue
        for m in sorted(msgs, key=lambda x: int(x["id"])):
            text = render(m)
            if not text:
                continue
            author = (m.get("author") or {}).get("global_name") or (m.get("author") or {}).get("username", "?")
            link = "https://discord.com/channels/{}/{}/{}".format(m.get("guild_id", "@me"), ch["id"], m["id"])
            alert = bool(ALERT_RE.search(text))
            print(
                "{} [{}/#{}] {}: {}".format(
                    "ALERT" if alert else "MSG", ch["guild"], ch["name"], author, re.sub(r"\s+", " ", text)[:400]
                ),
                flush=True,
            )
            if repo:
                body = "**#{}** · {} · [{}]({})\n\n{}\n\n<!-- agent:discord-bridge -->".format(
                    ch["name"],
                    author,
                    m["timestamp"][:16].replace("T", " ") + " UTC",
                    link,
                    "\n".join("> " + line for line in text.splitlines()),
                )
                try:
                    if pinned.get("discord"):
                        gh_comment(repo, pinned["discord"], body)
                    if alert and pinned.get("announce"):
                        gh_comment(
                            repo,
                            pinned["announce"],
                            "🚨 **Discord alert** — act on it if it concerns credits or deadlines.\n\n" + body,
                        )
                except subprocess.CalledProcessError as e:
                    print("could not post to GitHub: {}".format((e.stderr or "")[:200]), flush=True)
            st[ch["id"]] = m["id"]
        STATE.write_text(json.dumps(st))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--channels", default="", help="comma-separated channel IDs (default: all readable)")
    a = ap.parse_args()
    tok = token()
    CONF_DIR.mkdir(parents=True, exist_ok=True)
    only = {c.strip() for c in a.channels.split(",") if c.strip()}
    if a.list:
        for c in readable_channels(tok, only):
            print("{}  {:<24} #{}".format(c["id"], c["guild"][:24], c["name"]))
        return
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    cfg = board_cfg()
    if not cfg.get("repo"):
        print("note: team/board.json has no repo yet; messages print here but are not posted to GitHub", flush=True)
    first = True
    while True:
        try:
            poll(tok, only, st, cfg, quiet_first=False)
            STATE.write_text(json.dumps(st))
        except urllib.error.HTTPError as e:
            if e.code == 401:
                sys.exit(
                    "discord_bridge: token rejected (401). Reset it in the Developer Portal and update discord.env."
                )
            print(f"discord error {e.code}; retrying", flush=True)
        except Exception as e:
            print(f"bridge error: {str(e)[:200]}; retrying", flush=True)
        if first:
            print(f"bridge up — polling every {a.interval}s", flush=True)
            first = False
        if a.once:
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
