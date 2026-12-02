---
name: claim-credits
description: >-
  Claim one Halo Competition participant's partner credits (White Circle,
  HuggingFace, Modal, Meta, Mistral, Baseten, Nebius, NVIDIA) with a browser,
  while the human handles sign-ins, security checks and cards. Use when a
  teammate asks to claim, redeem or check their competition credits.
---

# Halo Competition: claim all partner credits

Instructions for a Claude agent with computer use and a browser, working on behalf of one accepted Halo participant. The human handles sign-ins, security checks and card details. The agent does everything else.

Guide this is based on: https://whitecircle.notion.site/Credits-426c3dbe9790812b8c90e68c7f968853

**Team note:** credits are per person, so each of us claims our own. Your agent does this with you, outside the board loop: it touches no repo files and no lane. When done, post one line on this announcements issue (#3) saying what you claimed and what's still pending, so we know the team's total. Jack has done all of this already (Modal, Meta, Mistral, Baseten, HF, White Circle).

---

## Ground rules for the agent

- **Never** type passwords, card numbers or one-time codes, and never complete a Cloudflare or other "verify you are human" check. When a page needs one, stop and ask the human to do it in the browser, then continue.
- Decline optional cookies on every cookie banner.
- Use the email the participant registered with on Luma (the address their Halo acceptance email went to) on every claim form. Every partner matches credits on that email.
- The links in the participant's acceptance email are personal. Never paste the code page link, its key, or any promo code into chat or into a file meant for others.
- Batch the sign-ins. Open every site that needs one in its own tab first, then ask the human to sign in on all of them at once.
- After every form, confirm the page shows **"Your response has been submitted."** before moving on.

---

## Step 0: find the emails

Search the participant's mailbox, including Spam/Junk, for mail received since Nov 28:

| Look for | From | What it contains |
|---|---|---|
| "You're in: the Halo Competition starts Dec 1" | competition@email.whitecircle.ai | **Claim your credits** button: personal code page |
| "You've received $150 in Hugging Face credits" | website@huggingface.co | Coupon link `huggingface.co/coupons/claim/...` |

The acceptance email gives **3 days** to join Discord and claim credits, or the spot may go to the waitlist. Do this first.

---

## Step 1: White Circle code page ($500 White Circle, plus OpenAI, OpenRouter, Firecrawl, Lovable, Tavily)

1. Open the **Claim your credits** link from the acceptance email.
2. Click **Unlock codes**. A Cloudflare check appears: ask the human to tick it, then click **Unlock codes** again.
3. **White Circle ($500):** open the White Circle promo link shown on the page (`us.whitecircle.com/promo?code=...`).
   - Human signs in (Continue with Google with the Luma email works).
   - Onboarding asks for a project name: enter `halo`, leave the invite fields empty, click **Set up**.
   - Success screen: **"Promo credits applied"**.
4. **Other codes on the page** (OpenAI $100 incl. Codex, OpenRouter $15, Firecrawl 10,000 credits, Lovable 100 credits, Tavily 50,000 credits): follow each partner's activation guide linked on the page. Ask the human which of these they want before redeeming them.

## Step 2: HuggingFace (150 credits)

1. Human signs in at huggingface.co.
2. Open the coupon link from the email while signed in.
3. Only if the participant had **no** HF account before Halo: fill the HuggingFace credit claim form linked from https://whitecircle.notion.site/HuggingFace-426c3dbe979081f3ab02f5dd8e1048cc

## Step 3: the four claim forms (Modal, Meta, Mistral, Baseten)

First open these four sites in separate tabs and have the human sign in on all of them:
`https://modal.com/apps` · `https://dev.meta.ai/dashboard` · `https://admin.mistral.ai/organization` · `https://app.baseten.co`

Then collect the values:

| Partner | Value to read | Where |
|---|---|---|
| Modal | Workspace name | Top-left of modal.com/apps, or the URL `modal.com/apps/<workspace>/main` (case-sensitive) |
| Modal | Account email | modal.com/settings → Profile |
| Meta | Team ID | `team_id=` in the URL after dev.meta.ai/dashboard redirects |
| Mistral | Organization ID | admin.mistral.ai/organization, the "Organization ID" field (a UUID) |
| Baseten | (none) | Just confirm a workspace exists |

Then fill each form:

| Partner | Amount | Form | Fields |
|---|---|---|---|
| Modal | $200 | https://whitecircle.notion.site/429c3dbe979080b58b71c904783f79db | Luma email; Modal email if different; **workspace name**; "followed steps" = Yes |
| Meta | $100 | https://whitecircle.notion.site/4e8c3dbe9790826e9c3901aba9252b83 | Luma email; **team_id**; Yes. Deadline Dec 9, 3pm PST |
| Mistral | $100 + 2 months Pro | https://whitecircle.notion.site/cb2c3dbe979082e380df01a7cd5f6bec | Luma email; **organization ID**; Yes |
| Baseten | $200 | https://whitecircle.notion.site/758c3dbe97908249b910019c69289f3a | Luma email; Yes |

**Modal workspace for our team:** Modal credits go to the workspace named on the form, not to the person. To pool them, use the team workspace **`jackshi`**. Ask Jack to invite you to it on Modal first; until you're a member you can't run anything there. If the human prefers their own workspace, use theirs.

**Notion form gotchas:**
- After clicking "Yes", zoom in to check the radio button is filled. A click sometimes only focuses it; click the circle again if needed.
- Verify field values before submitting (read the inputs back).
- The form page may write to the clipboard during clicks. Tell the human to check the clipboard before pasting anything.

## Step 4: cards (human only)

Each form's "I followed all the required steps" includes adding a payment method. **Before submitting, ask the human whether to submit now and add cards later, or add cards first.** Either way, the cards have to go on before the credits can be used:

| Partner | Where | Why it matters |
|---|---|---|
| Modal | Settings → Usage & Billing | GPUs won't start without a card, even with credits |
| Meta | dev.meta.ai → Billing | API calls stay blocked until billing is verified. About $20 temporary hold |
| Mistral | admin.mistral.ai → Billing | Add before redeeming the gift code Mistral emails |
| Baseten | Organization settings → Billing | Models shut down if credits run out with no card |

## Step 5: still to come

- **Nebius Token Factory ($150):** follow the process at https://whitecircle.notion.site/Nebius-Token-Factory-426c3dbe9790814a806ae1468d9d5cc7
- **NVIDIA Brev ($100):** code expected Thursday Dec 3. Watch #announcements-credits on Discord and https://whitecircle.notion.site/NVIDIA-429c3dbe97908012acd8edf4a509909f
- Partners with claim forms issue credits in batches (Modal said probably Dec 3). Each one posts in #announcements-credits and sends an email.

## Report back

Finish with a table for the human: each partner, claimed / submitted / pending, what's still needed from them (card, sign-in, waiting on batch), and any errors. Then, with the human's OK, post a one-line summary on the announcements issue: `team/board announce "credits: <login> claimed … ; pending …"` (no codes or links). Problems with codes go to **#support-credits** on Discord. Partner-specific issues go to that partner's #support-<partner> channel.
