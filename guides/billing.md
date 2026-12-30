---
description: How your organization's balance is funded and spent, and what keeps it from running out.
---

# Billing

Your organization's balance pays for requests served with otari.ai's own
provider keys and for otari.ai's hosted tools. Requests that use your own
provider keys are billed by that provider instead.

Only owners and admins see billing: open the account menu in the bottom-left corner, choose
**Settings**, then **Organization** → **Billing**.

## The balance

Each request is charged to the balance when it finishes. While it runs, its
expected cost is held, so the Billing page shows what is **Available**: the
balance minus what running requests hold.

When nothing is available, new requests paid from the balance are refused until funds arrive. Requests on your own provider keys are not affected.
Requests already running finish, so the balance can end slightly below zero.

A refused request answers `402` with the code `insufficient_funds` and a link to
the Billing page, in the message, in a `billing_url` field and in the
`Otari-Billing-Url` header. Owners and admins also see a banner across the
dashboard, and a refused Playground message offers **Add funds** in place.

The banner stays away from a [plan](#subscription-plans) subscriber while the
plan pays for their requests. When the plan is used up or its renewal is unpaid,
and pay as you go is off, the banner and the Playground say so and link to the
Billing page to turn on pay as you go or update the card.

## Your free first turn

The organization created when you sign up gets one free first turn if it has no
funds, no plan, no auto top-up and no provider key of its own, so its first
call works before anything is paid. A turn is:

- **One request.** Otari answers it on `gpt-oss-120b` in place of the otari.ai
  model the request named, with at most 32,768 characters in and 20,000 tokens
  out. The input limit counts the system prompt and tool definitions, and a
  longer request is refused. It covers text only, with one completion per
  request. A request that asks for tools Otari or the provider would run, that
  refers to content stored at the provider, or that names a routing policy is
  not served free. Tools your own code runs are fine.
- **Up to 2 follow-ups.** A follow-up is a request that sends back a tool's
  result, as a coding tool does after running a tool the model asked for. It
  is served on the same terms when it arrives within 5 minutes of the first
  request being answered.

Follow-ups go one at a time: a follow-up sent while another request of the turn
is still running waits for it for a few seconds, then is refused. Everything in
the turn, however many requests it holds, shares one $0.50 ceiling, and a
request the turn cannot fit under it is refused. A request that fails before
producing anything gives its place back, up to 3 times per turn.

An answer served free carries an `Otari-Sponsored: true` response header, and
no other answer does. Nothing is charged to the balance, though Transactions
shows a "Free first request" row marked "Free". Each person gets one free turn,
and creating another organization does not give you a second.

When the turn is used, the next request answers `402` with the code
`insufficient_funds`, like any request the balance cannot pay. A follow-up that
arrives after the turn's follow-ups, 5 minutes or $0.50 are used up opens with:

> Your free first turn is used. It covers one request on openai/gpt-oss-120b,
> and up to 2 follow-ups carrying a tool's result within 5 minutes of it.

The message then says the funds are insufficient and links to the Billing page,
as in [The balance](#the-balance). Any other refused request gets the plain
message. [Add funds](#three-ways-to-add-funds) or
start a plan to keep going.

## Three ways to add funds

| | Charges | Controlled by |
| --- | --- | --- |
| **One-off top-up** | Once, for $5 to $10,000 | Any owner or admin |
| **Auto top-up** | When the balance falls below a threshold | The cardholder who set it up |
| **Recurring top-up** | Every day, every week, or on a day of the month | The cardholder |

Payment happens on Stripe. Each charge adds a 4.5% service fee and VAT based on
the billing address; only the amount itself goes to the balance. **Add funds**
shows the amount, the fee and the total before you continue to Stripe. The person who
paid gets the receipt by email, and each deposit is listed under
**Transactions**.

## Redeeming a voucher

A voucher is a code from otari.ai that adds credit to the balance. Any owner or
admin can redeem one under **Redeem a voucher** on the Billing page; the credit
goes to the organization the dashboard is showing.

- Each person can redeem a voucher once. Another owner or admin of the same
  organization can redeem it too.
- A voucher expires, may have a total redemption limit, and works only in the
  region it was issued for.
- Voucher credit is spent before paid funds and does not expire once redeemed.

Credits, including vouchers, are listed under
**Transactions** without a receipt.

## Auto top-up

An auto top-up refills the balance automatically. You set:

- **Threshold**: when the balance drops below it, a top-up is charged.
- **Amount**: what each top-up adds. It must be at least the threshold.
- **Monthly limit**: the most the card is charged per calendar month (UTC),
  fee and VAT included. Once reached, no more top-ups until the 1st; requests
  keep running on what is left.

Top-ups are at least one minute apart.

Whoever sets up the auto top-up saves their own card on Stripe and becomes the
**cardholder**. Only they can change the card or the amounts. Any other owner
or admin can turn it off and set up their own. If the cardholder stops being an
owner or admin, the auto top-up turns off.

### When it pauses

An auto top-up pauses, and says why on the Billing page and by email, when:

- the card is declined three times in a row, for example because it expired;
- the card is removed on Stripe;
- Stripe cannot prepare the charge, usually because the billing address is
  incomplete;
- the cardholder's bank asks to confirm a charge and it is not confirmed within
  three days.

The cardholder resumes it by changing the card, or by opening
**Manage auto top-up** and saving it again. Meanwhile, any owner or admin can
add a one-off top-up.

## Being told before requests stop

otari.ai emails every owner and admin when something needs attention. Each
alert is sent once while its condition lasts, its subject starts with the
organization's name, and an all-clear follows when it ends. To include an
on-call inbox or shared alias, invite it to the organization as an admin.

| Alert | Sent when |
| --- | --- |
| **Requests are being refused** | The balance is used up. At most once an hour. All-clear: **Requests are being served again**. |
| **Monthly limit reached** | An auto top-up would pass the monthly limit. |
| **Auto top-up declined** | The first decline in a row. Sent to the cardholder only, with the reason when the bank gives one; the Billing page shows the failed attempt until a charge goes through. |
| **Auto top-up paused** | One of the pause reasons above. |
| **Waiting on the bank** | The cardholder's bank asked for confirmation. The cardholder gets a separate email with the link. |
| **Last auto top-up this month**, **One auto top-up left**, **On pace to reach the limit** | The monthly limit is getting close. At most once a month each. |
| **Auto top-up turned off** | Someone other than the cardholder turned it off, or the cardholder no longer manages the organization. |

Each email's button, such as **Add funds** or **Change the card**, opens the
fix on the Billing page, switching to the right organization if needed. Only
the cardholder's emails offer changes to the auto top-up; everyone else's offer
**Add funds**.

## Subscription plans

Otari Go ($10 a month) and Otari Pro ($40 a month) are early-access plans. A plan includes a monthly usage allowance for the open-weight models otari.ai serves ($30 on Go, $120 on Pro), plus monthly allowances of web searches, web fetches and code runs. Every model counts as open-weight except the closed ones: Claude, GPT and o-series (but not gpt-oss), Gemini (but not Gemma) and Grok, whichever provider serves them, and any model served by Anthropic, OpenAI, Gemini, Vertex AI or xAI directly. The deployment's `closed_model_*` settings ([Configuration](https://docs.otari.ai/self-hosting/configuration)) set these lists, which decide coverage on their own: a model's `open_weights` capability in the catalog does not. Plans are by invitation. On the **Billing** page an owner or admin sees both plans and can press **Request access**; invites go out in the order requests arrive, and pay as you go keeps working meanwhile. Once an invite is sent to your verified address, that plan shows **Subscribe** and needs no code; an invitation code can also be entered under **Have an invite code?**. Payment happens on Stripe.

A plan is personal. It covers only requests made with the subscriber's own API keys. Requests from other members, and requests to closed models such as Claude, GPT and Gemini, are paid from the balance as usual.

**Usage.** The Billing page shows what is left of this month's allowance. The subscriber is emailed at 80% and again when it is used up. Usage resets on the date the plan renews each month, and unused usage does not carry over. Up to 3 requests (Go) or 10 (Pro) that the plan covers can run at once; a request over that waits briefly, then gets a 429.

**When the allowance runs out.** Requests the plan covered stop until it renews, and the error says why. To keep going, turn on **Pay as you go** on the Billing page, and further requests are paid from the balance at standard prices plus the top-up fee, or upgrade. [Budgets](budgets.md) count every request at list price, including usage the plan covers. Only the subscriber or the organization's owner can turn it on. API keys the subscriber made before subscribing were already paid from the balance, so they go back to it once the allowance runs out, even with pay as you go off; the used-up email says so.

**Changing or cancelling.** An upgrade to Otari Pro starts a new month at once with Pro's allowance minus what Go's month already used (usage and tool calls), charged at Pro's price minus a credit for the unused days of Go. The upgrade dialog shows the amount charged today before you confirm. A downgrade takes effect at the next renewal. A cancelled plan stays active until the end of the paid month and is not refunded. Only the subscriber or the owner can change or cancel the plan.

**Payments and leaving.** If a renewal payment fails, the plan covers nothing until Stripe collects it; pay as you go keeps requests going meanwhile. If the subscriber leaves the organization, the plan ends with its paid month and they are emailed.

## Budgets are a different control

The balance limits what the organization can pay for. [Budgets](budgets.md)
limit what a workspace, a member or a provider spends over a period. A request has to fit
both.
