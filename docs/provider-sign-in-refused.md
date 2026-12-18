# When a provider sign-in is refused

Otari knows an account by the provider that signs it in and by that provider's own id for the person. It never knows an account by an email address, so a sign-in through Google or GitHub reaches an account only where that provider is already how the account signs in. Otherwise it is refused.

This page is for a person reading that refusal, and for the deployment operator they may ask about it.

## What the refusal says, and who resolves it

Every refusal names the provider it refused and then gives advice that depends on what the account does sign in with. There are three, and a person resolves the first two themselves.

| What the refusal says | What it means | Who resolves it |
|---|---|---|
| "Sign in with its password, or reset the password if you have forgotten it or never confirmed the address." | A password is the account's way in, and an address a provider asserts is not one | the person |
| "Sign in with the provider that account uses." | The account signs in through a different provider | the person |
| "Sign in with a passkey if the account holds one, or ask whoever administers this deployment to restore it." | Nothing Otari read when it refused names a way in | see below |

The advice is chosen from the account itself, so the message a person reads already tells them which of the three cases they are in. Each refusal also writes a log line naming the account and the provider, which is how a deployment operator confirms which account a report is about.

## The third case

Try the passkey first. Otari does not read passkeys when it refuses, so a person who registered one still signs in with it and the refusal cannot tell them so.

**If there is no passkey, the account has no way in and no repair yet.** Say so plainly rather than attempting one. A deployment operator can issue a password link for some accounts (`POST /api/v1/admin/users/{user_id}/password-link`), and it refuses exactly this shape today; the release that repairs that refusal is what gives this case its remedy.

Two things are worth knowing while it is unrepaired. The account spends nothing and reaches nothing until somebody signs in to it, so there is no hurry beyond the person's own. And its API keys keep working, so anything already automated against it is unaffected.

If you run Otari yourself and you find an account in this state, report it. The shape was measured as absent on the deployments we can see, so a real one is worth knowing about.

## Two cases this page is not about

An account whose provider the deployment no longer offers is locked deliberately. Turning that provider back on restores it.

A person whose provider account was replaced, so the provider now calls them something else, gets a different refusal naming the account they already hold. Nothing removes a link yet, so there is no repair for that here either.
