# Sign-in and accounts

This page sets up the ways people sign in to a gateway's dashboard, and explains
accounts, sessions, signup and the deployment-wide account controls. Password
sign-in needs no setup; passkeys and Google or GitHub sign-in do.

## Set up passkeys

1. Set `public_base_url`, which sets the origin and relying-party ID.
2. Only when passkeys must be bound to a parent domain, set `webauthn_rp_id`.
3. Where an edge serves the dashboard on a different host from the gateway, set
   `webauthn_rp_id` to the dashboard's host or a parent of it, and list the
   dashboard origin (and the gateway's, if passkeys are used there too) in
   `webauthn_allowed_origins`. The ID is not derived from `ui_base_url`, so
   without this the ceremony fails in the browser and nothing is logged
   ([#1134](https://github.com/mozilla-ai/otari/issues/1134)).

## Set up OAuth sign-in

1. Set `public_base_url`.
2. Register this redirect URI with the provider:

   ```text
   {public_base_url}/auth/{provider}/callback
   ```

   The gateway answers that path and redirects the browser into the dashboard.
3. Set the provider's client ID and secret (`google_client_id` and
   `google_client_secret`, or `github_client_id` and `github_client_secret`).
4. Where an edge serves the dashboard elsewhere, also set `ui_base_url`; see
   [The interface address](configuration.md#the-interface-address).

## How it works

### Users and identities

Otari keeps identities for dashboard sign-in and user records for request
attribution and per-user budgets. Deleting or deactivating a user blocks future
access but keeps historical usage.

**Account settings** (account menu, then **Settings**, then **Account** →
**Account settings**) holds your **Appearance** (light or dark) and the name you
are known by in the account menu, the organization's member list and the user
column of Sessions. Someone invited has
no name until they set one; with no name, you are shown by your sign-in address.

Signing in can also add you to an organization that has proven your email
domain; see [Email-domain auto-join](https://docs.otari.ai/guides/organize/members#email-domain-auto-join).

### Deleting your account

**Account settings** ends with **Delete account** (`DELETE /api/v1/auth/account`).
You confirm it by typing your sign-in address, and your password if you have
one. It cannot be undone.

What identifies you is deleted: your sign-in identity, sessions, passkeys and
linked Google or GitHub accounts, your Playground conversations, your agent
traces and telemetry, your files (their bytes go with the next files sweep),
your keys, and the end users your service keys named.

What the deployment still has to count is kept, under a new id that nothing
links back to you: your usage rows stay in their organizations' totals with
their tokens and cost, and lose their request tags, session labels and end-user
identifier. An organization nobody else is active in is renamed **Deleted
organization**, its keys are revoked, and the credentials it stored are removed:
provider and web search keys, MCP server tokens, guardrail secrets and its
single sign-on connection. Its usage and the rest of its configuration stay
attached to it.
In an organization other people use, you lose only your membership.
Invitations to your address are withdrawn in every organization.
Vector stores you created are not deleted, since their chunks are in a
workspace's vector database, which deleting an account never reaches. Your
private stores stay private, reached by no key, until one of the workspace's
owners or admins deletes them, which removes their chunks, or forgets them,
which removes Otari's records and can leave the chunks. If nobody else is active
in the organization, nobody is left to do either, and the chunks stay until
someone removes them in the vector database directly: delete your stores before
your account if you want them gone (see
[Vector stores](https://docs.otari.ai/reference/gateway/vector-stores#who-reaches-a-store)).

Deletion is refused while you are the last active owner of an organization
other people are active in; make one of them an owner first. The bootstrap
operator cannot delete its own account. If concurrent membership changes
prevent deletion from finishing, try again.

The `erased_account` table keeps each deleted account's old id and when it was
deleted, and nothing else, so an operator restoring a backup taken before a
deletion knows which accounts to delete again.

### Dashboard sessions and identity

The first operator signs in with the master key, which Otari exchanges for an
opaque, HttpOnly session cookie. The setup link a first run prints carries a
generated master key and asks only for the email and password. Once the
operator sets an email and password, the dashboard signs in with those; the master key stays an API credential and
recovery path.

The email and password form appears whenever any active identity has a
password, even before the operator claims the deployment. Until then, the
master-key box is shown beside it.

A link to a dashboard page opened while signed out shows the sign-in screen
first, then that page.

Sessions expire after `dashboard_session_ttl_hours` and can be revoked.
Password changes, master-key rotation, sign-out and identity deactivation
revoke the relevant sessions. A request with a session that no longer
authenticates gets 401 "Your dashboard session has ended. Sign in again."

A session authorizes the management API only. Inference paths such as
`/api/v1/chat/completions` take an API key or the master key, never a cookie: a
keyless request falls to the deployment's default workspace, so a cookie there
would let any member of any organization spend that workspace's provider
credential.

The Playground is the exception, through its own endpoint,
`POST /api/v1/playground/chat/completions`:

- It bills the signed-in person, in a workspace they are proven to belong to.
- A viewer of the organization or workspace is refused (`403`), for completions
  and Playground file uploads alike.
- No credential is minted for or held in the browser.
- The usage row has no `api_key_id` and its own endpoint label, so in-product
  traffic stays separate from integrations.

### Passkeys

Passkeys are optional and add to password sign-in; a passkey never creates an
account. Each passkey is bound to a relying-party ID (a domain), taken from
`public_base_url` unless `webauthn_rp_id` sets one. Changing the relying-party
ID makes existing passkeys unusable; the dashboard keeps listing them so their
owner can remove them.

`passkeys_enabled` (`OTARI_PASSKEYS_ENABLED`, default `true`) is the only way
to turn passkeys off while keeping `public_base_url`, which OAuth redirects and
mail links need. With it `false`:

- the passkey routes are not mounted (they answer 404, not 503)
- no `passkey` sign-in method is published, and the dashboard hides its
  passkeys page
- the `webauthn_*` settings are not checked at startup
- registered passkeys stay in the database and work again if it is turned back
  on

### OAuth sign-in (Google and GitHub)

#### How provider accounts are linked

Otari links each provider account to one Otari account by the provider's ID for
the person, not by address:

- A second provider is refused rather than linked. A different sign-in method is
  a different account, and because one address belongs to one account, that
  second account needs a second address.
- An account a provider signs in is refused a password:
  `PUT /api/v1/auth/password` answers `409`. An account that holds both already
  can still change the password it has.
- A linked sign-in keeps working after the address changes at the provider.
- A second account at the same provider is refused, even with the same address.
- There is no way to remove a link yet, so a person whose provider account was
  replaced cannot sign in. The refusal names the account they already hold
  rather than admitting the new identity.

**First sign-in.** An address is not a way in, so a first sign-in reaches an
existing account only where this provider is already how that account signs in.
That is an account nobody has claimed, meaning one that holds no password and no
verified address, as an invitee's does until they claim it, or an account that names
this provider and holds no password, which is how a sign-in made before Otari
stored the provider's ID left one. Any other account is refused, and the person
is told which way that is, so most refusals need nobody else. See
[When a provider sign-in is refused](provider-sign-in-refused.md) for the three
it gives and the one case that has no repair yet.

Where no account holds the address, `open_signup` decides, as for
[signup](#signup):

- Disabled: the sign-in is refused. So is one on an account an organization
  invited whose address nobody has verified, unless it is still an active
  member or has an invitation it can accept.
- Enabled: Otari creates an account with its own organization and workspace,
  with no verification email, since the provider verified the address.

**Refusals and errors.**

- A first sign-in is refused if the provider did not verify the address.
- Any sign-in is refused if the provider says the address is unverified, or if
  the account is deactivated.
- A provider that shares no address is refused with a message saying so.
- A provider that fails, cannot be reached, or refuses this deployment's client
  credentials gets 502. Only a code the provider calls invalid, expired or
  spent gets 400.

**What a first sign-in records.** On an address nobody has verified, or one an
organization supplied (see [Invitations](https://docs.otari.ai/guides/organize/members#invitations)), the first
sign-in marks it verified. On an unverified address it also replaces the signup
display name with the provider's, and renames the organization signup created
after it, unless someone else belongs to it. It removes no password, because an
account that holds one is not an account it can reach, but it does clear any
pending verification or reset link, end the sessions and delete the passkeys,
since none of those was set up by somebody the provider has now vouched for.

Later linked sign-ins leave the password and verification alone, unless the
address has since lost its proof (an operator's
[password link](#deployment-wide-account-administration) passed on rather than
mailed does that). Then the sign-in proves the address again and removes what
was set up before it: the password, any verification or reset link, the stored
IP agreement, and **every** session, passkey and personal access token the
account holds, whatever opened them. The callback response flags that (`password_removed`), and the dashboard
warns the person before they continue.

**Terms.** With `terms_url` set, a sign-in that creates an account, or is the
first way in to one an organization still wants, needs the person to accept
the terms. The dashboard shows a notice under the provider buttons that
continuing accepts them, and returns the acceptance with the callback
(`terms_accepted`). Without it, the
sign-in is refused with `terms_not_accepted` and nothing is kept (no account,
organization, workspace, link or session). Sign-ins to an already claimed
account, or through an already linked provider account, do not ask.

A sign-in that creates an account, or is the first way in to one an
organization still wants, is reported as a signup to the deployment's growth
integration, like the other signup paths.

### Signup

Signup sets a password for an address and sends a verification link. Signup
needs [mail](configuration.md#mail) that reaches a mailbox, because an account
that cannot verify its address cannot sign in, so a deployment that cannot
deliver a link refuses signup rather than stranding the caller.

The link verifies the address only together with that password, because anyone
can sign up with an address they do not hold:

- The verification page asks for the password. A wrong one is refused without
  spending the link; an unknown, expired or spent link gets a different
  message that says nothing about the password.
- Wrong passwords are throttled per client address; a right one uses up no
  attempt. An attempt counts while it is being answered, so a burst of attempts
  from one address cannot all pass together, and a right password sent in the
  middle of one can be asked to try again.
- Signing up again before verifying changes nothing: the first password is the
  one the link takes. An owner who never signed up, or forgot that password,
  uses "Forgot your password?" instead.
- The verification and reset pages check their link on open, without spending
  it, and say at once if it expired, was used, or was replaced by a newer one.

With `terms_url` set, signup is refused unless the terms are accepted, with the
form or with a provider (see [OAuth sign-in](#oauth-sign-in-google-and-github)).

A deployment can reject addresses from known disposable email domains during
email signup, including for invited addresses. The API returns HTTP 400 with
code `disposable_email_address`. The signup page displays “Try a different
email address. This one appears to be temporary.” On otari.ai, contact support
if you think your address was blocked by mistake. Existing accounts and Google
or GitHub sign-in are unaffected. Standalone Otari imposes no additional
address restriction by default.

Where `ip_consent_providers` lists a provider, every way in offers an optional
checkbox: to use that provider's models, the person agrees that the deployment
stores their IP address and its country. The signup form, a Google, GitHub or
SSO sign-in, a first password through an invitation link and a password reset
all carry it. The box starts unchecked, and a way in works the same without it.
Only a checked box stores anything: the address of that request, its country
and the time, on the account. Nothing else records an address.

The account page offers the same checkbox, for somebody who skipped it at
signup or wants to withdraw it. Checking it again replaces the stored address
with the current one. Unchecking it erases the address and the country.
Deleting the account deletes them too. The country is read as it is for
[supported countries](configuration.md#supported-countries), so it is empty with
no country source, and behind a proxy the address is the proxy's own unless
`forwarded_allow_ips` trusts it. See [IP consent](configuration.md#ip-consent)
for which providers wait for the agreement.

A deployment can also ask an email signup to pass a challenge, such as a
CAPTCHA, before anything else is checked. The signup page sends the challenge's
token as `challenge_token`, and a signup it does not admit is refused with HTTP
403 and code `signup_verification_required`. Standalone Otari asks for none.

What an unknown address does depends on `open_signup`:

- `false` (default), for a single-tenant deployment: signup only completes an
  identity an organization still wants, which is an active member or an invitee
  with a pending invitation. Revoking the invitation or removing the member also
  stops any verification or reset link minted before. Creating an organization
  requires an active membership in one, so a removed member cannot make
  themselves a tenant.
- `true`, for many tenants: an unknown address is registered with its own
  organization and workspace. So is an address an organization no longer wants
  (invitation revoked, declined or expired, or member removed) when its owner
  first proves it: by signing up (or verifying that signup), by a first
  provider sign-in, or by choosing a password through "Forgot your password?"
  while it is unverified or unproved (see
  [Invitations](https://docs.otari.ai/guides/organize/members#invitations)). An address is claimed once: someone
  who already proved it and later loses their last organization keeps the
  account, and signs in to the empty state where they can create one. An
  address with a pending invitation is claimed as is and finds it under
  Invitations.

Signup never sets a password on an already verified address (the state a
Google or GitHub sign-in leaves). Instead it mails the address a notice saying
it already has an account and how it signs in.

#### Forgot your password?

"Forgot your password?" mails a link to set or reset the password of an
address that has one, or of one an organization still wants, an active member or
an invitee with a pending invitation, that nobody has signed in to yet.

- Completing it verifies the address. Where the address was unverified or
  unproved, it also ends every session and removes every passkey set up
  before. Where it was unverified, the signup display name is dropped and the
  organization signup created is renamed after the address, unless someone
  else belongs to it.
- With `open_signup` disabled, an unverified address gets a link, and the link
  completes, only while it is an active member or has an invitation it can
  accept.
- Where terms are published, the reset page says that setting the password
  accepts them, and the gateway records that acceptance for an account that
  accepted none.
- An address that signs in only through a provider gets no link, but the same
  notice signup sends.

#### What the responses reveal

Signup and reset give the same response whether the address was unknown,
claimed, verified or just claimed, and notices go only to the address's own
mailbox. Response timing still differs, because the eligible path sends mail
before answering ([otari#720](https://github.com/mozilla-ai/otari/issues/720)).

Open signup puts tenant creation on an unauthenticated route. The per-IP
throttle on the public auth routes is its only bound, and nothing expires the
organization an unverified signup leaves behind, so run it behind your edge
controls.

### Deployment-wide account administration

The master key controls the deployment. A dashboard session can do
deployment-wide operations only when its identity has operator authority;
organization roles do not grant access to process-wide settings or credentials.

Send the master key as `Authorization: Bearer <master-key>` or
`Otari-Key: <master-key>`. Applications should use scoped API keys. An
inference request on the master key uses the deployment's default workspace.

Operators can read the operator usage API (`/api/v1/usage`), covering every
workspace of the operator's active organization. For the master key that is the
bootstrap operator's active organization, which is the default organization
until that account switches or the role is handed to an account in another one.

The **Accounts** page (`/api/v1/admin/users`) lists every account, a page at a
time, searchable by name or email (`search`, case-insensitive). From it an
operator can:

- deactivate or reactivate an account. Deactivating ends its sessions and voids
  its pending verification and reset links, so reactivating does not revive
  them.
- grant or remove operator access.
- send a password link.

The bootstrap operator can also hand that role to another operator (see
[The bootstrap operator](#the-bootstrap-operator)).

#### The bootstrap operator

The bootstrap operator is the account the deployment provisioned on first start,
or the one the role was last handed to. Every other operator holds operator
access that can be removed. The bootstrap operator differs in that:

- the master key acts as it, for master-key sign-in and for requests carrying the
  master key, including tenant management in its active organization;
- its password is the one that retires master-key sign-in, and the only one the
  master key can reset;
- only the master key can get a password link for it, so a session cannot set
  its password without the current one;
- it cannot be deactivated, lose operator access, or have its address blocked.

`POST /api/v1/admin/users/{user_id}/bootstrap-operator` hands the role to another
account ([how to](run-the-dashboard.md#hand-over-the-bootstrap-operator)). Only the
bootstrap operator or the master key may call it, so no other operator can take
the role for themselves. From a dashboard session it takes the caller's
`current_password`, as a password change does, and a session whose account has
no password is refused: set one first, or use the master key. It is refused with 400 for a
target that is not an active operator with an unblocked email address its owner proved
and a password, which is what keeps master-key sign-in retired.

After a handover:

- the previous bootstrap operator stays an operator, which the new one can
  remove from **Accounts**;
- a password link issued to the new bootstrap operator before the handover no
  longer works;
- sessions the previous one already holds stay theirs, so a session opened with
  the master key before the handover keeps acting as the previous account;
- the master key acts as the new bootstrap operator, so whoever holds it can
  reset that account's password and sign in as it. Rotate the master key when
  someone who should no longer have that power holds it.

#### Password links

A password link helps someone who cannot sign in, and is the only way back
from a forgotten password on a deployment without mail.

- With mail configured, the link is emailed to the account's address.
  Otherwise, or if sending fails, the operator gets the link to pass on.
- It works once, expires after `password_reset_expiry_hours`, and replaces any
  earlier reset link.
- A password chosen through a passed-on link leaves the address verified but
  not proved, like an [invitation](https://docs.otari.ai/guides/organize/members#invitations) link.
- It is refused for a deactivated account, one with no address, one with no
  password that signs in with a provider or passkey, the bootstrap operator's
  account unless the request carries the master key, and, with `open_signup`
  disabled, an unverified address no organization still has as a member or
  invitee. With `open_signup` enabled, such an address gets a link, and the
  password chosen through it gives the account its own organization and
  workspace.

`PUT /api/v1/auth/password` with the master key acts only on the operator's own
account: an address sent with it is the operator's sign-in address, and on an
unclaimed deployment it claims the deployment. It refuses an address another
account holds, pointing to the password link.

#### Blocking email addresses

The **Accounts** page also keeps the email blocklist
(`/api/v1/admin/blocked-emails`). An entry is either:

- a whole address (`person@example.com`), or
- a domain (`example.com`, also accepted as `@example.com` or
  `*.example.com`), which also blocks every subdomain.

Entries match case-insensitively, and an internationalized domain matches in
either spelling. `*.` and `@` mark a domain, so they are refused in front of an
address.

A blocked address cannot sign up, be invited into an organization, accept an
earlier invitation, or sign in by password, passkey or provider. Links mailed
before the block are refused as invalid, and an operator cannot send it a
password link.

- Signup, resending verification and password reset answer as for an unknown
  address and send nothing, so the block is not revealed.
- A sign-in is refused with 403 once the credential checks out, and a first
  provider sign-in keeps nothing it would have created.
- A sign-in in flight when an entry is added cannot leave a live session.

Adding an entry ends the dashboard sessions of every matching account; the
response says how many. Their API keys stop working too, refused with 401 for
as long as the entry stands. The accounts and their keys are kept, so removing
the entry lets them sign in again and their keys work again, unless another
entry, such as their domain, still matches them. Keys owned by a
user the API created, rather than by a signed-in account, are not matched.

An operator cannot block their own address or the bootstrap operator's, just as
neither can be deactivated.
