# Members and invitations

Organization **Admins and Owners** can invite other members to collaborate and control which workspaces they can access. This makes it easy to give each person access only to the areas relevant to their work.

## Invite a member

1. Open the account menu and choose **Settings**, then **Organization** → **Members & roles**.
2. Click **Invite member**.
3. Enter one or more **Email addresses** separated by commas or new lines.
4. Select the **Organization role** you want to assign: Owner, Admin, Member, or Viewer.
5. Choose the workspaces the new member should have access to.
6. Click **Invite member**. The user will receive an invitation by email, and their membership will become active once they accept it. When no email goes out, the dialog shows an accept link to share with them instead, except where [Delivery](#invitations) says it does not.

![The Invite member dialog, with two addresses, the Admin role and one workspace chosen.](assets/screenshots/invite-member.png)

You can paste up to 100 addresses at once. Everyone gets the same role and
workspaces. Each address succeeds or fails on its own, and the result shows, for
each one, whether its email went out or, where one is shown, the link to share.

## Add people to a workspace

**People**, in the workspace's sidebar, lists the selected workspace's members,
with each person's role in that workspace. Whoever manages the workspace (an
organization owner or admin, or an owner or admin of the workspace) adds people
to it there, and sees a **Members** view beside an **Invited** view, each with
its count.

1. Select the workspace in the top-left corner and open **People**.
2. Click **Add people**.
3. In **People**, search for someone already in the organization, or enter an
   email address and pick **Invite** with that address. Pasting several
   addresses at once, separated by commas, spaces or new lines, adds each one.
4. Select their **Workspace role**: Member, Viewer, Admin, or Owner.
5. Click the button: **Add** for people in the organization, **Invite** for new
   people, or Add and invite for a mix of both.

Each person you choose shows whether they are in the organization already or
will be invited. Every address is checked against the organization's
invitations as you enter it, and the button waits until that check answers.
Anyone who cannot be added (already in the workspace, already invited, invited
to another workspace, or new when you cannot invite) is listed with the reason
before you submit. Someone already in the organization is added to the
workspace right away. Anyone else is invited to the organization as a Member (a
Viewer, for the Viewer role) and joins the workspace with the chosen role when
they accept; the dialog says so above its buttons. Only an organization owner or
admin can invite someone new. The result lists each person as **Added**,
**Invited**, **Already here**, or **Not added** with the reason.

![The Add people dialog, with two addresses to invite and the Admin workspace role.](assets/screenshots/add-people.png)

To change someone's role in the workspace, pick it in the **Workspace role**
column of their row, or on their own page. Member applies at once; Admin, Owner
and Viewer ask you to confirm first. Changing someone to Viewer turns off the
API keys they created in that workspace; they can turn them back on if they get
a higher role there again. The menu at the end of a person's row offers
**Remove from workspace**, which keeps them in the organization and disables
their API keys for that workspace.
Your own row shows your role as text, with neither: someone else who manages
the workspace, or an organization owner or admin, changes your role or removes
you, so one click cannot lock you out of it.

A Viewer in the organization stays limited whatever their workspace role: as a
workspace Member they are read-only, and as a workspace Admin or Owner they can
manage the workspace but cannot create API keys. People notes this under their
workspace role. Change their organization role on **Members & roles**.

Organization owners and admins are members of every workspace, and manage it.
The menu in the top-left corner lists every workspace for them, and every
workspace's People page lists them as "Organization owner" or "Organization
admin", with no workspace role to pick and no **Remove from workspace**.
Someone who was not added to the workspace by name is also marked
"Via organization role".

A workspace's default limit is for each person added to it by name, so an
organization owner or admin has it only where they were added. Whoever creates a
workspace is added to it. To add someone else, an organization owner or admin
opens **Edit member** on **Members & roles** and ticks the workspace, which gives
them its default limit or the budget picked there. Unticking it disables their
API keys for that workspace and leaves them a member of it. Only an organization
owner can untick it for an owner, and only an organization owner or admin for an
admin.

**Invited** lists the invitations that bring someone into the workspace: those
that name it, and those that make someone an organization owner or admin, who is
in every workspace. Each row shows the address, the role it brings here, who
sent it, whether it is still pending or has expired, and when its link expires.
An invitee has no person page until they accept. An organization owner or admin
can **Send again** or **Cancel invitation** from a row's menu. An owner or admin
of the workspace who does not manage the organization reads the list without
those actions.

In Add people, an address with a pending invitation says what it offers. If the
invitation brings them into this workspace there is nothing to do. If it names
other workspaces, they can be added here once they accept, or an organization
owner or admin cancels it and invites them again. An organization owner or admin
gets **Send again** and **Cancel invitation** beside the address, without
leaving the dialog; anyone else is told that an organization owner or admin can.
The same two actions appear in the result when the server refused an address
because someone invited it meanwhile.

An address whose invitation has expired is marked "Invitation expired". Inviting
it replaces the expired invitation with a fresh one that covers only this
workspace, with the organization role the dialog would give anyone new. Before
you submit, the dialog names what the expired invitation offered (its
organization role and workspaces) and what the new one will, and the result says
it again, so an invitation for an admin is never turned into one for a member
without saying so. To send the original offer again unchanged, use **Send
again** under **Invited** instead. Only an organization owner or admin can
invite again; anyone else is told so.

A person's organization role, and removing them from the organization, are on
**Members & roles**.

## Manage existing members

Admins and Owners can also manage existing members. On **Members & roles**,
the **Organization role** column changes a member's organization role, and asks
before making someone an admin or an owner, who can manage every workspace.

Making an owner or admin a member or viewer asks first too, and names the
workspaces they lose: every one they were not added to by name. Any API keys
they have there stop working, and giving the role back does not turn those keys
on again. To keep their access to a workspace, add them to it in **Edit member**
first.
In a workspace they keep where they end up a viewer, the keys they made for
themselves stop too, except keys from before Otari recorded who made them, which
keep working. [Who manages which keys](api-keys.md#who-manages-which-keys)
has the details.

The menu at the end of a member's row offers:

- **Edit member** changes which workspaces they can use, and their
  role and budget in each;
- **Remove** takes them out of the organization.

Tabs choose which members the page lists. **In the organization** lists the
members who are in, and **Invited** lists the invitations nobody has answered
yet. One tab follows for each way a membership ends: **Removed**, **Declined**
and **Revoked**. Every row in those
three grants nothing, and the menu on a **Removed** row offers **Restore**,
which the next section explains. The tabs are for owners and admins, because a
row says why the membership ended and that can name somebody who refused an
invitation; everyone else sees the members who are in the organization.

Each row under **Invited** shows the organization role and workspaces the
invitation offers, who sent it, whether it has expired, and when its link
expires. Its menu offers:

- **Send again**, which sends a new accept link (or shows it, when no email goes
  out and links are shown). The old link stops working. Use this to recover a
  lost link, or instead of inviting the same address again, which is refused
  while an invitation is pending.
- **Cancel invitation**, which withdraws it. The same address can be invited
  again.

Organization owners and admins manage workspaces, provider keys, guardrails,
pricing and members. They see usage across the organization. Workspace owners
and admins see everyone's usage in the workspaces they manage. Members and
viewers see only their own usage. See [Roles](workspaces.md#roles) and
[Review usage and requests](review-usage-and-requests.md#requests).

## Let colleagues join by email domain

An owner or admin can claim an email domain, so colleagues with a verified
address there join without an invitation. See
[Email-domain auto-join](#email-domain-auto-join) for what this grants.

1. On **Email domains**, click **Claim domain**, enter the domain, and choose the
   role they join as: Member or Viewer.
2. Publish the record the page shows as a TXT record at the domain's apex:

   ```text
   otari-domain-verification=<token>
   ```

3. Click **Verify domain**. Once Otari finds the record, the domain starts
   admitting people.

Once the proof expires, the domain stops admitting people until you verify it
again from the same row. Verifying before then does not extend the proof.

## How it works

### Invitations

**Delivery.** Where mail is set up, Otari emails the accept link. When the email does not go out (no mail, a failed send, or a mail limit), the dashboard shows the link to share by hand. A link that was emailed is never shown to the inviter. The email names the inviter by name and address. Where [signup is open](https://docs.otari.ai/self-hosting/configuration#signup), only a deployment operator is shown a link: opening one accepts for the invitee, so anyone else's invitee signs in with that address and accepts from their pending invitations instead. When that invitee cannot sign in yet and the email did not go out, the inviter sends a new one with **Send again** once mail can go out again. On a deployment with no mail and no Google or GitHub, an invitee who cannot sign in gets a password link from a deployment operator.

**Who sees them.** Organization owners and admins see every invitation the
organization has sent and nobody has answered, including ones that have
expired. An owner or admin of a workspace who does not manage the organization
sees the invitations that bring someone into that workspace: those that name it,
and those for an organization owner or admin, who will be in every workspace.
They see only their own workspace's role in each invitation, never the other
workspaces it names. They cannot resend or cancel an invitation; an
organization owner or admin does that. Every invitation shows who last sent it.
Through the API, `GET /organizations/me/member-invitations` takes
`workspace_id` for one workspace's invitations and `email` (repeatable, up to
100) for given addresses.

**Mail limits.** Over any 24 hours, an organization can send only so many
invitation emails, and an address can receive only so many from all organizations
together. An invitation over a limit is still created, and its link is shown to
share where links are shown at all, so a bulk invite never stops partway. Self-hosted deployments set the
limits under [Mail](https://docs.otari.ai/self-hosting/configuration#invitations).

**Accepting.**

- Invitations waiting for you are listed under **Invitations**, reached from the
  organization switcher. Someone signed in who belongs to no organization is
  taken there when an invitation is waiting; otherwise Activity says how to get
  in. Creating an organization is offered only where signup is open.
- Opening an invitation link while signed in as a different address says who the
  invitation is for and offers to sign out, because accepting always adds the
  invited address.
- After you set a password from an invitation link, the sign-in screen opens
  with your address filled in.
- If the invited address has never signed in, the accept page asks for a first
  password, and they can sign in right away. No verification email is needed.
  Where the deployment publishes terms, they accept them here too.
- An address that can already sign in just accepts; the link cannot set or
  replace its password.
- If another organization has already invited the address, the link cannot set
  a password either, and the accept page says so. The person accepts,
  then signs in with Google or GitHub, uses "Forgot your password?", or asks the
  gateway's administrator, whichever the deployment offers.
- If the address signed up with a password and has not verified itself yet, the
  link cannot set a password either. The person accepts, then opens the
  verification link emailed at signup. Whoever signed up may not be the invitee,
  so the page names whatever else the deployment offers as well. Where the
  deployment cannot deliver email, that verification link reached nobody, so
  the page names only the other ways in.
- An invitee does not need the link. Signing up, or signing in with Google or
  GitHub, with the invited address completes the account, and pending invitations
  are listed under **Invitations** in the dashboard to accept or decline. Someone
  with no organization yet is taken there after signing in.

**Addresses an organization recorded.** A password chosen through an invitation link counts as
verified for signing in, but Otari records that the organization supplied the
address rather than that the person proved it. Until the person proves it, by a
Google or GitHub sign-in or a password reset by email, such an address does not
trigger [email-domain auto-join](#email-domain-auto-join), and other
organizations cannot invite it.

**When a link stops working.**

- A link works once, and expires after seven days unless a self-hosted deployment
  [changes that](https://docs.otari.ai/self-hosting/configuration#invitations).
- A pending invitation closes when the person is removed, or accepts or
  declines from their dashboard.
- Revoking an invitation removes access only while it is still pending; someone
  who became a member another way keeps their access.
- An address whose account an operator deactivated cannot be invited, and its
  pending invitations stop working until it is reactivated.
- Refusals never reveal another organization's details.

Treat invitation links like passwords: whoever holds an unused link can join as
that address, and may choose its first password. Send it only to that person.

**Inviting is the only way an admin admits somebody.** An admin cannot put an
address into their organization in one step. Every membership an admin creates
starts as an invitation, which records who offered it and, once accepted, when.

Memberships also arrive without an admin choosing the address:
[email-domain auto-join](#email-domain-auto-join), a first sign-in through an
organization's own connection, a first sign-in that founds an organization,
creating an organization, and the deployment's own first boot. Those are the
holder's own act or the operator's, not one organization reaching for somebody
else's address.

One thing an invitation does not promise. Where the deployment cannot email the
link, the response hands it to the admin on the terms **Delivery** above sets,
and they can open it as the invitee; what survives is the record that the
invitation existed.

**Accepting is what admits an invitee.** Sending an invitation creates no
membership and changes none, so a first invitation leaves nothing for an owner
or admin to restore, and accepting is also what grants the workspaces the
invitation offered. A member whose invitation offered no workspace cannot own an
API key until a manager gives them one from
[Manage existing members](#manage-existing-members); an owner or admin reaches
every workspace anyway, as
[Who manages which keys](api-keys.md#who-manages-which-keys) describes.

**Restore** asks a different question: what ended the membership?
A removal by an owner or admin can be undone, so Restore is how that member
comes back. A refusal by the member, or an offer withdrawn before anybody
answered it, cannot be undone by the side that did not make it, so another
invitation they accept is their way back, whatever the deployment's
[signup setting](https://docs.otari.ai/self-hosting/configuration#signup) and whoever asks. While a new
invitation to them is pending, accepting it is what makes them active. Each ended
tab holds one of those three answers, so the menu says why Restore is unavailable
before anyone tries it.

A restore adds nothing of its own. Removing somebody from the
organization does not take away their place in its workspaces, so they come back
holding the same ones, and no others. Their own active organization stays where
they left it, because the member is not the one asking. An account somebody has
deactivated cannot be restored at all, since a membership grants it nothing. No
row says so, because that is not a membership's state, so Restore is offered and
refused when it is pressed.

Inviting a member again does not change that answer. The invitation leaves the
membership as it is until they accept, so Restore still works for a member an
owner or admin removed while a new invitation to them is pending.

**Which organization you act in.** After signing in, it is the one you last used,
or the oldest you still belong to if you were removed from it. Being removed,
declining, or having an invitation revoked moves you to the oldest organization
you still belong to. With none, the dashboard shows your invitations, and offers
to create an organization where signup is open.

### Email-domain auto-join

A claimed email domain lets people join without anyone deciding about each one,
so it is deliberately limited.

- **Only a proven claim admits anyone.** Any number of organizations may claim
  the same domain, including one another organization has proven. A claim is
  proven when its organization verifies it and the published record matches.
  Verifying is refused while another organization's proof is current. An
  unproven claim therefore cannot stop the domain's real owner from proving it.
- **Only Member and Viewer** can be granted, never organization management.
- **Only proved addresses** join. An unverified address, or one an organization
  only supplied through an invitation link, is skipped.
- **Existing memberships are left alone.** A suspended membership is not revived,
  an existing role is not overwritten, and no workspace is granted, so somebody
  taken off a workspace on purpose is not put back by signing in.
- **The workspace named Default workspace is granted** to a new member, at the same role, so they have somewhere to work. If no workspace has that name and the organization has only one workspace, that one is granted. An organization with several workspaces, none of that name, grants none, and an owner or admin assigns one from **Members & roles**.
- **Joining does not change** the person's active organization.
- **Public email providers** cannot be claimed.
- **Other organizations can invite** an address at a proven domain. While the
  proof is current, Otari sends that address no new invitation email, and a
  link created for sharing by hand does not open. An email already sent, or
  already past that check when the proof landed, is not recalled, and its link
  still opens.

A proof expires after the deployment's set time, since domains change hands.
Otari does not re-check DNS between verifications, so until then a transferred
domain still admits people. Re-verify from **Email domains** to renew it.
