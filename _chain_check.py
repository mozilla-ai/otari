from alembic.config import Config
from alembic.script import ScriptDirectory

sd = ScriptDirectory.from_config(Config("alembic.ini"))
# walk back from both heads, print rev -> down_revision until they meet
for head in sd.get_heads():
    rev = sd.get_revision(head)
    chain = []
    while rev is not None and len(chain) < 12:
        chain.append((rev.revision, rev.down_revision))
        if rev.down_revision is None:
            break
        dn = rev.down_revision
        if isinstance(dn, tuple):
            dn = dn[0]
        rev = sd.get_revision(dn)
    for r, d in chain:
        print(f"{r}  <-  {d}")
    print("---")
