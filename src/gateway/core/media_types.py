import mimetypes


def guess_mime_type(filename: str | None, declared: str | None = None) -> str:
    if declared and declared != "application/octet-stream":
        return declared
    if filename:
        guessed, _ = mimetypes.guess_type(filename)
        if guessed:
            return guessed
    return declared or "application/octet-stream"
