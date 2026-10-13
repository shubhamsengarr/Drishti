import re

from fastapi import HTTPException

_DOC_ID = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


def valid_doc_id(doc_id: str) -> str:
    """doc_ids become directory names, so reject anything that could escape the data dir."""
    if not _DOC_ID.match(doc_id):
        raise HTTPException(400, "Invalid doc_id")
    return doc_id
