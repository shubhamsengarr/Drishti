import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from ..qa import LLMFailure, answer_question
from ..rag.index import index_dir
from ..schemas import AskRequest, AskResponse
from .common import valid_doc_id

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    doc_id = valid_doc_id(req.doc_id)
    if not (index_dir(doc_id) / "meta.json").exists():
        raise HTTPException(404, f"Unknown or unindexed document: {doc_id}")
    try:
        return answer_question(doc_id, req.question.strip())
    except LLMFailure as e:
        # Groq failed: 502 with a clear error AND the retrieved passages, so the UI can still show them
        return JSONResponse(status_code=502, content={
            "error": {"code": e.code, "message": e.message}, **AskResponse(**e.body).model_dump()})
