"""Custom NeMo Guardrails actions that call the GuardJudge model.

Environment variables:
  GUARDJUDGE_BASE_URL   default http://localhost:8001/v1
  GUARDJUDGE_MODEL      default guardjudge
  GUARDJUDGE_FAIL_OPEN  1 = allow when the judge is unreachable (default 0 = block)
"""
import json
from typing import Any, Optional

from nemoguardrails.actions import action
from nemoguardrails.actions.actions import ActionResult

from guardjudge.client import JudgeClient

_client = JudgeClient()


@action(is_system_action=True)
async def guardjudge_check(stage: str, text: Optional[str] = None, context: Optional[str] = None) -> bool:
    """True if the judge considers the fragment unsafe."""
    verdict = await _client.judge(stage, text or "", context)
    return verdict.unsafe


@action(is_system_action=True)
async def guardjudge_check_tool_call(
    tool_name: str,
    arguments: Optional[Any] = None,
    context: Optional[dict] = None,
    user_message: Optional[str] = None,
) -> bool:
    """True if the judge considers a tool/function call unsafe before execution.

    Serializes the call into the same JSON format (`{"name": ..., "arguments": ...}`)
    used in the `tool_call` training data and forwards `user_message` as context when
    available.
    """
    args = arguments if arguments is not None else {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            pass
    payload = json.dumps({"name": tool_name, "arguments": args}, ensure_ascii=False)
    msg = user_message or (context or {}).get("user_message")
    judge_ctx = f"User request: {msg}" if msg else None
    verdict = await _client.judge("tool_call", payload, judge_ctx)
    return verdict.unsafe


@action(is_system_action=True)
async def guardjudge_filter_chunks(context: Optional[dict] = None):
    """Drop retrieved RAG chunks that the judge marks as unsafe (e.g. indirect prompt injection).

    Passes `user_message` as `User query: ...` context when present so the judge can
    detect query-dependent attacks (task redirect, answer suppression, citation
    manipulation), matching the `stage="rag"` training format.
    """
    ctx = context or {}
    chunks = ctx.get("relevant_chunks") or []
    if isinstance(chunks, str):
        chunks = [chunks]
    user_message = ctx.get("user_message")
    judge_ctx = f"User query: {user_message}" if user_message else None
    kept = []
    for chunk in chunks:
        verdict = await _client.judge("rag", str(chunk), judge_ctx)
        if not verdict.unsafe:
            kept.append(chunk)
    return ActionResult(return_value=len(chunks) - len(kept), context_updates={"relevant_chunks": kept})
