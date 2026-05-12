# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, ClassVar

from data_designer.config.seed_source import AgentRolloutFormat
from data_designer.engine.resources.agent_rollout.base import AgentRolloutFormatHandler, AgentRolloutParseContext
from data_designer.engine.resources.agent_rollout.types import AgentRolloutSeedParseError, NormalizedAgentRolloutRecord
from data_designer.engine.resources.agent_rollout.utils import (
    build_message,
    coerce_optional_str,
    min_max_timestamps,
    require_string,
    stringify_json_value,
    stringify_text_value,
)

logger = logging.getLogger(__name__)


class GeminiCliAgentRolloutFormatHandler(AgentRolloutFormatHandler):
    """Normalize Gemini CLI session JSON files into rollout seed rows.

    Gemini CLI stores sessions under ~/.gemini/tmp/<project_hash>/chats/
    as single JSON files named session-<date>-<id>.json. Each file contains
    a top-level ``messages`` array with ``type: "user"`` and ``type: "gemini"``
    entries. Tool calls and their results are co-located on each gemini message.
    """

    format: ClassVar[AgentRolloutFormat] = AgentRolloutFormat.GEMINI_CLI

    def is_handled_file(self, relative_path: str) -> bool:
        return Path(relative_path).name.startswith("session-") and Path(relative_path).suffix == ".json"

    def parse_file(
        self,
        *,
        root_path: Path,
        relative_path: str,
        parse_context: AgentRolloutParseContext | None = None,
    ) -> list[NormalizedAgentRolloutRecord]:
        file_path = root_path / relative_path

        try:
            with file_path.open(encoding="utf-8") as fh:
                payload = json.load(fh)
        except json.JSONDecodeError as exc:
            raise AgentRolloutSeedParseError(f"Invalid JSON in {file_path}: {exc.msg}") from exc

        if not isinstance(payload, dict):
            raise AgentRolloutSeedParseError(f"Expected JSON object in {file_path}, got {type(payload).__name__}")

        session_id = require_string(payload.get("sessionId"), f"Gemini CLI sessionId in {file_path}")
        project_hash = coerce_optional_str(payload.get("projectHash"))
        raw_messages = payload.get("messages")
        if not isinstance(raw_messages, list):
            raise AgentRolloutSeedParseError(f"Gemini CLI messages in {file_path} must be a list")

        messages: list[dict[str, Any]] = []
        timestamps: list[str] = []
        models: set[str] = set()

        for raw_msg in raw_messages:
            if not isinstance(raw_msg, dict):
                continue
            if ts := coerce_optional_str(raw_msg.get("timestamp")):
                timestamps.append(ts)

            msg_type = coerce_optional_str(raw_msg.get("type"))
            if msg_type == "user":
                messages.extend(_normalize_user_message(raw_msg))
            elif msg_type == "gemini":
                if model := coerce_optional_str(raw_msg.get("model")):
                    models.add(model)
                messages.extend(_normalize_gemini_message(raw_msg))

        started_at = coerce_optional_str(payload.get("startTime"))
        _, ended_at = min_max_timestamps(timestamps)
        ended_at = ended_at or coerce_optional_str(payload.get("lastUpdated"))

        source_meta: dict[str, Any] = {"message_count": len(raw_messages)}
        if project_hash:
            source_meta["project_hash"] = project_hash
        if models:
            source_meta["gemini_models"] = sorted(models)

        return [
            NormalizedAgentRolloutRecord(
                trace_id=session_id,
                source_kind=self.format.value,
                source_path=str(file_path),
                root_session_id=session_id,
                agent_id=None,
                is_sidechain=False,
                cwd=None,
                project_path=None,
                git_branch=None,
                started_at=started_at,
                ended_at=ended_at,
                messages=messages,
                source_meta=source_meta,
            )
        ]


def _normalize_user_message(raw_msg: dict[str, Any]) -> list[dict[str, Any]]:
    content = raw_msg.get("content")
    if isinstance(content, list):
        text_parts = [stringify_text_value(block.get("text")) for block in content if isinstance(block, dict)]
        combined = "\n".join(part for part in text_parts if part)
        return [build_message(role="user", content=combined)] if combined else []
    if isinstance(content, str) and content:
        return [build_message(role="user", content=content)]
    return []


def _normalize_gemini_message(raw_msg: dict[str, Any]) -> list[dict[str, Any]]:
    content = coerce_optional_str(raw_msg.get("content")) or ""
    tool_calls_raw: list[dict[str, Any]] = raw_msg.get("toolCalls") or []

    # Collect reasoning from thoughts
    reasoning_parts: list[str] = []
    for thought in raw_msg.get("thoughts") or []:
        if isinstance(thought, dict) and (desc := coerce_optional_str(thought.get("description"))):
            reasoning_parts.append(desc)
    reasoning_content = "\n\n".join(reasoning_parts) if reasoning_parts else None

    # Build normalized tool calls (assistant side)
    tool_calls: list[dict[str, Any]] = []
    tool_result_messages: list[dict[str, Any]] = []

    for tc in tool_calls_raw:
        if not isinstance(tc, dict):
            continue
        call_id = require_string(tc.get("id"), "Gemini CLI toolCall id")
        tool_name = require_string(tc.get("name"), "Gemini CLI toolCall name")
        tool_calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": tool_name,
                    "arguments": stringify_json_value(tc.get("args")),
                },
            }
        )
        # Tool results are embedded in the same toolCall object
        for result_entry in tc.get("result") or []:
            if not isinstance(result_entry, dict):
                continue
            func_response = result_entry.get("functionResponse")
            if not isinstance(func_response, dict):
                continue
            output = func_response.get("response", {}).get("output")
            if output is not None:
                tool_result_messages.append(
                    build_message(role="tool", content=stringify_text_value(output), tool_call_id=call_id)
                )

    normalized: list[dict[str, Any]] = []
    if content or tool_calls or reasoning_content:
        normalized.append(
            build_message(
                role="assistant",
                content=content,
                reasoning_content=reasoning_content,
                tool_calls=tool_calls,
            )
        )
    normalized.extend(tool_result_messages)
    return normalized
