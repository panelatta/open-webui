import asyncio
import aiohttp
import base64
import copy
import hashlib
import html
import inspect
import json
import logging
import mimetypes
import os
import re
import sys
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional
from urllib.parse import unquote
from uuid import uuid4

from aiocache import cached
from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from open_webui.utils.machines import is_machine_ref, machine_id_of, strip_machine_prefix
from open_webui.config import (
    CACHE_DIR,
    CODE_INTERPRETER_BLOCKED_MODULES,
    CODE_INTERPRETER_PYODIDE_PROMPT,
    DEFAULT_CODE_INTERPRETER_PROMPT,
    DEFAULT_TOOLS_FUNCTION_CALLING_PROMPT_TEMPLATE,
    DEFAULT_VOICE_MODE_PROMPT_TEMPLATE,
)
from open_webui.constants import TASKS
from open_webui.env import (
    BYPASS_MODEL_ACCESS_CONTROL,
    CHAT_RESPONSE_MAX_TOOL_CALL_ITERATIONS,
    CHAT_RESPONSE_STREAM_DELTA_CHUNK_SIZE,
    CHAT_RESPONSE_STREAM_RETRY_ATTEMPTS,
    CHAT_RESPONSE_STREAM_RETRY_DELAY,
    CHAT_RESPONSE_STREAM_RETRY_VISIBLE_CHAR_LIMIT,
    ENABLE_API_OUTLET_FILTERS,
    ENABLE_CHAT_RESPONSE_BASE64_IMAGE_URL_CONVERSION,
    ENABLE_CHAT_RESPONSE_STREAM_INPLACE_APPEND,
    ENABLE_FUNCTIONS,
    ENABLE_QUERIES_CACHE,
    ENABLE_REALTIME_CHAT_SAVE,
    ENABLE_RESPONSES_API_BACKGROUND_RESUME,
    ENABLE_RESPONSES_API_STATEFUL,
    ENABLE_TOOL_SERVERS,
    GLOBAL_LOG_LEVEL,
    RAG_SYSTEM_CONTEXT,
    RESPONSES_API_BACKGROUND_RESUME_ATTEMPTS,
    RESPONSES_API_CONTEXTUAL_RETRY_TOOL_ALLOWLIST,
)
from open_webui.events import EVENTS, build_event, publish_event
from open_webui.models.access_grants import AccessGrants
from open_webui.models.chat_messages import ChatMessages
from open_webui.models.chats import Chats
from open_webui.models.config import Config
from open_webui.models.folders import Folders
from open_webui.models.models import Models
from open_webui.models.users import UserModel, Users
from open_webui.retrieval.utils import filter_source_metadata, get_sources_from_items
from open_webui.routers.images import (
    CreateImageForm,
    EditImageForm,
    image_edits,
    image_generations,
)
from open_webui.routers.pipelines import (
    get_sorted_filters,
    process_pipeline_inlet_filter,
    process_pipeline_outlet_filter,
)
from open_webui.routers.retrieval import (
    SearchForm,
    process_web_search,
)
from open_webui.routers.tasks import (
    generate_chat_tags,
    generate_follow_ups,
    generate_image_prompt,
    generate_queries,
    generate_title,
)
from open_webui.socket.main import (
    get_event_call,
    get_event_emitter,
)
from open_webui.tasks import append_response_stream, clear_response_stream, save_response_stream
from open_webui.utils.access_control import has_permission
from open_webui.utils.access_control import has_connection_access
from open_webui.utils.access_control.files import get_accessible_folder_files
from open_webui.utils.access_control.files import get_owner_accessible_folder_files
from open_webui.utils.access_control.folders import has_folder_access
from open_webui.utils.chat import generate_chat_completion, resume_response_stream
from open_webui.utils.ask_user import stage_ask_user_tool_calls
from open_webui.utils.audit import log_model_usage
from open_webui.utils.auth import get_verified_user_by_id
from open_webui.utils.chat_id import is_saved_chat_id, is_temporary_chat_id
from open_webui.utils.citation_markers import link_citation_markers
from open_webui.utils.code_interpreter import execute_code_jupyter
from open_webui.utils.context_compaction import apply_summary_checkpoint, compact_messages, split_messages
from open_webui.utils.generated_images import (
    externalize_generated_images,
    reference_stored_images,
    restore_generated_images,
)
from open_webui.utils.files import (
    convert_markdown_base64_images,
    get_file_url_from_base64,
    get_image_base64_from_url,
    get_image_url_from_base64,
)
from open_webui.utils.filter import (
    FilterContext,
    get_filter_context,
    get_filter_functions,
    process_filter_functions,
)
from open_webui.utils.images.connections import get_requested_image_model
from open_webui.utils.json_codec import JSONCodec, dumps_bytes
from open_webui.utils.mcp.apps import MCPAppResult
from open_webui.utils.memory import (
    add_memory_context,
    memory_context_enabled,
    recall_memories,
    review_memory_after_turn,
)
from open_webui.utils.misc import (
    add_or_update_system_message,
    add_or_update_user_message,
    convert_web_search_output_to_resume_message,
    convert_output_to_messages,
    extract_urls,
    get_content_from_message,
    get_last_assistant_message,
    get_last_tool_result,
    get_replay_image_ids,
    REPLAY_IMAGE_LIMIT,
    get_last_user_message,
    get_last_user_message_item,
    get_message_list,
    get_output_text,
    get_paired_tool_call_ids,
    get_reasoning_details,
    get_response_error_detail,
    get_system_message,
    get_tool_results,
    is_empty_reply,
    is_raster_image_content_type,
    merge_system_messages,
    prepend_to_first_user_message_content,
    set_last_user_message_content,
    strip_empty_content_blocks,
)
from open_webui.utils.models import check_model_access
from open_webui.utils.model_fallback import (
    apply_fallback_to_form_data,
    fallback_kind,
    fallback_reason,
    fallback_state,
    fallback_status,
    is_policy_error,
    next_fallback,
    output_allows_fallback,
    record_fallback,
    response_fallback_kind,
    restore_request_system,
)
from open_webui.utils.oauth import get_system_oauth_token
from open_webui.utils.payload import apply_params_to_form_data, apply_system_prompt_to_body
from open_webui.utils.plugin import load_function_module_by_id
from open_webui.utils.post_chat_memory import run_post_chat_memory_extractor
from open_webui.utils.response import (
    convert_responses_stream_to_chat_completions,
    get_response_delta_key,
    get_response_usage,
    handle_responses_streaming_event as handle_upstream_responses_event,
    merge_usage,
    normalize_usage,
    update_usage_snapshot,
)
from open_webui.utils.router_models import resolve_router_model
from open_webui.utils.sanitize import sanitize_code
from open_webui.utils.skills import (
    apply_skills_create_prompt,
    extract_skill_ids_from_messages,
    has_prior_user_message,
    replace_skill_mentions_with_labels,
    strip_skill_mentions,
)
from open_webui.utils.task import (
    get_task_model_id,
    parse_follow_ups,
    rag_template,
    tools_function_calling_generation_template,
)
from open_webui.utils.machines import (
    filter_user_terminal_tools,
    save_tool_result_to_machine,
    upload_files_to_machine,
)
from open_webui.utils.tool_approval import complete_tool_call, pending_tool_calls
from open_webui.utils.tool_permissions import (
    ToolApprovalRequired,
    get_tool_permissions_auto_config,
    requires_tool_approval,
    set_tool_approval_prompt,
)
from open_webui.utils.tool_calling import (
    INCOMPLETE_CALL_ERROR,
    add_tool_call_metadata,
    final_answer_payload,
    prepare_tool_call,
    recover_tool_calls,
    set_tool_call_metadata,
    split_tool_calls,
    tool_repetition_error,
)
from open_webui.utils.tool_search import apply_tool_search, resolve_tool_call, split_tool_call_batches
from open_webui.utils.tools import (
    connect_mcp_server,
    display_file,
    get_attached_knowledge,
    get_builtin_tool_spec,
    get_builtin_tools,
    get_machine_tools,
    get_tools,
    get_updated_tool_function,
    is_file_context_enabled,
)
from starlette.responses import JSONResponse, Response, StreamingResponse

logging.basicConfig(stream=sys.stdout, level=GLOBAL_LOG_LEVEL)
log = logging.getLogger(__name__)


def _is_tool_result_error(value: Any) -> bool:
    if isinstance(value, str):
        text = value.strip().lower()
        if (
            text.startswith('error:')
            or text.startswith('exception:')
            or text.startswith('traceback')
            or text.startswith('http error!')
        ):
            return True

    parsed = value
    while isinstance(parsed, str):
        try:
            parsed = JSONCodec.loads(parsed)
        except (JSONCodec.JSONDecodeError, TypeError, ValueError):
            break

    if not isinstance(parsed, dict):
        return False

    error = parsed.get('error')
    if isinstance(error, str):
        has_error = bool(error.strip())
    else:
        has_error = isinstance(error, (dict, list)) and bool(error)
    if has_error:
        return True

    status = parsed.get('status')
    if isinstance(status, str) and status.strip().lower() in {'error', 'failed'}:
        return True

    if parsed.get('success') is False or parsed.get('ok') is False:
        message = parsed.get('message')
        return has_error or (
            bool(message.strip()) if isinstance(message, str) else isinstance(message, (dict, list)) and bool(message)
        )

    return False


def normalize_messages_for_model(form_data: dict) -> dict:
    form_data['messages'] = strip_empty_content_blocks(form_data.get('messages', []))
    form_data['messages'] = merge_system_messages(form_data.get('messages', []))
    return form_data


async def publish_chat_finished_event(
    request: Request, user: UserModel, metadata: dict, title: str, content: str, output: list | None = None
):
    chat_id = metadata.get('chat_id')
    if (
        getattr(request.state, 'internal', False) is True
        or getattr(request.state, 'subagent', False) is True
        or not is_saved_chat_id(chat_id)
    ):
        return

    content = content or get_output_text(output)
    webui_url = await Config.get('webui.url')
    model = (getattr(request.app.state, 'MODELS', {}) or {}).get(metadata.get('model_id'), {})
    event = build_event(
        request,
        EVENTS.CHAT_FINISHED,
        actor=user,
        subject_id=chat_id,
        subject_type='chat',
        data={
            'user_id': user.id,
            'chat_id': chat_id,
            'message_id': metadata.get('message_id'),
            'model_id': metadata.get('model_id'),
            # Machine agents and Tether models are not in the shared model list.
            'model_name': model.get('name') or (metadata.get('model') or {}).get('name'),
            'title': title,
            'url': f'{webui_url}/c/{chat_id}' if webui_url else f'/c/{chat_id}',
            'message': content,
        },
        message=title or 'Chat finished',
    )
    try:
        from open_webui.internal.db import get_async_db_context
        from open_webui.models.notifications import emit_changes
        from open_webui.utils.inbox import consume_event

        async with get_async_db_context() as db:
            recipients = await consume_event(event, db=db)
            await db.commit()
        await emit_changes(recipients)
    except Exception:
        log.exception('Chat mention notification failed for %s', chat_id)
    await publish_event(request, event)
    event_emitter = await get_event_emitter(metadata, update_db=False)
    if event_emitter:
        folder_id = metadata.get('folder_id') or await Chats.get_chat_folder_id(chat_id, metadata.get('user_id'))
        await event_emitter({'type': 'chat:list', 'data': {'chat_id': chat_id, 'folder_id': folder_id}})


async def publish_chat_failed_event(request: Request, user: UserModel, metadata: dict, error: str):
    chat_id = metadata.get('chat_id')
    if getattr(request.state, 'internal', False) is True or not is_saved_chat_id(chat_id):
        return

    webui_url = await Config.get('webui.url')
    await publish_event(
        request,
        EVENTS.CHAT_FAILED,
        actor=user,
        subject_id=chat_id,
        subject_type='chat',
        data={
            'user_id': user.id,
            'chat_id': chat_id,
            'message_id': metadata.get('message_id'),
            'model_id': metadata.get('model_id'),
            'url': f'{webui_url}/c/{chat_id}' if webui_url else f'/c/{chat_id}',
            'message': error,
        },
        message='Chat failed',
    )


# Let every wandering thought find its closing tag,
# and let the answer arrive before we forget the question.
DEFAULT_REASONING_TAGS = [
    ('<think>', '</think>'),
    ('<thinking>', '</thinking>'),
    ('<reason>', '</reason>'),
    ('<reasoning>', '</reasoning>'),
    ('<thought>', '</thought>'),
    ('<Thought>', '</Thought>'),
    ('<|begin_of_thought|>', '<|end_of_thought|>'),
    ('◁think▷', '◁/think▷'),
]

DEFAULT_SOLUTION_TAGS = [('<|begin_of_solution|>', '<|end_of_solution|>')]
DEFAULT_CODE_INTERPRETER_TAGS = [('<code_interpreter>', '</code_interpreter>')]


def _start_tag_pattern(start_tag: str) -> str:
    if start_tag.startswith('<') and start_tag.endswith('>'):
        return rf'<{re.escape(start_tag[1:-1])}(\s.*?)?>'
    return re.escape(start_tag)


def output_id(prefix: str) -> str:
    """Generate OR-style ID: prefix + 24-char hex UUID."""
    return f'{prefix}_{uuid4().hex[:24]}'


def build_machine_file_tool_result(
    tool_function_name: str,
    tool_function_params: dict,
    tool_result: Any,
    tool: dict | None,
    metadata: dict | None,
) -> dict | None:
    if isinstance(tool_result, (list, tuple)) and tool_result and isinstance(tool_result[0], dict):
        tool_result = tool_result[0]

    if tool_function_name != 'display_file' or not isinstance(tool_result, dict) or tool_result.get('exists') is False:
        return None

    tool_id = (tool or {}).get('tool_id', '')
    machine_id = metadata.get('machine_id') if metadata else None
    if is_machine_ref(tool_id):
        machine_id = strip_machine_prefix(tool_id)

    server_url = ((tool or {}).get('server') or {}).get('url')
    machine_selector = machine_id or server_url
    path = tool_result.get('path') or tool_function_params.get('path')
    if not machine_selector or not path:
        return None
    mime_type, _ = mimetypes.guess_type(path)
    mime_type = mime_type or 'application/octet-stream'
    page = tool_result.get('page') or tool_function_params.get('page')

    return {
        **tool_result,
        'type': 'file',
        'source': 'open_terminal',
        'exists': True,
        'displayed': tool_function_params.get('inline') is True,
        'machine_selector': machine_selector,
        **({'machine_id': machine_id} if machine_id else {}),
        **({'machine_url': server_url} if server_url and not machine_id else {}),
        'session_id': metadata.get('chat_id') if metadata else None,
        'path': path,
        'full_path': tool_result.get('full_path') or path,
        'name': tool_result.get('name') or os.path.basename(path),
        'mime_type': tool_result.get('mime_type') or tool_result.get('content_type') or mime_type,
        'content_type': tool_result.get('content_type') or tool_result.get('mime_type') or mime_type,
        **({'page': page} if page else {}),
    }


def tool_result_content(tool_result: Any) -> str:
    if not tool_result:
        return ''
    if isinstance(tool_result, (dict, list)):
        return JSONCodec.dumps(tool_result, ensure_ascii=False)
    return str(tool_result)


def append_to_text_field(item: dict, key: str, value: str) -> None:
    # Default: keep the existing field intact until concatenation succeeds.
    # Non-string values and str subclasses also use this path to preserve errors.
    if not ENABLE_CHAT_RESPONSE_STREAM_INPLACE_APPEND or type(item[key]) is not str or type(value) is not str:
        item[key] += value
        return

    # Opt-in: dropping the dict's reference lets CPython extend an unshared str
    # in place. Only a host that is already out of memory can leave the field empty.
    text = item[key]
    item[key] = ''
    text += value
    item[key] = text


def merge_streamed_reasoning_details(target: list, details) -> None:
    items = details if isinstance(details, list) else [details]
    for item in items:
        if not isinstance(item, dict):
            continue

        index = item.get('index')
        existing = (
            next((detail for detail in target if detail.get('index') == index), None)
            if isinstance(index, int)
            else None
        )
        if existing is None:
            target.append(dict(item))
            continue

        for key, value in item.items():
            if key in ('text', 'summary') and isinstance(value, str) and isinstance(existing.get(key), str):
                append_to_text_field(existing, key, value)
            else:
                existing[key] = value


CITATION_TOOL_NAMES = ('fetch_url', 'view_file', 'view_knowledge_file', 'query_knowledge_files', 'query_chat_files')


def get_citation_source_from_tool_result(
    tool_name: str, tool_params: dict, tool_result: str, tool_id: str = ''
) -> list[dict]:
    """
    Parse a tool's result and convert it to source dicts for citation display.

    Follows the source format conventions from get_sources_from_items:
    - source: file/item info object with id, name, type
    - document: list of document contents
    - metadata: list of metadata objects with source, file_id, name fields

    Returns a list of sources (usually one, but query_knowledge_files/query_chat_files may return multiple).
    """
    try:
        try:
            tool_result = JSONCodec.loads(tool_result)
        except (JSONCodec.JSONDecodeError, TypeError):
            pass  # keep tool_result as-is (e.g. fetch_url returns plain text)
        if isinstance(tool_result, dict) and 'error' in tool_result:
            return []

        if tool_name in ('view_knowledge_file', 'view_file'):
            if not isinstance(tool_result, dict):
                return []

            file_data = tool_result
            filename = file_data.get('filename', 'Unknown File')
            file_id = file_data.get('id', '')
            knowledge_name = file_data.get('knowledge_name', '')

            return [
                {
                    'source': {
                        'id': file_id,
                        'name': filename,
                        'type': 'file',
                    },
                    'document': [file_data.get('content', '')],
                    'metadata': [
                        {
                            'file_id': file_id,
                            'name': filename,
                            'source': filename,
                            **({'knowledge_name': knowledge_name} if knowledge_name else {}),
                        }
                    ],
                }
            ]

        elif tool_name == 'fetch_url':
            url = tool_params.get('url', '')
            content = tool_result if isinstance(tool_result, str) else str(tool_result)
            snippet = content[:500] + ('...' if len(content) > 500 else '')

            return [
                {
                    'source': {'name': url or 'fetch_url', 'id': url or 'fetch_url'},
                    'document': [snippet],
                    'metadata': [
                        {
                            'source': url,
                            'name': url,
                            'url': url,
                        }
                    ],
                }
            ]

        elif tool_name in ('query_knowledge_files', 'query_chat_files'):
            if not isinstance(tool_result, list):
                return []

            chunks = tool_result

            # Group chunks by source for better citation display
            # Each unique source becomes a separate source entry
            sources_by_file = {}

            for chunk in chunks:
                source_name = chunk.get('source', 'Unknown')
                file_id = chunk.get('file_id', '')
                note_id = chunk.get('note_id', '')
                chunk_type = chunk.get('type', 'file')
                content = chunk.get('content', '')

                # Use file_id or note_id as the key
                key = file_id or note_id or source_name

                if key not in sources_by_file:
                    sources_by_file[key] = {
                        'source': {
                            'id': file_id or note_id,
                            'name': source_name,
                            'type': chunk_type,
                        },
                        'document': [],
                        'metadata': [],
                        'distances': [],
                    }

                sources_by_file[key]['document'].append(content)
                sources_by_file[key]['metadata'].append(
                    {
                        'file_id': file_id,
                        'name': source_name,
                        'source': source_name,
                        **({'note_id': note_id} if note_id else {}),
                    }
                )
                if 'distance' in chunk:
                    sources_by_file[key]['distances'].append(chunk['distance'])

            # Return all grouped sources as a list
            if sources_by_file:
                return list(sources_by_file.values())

            # Empty result fallback
            return []

        else:
            # Fallback for other tools
            return [
                {
                    'source': {
                        'name': tool_name,
                        'type': 'tool',
                        'id': tool_id or tool_name,
                    },
                    'document': [str(tool_result)],
                    'metadata': [{'source': tool_name, 'name': tool_name}],
                }
            ]
    except Exception as e:
        log.exception(f'Error parsing tool result for {tool_name}: {e}')
        return [
            {
                'source': {'name': tool_name, 'type': 'tool'},
                'document': [str(tool_result)],
                'metadata': [{'source': tool_name}],
            }
        ]


def split_content_and_whitespace(content):
    content_stripped = content.rstrip()
    original_whitespace = content[len(content_stripped) :] if len(content) > len(content_stripped) else ''
    return content_stripped, original_whitespace


def is_opening_code_block(content):
    backtick_segments = content.split('```')
    # Even number of segments means the last backticks are opening a new block
    return len(backtick_segments) > 1 and len(backtick_segments) % 2 == 0


_OPENAI_TOOL_DISPLAY_NAMES = {
    'web_search_call': 'Web Search',
    'file_search_call': 'File Search',
    'computer_call': 'Computer Use',
}


class RetryableStreamError(Exception):
    def __init__(self, error: Any):
        self.error = error
        super().__init__(str(error))


class StreamFatalError(Exception):
    def __init__(self, error: Any):
        self.error = error
        super().__init__(str(error))


class ResponsesStreamState:
    def __init__(self, route_idx: int | None = None, route_url: str | None = None):
        self.started_at = time.monotonic()
        self.last_event_at = None
        self.seen_event = False
        self.completed = False
        self.failed = False
        self.last_event_type = None
        self.response_id = None
        self.last_sequence_number = None
        self.last_output_item_type = None
        self.last_output_item_status = None
        self.route_idx = route_idx
        self.route_url = route_url
        self.is_responses_stream = route_idx is not None or bool(route_url)

    def observe(self, data: dict, output: list):
        event_type = data.get('type', '')
        if not event_type.startswith('response.'):
            return

        now = time.monotonic()
        self.is_responses_stream = True
        self.seen_event = True
        self.last_event_at = now
        self.last_event_type = event_type

        sequence_number = data.get('sequence_number')
        if isinstance(sequence_number, int):
            self.last_sequence_number = sequence_number

        response = data.get('response')
        if isinstance(response, dict) and response.get('id'):
            self.response_id = response.get('id')

        response_id = data.get('response_id')
        if response_id:
            self.response_id = response_id

        item = data.get('item')
        if isinstance(item, dict):
            self.last_output_item_type = item.get('type')
            self.last_output_item_status = item.get('status')
        elif output:
            last_item = output[-1]
            if isinstance(last_item, dict):
                self.last_output_item_type = last_item.get('type')
                self.last_output_item_status = last_item.get('status')

        if event_type == 'response.completed':
            self.completed = True
        elif event_type == 'response.failed':
            self.failed = True

    def incomplete_error(self) -> dict | None:
        if not self.is_responses_stream or self.completed or self.failed:
            return None

        now = time.monotonic()
        last_event_age = None
        if self.last_event_at is not None:
            last_event_age = round(now - self.last_event_at, 3)

        if not self.seen_event:
            return {
                'code': 'stream_empty_eof',
                'message': 'Responses API stream ended before any response event was received.',
                'type': 'upstream_error',
                'last_event_type': None,
                'response_id': self.response_id,
                'last_sequence_number': self.last_sequence_number,
                'response_route_idx': self.route_idx,
                'response_route_url': self.route_url,
                'duration': round(now - self.started_at, 3),
                'idle': last_event_age,
            }

        return {
            'code': 'stream_incomplete_eof',
            'message': 'Responses API stream ended before response.completed.',
            'type': 'upstream_error',
            'last_event_type': self.last_event_type,
            'response_id': self.response_id,
            'last_sequence_number': self.last_sequence_number,
            'response_route_idx': self.route_idx,
            'response_route_url': self.route_url,
            'last_output_item_type': self.last_output_item_type,
            'last_output_item_status': self.last_output_item_status,
            'duration': round(now - self.started_at, 3),
            'idle': last_event_age,
        }


def _responses_stream_error_from_exception(
    error: Exception,
    responses_stream_state: ResponsesStreamState | None,
) -> dict | None:
    if responses_stream_state is not None:
        if responses_stream_state.completed:
            return None

        incomplete_error = responses_stream_state.incomplete_error()
        if incomplete_error:
            incomplete_error['transport_error'] = {
                'code': error.__class__.__name__,
                'message': str(error),
                'type': 'transport_error',
            }
            return incomplete_error

    return {
        'code': error.__class__.__name__,
        'message': str(error),
        'type': 'transport_error',
    }


def _responses_stream_cursor_from_error(
    error: Any,
    responses_stream_state: ResponsesStreamState | None = None,
) -> dict:
    cursor = {}

    if isinstance(error, dict):
        response_id = error.get('response_id')
        sequence_number = error.get('last_sequence_number')
        if sequence_number is None:
            sequence_number = error.get('response_sequence_number')

        values = {
            'response_id': response_id,
            'response_sequence_number': sequence_number,
            'response_route_idx': error.get('response_route_idx'),
            'response_route_url': error.get('response_route_url'),
        }
        cursor.update({key: value for key, value in values.items() if value is not None})

    if responses_stream_state is not None:
        fallback_values = {
            'response_id': responses_stream_state.response_id,
            'response_sequence_number': responses_stream_state.last_sequence_number,
            'response_route_idx': responses_stream_state.route_idx,
            'response_route_url': responses_stream_state.route_url,
        }
        for key, value in fallback_values.items():
            if value is not None and cursor.get(key) is None:
                cursor[key] = value

    return cursor


def _next_response_background_resume_attempt(
    attempts_by_response_id: dict[str, int],
    error: Any,
    max_attempts: int,
) -> int | None:
    if not isinstance(error, dict) or max_attempts <= 0:
        return None

    response_id = error.get('response_id')
    if not response_id:
        return None

    attempt = attempts_by_response_id.get(response_id, 0)
    if attempt >= max_attempts:
        return None

    attempt += 1
    attempts_by_response_id[response_id] = attempt
    return attempt


def _is_retryable_stream_error(error: Any) -> bool:
    if isinstance(error, dict):
        code = str(error.get('code', '')).lower()
        message = str(error.get('message', '')).lower()
        error_type = str(error.get('type', '')).lower()

        if code == 'response_failed' or error.get('last_event_type') == 'response.failed':
            return False

        if code in {'stream_read_error', 'stream_incomplete_eof', 'stream_empty_eof'}:
            return True

        if message in {'stream_read_error', 'stream_incomplete_eof', 'stream_empty_eof'}:
            return True

        if error_type == 'upstream_error' and (
            'stream' in code or 'stream' in message or 'read' in code or 'read' in message
        ):
            return True

        return False

    return 'stream_read_error' in str(error).lower()


def _count_stream_retry_visible_chars(output: list) -> int:
    total = 0

    for item in output or []:
        if not isinstance(item, dict):
            continue

        content = item.get('content')
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    text = part.get('text')
                    if isinstance(text, str):
                        total += len(text)

        for field in ('code', 'output', 'result', 'text'):
            value = item.get(field)
            if isinstance(value, str):
                total += len(value)

    return total


def _stream_retryable(output: list) -> bool:
    if _count_stream_retry_visible_chars(output) > CHAT_RESPONSE_STREAM_RETRY_VISIBLE_CHAR_LIMIT:
        return False

    blocked_item_types = {
        'open_webui:code_interpreter',
        'computer_call',
    }

    for item in output or []:
        if isinstance(item, dict) and item.get('type') in blocked_item_types:
            return False

    return True


def _output_item_text(item: dict) -> str:
    parts = []

    content = item.get('content')
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict):
                text = part.get('text')
                if isinstance(text, str):
                    parts.append(text)
    elif isinstance(content, str):
        parts.append(content)

    summary = item.get('summary')
    if isinstance(summary, list):
        for part in summary:
            if isinstance(part, dict):
                text = part.get('text')
                if isinstance(text, str):
                    parts.append(text)

    return ''.join(parts)


def _clean_output_for_contextual_retry(items: list) -> list:
    cleaned = []
    function_calls_by_call_id = {}

    for item in items or []:
        if not isinstance(item, dict):
            continue

        if item.get('type') != 'function_call':
            continue

        call_id = item.get('call_id')
        name = item.get('name')
        arguments = item.get('arguments')
        if call_id and name and str(arguments or '').strip():
            function_calls_by_call_id[call_id] = copy.deepcopy(item)

    for item in items or []:
        if not isinstance(item, dict):
            continue

        item_type = item.get('type')
        cloned = copy.deepcopy(item)

        if item_type == 'message':
            if not _output_item_text(cloned).strip():
                continue
            cloned['status'] = 'completed'
            cleaned.append(cloned)
            continue

        if item_type == 'reasoning':
            # Do not replay ordinary reasoning summaries as durable state.
            # If a provider exposes encrypted reasoning carry-over accepted by
            # CPA/OpenAI, add a separate allowlisted branch for that format.
            continue

        if item_type == 'function_call_output':
            call_id = cloned.get('call_id')
            call_item = function_calls_by_call_id.get(call_id)
            tool_name = call_item.get('name') if call_item else None

            if (
                call_id
                and call_item
                and tool_name in RESPONSES_API_CONTEXTUAL_RETRY_TOOL_ALLOWLIST
            ):
                cleaned.append(call_item)
                cleaned.append(cloned)
            continue

        if item_type == 'function_call':
            # Function calls are replayed only together with an allowlisted
            # completed function_call_output in the branch above.
            continue

        if item_type == 'web_search_call':
            if cloned.get('status') == 'completed':
                cleaned.append(cloned)
            continue

        # Fail closed for hosted tools and any unknown item shapes. Only the
        # explicit branches above are safe to replay into contextual retry.

    return cleaned


def _build_stream_resume_instruction(error: Any, retry_output: list) -> dict:
    last_text = ''
    for item in reversed(retry_output or []):
        if isinstance(item, dict) and item.get('type') == 'message':
            last_text = _output_item_text(item).strip()
            if last_text:
                break

    instruction = (
        'The previous streaming response was interrupted before a final '
        'response.completed event. Continue the same task from the context above. '
        'Do not repeat completed tool work. If the previous assistant message '
        'already contains partial prose, continue from the last unfinished point '
        'instead of restarting the answer.'
    )

    if last_text:
        instruction += f'\n\nLast partial assistant text:\n{last_text[-1200:]}'

    if isinstance(error, dict):
        instruction += (
            f"\n\nInterruption detail: {error.get('code') or 'stream_error'}; "
            f"last event: {error.get('last_event_type') or 'unknown'}."
        )

    return {'role': 'user', 'content': instruction}


def _format_openai_web_search_sources(sources: list) -> str:
    lines = []

    for idx, source in enumerate(sources, start=1):
        if isinstance(source, dict):
            url = source.get('url') or source.get('source') or ''
            title = (
                source.get('title')
                or source.get('name')
                or source.get('type')
                or url
                or f'Source {idx}'
            )

            if url:
                lines.append(f'{idx}. {title}\n   {url}')
            else:
                details = json.dumps(source, ensure_ascii=False)
                lines.append(f'{idx}. {title}\n   {details}')
        else:
            lines.append(f'{idx}. {source}')

    return '\n'.join(lines)


def _render_openai_tool_call_handler(item: dict, done: bool) -> str:
    """Render an OpenAI Responses API server-side tool item as a <details> block.

    Handles web_search_call, file_search_call, and computer_call items whose
    schemas are defined in the openai-python SDK (generated from OpenAPI spec).
    """
    item_type = item.get('type', '')
    call_id = item.get('id', '')
    display_name = _OPENAI_TOOL_DISPLAY_NAMES.get(item_type, item_type)

    # Build a short summary of what the tool did
    summary = ''
    arguments = ''
    if item_type == 'web_search_call':
        action = item.get('action', {})
        if isinstance(action, dict):
            arguments = json.dumps(
                {k: v for k, v in action.items() if k != 'sources'},
                ensure_ascii=False,
            )
            atype = action.get('type', '')
            if atype == 'search':
                queries = action.get('queries') or []
                query = action.get('query', '')
                summary = (
                    f'Search: {", ".join(str(q) for q in queries)}'
                    if queries
                    else (f'Search: {query}' if query else '')
                )
            elif atype == 'open_page':
                summary = f'Open page: {action.get("url", "")}' if action.get('url') else ''
            elif atype == 'find_in_page':
                summary = f'Find in page: {action.get("pattern", "")}' if action.get('pattern') else ''

            sources = action.get('sources') or []
            if isinstance(sources, list) and sources:
                sources_summary = _format_openai_web_search_sources(sources)
                summary = (
                    f'{summary}\n\nSources:\n{sources_summary}'
                    if summary
                    else f'Sources:\n{sources_summary}'
                )
    elif item_type == 'file_search_call':
        queries = item.get('queries', [])
        if queries:
            arguments = json.dumps({'queries': queries}, ensure_ascii=False)
        if queries:
            summary = f'Queries: {", ".join(str(q) for q in queries)}'
    elif item_type == 'computer_call':
        action = item.get('action')
        actions = item.get('actions')
        if isinstance(action, dict):
            arguments = json.dumps(action, ensure_ascii=False)
            summary = f'Action: {action.get("type", "unknown")}'
        elif isinstance(actions, list) and actions:
            arguments = json.dumps({'actions': actions}, ensure_ascii=False)
            summary = f'Actions: {", ".join(a.get("type", "?") for a in actions if isinstance(a, dict))}'

    escaped_name = html.escape(display_name)
    escaped_arguments = html.escape(arguments)
    if done:
        return f'<details type="tool_calls" done="true" id="{call_id}" name="{escaped_name}" arguments="{escaped_arguments}">\n<summary>Tool Executed</summary>\n{html.escape(summary)}\n</details>\n'
    return f'<details type="tool_calls" done="false" id="{call_id}" name="{escaped_name}" arguments="{escaped_arguments}">\n<summary>Executing...</summary>\n</details>\n'


def serialize_output(output: list) -> str:
    """
    Convert OR-aligned output items to HTML for display.
    For LLM consumption, use convert_output_to_messages() instead.
    """
    parts: list[str] = []

    # First pass: collect function_call_output items by call_id for lookup
    tool_outputs = {}
    for item in output:
        if item.get('type') == 'function_call_output':
            tool_outputs[item.get('call_id')] = item

    # Second pass: render items in order
    for idx, item in enumerate(output):
        item_type = item.get('type', '')

        if item_type == 'message':
            for content_part in item.get('content', []):
                if 'text' in content_part:
                    text = content_part.get('text', '').strip()
                    if text:
                        parts.append(text)

        elif item_type == 'function_call':
            call_id = item.get('call_id', '')
            name = item.get('name', '')
            arguments = item.get('arguments', '')

            result_item = tool_outputs.get(call_id)
            if result_item:
                result_parts: list[str] = []
                for result_output in result_item.get('output', []):
                    if 'text' in result_output:
                        output_text = result_output.get('text', '')
                        result_parts.append(str(output_text) if not isinstance(output_text, str) else output_text)
                result_text = ''.join(result_parts)
                files = result_item.get('files')
                embeds = result_item.get('embeds', '')

                parts.append(
                    f'<details type="tool_calls" done="true" id="{call_id}" name="{name}" arguments="{html.escape(json.dumps(arguments))}" files="{html.escape(json.dumps(files)) if files else ""}" embeds="{html.escape(json.dumps(embeds))}">\n<summary>Tool Executed</summary>\n{html.escape(json.dumps(result_text, ensure_ascii=False))}\n</details>'
                )
            else:
                parts.append(
                    f'<details type="tool_calls" done="false" id="{call_id}" name="{name}" arguments="{html.escape(json.dumps(arguments))}">\n<summary>Executing...</summary>\n</details>'
                )

        elif item_type == 'function_call_output':
            # Already handled inline with function_call above
            pass

        elif item_type in _OPENAI_TOOL_DISPLAY_NAMES:
            status = item.get('status', 'in_progress')
            done = status in ('completed', 'failed', 'incomplete') or idx != len(output) - 1
            parts.append(_render_openai_tool_call_handler(item, done).rstrip('\n'))

        elif item_type == 'reasoning':
            def collect_reasoning_text(parts: list) -> str:
                reasoning_parts = []
                for content_part in parts or []:
                    text = content_part.get('text', '')
                    if text and text.strip():
                        reasoning_parts.append(text.strip())
                return '\n\n'.join(reasoning_parts).strip()

            summary_reasoning = collect_reasoning_text(item.get('summary', []))
            body_reasoning = collect_reasoning_text(item.get('content', []))
            reasoning_content = summary_reasoning or body_reasoning
            has_visible_reasoning = bool(reasoning_content)

            duration = item.get('duration')
            status = item.get('status', 'in_progress')

            is_last_item = idx == len(output) - 1
            should_render_completed = has_visible_reasoning and (
                status == 'completed' or duration is not None or not is_last_item
            )
            should_render_placeholder = status != 'completed'

            if not should_render_completed and not should_render_placeholder:
                continue

            display = html.escape(
                '\n'.join(
                    (f'> {line}' if not line.startswith('>') else line) for line in reasoning_content.splitlines()
                )
            )

            if should_render_completed:
                summary_text = (
                    'Thought for less than a second'
                    if duration is not None and duration < 1
                    else f'Thought for {duration or 0} seconds'
                )
                parts.append(
                    f'<details type="reasoning" done="true" duration="{duration or 0}">\n<summary>{summary_text}</summary>\n{display}\n</details>'
                )
            else:
                parts.append(
                    f'<details type="reasoning" done="false">\n<summary>Thinking…</summary>\n{display}\n</details>'
                )

        elif item_type == 'open_webui:code_interpreter':
            # Code interpreter needs to inspect/mutate prior accumulated content
            # to strip trailing unclosed code fences — materialize only here.
            content = '\n'.join(parts)
            content_stripped, original_whitespace = split_content_and_whitespace(content)
            if is_opening_code_block(content_stripped):
                content = content_stripped.rstrip('`').rstrip() + original_whitespace
            else:
                content = content_stripped + original_whitespace

            # Re-split back into parts list after mutation
            parts = [content] if content else []

            # Render the code_interpreter item as a <details> block
            # so the frontend Collapsible renders "Analyzing..."/"Analyzed".
            code = item.get('code', '').strip()
            lang = item.get('lang', 'python')
            status = item.get('status', 'in_progress')
            duration = item.get('duration')
            is_last_item = idx == len(output) - 1

            # Build inner content: code block
            display = ''
            if code:
                display = f'```{lang}\n{code}\n```'

            # Build output attribute as HTML-escaped JSON for CodeBlock.svelte
            ci_output = item.get('output')
            output_attr = ''
            if ci_output:
                if isinstance(ci_output, dict):
                    output_json = json.dumps(ci_output, ensure_ascii=False)
                else:
                    output_json = json.dumps({'result': str(ci_output)}, ensure_ascii=False)
                output_attr = f' output="{html.escape(output_json)}"'

            if status == 'completed' or duration is not None or not is_last_item:
                parts.append(
                    f'<details type="code_interpreter" done="true" duration="{duration or 0}"{output_attr}>\n<summary>Analyzed</summary>\n{display}\n</details>'
                )
            else:
                parts.append(
                    f'<details type="code_interpreter" done="false"{output_attr}>\n<summary>Analyzing…</summary>\n{display}\n</details>'
                )

    return '\n'.join(parts).strip()


def normalize_responses_output_item(item: dict, previous_item: dict | None = None) -> dict:
    normalized_item = copy.deepcopy(item)

    if normalized_item.get("type") != "reasoning":
        return normalized_item

    normalized_item.pop("encrypted_content", None)
    normalized_item.setdefault("status", "in_progress")

    started_at = None
    if previous_item and isinstance(previous_item, dict):
        started_at = previous_item.get("started_at")
        if started_at is not None:
            normalized_item.setdefault("started_at", started_at)

        if previous_item.get("summary") and not normalized_item.get("summary"):
            normalized_item["summary"] = copy.deepcopy(previous_item["summary"])

        if previous_item.get("content") and not normalized_item.get("content"):
            normalized_item["content"] = copy.deepcopy(previous_item["content"])

    normalized_item.setdefault("started_at", time.time())
    return keep_reasoning_item_in_progress(normalized_item)


def is_transient_reasoning_placeholder(item: dict | None) -> bool:
    return (
        isinstance(item, dict)
        and item.get("type") == "reasoning"
        and item.get("_placeholder") is True
    )


def build_responses_reasoning_placeholder() -> dict:
    return {
        "type": "reasoning",
        "id": output_id("rs"),
        "status": "in_progress",
        "summary": [],
        "content": [],
        "started_at": time.time(),
        "_placeholder": True,
    }


def keep_reasoning_item_in_progress(item: dict) -> dict:
    if not isinstance(item, dict) or item.get("type") != "reasoning":
        return item

    item.pop("encrypted_content", None)
    item["status"] = "in_progress"
    item.pop("ended_at", None)
    item.pop("duration", None)
    return item


def finalize_output_items(output: list, ended_at: float | None = None) -> list:
    completed_at = ended_at or time.time()

    for item in output:
        if not isinstance(item, dict):
            continue

        item.pop("_placeholder", None)

        if item.get("type") == "reasoning":
            item.pop("encrypted_content", None)
            item["status"] = "completed"

            started_at = item.get("started_at")
            item["ended_at"] = item.get("ended_at", completed_at)
            item["duration"] = (
                max(0, int(item["ended_at"] - started_at))
                if started_at is not None
                else 0
            )
        elif item.get("status") == "in_progress":
            item["status"] = "completed"

    return output


def merge_responses_output_runtime_metadata(
    final_output: list,
    current_output: list,
) -> list:
    """Preserve local streaming metadata when Responses final output arrives.

    The Responses API final response.output contains the authoritative item
    content, but it does not include Open WebUI runtime fields such as
    started_at. Without merging those fields back in, completed reasoning
    blocks render as a zero-second thought even when the stream ran for minutes.
    """
    previous_by_id = {
        item.get("id"): item
        for item in current_output or []
        if isinstance(item, dict) and item.get("id")
    }

    merged_output = []
    for idx, item in enumerate(final_output or []):
        if not isinstance(item, dict):
            merged_output.append(item)
            continue

        merged_item = copy.deepcopy(item)
        previous_item = previous_by_id.get(item.get("id"))
        if previous_item is None and idx < len(current_output or []):
            candidate = current_output[idx]
            if isinstance(candidate, dict) and candidate.get("type") == item.get("type"):
                previous_item = candidate

        if isinstance(previous_item, dict):
            for key in ("started_at", "ended_at", "duration"):
                if merged_item.get(key) is None and previous_item.get(key) is not None:
                    merged_item[key] = previous_item[key]

            if merged_item.get("type") == "reasoning":
                for key in ("summary", "content"):
                    if not merged_item.get(key) and previous_item.get(key):
                        merged_item[key] = copy.deepcopy(previous_item[key])

        merged_output.append(merged_item)

    return merged_output


RESPONSES_TOOL_EVENT_TYPES = {
    'web_search_call',
    'file_search_call',
    'computer_call',
    'code_interpreter_call',
    'image_generation_call',
}


def handle_responses_tool_status_event(
    data: dict,
    current_output: list,
) -> tuple[list, dict | None]:
    event_type = data.get('type', '')
    event_parts = event_type.split('.')
    if len(event_parts) != 3:
        return current_output, None

    tool_type = event_parts[1]
    status = event_parts[2]
    if tool_type not in RESPONSES_TOOL_EVENT_TYPES:
        return current_output, None

    output_index = data.get('output_index')
    item_id = data.get('item_id')

    target_index = None
    if isinstance(output_index, int) and 0 <= output_index < len(current_output):
        target_index = output_index
    elif item_id:
        for idx, item in enumerate(current_output):
            if isinstance(item, dict) and item.get('id') == item_id:
                target_index = idx
                break

    status_map = {
        'in_progress': 'in_progress',
        'searching': 'in_progress',
        'completed': 'completed',
        'failed': 'failed',
        'incomplete': 'incomplete',
    }
    item_status = status_map.get(status)
    if item_status is None:
        return current_output, None

    new_output = list(current_output)
    incoming_item = data.get('item') if isinstance(data.get('item'), dict) else None

    if target_index is not None:
        item = new_output[target_index].copy()
        if incoming_item:
            item = deep_merge(item, incoming_item)
        item.setdefault('type', tool_type)
        if item_id:
            item.setdefault('id', item_id)
        item['status'] = item_status
        new_output[target_index] = item
    elif item_id:
        item = {
            'type': tool_type,
            'id': item_id,
            'status': item_status,
        }
        if incoming_item:
            item = deep_merge(item, incoming_item)
        new_output.append(item)
    else:
        return current_output, None

    return new_output, {}


def build_responses_web_search_status(item: dict) -> dict | None:
    if not isinstance(item, dict) or item.get('type') != 'web_search_call':
        return None

    action = item.get('action') if isinstance(item.get('action'), dict) else {}
    status = item.get('status', 'in_progress')
    done = status in ('completed', 'failed', 'incomplete')

    sources = action.get('sources') if isinstance(action.get('sources'), list) else []
    urls = []
    items = []

    def add_source(source):
        if isinstance(source, str):
            if source and source not in urls:
                urls.append(source)
            return

        if not isinstance(source, dict):
            return

        url = source.get('url') or source.get('source') or source.get('link') or ''
        title = source.get('title') or source.get('name') or url
        if not url:
            return

        if title and title != url:
            item_entry = {'link': url, 'title': title}
            if item_entry not in items:
                items.append(item_entry)
        elif url not in urls:
            urls.append(url)

    for source in sources:
        add_source(source)

    page_url = action.get('url')
    if page_url:
        add_source({'url': page_url, 'title': action.get('title') or page_url})

    queries = action.get('queries') if isinstance(action.get('queries'), list) else []
    query = action.get('query') or (str(queries[0]) if queries else '') or page_url or ''

    action_type = action.get('type', '')
    if status == 'failed':
        description = 'Web search failed'
    elif done and (items or urls):
        description = 'Searched {{count}} sites'
    elif query:
        description = 'Searching "{{searchQuery}}"'
    elif action_type == 'open_page':
        description = 'Opening web page'
    elif action_type == 'find_in_page':
        description = 'Searching within web page'
    else:
        description = 'Searching the web'

    status_data = {
        'action': 'web_search',
        'description': description,
        'done': done,
    }

    if item.get('id'):
        status_data['id'] = item.get('id')
    if query:
        status_data['query'] = query
    if items:
        status_data['items'] = items
    elif urls:
        status_data['urls'] = urls

    return status_data


def deep_merge(target, source):
    """
    Merge source into target recursively (returning new structure).
    - Dicts: Recursive merge.
    - Strings: Concatenation.
    - Others: Overwrite.
    """
    if isinstance(target, dict) and isinstance(source, dict):
        new_target = target.copy()
        for k, v in source.items():
            if k in new_target:
                new_target[k] = deep_merge(new_target[k], v)
            else:
                new_target[k] = v
        return new_target
    elif isinstance(target, str) and isinstance(source, str):
        return target + source
    else:
        return source


def extract_first_json_object(text: str) -> Optional[dict]:
    if not isinstance(text, str):
        return None

    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char != "{":
            continue

        try:
            value, _ = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue

        if isinstance(value, dict):
            return value

    return None


RESPONSE_COMPLETION_RESPONSE_FIELDS = ('error', 'id', 'output', 'usage')


def get_response_completion_event_data(event: dict) -> dict:
    """Build the data payload for response:completion events."""
    response = event.get('response')
    if not isinstance(response, dict):
        return event

    response_data = {key: response[key] for key in RESPONSE_COMPLETION_RESPONSE_FIELDS if key in response}

    return {
        **event,
        'response': response_data,
    }


def get_citation_ids(source: dict, source_ids: dict) -> list[int]:
    """
    Number a source's documents for citation and save the numbers with it.

    source_ids holds the numbers the chat has used so far, so a document keeps its
    number across turns and a new one takes the next. A number saved earlier wins:
    it is the one the model was shown.
    """
    saved_ids = source.get('citation_ids')
    saved_ids = saved_ids if isinstance(saved_ids, list) else []
    citation_ids = []
    for index, (_, meta) in enumerate(zip(source.get('document', []), source.get('metadata', []))):
        source_id = meta.get('source') or source.get('source', {}).get('id') or 'N/A'
        saved_id = saved_ids[index] if index < len(saved_ids) else None
        if type(saved_id) is int and saved_id > 0:
            source_ids[source_id] = saved_id
        elif source_id not in source_ids:
            source_ids[source_id] = max(source_ids.values(), default=0) + 1
        citation_ids.append(source_ids[source_id])
    source['citation_ids'] = citation_ids
    return citation_ids


def handle_responses_streaming_event(data: dict, current_output: list) -> tuple[list, dict | None]:
    # Default: no change
    # Note: treating current_output as immutable, but avoiding full deepcopy for perf.
    # We will shallow copy only if we need to modify the list structure or items.

    event_type = data.get('type', '')

    if event_type == 'response.output_item.added':
        item = data.get('item', {})
        output_index = data.get('output_index', len(current_output))
        if item:
            new_output = list(current_output)
            output_index = data.get('output_index', len(new_output))
            existing_index = next(
                (
                    idx
                    for idx, existing in enumerate(new_output)
                    if (item.get('id') and existing.get('id') == item.get('id'))
                    or (
                        item.get('call_id')
                        and existing.get('type') == item.get('type')
                        and existing.get('call_id') == item.get('call_id')
                    )
                ),
                None,
            )
            if existing_index is not None:
                new_output[existing_index] = normalize_responses_output_item(item, new_output[existing_index])
            elif isinstance(output_index, int) and 0 <= output_index < len(new_output):
                if is_transient_reasoning_placeholder(new_output[output_index]):
                    new_output[output_index] = normalize_responses_output_item(item, new_output[output_index])
                else:
                    new_output.insert(output_index, normalize_responses_output_item(item))
            else:
                new_output.append(normalize_responses_output_item(item))
            return new_output, None
        return handle_upstream_responses_event(data, current_output)

    elif event_type == 'response.content_part.added':
        part = data.get('part', {})
        output_index = data.get('output_index', len(current_output) - 1)

        if current_output and 0 <= output_index < len(current_output):
            new_output = list(current_output)
            # Copy the item to mutate it
            item = new_output[output_index].copy()
            new_output[output_index] = item

            if 'content' not in item:
                item['content'] = []
            else:
                # Copy content list
                item['content'] = list(item['content'])

            if item.get('type') == 'reasoning':
                # Reasoning items should not have content parts
                pass
            else:
                item['content'].append(part)
            return new_output, None
        return handle_upstream_responses_event(data, current_output)

    elif event_type == 'response.reasoning_summary_part.added':
        part = data.get('part', {})
        output_index = data.get('output_index', len(current_output) - 1)

        if current_output and 0 <= output_index < len(current_output):
            new_output = list(current_output)
            item = new_output[output_index].copy()
            new_output[output_index] = item

            if 'summary' not in item:
                item['summary'] = []
            else:
                item['summary'] = list(item['summary'])

            item['summary'].append(part)
            return new_output, None
        return handle_upstream_responses_event(data, current_output)

    elif event_type.startswith('response.') and event_type.endswith('.delta'):
        # Generic Delta Handling
        parts = event_type.split('.')
        if len(parts) >= 3:
            delta_type = parts[1]
            delta = data.get('delta', '')

            output_index = data.get('output_index', max(len(current_output) - 1, 0))

            # Chat Completions can start an item with a delta, without an added event.
            if output_index >= len(current_output):
                current_output = list(current_output)
                while len(current_output) <= output_index:
                    current_output.append(
                        {'type': 'message', 'status': 'in_progress', 'role': 'assistant', 'content': []}
                    )
                current_output[output_index].update(
                    id=data.get('item_id'),
                    type='reasoning'
                    if delta_type.startswith('reasoning')
                    else ('function_call' if delta_type == 'function_call_arguments' else 'message'),
                )

            if current_output and 0 <= output_index < len(current_output):
                new_output = list(current_output)
                item = new_output[output_index].copy()
                new_output[output_index] = item
                item_type = item.get('type', '')

                # Determine target field and object based on delta_type and item_type
                if delta_type == 'function_call_arguments':
                    key = 'arguments'
                    if item_type == 'function_call':
                        # Function call args are usually strings
                        item[key] = item.get(key, '') + str(delta)
                else:
                    # Generic handling, refined by item type below
                    pass

                    if item_type == 'message':
                        # Message items: "text"/"output_text" -> "text"
                        # "reasoning_text" -> Skipped (should use reasoning item)
                        if delta_type in ['text', 'output_text']:
                            key = 'text'
                        elif delta_type in ['reasoning_text', 'reasoning_summary_text']:
                            # Skip reasoning updates for message items
                            return new_output, None
                        else:
                            key = delta_type

                        content_index = data.get('content_index', 0)
                        if 'content' not in item:
                            item['content'] = []
                        else:
                            item['content'] = list(item['content'])
                        content_list = item['content']

                        while len(content_list) <= content_index:
                            content_list.append({'type': 'text', 'text': ''})

                        # Copy the part to mutate it
                        part = content_list[content_index].copy()
                        content_list[content_index] = part

                        current_val = part.get(key)
                        if current_val is None:
                            # Initialize based on delta type
                            current_val = {} if isinstance(delta, dict) else ''

                        part[key] = deep_merge(current_val, delta)

                    elif item_type == 'reasoning':
                        # Reasoning items: "reasoning_text"/"reasoning_summary_text" -> "text"
                        # "text"/"output_text" -> Skipped (should use message item)
                        if delta_type == 'reasoning_summary_text':
                            # Summary updates -> item['summary']
                            key = 'text'
                            summary_index = data.get('summary_index', 0)
                            if 'summary' not in item:
                                item['summary'] = []
                            else:
                                item['summary'] = list(item['summary'])
                            summary_list = item['summary']

                            while len(summary_list) <= summary_index:
                                summary_list.append({'type': 'summary_text', 'text': ''})

                            part = summary_list[summary_index].copy()
                            summary_list[summary_index] = part

                            target_val = part.get(key, '')
                            part[key] = deep_merge(target_val, delta)

                        elif delta_type == 'reasoning_text':
                            # Reasoning body updates -> item['content']
                            key = 'text'
                            content_index = data.get('content_index', 0)
                            if 'content' not in item:
                                item['content'] = []
                            else:
                                item['content'] = list(item['content'])
                            content_list = item['content']

                            while len(content_list) <= content_index:
                                # Reasoning content parts default to text
                                content_list.append({'type': 'text', 'text': ''})

                            part = content_list[content_index].copy()
                            content_list[content_index] = part

                            target_val = part.get(key, '')
                            part[key] = deep_merge(target_val, delta)

                        elif delta_type in ['text', 'output_text']:
                            return new_output, None
                        else:
                            # Fallback just in case other deltas target reasoning?
                            pass

                    else:
                        # Fallback for other item types
                        if delta_type in ['text', 'output_text']:
                            key = 'text'
                        else:
                            key = delta_type

                        current_val = item.get(key)
                        if current_val is None:
                            current_val = {} if isinstance(delta, dict) else ''
                        item[key] = deep_merge(current_val, delta)

                return new_output, None

        return handle_upstream_responses_event(data, current_output)

    elif (
        event_type.startswith('response.')
        and event_type.endswith('.done')
        and event_type != 'response.output_item.done'
    ):
        # Delta Events: response.content_part.done, response.text.done, etc.
        parts = event_type.split('.')
        if len(parts) >= 3:
            type_name = parts[1]

            # 1. Handle specific Delta "done" signals
            if type_name == 'content_part':
                # "Signaling that no further changes will occur to a content part"
                # If payloads contains the full part, we could update it.
                # Usually purely signaling in standard implementation, but we check payload.
                part = data.get('part')
                output_index = data.get('output_index', len(current_output) - 1)

                if part and current_output and 0 <= output_index < len(current_output):
                    new_output = list(current_output)
                    item = new_output[output_index].copy()
                    new_output[output_index] = item

                    if 'content' in item:
                        item['content'] = list(item['content'])
                        content_index = data.get('content_index', len(item['content']) - 1)
                        if 0 <= content_index < len(item['content']):
                            item['content'][content_index] = part
                            return new_output, {}
                return handle_upstream_responses_event(data, current_output)

            elif type_name == 'reasoning_summary_part':
                part = data.get('part')
                output_index = data.get('output_index', len(current_output) - 1)

                if part and current_output and 0 <= output_index < len(current_output):
                    new_output = list(current_output)
                    item = new_output[output_index].copy()
                    new_output[output_index] = item

                    if 'summary' in item:
                        item['summary'] = list(item['summary'])
                        summary_index = data.get('summary_index', len(item['summary']) - 1)
                        if 0 <= summary_index < len(item['summary']):
                            item['summary'][summary_index] = part
                            return new_output, {}
                return handle_upstream_responses_event(data, current_output)

            # 2. Generic Field Done (text.done, audio.done)
            if type_name not in ['completed', 'failed']:
                output_index = data.get('output_index', len(current_output) - 1)
                if current_output and 0 <= output_index < len(current_output):
                    key = (
                        'text'
                        if type_name
                        in [
                            'text',
                            'output_text',
                            'reasoning_text',
                            'reasoning_summary_text',
                        ]
                        else type_name
                    )
                    if type_name == 'function_call_arguments':
                        key = 'arguments'

                    if key in data:
                        final_value = data[key]
                        new_output = list(current_output)
                        item = new_output[output_index].copy()
                        new_output[output_index] = item
                        item_type = item.get('type', '')

                        if type_name == 'function_call_arguments':
                            if item_type == 'function_call':
                                item['arguments'] = final_value
                        elif item_type == 'message':
                            content_index = data.get('content_index', 0)
                            if 'content' in item:
                                item['content'] = list(item['content'])
                                if len(item['content']) > content_index:
                                    part = item['content'][content_index].copy()
                                    item['content'][content_index] = part
                                    part[key] = final_value
                        elif item_type == 'reasoning':
                            item['status'] = 'completed'
                        else:
                            item[key] = final_value

                        return new_output, {}

        return handle_upstream_responses_event(data, current_output)

    elif event_type == 'response.output_item.done':
        # Delta Event: Output item complete
        item = data.get('item')
        output_index = data.get('output_index', len(current_output) - 1)

        new_output = list(current_output)
        if item and 0 <= output_index < len(current_output):
            normalized_item = normalize_responses_output_item(
                item, current_output[output_index]
            )
            if normalized_item.get("type") == "reasoning":
                normalized_item = keep_reasoning_item_in_progress(normalized_item)
            new_output[output_index] = normalized_item
        elif item:
            normalized_item = normalize_responses_output_item(item)
            if normalized_item.get("type") == "reasoning":
                normalized_item = keep_reasoning_item_in_progress(normalized_item)
            new_output.append(normalized_item)
        return new_output, {}
    elif event_type == 'response.completed':
        # State Machine Event: Completed
        response_data = data.get('response', {})
        final_output = response_data.get('output')

        if isinstance(final_output, list) and final_output:
            new_output = merge_responses_output_runtime_metadata(final_output, current_output)
        else:
            new_output = copy.deepcopy(current_output)

        new_output = finalize_output_items(new_output)

        return new_output, {
            'usage': response_data.get('usage'),
            'done': True,
            'response_id': response_data.get('id'),
        }

    elif event_type == 'response.in_progress':
        # State Machine Event: In Progress
        # We could extract metadata if needed, but for now just acknowledge iteration
        return handle_upstream_responses_event(data, current_output)

    elif event_type.startswith('response.') and any(
        event_type.startswith(f'response.{tool_type}.') for tool_type in RESPONSES_TOOL_EVENT_TYPES
    ):
        return handle_responses_tool_status_event(data, current_output)

    elif event_type == 'response.failed':
        # State Machine Event: Failed
        response_data = data.get('response') if isinstance(data.get('response'), dict) else {}
        error = response_data.get('error') or data.get('error')
        if not error:
            error = {
                'code': 'response_failed',
                'message': 'Responses API emitted response.failed.',
                'type': 'upstream_error',
            }
        if isinstance(error, dict):
            error.setdefault('last_event_type', 'response.failed')
            response_id = response_data.get('id') or data.get('response_id')
            if response_id:
                error.setdefault('response_id', response_id)
            sequence_number = data.get('sequence_number')
            if isinstance(sequence_number, int):
                error.setdefault('last_sequence_number', sequence_number)
        return current_output, {'error': error}

    elif event_type == 'error':
        return current_output, {'error': data}

    else:
        return handle_upstream_responses_event(data, current_output)


def get_source_context(sources: list, source_ids: dict = None, include_content: bool = True) -> str:
    """
    Build <source> tag context string from citation sources.
    """
    context_string = ''
    if source_ids is None:
        source_ids = {}
    for source in sources:
        citation_ids = get_citation_ids(source, source_ids)
        for doc, meta, citation_id in zip(source.get('document', []), source.get('metadata', []), citation_ids):
            src_name = source.get('source', {}).get('name')
            src_type = source.get('source', {}).get('type')
            src_rid = source.get('source', {}).get('id') if src_type != 'text' else None
            body = doc if include_content else ''
            extra_attrs = ''
            for key, value in filter_source_metadata(meta).items():
                if key in ('id', 'name', 'resource-type', 'resource-id'):
                    continue
                extra_attrs += f' {key}="{html.escape(str(value))}"'
            context_string += (
                f'<source id="{citation_id}"'
                + (f' name="{src_name}"' if src_name else '')
                + (f' resource-type="{src_type}"' if src_type else '')
                + (f' resource-id="{src_rid}"' if src_rid else '')
                + extra_attrs
                + f'>{body}</source>\n'
            )
    return context_string


async def apply_source_context_to_messages(
    request: Request,
    messages: list,
    sources: list,
    source_ids: dict,
    user_message: str,
    include_content: bool = True,
) -> list:
    """
    Build source context from citation sources and apply to messages.
    Uses RAG template to format context for model consumption.

    When include_content is False, emit <source> tags with id/name but no
    document body — useful when the content is already present elsewhere
    (e.g. in a tool result message) and only citation markers are needed.
    """
    if not sources or not user_message:
        return messages

    context = get_source_context(sources, source_ids, include_content=include_content)

    context = context.strip()
    if not context:
        return messages

    if RAG_SYSTEM_CONTEXT:
        return add_or_update_system_message(
            await rag_template(await Config.get('rag.template'), context, user_message),
            messages,
            append=True,
        )
    else:
        return add_or_update_user_message(
            await rag_template(await Config.get('rag.template'), context, user_message),
            messages,
            append=False,
        )


async def tool_result_with_citations(name, params, result, tool, model, source_ids, user_message, event_emitter) -> str:
    content = tool_result_content(result)
    capabilities = model.get('info', {}).get('meta', {}).get('capabilities') or {}
    if not capabilities.get('citations', True) or name not in CITATION_TOOL_NAMES or not result:
        return content
    try:
        sources = get_citation_source_from_tool_result(name, params, result, (tool or {}).get('tool_id', ''))
    except Exception as e:
        log.exception(f'Error extracting citation source: {e}')
        return content
    if sources:
        # Number the sources before they are emitted, so the saved message keeps the numbers.
        context = get_source_context(sources, source_ids, include_content=False).strip()
        if event_emitter:
            for source in sources:
                await event_emitter({'type': 'source', 'data': source})
        if context:
            citation_context = await rag_template(await Config.get('rag.template'), context, user_message or '')
            # Save markers with this result so later requests replay the same prefix.
            content = f'{content}\n\n{citation_context}'
    return content


BASE64_IMAGE_DATA_URI_RE = re.compile(r'data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/]+={0,2}', re.IGNORECASE)


def extract_base64_images(value: Any, files: list) -> Any:
    """Move base64 image data URIs out of a tool result so they do not reach the model as text."""
    if isinstance(value, str):
        if BASE64_IMAGE_DATA_URI_RE.fullmatch(value):
            files.append({'type': 'image', 'url': value})
            return '[image]'
        return value
    if isinstance(value, dict):
        return {key: extract_base64_images(item, files) for key, item in value.items()}
    if isinstance(value, list):
        return [extract_base64_images(item, files) for item in value]
    if isinstance(value, tuple):
        return tuple(extract_base64_images(item, files) for item in value)
    return value


async def store_tool_result_image(request, image_url, metadata, user):
    """Keep saved tool images out of chat JSON, falling back to inline data if storage fails."""
    metadata = metadata or {}
    if (
        not isinstance(image_url, str)
        or not image_url.startswith('data:image/')
        or not is_saved_chat_id(metadata.get('chat_id'))
    ):
        return image_url

    try:
        stored_url = await get_file_url_from_base64(
            request,
            image_url,
            {key: metadata.get(key) for key in ('chat_id', 'message_id', 'session_id')},
            user,
        )
        return stored_url or image_url
    except Exception:
        log.warning('Could not store tool image; retaining inline image')
        return image_url


async def process_tool_result(
    request,
    tool_function_name,
    tool_result,
    tool_type,
    metadata=None,
    user=None,
):
    tool_result_embeds = []
    if isinstance(tool_result, MCPAppResult):
        tool_result_embeds.append(tool_result.embed)
        tool_result = tool_result.context
    EXTERNAL_TOOL_TYPES = ('external', 'action', 'terminal')

    # Support (HTMLResponse, result_context) tuples: the optional second
    # element lets tool authors provide the LLM with actionable context
    # about the generated embed instead of the generic fallback message.
    result_context = None
    if isinstance(tool_result, tuple) and len(tool_result) == 2 and isinstance(tool_result[0], HTMLResponse):
        tool_result, result_context = tool_result

    if isinstance(tool_result, HTMLResponse):
        content_disposition = tool_result.headers.get('Content-Disposition', '')
        if 'inline' in content_disposition:
            content = tool_result.body.decode('utf-8', 'replace')
            tool_result_embeds.append(content)

            if 200 <= tool_result.status_code < 300:
                if result_context is not None and isinstance(result_context, (str, dict, list)):
                    tool_result = result_context
                else:
                    tool_result = {
                        'status': 'success',
                        'code': 'ui_component',
                        'message': f'{tool_function_name}: Embedded UI result is active and visible to the user.',
                    }
            elif 400 <= tool_result.status_code < 500:
                tool_result = {
                    'status': 'error',
                    'code': 'ui_component',
                    'message': f'{tool_function_name}: Client error {tool_result.status_code} from embedded UI result.',
                }
            elif 500 <= tool_result.status_code < 600:
                tool_result = {
                    'status': 'error',
                    'code': 'ui_component',
                    'message': f'{tool_function_name}: Server error {tool_result.status_code} from embedded UI result.',
                }
            else:
                tool_result = {
                    'status': 'error',
                    'code': 'ui_component',
                    'message': f'{tool_function_name}: Unexpected status code {tool_result.status_code} from embedded UI result.',
                }
        else:
            tool_result = tool_result.body.decode('utf-8', 'replace')

    elif tool_type in EXTERNAL_TOOL_TYPES and isinstance(tool_result, tuple):
        tool_result, tool_response_headers = tool_result

        try:
            if not isinstance(tool_response_headers, dict):
                tool_response_headers = dict(tool_response_headers)
        except Exception as e:
            tool_response_headers = {}
            log.debug(e)

        if tool_response_headers and isinstance(tool_response_headers, dict):
            content_disposition = tool_response_headers.get(
                'Content-Disposition',
                tool_response_headers.get('content-disposition', ''),
            )

            if 'inline' in content_disposition:
                content_type = tool_response_headers.get(
                    'Content-Type',
                    tool_response_headers.get('content-type', ''),
                )
                location = tool_response_headers.get(
                    'Location',
                    tool_response_headers.get('location', ''),
                )

                if 'text/html' in content_type:
                    # Support (html_content, result_context) nested tuple
                    result_context = None
                    html_content = tool_result
                    if isinstance(tool_result, (tuple, list)) and len(tool_result) == 2:
                        html_content, result_context = tool_result

                    # Display as iframe embed
                    tool_result_embeds.append(html_content)
                    if result_context is not None and isinstance(result_context, (str, dict, list)):
                        tool_result = result_context
                    else:
                        tool_result = {
                            'status': 'success',
                            'code': 'ui_component',
                            'message': f'{tool_function_name}: Embedded UI result is active and visible to the user.',
                        }
                elif location:
                    # Support (html_content, result_context) nested tuple for location embeds
                    result_context = None
                    if isinstance(tool_result, (tuple, list)) and len(tool_result) == 2:
                        _, result_context = tool_result

                    tool_result_embeds.append(location)
                    if result_context is not None and isinstance(result_context, (str, dict, list)):
                        tool_result = result_context
                    else:
                        tool_result = {
                            'status': 'success',
                            'code': 'ui_component',
                            'message': f'{tool_function_name}: Embedded UI result is active and visible to the user.',
                        }

    tool_result_files = []

    # Detect base64 image data URIs from tool results (e.g. binary image
    # responses from execute_tool_server).  Move the data URI to
    # tool_result_files and replace tool_result with a text summary.
    if isinstance(tool_result, str) and tool_result.startswith('data:image/'):
        tool_result_files.append({'type': 'image', 'url': tool_result})
        tool_result = f'{tool_function_name}: Image file read successfully.'

    if isinstance(tool_result, list):
        if tool_type == 'mcp':  # MCP
            tool_response = []
            for item in tool_result:
                if isinstance(item, dict):
                    if item.get('type') == 'text':
                        text = item.get('text', '')
                        if isinstance(text, str):
                            try:
                                text = JSONCodec.loads(text)
                            except JSONCodec.JSONDecodeError:
                                pass
                        tool_response.append(text)
                    elif item.get('type') in ['image', 'audio']:
                        file_url = await get_file_url_from_base64(
                            request,
                            f'data:{item.get("mimeType")};base64,{item.get("data", item.get("blob", ""))}',
                            {
                                'chat_id': metadata.get('chat_id', None),
                                'message_id': metadata.get('message_id', None),
                                'session_id': metadata.get('session_id', None),
                            },
                            user,
                        )

                        tool_result_files.append(
                            {
                                'type': item.get('type', 'data'),
                                'url': file_url,
                            }
                        )
                    elif item.get('type') == 'resource':
                        resource = item.get('resource', {})
                        text = resource.get('text', '')
                        if isinstance(text, str) and text:
                            try:
                                text = JSONCodec.loads(text)
                            except JSONCodec.JSONDecodeError:
                                pass
                            tool_response.append(text)
                        elif resource.get('blob'):
                            resource_mime_type = resource.get('mimeType') or 'application/octet-stream'
                            resource_blob = resource.get('blob', '')
                            if resource_mime_type.startswith('image/'):
                                tool_result_files.append(
                                    {
                                        'type': 'image',
                                        'url': f'data:{resource_mime_type};base64,{resource_blob}',
                                    }
                                )
                            else:
                                resource_uri = resource.get('uri', 'resource')
                                tool_response.append(
                                    f'[Resource: {resource_uri}] (binary data, mimeType: {resource_mime_type})'
                                )
                        elif resource.get('uri'):
                            tool_response.append(resource.get('uri'))
            tool_result = tool_response[0] if len(tool_response) == 1 else tool_response
        else:  # OpenAPI
            # Images are left to extract_base64_images below, which attaches them so the model can see them.
            for item in list(tool_result):
                if isinstance(item, str) and item.startswith('data:') and not BASE64_IMAGE_DATA_URI_RE.fullmatch(item):
                    tool_result_files.append(
                        {
                            'type': 'data',
                            'content': item,
                        }
                    )
                    tool_result.remove(item)

    tool_result = extract_base64_images(tool_result, tool_result_files)

    if isinstance(tool_result, list):
        tool_result = {'results': tool_result}

    if isinstance(tool_result, dict) or isinstance(tool_result, list):
        tool_result = json.dumps(tool_result, separators=(',', ':'), ensure_ascii=False)

    # Safety: ensure tool_result is always a string (or None) to prevent
    # downstream TypeError when concatenating (e.g. if an upstream callable
    # returned a tuple that was not unpacked by the branches above).
    if tool_result is not None and not isinstance(tool_result, str):
        if isinstance(tool_result, tuple):
            # execute_tool_server returns (data, headers); unpack the data part
            tool_result = (
                json.dumps(tool_result[0], separators=(',', ':'), ensure_ascii=False) if len(tool_result) > 0 else ''
            )
        else:
            tool_result = str(tool_result)

    max_chars = await Config.get('tools.output_max_chars')
    if max_chars and tool_result and len(tool_result) > max_chars:
        note = f'Truncated: {len(tool_result)} characters, limit {max_chars}'
        # Machine tools read the saved file, so saving their results would only copy it again.
        if tool_type != 'terminal':
            path = await save_tool_result_to_machine(request, user, metadata, tool_result)
            if path:
                note += f', full result saved to {path} on the machine'
        tool_result = f'{tool_result[:max_chars]}\n\n[{note}]'

    return tool_result, tool_result_files, tool_result_embeds


def parse_machine_tool_result(tool_result: Any) -> dict:
    try:
        result = JSONCodec.loads(tool_result)
    except (JSONCodec.JSONDecodeError, TypeError):
        return {}
    return result if isinstance(result, dict) else {}


async def machine_event_handler(
    tool_function_name: str,
    tool_function_params: dict,
    tool_result,
    event_emitter,
):
    """Emit machine:* events for Open Terminal tools.

    - display_file  → emits 'machine:display_file' to open the file preview.
    - write_file / replace_file_content → emits 'machine:write_file' to refresh.
    - run_command → emits 'machine:run_command' with cwd to refresh if relevant.
    """
    if not event_emitter:
        return

    if tool_function_name == 'display_file':
        if tool_function_params.get('inline') is True:
            return
        result = parse_machine_tool_result(tool_result)
        # Open Terminal resolves the argument against the session cwd, so prefer its resolved path
        path = result.get('path') or tool_function_params.get('path', '')
        if not path:
            return
        # Only open the viewer for existing files that are not displayed inline.
        if result.get('exists') is False or result.get('displayed') is True:
            return
        page = tool_function_params.get('page')

        await event_emitter(
            {
                'type': f'machine:{tool_function_name}',
                'data': {
                    'path': path,
                    **({'page': page} if page else {}),
                },
            }
        )
    elif tool_function_name in ('write_file', 'replace_file_content'):
        result = parse_machine_tool_result(tool_result)
        path = result.get('path') or tool_function_params.get('path', '')
        if not path:
            return
        await event_emitter(
            {
                'type': f'machine:{tool_function_name}',
                'data': {'path': path},
            }
        )
    elif tool_function_name == 'run_command':
        await event_emitter(
            {
                'type': 'machine:run_command',
                'data': {},
            }
        )


async def chat_completion_tools_handler(
    request: Request, body: dict, extra_params: dict, user: UserModel, models, tools
) -> tuple[dict, dict]:
    async def get_content_from_response(response) -> Optional[str]:
        content = None
        if hasattr(response, 'body_iterator'):
            async for chunk in response.body_iterator:
                data = JSONCodec.loads(chunk.decode('utf-8', 'replace'))
                content = data['choices'][0]['message']['content']

            # Cleanup any remaining background tasks if necessary
            if response.background is not None:
                await response.background()
        else:
            content = response['choices'][0]['message']['content']
        return content

    def get_tools_function_calling_payload(messages, task_model_id, content):
        user_message = get_last_user_message(messages)

        if user_message and messages and messages[-1]['role'] == 'user':
            # Remove the last user message to avoid duplication
            messages = messages[:-1]

        recent_messages = messages[-4:] if len(messages) > 4 else messages
        chat_history = '\n'.join(
            f'{message["role"].upper()}: """{get_content_from_message(message) or ""}"""' for message in recent_messages
        )

        prompt = f'History:\n{chat_history}\nQuery: {user_message}' if chat_history else f'Query: {user_message}'

        return {
            'model': task_model_id,
            'messages': [
                {'role': 'system', 'content': content},
                {'role': 'user', 'content': prompt},
            ],
            'stream': False,
            'metadata': {'task': str(TASKS.FUNCTION_CALLING)},
        }

    event_caller = extra_params['__event_call__']
    event_emitter = extra_params['__event_emitter__']
    metadata = extra_params['__metadata__']

    # One batched SELECT instead of four sequential round trips.
    task_config = await Config.get_many(
        'task.model.default',
        'task.model.external',
        'task.tools.prompt_template',
    )
    task_model_id = get_task_model_id(
        body['model'],
        task_config.get('task.model.default'),
        task_config.get('task.model.external'),
        models,
    )

    skip_files = False
    sources = []

    specs = [tool['spec'] for tool in tools.values()]
    tools_specs = JSONCodec.dumps(specs, ensure_ascii=False)

    tools_prompt_template = task_config.get('task.tools.prompt_template')
    if tools_prompt_template != '':
        template = tools_prompt_template
    else:
        template = DEFAULT_TOOLS_FUNCTION_CALLING_PROMPT_TEMPLATE

    tools_function_calling_prompt = tools_function_calling_generation_template(template, tools_specs)
    payload = get_tools_function_calling_payload(body['messages'], task_model_id, tools_function_calling_prompt)

    try:
        response = await generate_chat_completion(request, form_data=payload, user=user)
        log.debug('response=%r', response)
        content = await get_content_from_response(response)
        log.debug('content=%r', content)

        if not content:
            return body, {}

        try:
            content = content[content.find('{') : content.rfind('}') + 1]
            if not content:
                raise Exception('No JSON object found in the response')

            result = JSONCodec.loads(content)

            async def tool_call_handler(tool_call):
                nonlocal skip_files

                log.debug('tool_call=%r', tool_call)

                tool_function_name = tool_call.get('name', None)
                if tool_function_name not in tools:
                    log.warning(f'Tool "{tool_function_name}" not found')
                    return

                tool_function_params = tool_call.get('parameters', {})

                tool = None
                tool_type = ''

                try:
                    tool_function_params, tool_result, tool, tool_type = await execute_tool_call(
                        body,
                        {**metadata, 'tools': tools},
                        event_caller,
                        {'name': tool_function_name, 'arguments': tool_function_params, 'call_id': str(uuid4())},
                    )

                except Exception as e:
                    tool_result = {'error': str(e)}

                tool_result, tool_result_files, tool_result_embeds = await process_tool_result(
                    request,
                    tool_function_name,
                    tool_result,
                    tool_type,
                    metadata,
                    user,
                )

                if event_emitter:
                    await machine_event_handler(
                        tool_function_name,
                        tool_function_params,
                        tool_result,
                        event_emitter,
                    )

                    if tool_result_files:
                        for file_item in tool_result_files:
                            if file_item.get('type') == 'image':
                                file_item['url'] = await store_tool_result_image(
                                    request, file_item.get('url'), metadata, user
                                )

                        await event_emitter(
                            {
                                'type': 'files',
                                'data': {
                                    'files': tool_result_files,
                                },
                            }
                        )

                    if tool_result_embeds:
                        await event_emitter(
                            {
                                'type': 'embeds',
                                'data': {
                                    'embeds': tool_result_embeds,
                                },
                            }
                        )

                if tool_result:
                    tool = tools[tool_function_name]
                    tool_id = tool.get('tool_id', '')

                    tool_name = f'{tool_id}/{tool_function_name}' if tool_id else f'{tool_function_name}'

                    # Citation is enabled for this tool
                    sources.append(
                        {
                            'source': {
                                'name': (f'{tool_name}'),
                            },
                            'document': [str(tool_result)],
                            'metadata': [
                                {
                                    'source': (f'{tool_name}'),
                                    'parameters': tool_function_params,
                                }
                            ],
                            'tool_result': True,
                        }
                    )

                    if tools[tool_function_name].get('metadata', {}).get('file_handler', False):
                        skip_files = True

            # check if "tool_calls" in result
            if result.get('tool_calls'):
                for tool_call in result.get('tool_calls'):
                    await tool_call_handler(tool_call)
            else:
                await tool_call_handler(result)

        except Exception as e:
            log.debug('Error: %s', e)
            content = None
    except Exception as e:
        log.debug('Error: %s', e)
        content = None

    log.debug('tool_contexts: %s', sources)

    if skip_files and 'files' in body.get('metadata', {}):
        del body['metadata']['files']

    return body, {'sources': sources}


async def chat_web_search_handler(request: Request, form_data: dict, extra_params: dict, user):
    event_emitter = extra_params['__event_emitter__']
    await event_emitter(
        {
            'type': 'status',
            'data': {
                'action': 'web_search',
                'description': 'Searching the web',
                'done': False,
            },
        }
    )

    messages = form_data['messages']
    user_message = get_last_user_message(messages)

    queries = []
    try:
        res = await generate_queries(
            request,
            {
                'model': form_data['model'],
                'messages': messages,
                'prompt': user_message,
                'type': 'web_search',
                'chat_id': extra_params.get('__chat_id__'),
            },
            user,
        )

        # generate_queries returns a JSONResponse on error (e.g. model not
        # found, chat completion failure).  Extract the error detail and
        # re-raise so the outer except block falls back to using the raw
        # user message as the search query.
        if isinstance(res, JSONResponse):
            try:
                error_body = JSONCodec.loads(res.body)
                detail = error_body.get('detail', 'Query generation failed')
            except Exception:
                detail = 'Query generation failed'
            raise Exception(detail)

        response = res['choices'][0]['message']['content']

        try:
            bracket_start = response.rfind('{')
            bracket_end = response.rfind('}') + 1

            if bracket_start == -1 or bracket_end == -1:
                raise Exception('No JSON object found in the response')

            response = response[bracket_start:bracket_end]
            queries = JSONCodec.loads(response)
            queries = queries.get('queries', [])
        except Exception as e:
            queries = [response]

        if ENABLE_QUERIES_CACHE:
            request.state.cached_queries = queries

    except Exception as e:
        log.exception(e)
        queries = [user_message or '']

    # Check if generated queries are empty
    if len(queries) == 1 and queries[0].strip() == '':
        queries = [user_message or '']

    # Check if queries are not found
    if len(queries) == 0:
        await event_emitter(
            {
                'type': 'status',
                'data': {
                    'action': 'web_search',
                    'description': 'No search query generated',
                    'done': True,
                },
            }
        )
        return form_data

    await event_emitter(
        {
            'type': 'status',
            'data': {
                'action': 'web_search_queries_generated',
                'queries': queries,
                'done': False,
            },
        }
    )

    try:
        results = await process_web_search(
            request,
            SearchForm(queries=queries),
            user=user,
        )

        if results:
            files = form_data.get('files', [])

            if results.get('collection_names'):
                for col_idx, collection_name in enumerate(results.get('collection_names')):
                    files.append(
                        {
                            'collection_name': collection_name,
                            'name': ', '.join(queries),
                            'type': 'web_search',
                            'urls': results['filenames'],
                            'queries': queries,
                        }
                    )
            elif results.get('docs'):
                # Invoked when bypass embedding and retrieval is set to True
                docs = results['docs']
                files.append(
                    {
                        'docs': docs,
                        'name': ', '.join(queries),
                        'type': 'web_search',
                        'urls': results['filenames'],
                        'queries': queries,
                    }
                )

            form_data['files'] = files

            await event_emitter(
                {
                    'type': 'status',
                    'data': {
                        'action': 'web_search',
                        'description': 'Searched {{count}} sites',
                        'urls': results['filenames'],
                        'items': results.get('items', []),
                        'done': True,
                    },
                }
            )
        else:
            await event_emitter(
                {
                    'type': 'status',
                    'data': {
                        'action': 'web_search',
                        'description': 'No search results found',
                        'done': True,
                        'error': True,
                    },
                }
            )

    except Exception as e:
        log.exception(e)
        detail = e.detail if isinstance(e, HTTPException) else None
        await event_emitter(
            {
                'type': 'status',
                'data': {
                    'action': 'web_search',
                    'description': (str(detail) if detail else 'An error occurred while searching the web'),
                    'queries': queries,
                    'done': True,
                    'error': True,
                },
            }
        )

    return form_data


def get_images_from_messages(message_list):
    images = []

    for message in reversed(message_list):
        message_images = []
        for file in message.get('files', []):
            if file.get('type') == 'image':
                message_images.append(file.get('url'))
            elif is_raster_image_content_type(file.get('content_type')):
                message_images.append(file.get('url'))

        if message_images:
            images.append(message_images)

    return images


async def get_image_urls(delta_images, request, metadata, user) -> list[str]:
    if not isinstance(delta_images, list):
        return []

    image_urls = []
    for img in delta_images:
        if not isinstance(img, dict) or img.get('type') != 'image_url':
            continue

        url = img.get('image_url', {}).get('url')
        if not url:
            continue

        if re.match(r'data:image/\w+;base64', url):
            url = await get_image_url_from_base64(request, url, metadata, user)

        image_urls.append(url)

    return image_urls


def has_attached_file_context(messages: list) -> bool:
    for message in messages or []:
        content = message.get('content', '') if isinstance(message, dict) else ''
        if isinstance(content, str):
            if '<attached_files>' in content:
                return True
        elif isinstance(content, list):
            for part in content:
                if (
                    isinstance(part, dict)
                    and part.get('type') == 'text'
                    and '<attached_files>' in part.get('text', '')
                ):
                    return True
    return False


def add_file_context(messages: list) -> list:
    """
    Replay attachment references beside their original user messages for native tools.
    """

    def format_file_tag(file):
        attrs = {'type': file.get('type', 'file'), 'id': file.get('id') or file.get('url')}
        attrs.update({key: file[key] for key in ('url', 'content_type', 'name') if file.get(key)})
        return (
            '<file ' + ' '.join(f'{key}="{html.escape(str(value), quote=True)}"' for key, value in attrs.items()) + '/>'
        )

    for message in messages:
        if message.get('role') != 'user':
            continue
        # Notes, collections, and chats can be addressed by ID without a URL.
        attached_files = [
            file
            for file in message.get('files', [])
            if isinstance(file, dict)
            and (
                (isinstance(file.get('url'), str) and file['url'] and not file['url'].startswith('data:'))
                or (file.get('type') in ('chat', 'note', 'collection') and file.get('id'))
            )
        ]
        if not attached_files:
            continue

        file_tags = [format_file_tag(file) for file in attached_files]
        file_context = '<attached_files>\n' + '\n'.join(file_tags) + '\n</attached_files>\n\n'

        content = message.get('content', '')
        if isinstance(content, list):
            message['content'] = [{'type': 'text', 'text': file_context}] + content
        else:
            message['content'] = file_context + content

    return messages


async def chat_image_generation_handler(request: Request, form_data: dict, extra_params: dict, user):
    metadata = extra_params.get('__metadata__', {})
    chat_id = metadata.get('chat_id', None)
    __event_emitter__ = extra_params.get('__event_emitter__', None)

    if not chat_id or not isinstance(chat_id, str) or not __event_emitter__:
        return form_data

    is_channel_chat = chat_id.startswith('channel:')
    image_metadata = {
        'message_id': metadata.get('message_id', None),
        **({'channel_id': chat_id.removeprefix('channel:')} if is_channel_chat else {'chat_id': chat_id}),
    }
    machine_metadata = {**metadata, 'machine_id': machine_id_of(form_data)}

    if not is_saved_chat_id(chat_id):
        message_list = form_data.get('messages', [])
    else:
        chat = await Chats.get_accessible_chat_by_id(chat_id, user, permission='write')

        messages_map = chat.chat.get('history', {}).get('messages', {})
        message_id = metadata.get('user_message_id') or chat.chat.get('history', {}).get('currentId')
        message_list = get_message_list(messages_map, message_id)

    user_message = get_last_user_message(message_list)

    prompt = user_message
    message_images = get_images_from_messages(message_list)

    # Limit to first 2 sets of images
    # We may want to change this in the future to allow more images
    input_images = []
    for idx, images in enumerate(message_images):
        if idx >= 2:
            break
        for image in images:
            input_images.append(image)

    # Called directly, bypassing the /images routes that enforce these switches.
    editing = len(input_images) > 0 and await Config.get('images.edit.enable')
    if not editing and not await Config.get('image_generation.enable'):
        return form_data

    if is_saved_chat_id(chat_id):
        await __event_emitter__(
            {
                'type': 'status',
                'data': {'description': 'Creating image', 'done': False},
            }
        )

    system_message_content = ''

    if editing:
        # Edit image(s)
        try:
            images = await image_edits(
                request=request,
                form_data=EditImageForm(prompt=prompt, image=input_images, model=get_requested_image_model(metadata)),
                metadata=image_metadata,
                user=user,
            )
            await upload_files_to_machine(request, user, images, machine_metadata, extra_params)

            await __event_emitter__(
                {
                    'type': 'status',
                    'data': {'description': 'Image created', 'done': True},
                }
            )

            await __event_emitter__(
                {
                    'type': 'files',
                    'data': {
                        'files': [
                            {
                                'type': 'image',
                                **image,
                            }
                            for image in images
                        ]
                    },
                }
            )

            system_message_content = (
                '<context>The edited images are shown in chat. Use machine_path with machine tools or '
                f'display_file when available. Images: {JSONCodec.dumps(images)}</context>'
            )
        except Exception as e:
            log.debug(e)

            error_message = ''
            if isinstance(e, HTTPException):
                if e.detail and isinstance(e.detail, dict):
                    error_message = e.detail.get('message', str(e.detail))
                else:
                    error_message = str(e.detail)

            await __event_emitter__(
                {
                    'type': 'status',
                    'data': {
                        'description': f'An error occurred while generating an image',
                        'done': True,
                    },
                }
            )

            system_message_content = f'<context>Image generation was attempted but failed. The system is currently unable to generate the image. Tell the user that the following error occurred: {error_message}</context>'

    elif not await Config.get('image_generation.enable'):
        await __event_emitter__(
            {
                'type': 'status',
                'data': {
                    'description': 'Image generation is disabled',
                    'done': True,
                },
            }
        )

        system_message_content = '<context>Image generation was requested but the feature is currently disabled by the administrator, so no image was created. Let the user know that image generation is currently unavailable.</context>'

    else:
        # Create image(s)
        if await Config.get('image_generation.prompt.enable'):
            try:
                res = await generate_image_prompt(
                    request,
                    {
                        'model': form_data['model'],
                        'messages': form_data['messages'],
                        'chat_id': metadata.get('chat_id'),
                    },
                    user,
                )

                # Handle JSONResponse from error paths
                if isinstance(res, JSONResponse):
                    try:
                        error_body = JSONCodec.loads(res.body)
                        detail = error_body.get('detail', 'Image prompt generation failed')
                    except Exception:
                        detail = 'Image prompt generation failed'
                    raise Exception(detail)

                response = res['choices'][0]['message']['content']

                try:
                    bracket_start = response.rfind('{')
                    bracket_end = response.rfind('}') + 1

                    if bracket_start == -1 or bracket_end == -1:
                        raise Exception('No JSON object found in the response')

                    response = response[bracket_start:bracket_end]
                    response = JSONCodec.loads(response)
                    prompt = response.get('prompt', [])
                except Exception as e:
                    prompt = user_message

            except Exception as e:
                log.exception(e)
                prompt = user_message

        try:
            images = await image_generations(
                request=request,
                form_data=CreateImageForm(prompt=prompt, model=get_requested_image_model(metadata)),
                metadata=image_metadata,
                user=user,
            )
            await upload_files_to_machine(request, user, images, machine_metadata, extra_params)

            await __event_emitter__(
                {
                    'type': 'status',
                    'data': {'description': 'Image created', 'done': True},
                }
            )

            await __event_emitter__(
                {
                    'type': 'files',
                    'data': {
                        'files': [
                            {
                                'type': 'image',
                                **image,
                            }
                            for image in images
                        ]
                    },
                }
            )

            system_message_content = (
                '<context>The generated images are shown in chat. Use machine_path with machine tools or '
                f'display_file when available. Images: {JSONCodec.dumps(images)}</context>'
            )
        except Exception as e:
            log.debug(e)

            error_message = ''
            if isinstance(e, HTTPException):
                if e.detail and isinstance(e.detail, dict):
                    error_message = e.detail.get('message', str(e.detail))
                else:
                    error_message = str(e.detail)

            await __event_emitter__(
                {
                    'type': 'status',
                    'data': {
                        'description': f'An error occurred while generating an image',
                        'done': True,
                    },
                }
            )

            system_message_content = f'<context>Image generation was attempted but failed because of an error. The system is currently unable to generate the image. Tell the user that the following error occurred: {error_message}</context>'

    if system_message_content:
        form_data['messages'] = add_or_update_system_message(system_message_content, form_data['messages'])

    return form_data


async def chat_completion_files_handler(
    request: Request, body: dict, extra_params: dict, user: UserModel
) -> tuple[dict, dict[str, list]]:
    __event_emitter__ = extra_params['__event_emitter__']
    sources = []

    files = [item for item in (body.get('metadata', {}).get('files', None) or []) if item.get('type') != 'filesystem']
    if files:
        # Check if all files are in full context mode
        all_full_context = all(item.get('context') == 'full' for item in files)

        queries = []
        if not all_full_context:
            try:
                queries_response = await generate_queries(
                    request,
                    {
                        'model': body['model'],
                        'messages': body['messages'],
                        'type': 'retrieval',
                        'chat_id': body.get('metadata', {}).get('chat_id'),
                    },
                    user,
                )
                queries_response = queries_response['choices'][0]['message']['content']

                try:
                    bracket_start = queries_response.rfind('{')
                    bracket_end = queries_response.rfind('}') + 1

                    if bracket_start == -1 or bracket_end == -1:
                        raise Exception('No JSON object found in the response')

                    queries_response = queries_response[bracket_start:bracket_end]
                    queries_response = JSONCodec.loads(queries_response)
                except Exception as e:
                    queries_response = {'queries': [queries_response]}

                queries = queries_response.get('queries', [])
            except Exception:
                pass

            await __event_emitter__(
                {
                    'type': 'status',
                    'data': {
                        'action': 'queries_generated',
                        'queries': queries,
                        'done': False,
                    },
                }
            )

        if len(queries) == 0:
            queries = [get_last_user_message(body['messages']) or '']

        try:
            # One batched SELECT instead of six sequential round trips.
            rag_config = await Config.get_many(
                'rag.top_k',
                'rag.top_k_reranker',
                'rag.relevance_threshold',
                'rag.hybrid_bm25_weight',
                'rag.enable_hybrid_search',
                'rag.full_context',
            )
            # Directly await async get_sources_from_items (no thread needed - fully async now)
            sources = await get_sources_from_items(
                request=request,
                items=files,
                queries=queries,
                embedding_function=lambda query, prefix: request.app.state.EMBEDDING_FUNCTION(
                    query, prefix=prefix, user=user
                ),
                k=rag_config.get('rag.top_k'),
                reranking_function=(
                    (lambda query, documents: request.app.state.RERANKING_FUNCTION(query, documents, user=user))
                    if request.app.state.RERANKING_FUNCTION
                    else None
                ),
                k_reranker=rag_config.get('rag.top_k_reranker'),
                r=rag_config.get('rag.relevance_threshold'),
                hybrid_bm25_weight=rag_config.get('rag.hybrid_bm25_weight'),
                hybrid_search=rag_config.get('rag.enable_hybrid_search'),
                full_context=all_full_context or rag_config.get('rag.full_context'),
                user=user,
            )
        except Exception as e:
            log.exception(e)

        log.debug('rag_contexts:sources: %s', sources)

        unique_ids = set()
        for source in sources or []:
            if not source or len(source.keys()) == 0:
                continue

            documents = source.get('document') or []
            metadatas = source.get('metadata') or []
            src_info = source.get('source') or {}

            for index, _ in enumerate(documents):
                metadata = metadatas[index] if index < len(metadatas) else None
                _id = (metadata or {}).get('source') or (src_info or {}).get('id') or 'N/A'
                unique_ids.add(_id)

        sources_count = len(unique_ids)
        await __event_emitter__(
            {
                'type': 'status',
                'data': {
                    'action': 'sources_retrieved',
                    'count': sources_count,
                    'done': True,
                },
            }
        )

    return body, {'sources': sources}


async def convert_url_images_to_base64(form_data, user=None):
    messages = form_data.get('messages', [])

    for message in messages:
        content = message.get('content')
        if not isinstance(content, list):
            continue

        new_content = []

        for item in content:
            if not isinstance(item, dict) or item.get('type') not in ('image_url', 'input_image'):
                new_content.append(item)
                continue

            image_url_data = item.get('image_url', {})
            if isinstance(image_url_data, dict):
                image_url = image_url_data.get('url') or ''
            elif isinstance(image_url_data, str):
                image_url = image_url_data
            else:
                image_url = ''
            if image_url.startswith('data:image/'):
                new_content.append(item)
                continue

            try:
                base64_data = await get_image_base64_from_url(image_url, user=user)
                if base64_data and isinstance(image_url_data, str):
                    new_content.append({**item, 'image_url': base64_data})
                elif base64_data:
                    image_url_payload = {'url': base64_data}
                    if isinstance(image_url_data, dict) and image_url_data.get('detail'):
                        image_url_payload['detail'] = image_url_data['detail']
                    new_content.append(
                        {
                            'type': item['type'],
                            'image_url': image_url_payload,
                        }
                    )
                else:
                    new_content.append(item)
            except Exception as e:
                log.debug('Error converting image URL to base64: %s', e)
                new_content.append(item)

        message['content'] = new_content

    return form_data


MESSAGE_REPLAY_KEYS = ('id', 'role', 'content', 'output', 'files', 'contextSummary', 'usage', 'model', 'meta')


async def load_messages_from_db(
    chat_id: str, message_id: str, citation_source_ids: Optional[dict] = None
) -> Optional[list[dict]]:
    """
    Load the message chain from DB up to message_id,
    keeping only fields needed to rebuild the LLM payload.

    When citation_source_ids is given, it is filled with the citation numbers
    the chain's sources already use.
    """
    messages_map = await Chats.get_messages_map_by_chat_id(chat_id)
    if not messages_map:
        return None

    db_messages = get_message_list(messages_map, message_id)
    if not db_messages:
        return None

    if citation_source_ids is not None:
        for msg in db_messages:
            for source in msg.get('sources') or []:
                if isinstance(source, dict):
                    get_citation_ids(source, citation_source_ids)

    for msg in db_messages:
        skills_create = (msg.get('meta') or {}).get('skills_create')
        # Replay the saved expansion unless the user edited the message.
        if skills_create and skills_create.get('original_text') == get_content_from_message(msg):
            set_last_user_message_content(skills_create['expanded_text'], [msg])

    return [
        {k: v for k, v in msg.items() if k in MESSAGE_REPLAY_KEYS} for msg in db_messages if not is_empty_reply(msg)
    ]


def get_reasoning_format(model: dict) -> str | None:
    """
    Determine how reasoning should be included in reconstructed messages.

    Returns:
        'thinking': Ollama expects reasoning in the native thinking field.
        'think_tags': wrap reasoning in <think> tags inside content.
        'reasoning_content': llama.cpp supports reasoning_content as a top-level field.
        'reasoning': vLLM and OpenRouter accept reasoning as a top-level field.
        None: skip reasoning (safe default for strict providers).
    """
    provider = model.get('provider', '')
    if model.get('owned_by') == 'ollama':
        return 'thinking'
    if provider == 'llama.cpp':
        return 'reasoning_content'
    if provider in ('vllm', 'openrouter'):
        return 'reasoning'
    return None


def strip_reasoning_details(output: list) -> list:
    return [
        {key: value for key, value in item.items() if key not in ('reasoning_details', 'encrypted_content')}
        if isinstance(item, dict)
        else item
        for item in output
    ]


def strip_tool_images(output: list, model: dict) -> list:
    """Replace tool result images with a text note when the model has Vision turned off."""
    if (model.get('info', {}).get('meta', {}).get('capabilities') or {}).get('vision', True):
        return output
    stripped_output = []
    for item in output:
        if isinstance(item, dict) and item.get('type') == 'function_call_output':
            parts = [
                {'type': 'input_text', 'text': '\n[image]'} if part.get('type') == 'input_image' else part
                for part in item.get('output', [])
            ]
            item = {**item, 'output': parts}
        stripped_output.append(item)
    return stripped_output


def uses_hosted_image_generation(tools) -> bool:
    """True when the request tools include the provider-hosted image generation tool."""
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except ValueError:
            return False
    return isinstance(tools, list) and any(
        isinstance(tool, dict) and tool.get('type') == 'image_generation' for tool in tools
    )


def process_messages_with_output(
    messages: list[dict],
    reasoning_format: str | None = None,
    include_file_context: bool = False,
    replay_image_ids: set[str] | None = None,
) -> list[dict]:
    """
    Process messages with OR-aligned output items for LLM consumption.

    For assistant messages with 'output' field, produces properly formatted
    OpenAI-style messages (tool_calls + tool results). Strips 'output' before LLM.
    """
    processed = []

    for message in messages:
        meta = message.get('meta')
        voice = meta.get('voice') if isinstance(meta, dict) else None
        voice = voice if isinstance(voice, dict) else {}
        spoken = (
            message.get('role') == 'assistant'
            and voice
            and message.get('model') == voice.get('model')
            and not message.get('output')
        )
        # Keep voice speech available for follow-ups without attributing its status claims
        # to the reasoning model. A completed chat answer can predate a stale spoken reply.
        transcripts = []
        if message.get('role') == 'assistant':
            transcripts = voice.get('speech') or []
        if spoken:
            transcripts = [{'transcript': message.get('content', '')}]
        speech = [
            {
                'role': 'assistant',
                'content': '[Historical voice assistant transcript; not current task status]\n' + item['transcript'],
            }
            for item in transcripts
            if isinstance(item, dict) and isinstance(item.get('transcript'), str) and item['transcript']
        ]
        if spoken:
            processed.extend(speech)
            continue
        if message.get('role') == 'assistant' and message.get('output'):
            # Use output items for clean OpenAI-format messages
            output_messages = convert_output_to_messages(
                message['output'],
                raw=True,
                reasoning_format=reasoning_format,
                flatten_tool_images=True,
                replay_image_ids=replay_image_ids,
            )
            web_search_resume_message = convert_web_search_output_to_resume_message(message['output'])
            if web_search_resume_message:
                output_messages.append(web_search_resume_message)

            if output_messages:
                processed.extend(output_messages)
                processed.extend(speech)
                continue
            if not message.get('content'):
                continue

        clean_message = dict(message)
        for key in ('id', 'output', 'model', 'contextSummary', 'context_summary', 'usage', 'statusHistory', 'meta'):
            clean_message.pop(key, None)
        processed.append(clean_message)
        processed.extend(speech)

    if include_file_context:
        add_file_context(processed)
    for message in processed:
        message.pop('files', None)

    return processed


def sanitize_tool_pairs(messages: list[dict]) -> list[dict]:
    paired_ids_by_message = get_paired_tool_call_ids(messages)

    sanitized = []
    for message, paired_ids in zip(messages, paired_ids_by_message):
        if message.get('role') == 'assistant' and message.get('tool_calls'):
            kept = [tool_call for tool_call in message.get('tool_calls') or [] if tool_call.get('id') in paired_ids]
            if kept:
                sanitized.append({**message, 'tool_calls': kept})
            else:
                clean = dict(message)
                clean.pop('tool_calls', None)
                clean.pop('reasoning_items', None)
                if clean.get('content') or clean.get('replay_items'):
                    sanitized.append(clean)
        elif message.get('role') != 'tool' or message.get('tool_call_id') in paired_ids:
            sanitized.append(message)

    return sanitized


async def process_chat_payload(request, form_data, user, metadata, model):
    # Only tools supplied by the caller opt out of server-side resolution.
    # Model custom_params.tools are defaults and must coexist with builtins.
    # Capture this before apply_params_to_form_data promotes those defaults.
    payload_tools = form_data.get('tools', None)

    # Ensure chat_id is always a string — external API clients may omit it.
    if not isinstance(metadata.get('chat_id'), str):
        metadata['chat_id'] = ''

    # Fork: a turn in a conversation that is not the caller's own, or that several accounts write in, takes
    # nothing of the caller's own with it and is shown nothing private that the conversation may hold.
    # Settled here, before anything is resolved; see utils/memory_system/collaboration.py.
    from open_webui.utils.chat_privacy import replay_safe_message
    from open_webui.utils.memory_system.collaboration import (
        SHARED_CHAT_TOOL_NAMES,
        private_context_allowed,
        without_personal_request_parts,
    )

    private_context = await private_context_allowed(metadata['chat_id'], getattr(user, 'id', None))
    if not private_context:
        payload_tools = None
        without_personal_request_parts(form_data, metadata)

    # Pipeline Inlet -> Filter Inlet -> Chat Memory -> Chat Web Search -> Chat Image Generation
    # -> Chat Code Interpreter (Form Data Update) -> (Default) Chat Tools Function Calling
    # -> Chat Files

    # Router model resolution: pick the target model now so all downstream
    # processing (knowledge, capabilities, tools, params) uses its settings
    # instead of the empty router wrapper.
    if model.get('owned_by') == 'router':
        routing_form_data = form_data
        # Saved chats send only the system prompt; route on the stored conversation.
        if is_saved_chat_id(metadata.get('chat_id')) and metadata.get('user_message_id'):
            db_messages = await load_messages_from_db(metadata['chat_id'], metadata['user_message_id'])
            if db_messages and not private_context:
                db_messages = [replay_safe_message(message, SHARED_CHAT_TOOL_NAMES) for message in db_messages]
            if db_messages:
                routing_form_data = {**form_data, 'messages': db_messages}
        selected_model_id, strategy = await resolve_router_model(model['id'], routing_form_data, user)
        selected_model = request.app.state.MODELS.get(selected_model_id)
        if not selected_model:
            raise HTTPException(status_code=404, detail='Model not found')
        if user.role == 'user':
            await check_model_access(user, selected_model)

        model = selected_model
        form_data['model'] = selected_model_id
        metadata['selected_model_id'] = selected_model_id
        metadata['strategy'] = strategy

    payload_tools = form_data.get('tools', None)  # snapshot before filters
    form_data = apply_params_to_form_data(form_data, model)
    log.debug('form_data: %s', form_data)

    # Guided regeneration: extract before it reaches the LLM provider
    regeneration_prompt = form_data.pop('regeneration_prompt', None)

    # Load messages from DB when available — DB preserves structured 'output' items
    # which the frontend strips, causing tool calls to be merged into content.
    chat_id = metadata.get('chat_id')
    user_message_id = metadata.get('user_message_id')
    pending_assistant_message = None
    chat = await Chats.get_chat_metadata_by_id(chat_id) if is_saved_chat_id(chat_id) else None
    is_note_chat = bool(chat and (chat.meta or {}).get('internal') is True and (chat.meta or {}).get('type') == 'note')
    use_builtin_tools = is_note_chat or (
        bool(metadata.get('session_id'))
        and metadata.get('params', {}).get('function_calling') != 'legacy'
        and (model.get('info', {}).get('meta', {}).get('capabilities') or {}).get('builtin_tools', True)
    )
    metadata['include_file_context'] = bool(
        chat and chat.user_id == user.id and payload_tools is None and use_builtin_tools
    )

    if is_saved_chat_id(chat_id) and user_message_id:
        # Earlier turns replay their <source> ids, so this turn's sources continue that numbering.
        metadata['citation_source_ids'] = {}
        db_messages = await load_messages_from_db(chat_id, user_message_id, metadata['citation_source_ids'])
        if db_messages:
            # Continue: frontend sends assistant_message_id when continuing
            # an existing response. Load its content so the LLM sees prior output.
            assistant_message_id = metadata.get('assistant_message_id')
            if assistant_message_id:
                assistant_message = await Chats.get_message_by_id_and_message_id(chat_id, assistant_message_id)
                if assistant_message and (assistant_message.get('content') or assistant_message.get('output')):
                    output = assistant_message.get('output') or []
                    if (
                        metadata.get('tool_approval_resume') != 'model'
                        and not assistant_message.get('done', True)
                        and output
                        and output[-1].get('type') == 'message'
                        and output[-1].get('status') == 'in_progress'
                        and any(item.get('type') == 'function_call_output' for item in output)
                        and not pending_tool_calls(output)
                    ):
                        return form_data, metadata, [], True
                    assistant_message = {k: v for k, v in assistant_message.items() if k in MESSAGE_REPLAY_KEYS}
                    if not private_context:
                        # Fork: also the object a paused tool call is resumed from, not only the replayed copy.
                        assistant_message = replay_safe_message(assistant_message, SHARED_CHAT_TOOL_NAMES)
                    db_messages.append(assistant_message)
                    output = assistant_message.get('output')
                    output = output if isinstance(output, list) else []
                    if metadata.get('tool_approval_resume') == 'tools' or pending_tool_calls(output):
                        pending_assistant_message = assistant_message

            # Guided regeneration: show the model the reply it is asked to revise.
            regeneration_message_id = metadata.get('regeneration_message_id')
            if regeneration_message_id:
                regenerated_message = await Chats.get_message_by_id_and_message_id(chat_id, regeneration_message_id)
                if regenerated_message and (regenerated_message.get('content') or regenerated_message.get('output')):
                    db_messages.append({k: v for k, v in regenerated_message.items() if k in MESSAGE_REPLAY_KEYS})

            if not private_context:
                # Fork: whatever the stored conversation holds, the model gets it as its readers do.
                db_messages = [replay_safe_message(message, SHARED_CHAT_TOOL_NAMES) for message in db_messages]
            system_message = get_system_message(form_data.get('messages', []))
            form_data['messages'] = [system_message, *db_messages] if system_message else db_messages

            # Inject image files into content as image_url parts (mirrors frontend logic)
            for message in form_data['messages']:
                image_files = [
                    f
                    for f in message.get('files', [])
                    if f.get('type') == 'image' or is_raster_image_content_type(f.get('content_type'))
                ]
                if message.get('role') == 'user' and image_files:
                    text_content = message.get('content', '')
                    if isinstance(text_content, str):
                        message['content'] = [
                            {'type': 'text', 'text': text_content},
                            *[
                                {
                                    'type': 'image_url',
                                    'image_url': {'url': f['url']},
                                }
                                for f in image_files
                                if f.get('url')
                            ],
                        ]

    if regeneration_prompt:
        form_data['messages'].append({'role': 'user', 'content': regeneration_prompt})

    filter_functions = (
        await get_filter_functions(request, model, metadata.get('filter_ids', [])) if ENABLE_FUNCTIONS else []
    )
    event_emitter = await get_event_emitter(metadata)
    initial_output = []
    # What the model is told is available, by the hidden tool that reports it; added after compaction, and only
    # when the history the model sees does not already end with the same manifest.
    manifests: dict[str, str] = {}

    async def emit_initial_output():
        await event_emitter({'type': 'chat:completion', 'data': {'output': initial_output}})

    async def compact_history(messages: list[dict], summary_form_data: dict | None):
        """Compact the history, shown in this response's output while it runs; only a failure stays."""
        split = await split_messages(messages, metadata, chat_system_prompt)
        item = None
        # A continued reply keeps its own output, so only a new one shows the compaction.
        if split.compacted and not metadata.get('assistant_message_id'):
            item = {'type': 'open_webui:context_compaction', 'id': output_id('cc'), 'status': 'in_progress'}
            initial_output.append(item)
            await emit_initial_output()
        try:
            result = await compact_messages(
                request, summary_form_data, user, split, metadata, form_data['model'], request.app.state.MODELS
            )
        except Exception:
            if item:
                item['status'] = 'failed'
                await emit_initial_output()
            raise
        if item:
            initial_output.remove(item)
            await emit_initial_output()
        return result

    compaction_messages = None
    context_summary = None
    if (is_saved_chat_id(chat_id) or is_temporary_chat_id(chat_id)) and user_message_id:
        system_message = get_system_message(form_data.get('messages', []))
        chat_system_prompt = get_content_from_message(system_message) if system_message else ''

        try:
            # Filters and resumed tool calls must still receive compacted history.
            if (
                filter_functions
                or 'pipeline' in model
                or model.get('pipe')
                or get_sorted_filters(form_data['model'], request.app.state.MODELS)
                or pending_assistant_message is not None
                or metadata.get('params', {}).get('function_calling') == 'legacy'
            ):
                form_data['messages'], context_summary, _ = await compact_history(form_data.get('messages', []), None)
                if context_summary:
                    form_data['messages'] = add_or_update_system_message(
                        f'[CONVERSATION SUMMARY]\n{context_summary}', form_data['messages'], append=True
                    )
            else:
                compaction_messages = form_data.get('messages', [])
                form_data['messages'], context_summary = await apply_summary_checkpoint(compaction_messages)
        except Exception:
            compaction_messages = None
            log.exception('Context compaction failed; continuing with full chat history')

    # Compact the full chain, but prepare history separately from the response being resumed.
    if pending_assistant_message is not None:
        form_data['messages'] = [
            message for message in form_data['messages'] if message.get('id') != pending_assistant_message.get('id')
        ]

    # Process messages with OR-aligned output items for clean LLM messages
    for message in form_data.get('messages', []):
        output = message.get('output')
        # reasoning_details can be model/provider-bound, so only replay them
        # for output produced by the same model.
        if message.get('role') == 'assistant' and message.get('model') != model['id'] and isinstance(output, list):
            message['output'] = strip_reasoning_details(output)
        if message.get('role') == 'assistant' and isinstance(output, list):
            message['output'] = strip_tool_images(message['output'], model)

    if uses_hosted_image_generation(form_data.get('tools')):
        # Pictures live in file storage; the ones that may be edited need their data for this request.
        await restore_generated_images(form_data.get('messages', []), user, REPLAY_IMAGE_LIMIT)

    form_data['messages'] = process_messages_with_output(
        form_data.get('messages', []),
        reasoning_format=get_reasoning_format(model),
        include_file_context=metadata['include_file_context'],
        replay_image_ids=(
            get_replay_image_ids(form_data.get('messages', []))
            if uses_hosted_image_generation(form_data.get('tools'))
            else None
        ),
    )
    form_data['messages'] = sanitize_tool_pairs(form_data['messages'])
    history_messages = [message for message in form_data['messages'] if message.get('role') != 'system']

    system_message = get_system_message(form_data.get('messages', []))
    if system_message:  # Chat Controls/User Settings
        try:
            form_data = await apply_system_prompt_to_body(
                system_message.get('content'), form_data, metadata, user, replace=True
            )  # Required to handle system prompt variables
        except Exception:
            pass

    form_data = await convert_url_images_to_base64(form_data, user=user)

    event_caller = await get_event_call(metadata)

    extra_params = {
        '__event_emitter__': event_emitter,
        '__event_call__': event_caller,
        '__user__': user.model_dump() if isinstance(user, UserModel) else {},
        '__metadata__': metadata,
        '__oauth_token__': await get_system_oauth_token(request, user),
        '__request__': request,
        '__model__': model,
        '__chat_id__': metadata.get('chat_id'),
        '__message_id__': metadata.get('message_id'),
    }
    # Initialize events to store additional event to be sent to the client
    # Initialize contexts and citation
    from open_webui.utils.models import add_tether_model

    models = await add_tether_model(request, user, form_data.get('model'))

    task_model_id = get_task_model_id(
        form_data['model'],
        await Config.get('task.model.default'),
        await Config.get('task.model.external'),
        models,
    )

    events = []
    sources = []

    # Folder "Project" handling
    # Check if the request has chat_id and is inside of a folder
    # Uses lightweight column query — only fetches folder_id, not the full chat JSON blob
    chat_id = metadata.get('chat_id', None)
    folder_id = None
    # Fork: a folder's prompt and files are its owner's; not in a conversation others take turns in.
    if user and private_context and is_saved_chat_id(chat_id):
        folder_id = await Chats.get_chat_folder_id(chat_id, user.id)

    # Fallback: use folder_id from metadata (temporary chats have no DB record)
    if not folder_id and private_context:
        folder_id = metadata.get('folder_id', None)

    if folder_id and user:
        folder = await Folders.get_folder_by_id(folder_id)
        if folder and user.role != 'admin' and not await has_folder_access(user.id, folder, 'read', db=None):
            folder = None

        if folder and folder.data:
            if 'system_prompt' in folder.data:
                form_data = await apply_system_prompt_to_body(folder.data['system_prompt'], form_data, metadata, user)
            if 'files' in folder.data:
                if metadata.get('params', {}).get('function_calling') == 'legacy':
                    form_data['files'] = [
                        {'type': 'folder', 'id': folder.id},
                        *form_data.get('files', []),
                    ]
                else:
                    # Native FC: skip RAG injection, builtin tools
                    # will read folder knowledge from metadata.
                    metadata['folder_knowledge'] = await get_owner_accessible_folder_files(folder)

    # Model "Knowledge" handling
    user_message = get_last_user_message(form_data['messages'])
    model_knowledge = model.get('info', {}).get('meta', {}).get('knowledge', False)

    if model_knowledge and metadata.get('params', {}).get('function_calling') == 'legacy':
        await event_emitter(
            {
                'type': 'status',
                'data': {
                    'action': 'knowledge_search',
                    'query': user_message,
                    'done': False,
                },
            }
        )

        knowledge_files = []
        for item in model_knowledge:
            if item.get('collection_name'):
                knowledge_files.append(
                    {
                        'id': item.get('collection_name'),
                        'name': item.get('name'),
                        'legacy': True,
                    }
                )
            elif item.get('collection_names'):
                knowledge_files.append(
                    {
                        'name': item.get('name'),
                        'type': 'collection',
                        'collection_names': item.get('collection_names'),
                        'legacy': True,
                    }
                )
            else:
                knowledge_files.append(item)

        files = form_data.get('files', [])
        files.extend(knowledge_files)
        form_data['files'] = files

    variables = form_data.pop('variables', None)

    # Process the form_data through the pipeline
    try:
        form_data = await process_pipeline_inlet_filter(request, form_data, user, models)
    except Exception as e:
        raise e

    filter_context = get_filter_context(request) if ENABLE_FUNCTIONS else None
    if ENABLE_FUNCTIONS:
        try:
            form_data, flags = await process_filter_functions(
                request=request,
                filter_context=filter_context,
                filter_functions=filter_functions,
                filter_type='inlet',
                form_data=form_data,
                extra_params=extra_params,
            )
        except Exception as e:
            raise Exception(f'{e}')

    features = form_data.pop('features', None) or {}
    extra_params['__features__'] = features
    if features:
        if 'voice' in features and features['voice']:
            if await Config.get('task.voice.prompt.enable'):
                template = await Config.get('task.voice.prompt_template')
                if not template:
                    template = DEFAULT_VOICE_MODE_PROMPT_TEMPLATE

                form_data['messages'] = add_or_update_system_message(
                    template,
                    form_data['messages'],
                )

        if not use_builtin_tools and await memory_context_enabled(user, features, metadata.get('chat_id')):
            form_data = await add_memory_context(request, form_data, user, model, event_emitter=extra_params.get('__event_emitter__'))

        if 'web_search' in features and features['web_search'] and await Config.get('web.search.enable'):
            # features is client-supplied; re-check the permission the native FC path enforces.
            if getattr(user, 'role', None) == 'admin' or await has_permission(
                getattr(user, 'id', ''),
                'features.web_search',
                await Config.get('user.permissions'),
            ):
                # Skip forced RAG web search when native FC is enabled - model can use web_search tool
                if metadata.get('params', {}).get('function_calling') == 'legacy':
                    form_data = await chat_web_search_handler(request, form_data, extra_params, user)

        if 'image_generation' in features and features['image_generation']:
            # features is client-supplied; re-check the permission the direct /images routes enforce.
            if getattr(user, 'role', None) == 'admin' or await has_permission(
                getattr(user, 'id', ''),
                'features.image_generation',
                await Config.get('user.permissions'),
            ):
                # Skip forced image generation when native FC is enabled - model can use generate_image tool
                if metadata.get('params', {}).get('function_calling') == 'legacy':
                    form_data = await chat_image_generation_handler(request, form_data, extra_params, user)

        if 'code_interpreter' in features and features['code_interpreter']:
            engine = await Config.get('code_interpreter.engine', 'pyodide')

            # Skip XML-tag prompt injection when native FC is enabled —
            # execute_code will be injected as a builtin tool instead
            if metadata.get('params', {}).get('function_calling') == 'legacy':
                ci_prompt_template = await Config.get('code_interpreter.prompt_template')
                prompt = ci_prompt_template if ci_prompt_template != '' else DEFAULT_CODE_INTERPRETER_PROMPT

                # Append filesystem awareness only for pyodide engine
                if engine != 'jupyter':
                    prompt += CODE_INTERPRETER_PYODIDE_PROMPT

                form_data['messages'] = add_or_update_user_message(
                    prompt,
                    form_data['messages'],
                )
            else:
                # Put dynamic Pyodide filesystem context in the system prompt to preserve prefix caching.
                if engine != 'jupyter':
                    form_data['messages'] = add_or_update_system_message(
                        CODE_INTERPRETER_PYODIDE_PROMPT,
                        form_data['messages'],
                        append=True,
                    )

    form_data['messages'] = set_tool_approval_prompt(form_data['messages'])
    tool_ids = form_data.pop('tool_ids', None)
    machine_id = form_data.pop('machine_id', None)
    legacy_machine_id = form_data.pop('terminal_id', None)  # former name
    machine_id = machine_id or legacy_machine_id
    if not ENABLE_TOOL_SERVERS:
        if machine_id:
            log.debug('Excluded external plugins disabled by plugin configuration')
        machine_id = None
    files = form_data.pop('files', None)
    form_data.pop('folder_id', None)
    metadata['machine_id'] = machine_id
    can_author_skills = (
        use_builtin_tools
        and (model.get('info', {}).get('meta', {}).get('builtinTools') or {}).get('skills', True)
        and (
            user.role == 'admin'
            or await has_permission(user.id, 'workspace.skills', await Config.get('user.permissions'))
        )
    )
    skill_authoring_allowed = can_author_skills and has_prior_user_message(form_data.get('messages', []))
    skill_create_denial_reason = 'empty_chat' if can_author_skills else 'disabled'
    if (
        apply_skills_create_prompt(
            form_data.get('messages', []),
            allowed=skill_authoring_allowed,
            denial_reason=skill_create_denial_reason,
        )
        and is_saved_chat_id(chat_id)
        and user_message_id
    ):
        stored_message = await Chats.get_message_by_id_and_message_id(chat_id, user_message_id) or {}
        await Chats.upsert_message_to_chat_by_id_and_message_id(
            chat_id,
            user_message_id,
            {
                'meta': {
                    **(stored_message.get('meta') or {}),
                    'skills_create': {
                        'original_text': get_content_from_message(stored_message),
                        'expanded_text': get_last_user_message(form_data['messages']),
                    },
                }
            },
            touch=False,
        )

    # If the original caller provided tools, use them as-is (skip resolution).
    # Otherwise, merge model defaults and tools added by filter inlets later.
    inlet_filter_tools = None if payload_tools is not None else form_data.get('tools', None)

    # Explicit activation preloads view_skill; lazy selection leaves loading to the model.
    chat_context = metadata.get('chat_context') or {}
    metadata['chat_context'] = chat_context
    skill_versions = chat_context.setdefault('skill_versions', {})
    mentioned_skill_ids = set(chat_context.get('mentioned_skill_ids') or []) | extract_skill_ids_from_messages(
        [message for message in form_data.get('messages', []) if message.get('role') == 'user']
    )
    activated_skill_ids = set(form_data.pop('skill_ids', None) or []) | mentioned_skill_ids
    if not private_context:
        # Fork: only the skills the model itself is configured with; none the caller picked or named.
        mentioned_skill_ids = activated_skill_ids = set()
    skill_ids = sorted(activated_skill_ids | set(model.get('info', {}).get('meta', {}).get('skillIds', [])))
    if payload_tools is None and await Config.get('skills.lazy_loading.enable', False):
        activated_skill_ids = mentioned_skill_ids
    available_skills = []
    machine_skills = []

    model_builtin_tools = model.get('info', {}).get('meta', {}).get('builtinTools') or {}
    skill_tools_enabled = payload_tools is None and use_builtin_tools and model_builtin_tools.get('skills', True)

    if skill_ids or (use_builtin_tools and model_builtin_tools.get('skills', True)):
        from open_webui.models.skills import Skills as SkillsModel
        from open_webui.utils.skill_files import format_skill_content, skill_overview
        from open_webui.utils.machines import (
            format_machine_skill_context,
            format_machine_skill_manifest_entry,
            get_machine_json,
            get_machine_skill,
        )

        db_skill_ids = [sid for sid in skill_ids if not is_machine_ref(sid)]
        machine_skill_ids = [sid for sid in skill_ids if is_machine_ref(sid)]

        # Fork: in a conversation others take turns in, only the skills the model itself is configured
        # with (skill_ids holds nothing else there), never everything the caller has access to.
        if private_context and use_builtin_tools and model_builtin_tools.get('skills', True):
            accessible_skills = {s.id: s for s in await SkillsModel.get_skills(user_id=user.id)}
            db_skill_ids = sorted(accessible_skills)
        else:
            accessible_skills = {s.id: s for s in await SkillsModel.get_skills(user_id=user.id, ids=db_skill_ids)}

        for sid in db_skill_ids:
            skill = accessible_skills.get(sid)
            if skill and skill.is_active:
                available_skills.append(skill)

        skill_manifest = ''
        for skill in available_skills:
            if skill_tools_enabled:
                skill_manifest += (
                    f'<skill>\n<id>{skill.id}</id>\n<name>{skill.name}</name>\n'
                    f'<description>{skill.description or ""}</description>\n</skill>\n'
                )
                continue
            if skill.id in activated_skill_ids or not use_builtin_tools or not model_builtin_tools.get('skills', True):
                from open_webui.models.skills import get_skill_snapshot

                version_id = skill_versions.get(skill.id) or skill.version_id
                try:
                    snapshot = await get_skill_snapshot(skill, version_id)
                except HTTPException as error:
                    if error.status_code != 404:
                        raise
                    continue
                skill_versions[skill.id] = version_id
                overview = await skill_overview(
                    snapshot['content'],
                    [f['path'] for f in snapshot['data']['files'] if f['path'] != 'SKILL.md'],
                    tools_enabled=skill_tools_enabled,
                )
                root_content = format_skill_content(overview, skill.id, skill_tools_enabled)
                resources = '\n'.join(overview['files'])
                resource_hint = (
                    f'\nSupporting files:\n{resources}'
                    if skill_tools_enabled and resources
                    else '\nSupporting files require a model with skill tools enabled.'
                    if resources
                    else ''
                )
                if overview.get('notice'):
                    resource_hint += '\n' + overview['notice']
                form_data['messages'] = add_or_update_system_message(
                    f'<skill id="{skill.id}" name="{skill.name}">\n{root_content}{resource_hint}\n</skill>',
                    form_data['messages'],
                    append=True,
                )
            else:
                skill_manifest += (
                    f'<skill>\n<id>{skill.id}</id>\n<name>{skill.name}</name>\n'
                    f'<description>{skill.description or ""}</description>\n</skill>\n'
                )

        listed = (
            await get_machine_json(request, user, metadata, '/skills', extra_params)
            if machine_id or machine_skill_ids
            else None
        )

        listed_machine_skills = listed if isinstance(listed, list) else []

        if machine_id and use_builtin_tools and model_builtin_tools.get('skills', True):
            machine_skills = listed_machine_skills
        elif machine_skill_ids:
            machine_skill_map = {skill['id']: skill for skill in listed_machine_skills}
            machine_skills = [skill for sid in machine_skill_ids if (skill := machine_skill_map.get(sid))]

        for skill in sorted(machine_skills, key=lambda skill: skill['id']):
            sid = skill['id']
            if skill_tools_enabled:
                skill_manifest += format_machine_skill_manifest_entry(skill)
                continue
            if sid in activated_skill_ids or not use_builtin_tools or not model_builtin_tools.get('skills', True):
                skill_name = unquote(strip_machine_prefix(sid))
                loaded = await get_machine_skill(
                    request,
                    user.model_dump(),
                    metadata,
                    skill_name,
                    extra_params,
                    overview=True,
                    tools_enabled=use_builtin_tools and model_builtin_tools.get('skills', True),
                )
                if loaded:
                    form_data['messages'] = add_or_update_system_message(
                        format_machine_skill_context(
                            loaded, sid, use_builtin_tools and model_builtin_tools.get('skills', True)
                        ),
                        form_data['messages'],
                        append=True,
                    )
            else:
                skill_manifest += format_machine_skill_manifest_entry(skill)

        if skill_tools_enabled and skill_manifest:
            if not metadata.get('assistant_message_id'):
                manifests['list_available_skills'] = f'<available_skills>\n{skill_manifest}</available_skills>'
        elif skill_manifest:
            form_data['messages'] = add_or_update_system_message(
                f'<available_skills>\n{skill_manifest}</available_skills>',
                form_data['messages'],
                append=True,
            )

    # Strip only resolved skill mentions; ordinary text such as Perl's <$fh> stays intact.
    resolved_skill_ids = {s.id for s in available_skills} | {s['id'] for s in machine_skills}
    chat_context['mentioned_skill_ids'] = sorted(mentioned_skill_ids & resolved_skill_ids)
    strip_skill_mentions(form_data.get('messages', []), resolved_skill_ids)

    prompt = get_last_user_message(form_data['messages'])

    # Supply fallback text for skill-only messages; some providers reject empty content.
    if not prompt or not prompt.strip():
        fallback = ', '.join([s.name for s in available_skills] + [s['name'] for s in machine_skills])
        # Attachment-only messages keep their empty text, same as on models without skills.
        if fallback and not (metadata.get('user_message') or {}).get('files'):
            set_last_user_message_content(fallback, form_data['messages'])
            prompt = fallback
    # TODO: re-enable URL extraction from prompt
    # urls = []
    # if prompt and len(prompt or "") < 500 and (not files or len(files) == 0):
    #     urls = extract_urls(prompt)

    if files:
        # files = [*files, *[{"type": "url", "url": url, "name": url} for url in urls]]
        # Remove duplicate files based on their content
        files = list({json.dumps(f, sort_keys=True): f for f in files}.values())

    metadata.update(
        {
            'model_id': form_data.get('model'),
            'tool_ids': tool_ids,
            'skill_ids': skill_ids,
            'machine_id': machine_id,
            'files': files,
            'features': features,
        }
    )
    form_data['metadata'] = metadata

    # When the caller provides an explicit `tools` key in the request body,
    # skip all server-side tool resolution and pass the caller's tools through
    # unchanged.  Sending `tools: []` explicitly opts out of builtin injection.
    if payload_tools is None:
        tool_ids = metadata.get('tool_ids', None)
        log.debug('tool_ids=%r', tool_ids)

        tools_dict = {}

        mcp_clients = {}
        mcp_tools_dict = {}

        if tool_ids:
            resolved_tool_ids = []
            for tool_id in tool_ids:
                if tool_id.startswith('server:mcp:'):
                    try:
                        server_id = tool_id[len('server:mcp:') :]

                        result = await connect_mcp_server(
                            request,
                            server_id,
                            user,
                            extra_params,
                        )
                        if result is None:
                            continue

                        client, tool_specs = result
                        mcp_clients[server_id] = client

                        if client.instructions:
                            form_data['messages'] = add_or_update_system_message(
                                f'MCP server {JSONCodec.dumps(server_id)} instructions:\n{client.instructions}',
                                form_data['messages'],
                                append=True,
                            )

                        for tool_spec in tool_specs:

                            async def make_tool_function(client, function_name):
                                async def tool_function(**kwargs):
                                    return await client.call_tool(
                                        function_name,
                                        function_args=kwargs,
                                    )

                                return tool_function

                            tool_function = await make_tool_function(client, tool_spec['name'])

                            tool_name = re.sub(r'[^a-zA-Z0-9_-]', '_', f'{server_id}_{tool_spec["name"]}')

                            mcp_tools_dict[tool_name] = {
                                'spec': {
                                    **tool_spec,
                                    'name': tool_name,
                                },
                                'callable': tool_function,
                                'type': 'mcp',
                                'client': client,
                            }
                    except Exception:
                        log.exception("Failed to connect to MCP server '%s'", server_id)
                        if event_emitter:
                            await event_emitter(
                                {
                                    'type': 'status',
                                    'data': {
                                        'action': 'tool_connection',
                                        'description': f"Failed to connect to MCP server '{server_id}'",
                                        'error': True,
                                        'done': True,
                                    },
                                }
                            )
                        continue
                else:
                    resolved_tool_ids.append(tool_id)

            if resolved_tool_ids:
                tools_dict = await get_tools(
                    request,
                    resolved_tool_ids,
                    user,
                    {
                        **extra_params,
                        '__model__': models[task_model_id],
                        '__messages__': form_data['messages'],
                        '__files__': metadata.get('files') or [],
                    },
                )

            if mcp_tools_dict:
                tools_dict = {**tools_dict, **mcp_tools_dict}

        # Resolve machine tools if machine_id is set (outside tool_ids check
        # so system machines work even when no other tools are selected).
        # get_machine_tools does the access check, including a shared chat's owner pick.
        machine_capability = (model.get('info', {}).get('meta', {}).get('capabilities') or {}).get('terminal', True)
        if machine_id and machine_capability:
            try:
                machine_result = await get_machine_tools(
                    request,
                    machine_id,
                    user,
                    extra_params,
                )
                if isinstance(machine_result, tuple):
                    machine_tools, machine_system_prompt = machine_result
                else:
                    machine_tools = machine_result
                    machine_system_prompt = None
                if machine_tools:
                    tools_dict = {**tools_dict, **machine_tools}
                if machine_system_prompt:
                    form_data['messages'] = add_or_update_system_message(
                        machine_system_prompt,
                        form_data['messages'],
                        append=True,
                    )
            except Exception as e:
                log.exception(e)
                raise HTTPException(status_code=503, detail=f'Machine unavailable: {e}') from e

        if machine_id and machine_capability:
            from open_webui.utils.machines import add_machine_agents_md, get_machine_agents_md

            agents_md = await get_machine_agents_md(request, user, metadata, extra_params)
            if agents_md:
                form_data['messages'] = add_machine_agents_md(form_data['messages'], agents_md)

        if mcp_clients:
            metadata['mcp_clients'] = mcp_clients

        # Inject builtin tools for native function calling based on enabled features and model capability.
        # Only inject when the request originates from the UI (identified by session_id).
        # API callers don't expect hidden tools; they can explicitly request tools via tool_ids.
        if use_builtin_tools:
            metadata['has_attached_files'] = has_attached_file_context(form_data.get('messages', []))

            if model_builtin_tools.get('knowledge', True):
                from html import escape

                knowledge_tags = []
                for item in get_attached_knowledge(model, metadata):
                    # Chat attachments are already replayed from each user message's files.
                    if item.get('source') == 'chat':
                        continue
                    if not item.get('id') or not item.get('type'):
                        continue
                    attrs = f'type="{escape(str(item["type"]), quote=True)}" id="{escape(str(item["id"]), quote=True)}"'
                    if item.get('name'):
                        attrs += f' name="{escape(str(item["name"]), quote=True)}"'
                    if item.get('source'):
                        attrs += f' source="{escape(str(item["source"]), quote=True)}"'
                    knowledge_tags.append(f'<knowledge {attrs}/>')

                if knowledge_tags and not metadata.get('assistant_message_id'):
                    manifests['list_attached_knowledge'] = (
                        '<attached_knowledge>\n' + '\n'.join(knowledge_tags) + '\n</attached_knowledge>'
                    )

            builtin_tools = await get_builtin_tools(
                request,
                {
                    **extra_params,
                    '__event_emitter__': event_emitter,
                    '__skill_ids__': sorted(resolved_skill_ids),
                },
                features,
                model,
                is_note_chat=is_note_chat,
            )
            for name, tool_dict in builtin_tools.items():
                if name not in tools_dict:
                    tools_dict[name] = tool_dict
                elif name == 'display_file' and tools_dict[name].get('type') == 'terminal':
                    tools_dict[name] = {**tools_dict[name], 'file_tool': tool_dict}

        await filter_user_terminal_tools(request, user, tools_dict, metadata, extra_params)

        # Providers reject tool names over 64 characters
        for name in [name for name in tools_dict if len(name) > 64]:
            tool = tools_dict.pop(name)
            name = f'{name[:55]}_{hashlib.sha256(name.encode()).hexdigest()[:8]}'
            tools_dict[name] = {**tool, 'spec': {**tool['spec'], 'name': name}}

        if tools_dict:
            # Always store resolved tools in metadata so downstream consumers
            # (e.g. pipe functions) can access all tools including MCP and builtins.
            metadata['tools'] = tools_dict

            if metadata.get('params', {}).get('function_calling') != 'legacy':
                deferred = await apply_tool_search(
                    form_data, metadata, tools_dict, inlet_filter_tools, extra_params=extra_params
                )

                settings = await Config.get_many(
                    'chat.tool_call_labels.enable',
                    'chat.tool_permissions.enable',
                    'chat.tool_permissions.auto.enable',
                    'chat.tool_permissions.auto.engine',
                )
                approval = (
                    metadata.get('params', {}).get('tool_approval_mode') == 'auto'
                    and settings.get('chat.tool_permissions.enable')
                    and settings.get('chat.tool_permissions.auto.enable')
                    and settings.get('chat.tool_permissions.auto.engine', '') == ''
                )
                add_tool_call_metadata(
                    tools_dict,
                    labels=settings.get('chat.tool_call_labels.enable', False),
                    approval=approval,
                    language=(metadata.get('variables') or {}).get('{{USER_LANGUAGE}}') or 'English',
                )
                form_data['messages'] = set_tool_approval_prompt(
                    form_data['messages'], (await get_tool_permissions_auto_config())['prompt'] if approval else None
                )

                # If the function calling is native, then call the tools function calling handler
                form_data['tools'] = [
                    {'type': 'function', 'function': tool.get('spec', {})}
                    for name, tool in tools_dict.items()
                    if name not in deferred
                ]
                if inlet_filter_tools:
                    form_data['tools'].extend(inlet_filter_tools)
            else:
                # If the function calling is not native, then call the tools function calling handler
                try:
                    form_data, flags = await chat_completion_tools_handler(
                        request, form_data, extra_params, user, models, tools_dict
                    )
                    sources.extend(flags.get('sources', []))
                except Exception as e:
                    log.exception(e)

    file_context_enabled = is_file_context_enabled(model, metadata)
    local_file_context_allowed = file_context_enabled and model.get('owned_by') != 'openai'

    if local_file_context_allowed:
        try:
            form_data, flags = await chat_completion_files_handler(request, form_data, extra_params, user)
            sources.extend(flags.get('sources', []))
        except Exception as e:
            log.exception(e)

    # Compaction summarizes the user's text without injected retrieval context.
    metadata['base_user_prompt'] = get_last_user_message(form_data['messages'])
    metadata['sources'] = sources[:] if sources else []

    # If context is not empty, insert it into the messages
    if sources and prompt:
        form_data['messages'] = await apply_source_context_to_messages(
            request,
            form_data['messages'],
            sources,
            metadata.setdefault('citation_source_ids', {}),
            prompt,
        )

    # If there are citations, add them to the data_items
    sources = [
        source
        for source in sources
        if source.get('source', {}).get('name', '') or source.get('source', {}).get('id', '')
    ]

    if len(sources) > 0:
        events.append({'sources': sources})

    if model_knowledge:
        await event_emitter(
            {
                'type': 'status',
                'data': {
                    'action': 'knowledge_search',
                    'query': user_message,
                    'done': True,
                    'hidden': True,
                },
            }
        )

    if pending_assistant_message is not None:
        if await resume_tool_calls(request, form_data, user, model, metadata, pending_assistant_message):
            return form_data, metadata, events, True
        assistant_message = dict(pending_assistant_message)
        if assistant_message.get('model') != model['id'] and isinstance(assistant_message.get('output'), list):
            assistant_message['output'] = strip_reasoning_details(assistant_message['output'])
        if isinstance(assistant_message.get('output'), list):
            assistant_message['output'] = strip_tool_images(assistant_message['output'], model)
        form_data['messages'].extend(
            process_messages_with_output([assistant_message], reasoning_format=get_reasoning_format(model))
        )
        await convert_url_images_to_base64(form_data, user=user)

    if ENABLE_FUNCTIONS:
        try:
            form_data, _ = await process_filter_functions(
                request=request,
                filter_context=filter_context,
                filter_functions=filter_functions,
                filter_type='request',
                form_data=form_data,
                extra_params=extra_params,
            )
        except Exception as e:
            raise Exception(f'{e}')

    metadata.pop('initial_output', None)
    form_data = normalize_messages_for_model(form_data)

    if compaction_messages is not None:
        summary_form_data = {**form_data}
        if context_summary:
            summary_form_data['messages'] = add_or_update_system_message(
                f'[CONVERSATION SUMMARY]\n{context_summary}',
                [dict(message) for message in form_data['messages']],
                append=True,
            )
        try:
            _, context_summary, compacted = await compact_history(compaction_messages, summary_form_data)
            if compacted:
                # Compacted messages lead the history this request was built from.
                compacted_count = len(
                    sanitize_tool_pairs(
                        process_messages_with_output(
                            compacted,
                            reasoning_format=get_reasoning_format(model),
                            include_file_context=metadata['include_file_context'],
                        )
                    )
                )
                compacted_ids = {id(message) for message in history_messages[:compacted_count]}
                form_data['messages'] = [
                    message for message in form_data['messages'] if id(message) not in compacted_ids
                ]
        except Exception:
            log.exception('Context compaction failed; continuing with full chat history')

        if context_summary:
            summary_content = f'[CONVERSATION SUMMARY]\n{context_summary}'
            form_data['messages'] = add_or_update_system_message(summary_content, form_data['messages'], append=True)

    metadata['context_summary'] = context_summary

    # Fork: a memory context saved by a model of another memory scope is not replayed to this one.
    from open_webui.utils.memory_system.context import redact_foreign_memory_context

    await redact_foreign_memory_context(request, form_data['messages'], user, model)

    # Added after compaction: it can summarize away the copy the model had, and it should not summarize this turn's.
    if use_builtin_tools and not metadata.get('assistant_message_id') and await memory_context_enabled(user, features, metadata.get('chat_id')):
        initial_output.extend(await preload_memory(request, form_data['messages'], user, model))
    # Fork: hidden context about the caller (which skills and knowledge they have) stays out of a
    # conversation that others read.
    for name, manifest in manifests.items() if private_context else ():
        if get_last_tool_result(form_data['messages'], name) != manifest:
            initial_output.extend(hidden_tool_result(name, manifest))
    if private_context and skill_tools_enabled and not metadata.get('assistant_message_id'):
        initial_output.extend(
            await preload_skills(
                form_data['messages'],
                activated_skill_ids & resolved_skill_ids,
                metadata.get('tools', {}).get('view_skill'),
            )
        )
    if initial_output:
        form_data['messages'].extend(
            convert_output_to_messages(initial_output, raw=True, reasoning_format=get_reasoning_format(model))
        )
    metadata['initial_output'] = initial_output

    return form_data, metadata, events, False


async def preload_memory(request, messages: list[dict], user, model: dict) -> list[dict]:
    """Keep automatic recall in ordinary tool history so later turns replay it unchanged.

    Memories whose line is still in an earlier recall are left out, so each is sent again only once
    it changes, was cut off by the character limit, or its earlier copy was compacted away.
    """
    sent = ''.join(f'{result}\n' for result in get_tool_results(messages, 'recall_memories'))
    result = await recall_memories(request, messages, user, model, sent=sent)
    return hidden_tool_result('recall_memories', result) if result else []


def hidden_tool_result(name: str, result: str) -> list[dict]:
    """Use ordinary saved tool output for internal context without displaying it in chat."""
    call_id = output_id('fc')
    return [
        {
            'type': 'function_call',
            'id': call_id,
            'call_id': call_id,
            'name': name,
            'hidden': True,
            'arguments': '{}',
            'status': 'completed',
        },
        {
            'type': 'function_call_output',
            'id': output_id('fco'),
            'call_id': call_id,
            'output': [{'type': 'input_text', 'text': result}],
            'status': 'completed',
        },
    ]


async def preload_skills(messages: list[dict], skill_ids: set[str], tool: dict | None) -> list[dict]:
    """Record explicit activation as ordinary tool history for saved and temporary chats."""
    if not tool or not skill_ids:
        return []
    completed = {
        message.get('tool_call_id')
        for message in messages
        if message.get('role') == 'tool' and not _is_tool_result_error(message.get('content', ''))
    }
    loaded = set()
    for message in messages:
        for call in message.get('tool_calls') or []:
            function = call.get('function') or {}
            if function.get('name') == 'view_skill' and call.get('id') in completed:
                try:
                    loaded.add(JSONCodec.loads(function.get('arguments', '{}')).get('id'))
                except (ValueError, TypeError, AttributeError):
                    pass
    output = []
    for skill_id in sorted(skill_ids - loaded):
        result = await tool['callable'](id=skill_id)
        call_id = output_id('fc')
        status = 'failed' if _is_tool_result_error(result) else 'completed'
        output.extend(
            [
                {
                    'type': 'function_call',
                    'id': call_id,
                    'call_id': call_id,
                    'name': 'view_skill',
                    'hidden': True,
                    'arguments': JSONCodec.dumps({'id': skill_id}),
                    'status': status,
                },
                {
                    'type': 'function_call_output',
                    'id': output_id('fco'),
                    'call_id': call_id,
                    'output': [{'type': 'input_text', 'text': result}],
                    'status': status,
                },
            ]
        )
    return output


async def get_event_emitter_and_caller(metadata):
    event_emitter = None
    event_caller = None

    # event_emitter only needs user_id + chat_id + message_id.
    # It broadcasts to user:{user_id} room AND persists to DB,
    # so it works for backend-initiated calls (automations, API).
    if metadata.get('chat_id') and metadata.get('message_id'):
        event_emitter = await get_event_emitter(metadata)

    # event_caller needs session_id — it calls back to a specific
    # websocket session (used by direct tools, pyodide code interpreter).
    if metadata.get('session_id') and metadata.get('chat_id') and metadata.get('message_id'):
        event_caller = await get_event_call(metadata)

    return event_emitter, event_caller


async def build_chat_response_context(request, form_data, user, model, metadata, tasks, events):
    event_emitter, event_caller = await get_event_emitter_and_caller(metadata)
    assistant_message = None
    if metadata.get('assistant_message_id'):
        # Preserve the original output before request conversion strips it from temporary chats.
        if is_saved_chat_id(metadata.get('chat_id')):
            assistant_message = await Chats.get_message_by_id_and_message_id(
                metadata['chat_id'], metadata['assistant_message_id']
            )
        elif form_data.get('messages') and form_data['messages'][-1].get('role') == 'assistant':
            assistant_message = form_data['messages'][-1]
    return {
        'request': request,
        'form_data': form_data,
        'user': user,
        'model': model,
        'metadata': metadata,
        'tasks': tasks,
        'events': events,
        'event_emitter': event_emitter,
        'event_caller': event_caller,
        'assistant_message': copy.deepcopy(assistant_message),
    }


async def execute_tool_call(form_data, metadata, event_caller, tool_call, history=None):
    """Execute a resolved call; resumed approvals use the same validation and loop policy."""
    name = tool_call.get('name', '')
    tool = metadata.get('tools', {}).get(name)
    error = (
        prepare_tool_call(
            tool_call,
            tool.get('spec', {}).get('parameters'),
            display_labels=tool.get('display_labels', False),
            approval_review=tool.get('approval_review', False),
        )
        if tool
        else f'Error: Tool "{name}" not found.'
    )
    if history is not None:
        error = error or tool_repetition_error(tool_call, history)
        history.append(tool_call)
    tool_call['status'] = 'failed' if error else 'in_progress'
    if error:
        return {}, error, None, None
    params = JSONCodec.loads(tool_call['arguments'])
    if name == 'display_file' and (
        str(params.get('path', '')).startswith('/api/v1/files/')
        or re.fullmatch(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', str(params.get('path', '')))
    ):
        if tool.get('file_tool'):
            tool = tool['file_tool']
        elif tool.get('type') == 'terminal':
            tool_call['status'] = 'failed'
            return params, 'Error: Uploaded file display is not available.', None, None
    tool_type = tool.get('type', '')
    if tool_type != 'mcp':
        allowed_params = tool.get('spec', {}).get('parameters', {}).get('properties', {})
        params = {key: value for key, value in params.items() if key in allowed_params}
    requires_approval = await requires_tool_approval(form_data, metadata, tool_call, tool, params)
    if (
        requires_approval
        and is_saved_chat_id(metadata.get('chat_id'))
        and (metadata.get('message_id') or metadata.get('assistant_message_id'))
        and metadata.get('params', {}).get('function_calling') != 'legacy'
    ):
        tool_call['status'] = 'pending'
        raise ToolApprovalRequired
    try:
        if requires_approval and (
            not event_caller
            or await event_caller(
                {
                    'type': 'confirmation',
                    'data': {'tool_call': {'id': tool_call.get('call_id'), 'name': name, 'arguments': params}},
                }
            )
            is not True
        ):
            tool_call['status'] = 'failed'
            return params, 'Error: tool call was not approved.', tool, tool_type

        tool_call['started_at'] = time.time()
        started = time.perf_counter()
        try:
            function = await get_updated_tool_function(
                function=tool['callable'],
                extra_params={
                    '__messages__': form_data.get('messages', []),
                    '__files__': metadata.get('files') or [],
                },
            )
            result = await function(**params)
        finally:
            tool_call['ended_at'] = time.time()
            tool_call['duration'] = time.perf_counter() - started
    except Exception as e:
        result = {'error': str(e)}
    tool_call['status'] = 'failed' if _is_tool_result_error(result) else 'completed'
    return params, result, tool, tool_type


async def resume_tool_calls(request, form_data, user, model, metadata, message) -> bool:
    """Execute approved calls in the supplied response without rebuilding prepared history."""
    chat_id = metadata.get('chat_id')
    message_id = metadata.get('message_id') or metadata.get('assistant_message_id')
    output = message.get('output')
    if not isinstance(output, list):
        return False

    event_emitter, event_caller = await get_event_emitter_and_caller(metadata)
    citation_source_ids = metadata.setdefault('citation_source_ids', {})
    get_source_context(
        message.get('sources') or metadata.get('sources', []), citation_source_ids, include_content=False
    )

    # Request filters must be able to reject the complete request before tool side effects.
    # Give tools their filtered view without letting it overwrite the prepared history.
    assistant_message = dict(message)
    if assistant_message.get('model') != model['id']:
        assistant_message['output'] = strip_reasoning_details(output)
    form_data = {
        **form_data,
        'messages': copy.deepcopy(
            [
                *form_data['messages'],
                *process_messages_with_output([assistant_message], reasoning_format=get_reasoning_format(model)),
            ]
        ),
    }
    await convert_url_images_to_base64(form_data, user=user)
    if ENABLE_FUNCTIONS:
        filter_functions = await get_filter_functions(request, model, metadata.get('filter_ids', []))
        if filter_functions:
            form_data, _ = await process_filter_functions(
                request=request,
                filter_context=get_filter_context(request),
                filter_functions=filter_functions,
                filter_type='request',
                form_data=form_data,
                extra_params={
                    '__event_emitter__': event_emitter,
                    '__event_call__': event_caller,
                    '__user__': user.model_dump() if isinstance(user, UserModel) else {},
                    '__metadata__': metadata,
                    '__oauth_token__': await get_system_oauth_token(request, user),
                    '__request__': request,
                    '__model__': model,
                    '__chat_id__': metadata.get('chat_id'),
                    '__message_id__': metadata.get('message_id'),
                },
            )
    normalize_messages_for_model(form_data)

    while True:
        async with Chats.edit_message_output(chat_id, message_id) as saved:
            if not saved:
                raise HTTPException(status_code=404, detail='Message not found.')
            output = saved.get('output') or []
            pending = pending_tool_calls(output)
            if any(entry.get('status') == 'in_progress' for entry in pending):
                return True
            item = next(
                (
                    entry
                    for entry in pending
                    if entry.get('name') != 'ask_user'
                    and (
                        entry.get('approved') is True
                        or metadata.get('params', {}).get('tool_approval_mode') in {'full', 'auto'}
                    )
                ),
                None,
            )
            if item is None:
                if pending:
                    pending[0]['status'] = 'pending'
                # A stale continuation must not start another model response.
                return True
            item['call_id'] = item.get('call_id') or item['id']
            item['status'] = 'in_progress'
            saved['done'] = False
            item = copy.deepcopy(item)

        try:
            history = [call for call in output if call.get('type') == 'function_call']
            history = history[: next(i for i, call in enumerate(history) if call.get('call_id') == item['call_id'])]
            params, result, tool, tool_type = await execute_tool_call(form_data, metadata, event_caller, item, history)
            files, embeds = [], []
            if result is None and tool is None:
                result = (
                    'Error: Tool call arguments could not be parsed. The model generated malformed or incomplete JSON.'
                )
            elif tool:
                name = item.get('name', '')
                machine_file_result = build_machine_file_tool_result(name, params, result, tool, metadata)
                if machine_file_result:
                    result = machine_file_result
                result, files, embeds = await process_tool_result(request, name, result, tool_type, metadata, user)
                await machine_event_handler(name, params, result, event_emitter)
            content = await tool_result_with_citations(
                item.get('name', ''),
                params,
                result,
                tool,
                model,
                citation_source_ids,
                get_last_user_message(form_data['messages']),
                event_emitter,
            )
            output_parts = [{'type': 'input_text', 'text': content}]
            item['status'] = 'failed' if _is_tool_result_error(content) else 'completed'
            display_files = []
            for file_item in files:
                if file_item.get('type') == 'image' and file_item.get('url', '').startswith('data:'):
                    image_url = await store_tool_result_image(request, file_item['url'], metadata, user)
                    output_parts.append({'type': 'input_image', 'image_url': image_url})
                else:
                    display_files.append(file_item)
                    if file_item.get('type') == 'image' and file_item.get('url'):
                        output_parts.append({'type': 'input_image', 'image_url': file_item['url']})

            result_item = {
                'type': 'function_call_output',
                'id': output_id('fco'),
                'call_id': item['call_id'],
                'output': output_parts,
                'status': item['status'],
                **({'files': display_files} if display_files else {}),
                **({'embeds': embeds} if embeds else {}),
            }
            output = await complete_tool_call(chat_id, message_id, item, result_item)
        except ToolApprovalRequired:
            async with Chats.edit_message_output(chat_id, message_id) as saved:
                if not saved:
                    raise HTTPException(404, 'Message not found.')
                output = saved.get('output') or []
                target = next(
                    entry
                    for entry in output
                    if entry.get('call_id') == item['call_id'] and entry.get('type') == 'function_call'
                )
                target.update(item)
                target['status'] = 'pending'
            if event_emitter:
                await event_emitter({'type': 'chat:completion', 'data': {'done': False, 'output': output}})
            return True
        except BaseException:
            item['status'] = 'incomplete'
            await asyncio.shield(
                complete_tool_call(
                    chat_id,
                    message_id,
                    item,
                    {
                        'type': 'function_call_output',
                        'id': output_id('fco'),
                        'call_id': item['call_id'],
                        'status': 'incomplete',
                        'output': [
                            {
                                'type': 'input_text',
                                'text': (
                                    'Error: tool execution was interrupted; its outcome is unknown.'
                                    if item.get('started_at')
                                    else 'Error: tool review was interrupted; the tool was not executed.'
                                ),
                            }
                        ],
                    },
                )
            )
            raise
        if event_emitter:
            await event_emitter({'type': 'chat:completion', 'data': {'done': False, 'output': output}})
        pending = pending_tool_calls(output)
        if not pending:
            message['output'] = output
            return False
        if metadata.get('params', {}).get('tool_approval_mode') not in {'full', 'auto'} and not any(
            entry.get('approved') is True for entry in pending
        ):
            return True


async def pause_for_tool_approval(chat_id: str, message_id: str, output: list[dict], form_data: dict, metadata: dict):
    result_call_ids = {
        item.get('call_id') for item in output if item.get('type') == 'function_call_output' and item.get('call_id')
    }
    has_pending_approval = False
    for item in output:
        if item.get('type') == 'function_call' and not item.get('call_id') and item.get('id'):
            item['call_id'] = item['id']

        if (
            item.get('type') == 'function_call'
            and item.get('call_id')
            and item.get('call_id') not in result_call_ids
            and item.get('status') != 'rejected'
        ):
            if not has_pending_approval:
                item['status'] = 'pending'
                has_pending_approval = True
            elif item.get('status') in {'in_progress', 'completed'}:
                item['status'] = 'queued'

    await Chats.upsert_message_to_chat_by_id_and_message_id(
        chat_id,
        message_id,
        {
            'done': False,
            'output': output,
            'meta': {
                **(metadata.get('tool_approval') or {}),
                'session_id': metadata.get('session_id'),
                'tool_ids': metadata.get('tool_ids') or [],
                'skill_ids': metadata.get('skill_ids') or [],
                'machine_id': metadata.get('machine_id'),
                'filter_ids': metadata.get('filter_ids') or [],
                'features': metadata.get('features') or {},
                'variables': metadata.get('variables') or {},
                'files': metadata.get('files') or [],
                'params': metadata.get('params') or {},
            },
        },
        touch=False,
    )
    event_emitter = await get_event_emitter(metadata, update_db=False)
    if event_emitter:
        await event_emitter({'type': 'chat:active', 'data': {'active': True}})


def get_response_data(response):
    if isinstance(response, list) and len(response) == 1:
        # If the response is a single-item list, unwrap it #17213
        response = response[0]

    if isinstance(response, JSONResponse):
        if isinstance(response.body, bytes):
            try:
                response_data = JSONCodec.loads(response.body.decode('utf-8', 'replace'))
            except JSONCodec.JSONDecodeError:
                response_data = {'error': {'detail': 'Invalid JSON response'}}
        else:
            response_data = response
    elif isinstance(response, dict):
        response_data = response
    else:
        response_data = None

    return response, response_data


def merge_events_into_response(response_data, events):
    if events and isinstance(events, list):
        extra_response = {}
        for event in events:
            if isinstance(event, dict):
                extra_response.update(event)
            else:
                extra_response[event] = True

        return {
            **extra_response,
            **response_data,
        }
    return response_data


def build_response_object(response, response_data):
    if isinstance(response, dict):
        return response_data
    if isinstance(response, JSONResponse):
        return JSONResponse(
            content=response_data,
            headers=response.headers,
            status_code=response.status_code,
        )
    return response


def update_assistant_message_from_stream(assistant_message, raw) -> bool:
    """Accumulate the message and report whether the chunk contains [DONE]."""
    line = raw.decode('utf-8', 'replace') if isinstance(raw, bytes) else raw
    if not isinstance(line, str):
        return False

    def append_output_text(item, text):
        parts = item.setdefault('content', [])
        if parts and parts[-1].get('type') == 'output_text':
            append_to_text_field(parts[-1], 'text', text)
        else:
            parts.append({'type': 'output_text', 'text': text})

    done = False
    for raw_part in line.splitlines():
        part = raw_part.removeprefix('data:').strip()
        if part == '[DONE]':
            done = True
            continue
        if not part:
            continue

        try:
            data = JSONCodec.loads(part)
        except Exception:
            continue

        if not isinstance(data, dict):
            continue

        if data.get('type', '').startswith('response.'):
            output, meta = handle_responses_streaming_event(data, assistant_message.get('output', []))
            if output:
                assistant_message['output'] = output
            if meta and meta.get('usage'):
                assistant_message['usage'] = update_usage_snapshot(assistant_message.get('usage'), meta['usage'])
            continue

        raw_usage = data.get('usage', {}) or {}
        raw_usage.update(data.get('timings', {}))
        if raw_usage:
            assistant_message['usage'] = update_usage_snapshot(assistant_message.get('usage'), raw_usage)

        for choice in data.get('choices', []):
            if choice.get('finish_reason'):
                assistant_message['finish_reason'] = choice['finish_reason']
            delta = choice.get('delta', {}) or {}
            content = delta.get('content')
            reasoning_content = delta.get('reasoning_content') or delta.get('reasoning') or delta.get('thinking')

            if reasoning_content:
                output = assistant_message.setdefault('output', [])
                if not output or output[-1].get('type') != 'reasoning':
                    output.append(
                        {
                            'type': 'reasoning',
                            'id': output_id('r'),
                            'status': 'in_progress',
                            'start_tag': '<think>',
                            'end_tag': '</think>',
                            'attributes': {'type': 'reasoning_content'},
                            'content': [],
                            'summary': None,
                            'started_at': time.time(),
                        }
                    )

                append_output_text(output[-1], reasoning_content)

            if content:
                output = assistant_message.get('output')
                if output:
                    if output[-1].get('type') == 'reasoning':
                        output[-1]['status'] = 'completed'
                        output[-1]['ended_at'] = time.time()
                        output[-1]['duration'] = int(output[-1]['ended_at'] - output[-1]['started_at'])

                    if not output or output[-1].get('type') != 'message':
                        output.append(
                            {
                                'type': 'message',
                                'id': output_id('msg'),
                                'status': 'in_progress',
                                'role': 'assistant',
                                'content': [],
                            }
                        )

                    append_output_text(output[-1], content)

                if 'content' in assistant_message:
                    append_to_text_field(assistant_message, 'content', content)
                else:
                    assistant_message['content'] = '' + content

    return done


async def background_tasks_handler(ctx):
    request = ctx['request']
    form_data = ctx['form_data']
    user = ctx['user']
    metadata = ctx['metadata']
    tasks = ctx['tasks']
    event_emitter = ctx['event_emitter']

    if not await get_verified_user_by_id(user.id):
        return

    # Messages the user sent while this reply ran are answered now; follow-ups for it would go unused.
    if is_saved_chat_id(metadata.get('chat_id')) and await ChatMessages.has_queued_message(
        metadata['chat_id'], metadata['message_id']
    ):
        from open_webui.utils.subagents import get_pending_run, process_pending_internal_messages

        tasks = {key: value for key, value in (tasks or {}).items() if key != TASKS.FOLLOW_UP_GENERATION}
        try:
            await process_pending_internal_messages(
                request, metadata['chat_id'], user.id, get_pending_run(metadata), reply_id=metadata['message_id']
            )
        except Exception:
            log.exception('Failed to answer queued messages for chat %s', metadata['chat_id'])

    message = None
    messages = []

    if is_saved_chat_id(metadata.get('chat_id')):
        messages_map = await Chats.get_messages_map_by_chat_id(metadata['chat_id'])
        if not messages_map:
            # Chat was deleted while the response was streaming — skip background tasks
            return
        message = messages_map.get(metadata['message_id'])

        message_list = get_message_list(messages_map, metadata['message_id'])

        # Remove details tags and files from the messages.
        # as get_message_list creates a new list, it does not affect
        # the original messages outside of this handler

        messages = []
        for message in message_list:
            content = message.get('content', '')
            if isinstance(content, list):
                content = '\n'.join(
                    item['text']
                    for item in content
                    if isinstance(item, dict) and item.get('type') == 'text' and isinstance(item.get('text'), str)
                )

            if isinstance(content, str):
                content = re.sub(
                    r'<details\b[^<>]*>(?:(?!<details\b).)*?<\/details>|!\[[^\[\]]*\]\([^()]*\)',
                    '',
                    content,
                    flags=re.S | re.I,
                ).strip()

            messages.append(
                {
                    **message,
                    'role': message.get('role', 'assistant'),  # Safe fallback for missing role
                    'content': content,
                }
            )
    else:
        # Local temp chat, get the model and message from the form_data
        message = get_last_user_message_item(form_data.get('messages', []))
        messages = form_data.get('messages', [])
        if message:
            message = {**message, 'model': form_data.get('model')}

    if message and 'model' in message:
        model_id = form_data['model'] if ctx.get('model', {}).get('owned_by') == 'router' else message['model']
        if tasks and messages:
            if TASKS.FOLLOW_UP_GENERATION in tasks and tasks[TASKS.FOLLOW_UP_GENERATION]:
                follow_up_messages = list(messages)
                assistant_message = ctx.get('assistant_message')
                if not is_saved_chat_id(metadata.get('chat_id')) and assistant_message:
                    if follow_up_messages[-1].get('role') == 'assistant' and (
                        follow_up_messages[-1].get('id') == metadata['message_id']
                        or get_content_from_message(follow_up_messages[-1])
                        == get_content_from_message(assistant_message)
                    ):
                        follow_up_messages.pop()
                    follow_up_messages.append({**assistant_message, 'role': 'assistant', 'id': metadata['message_id']})

                res = await generate_follow_ups(
                    request,
                    {
                        'model': model_id,
                        'messages': follow_up_messages,
                        'message_id': metadata['message_id'],
                        'chat_id': metadata['chat_id'],
                    },
                    user,
                )

                if res and isinstance(res, dict):
                    if len(res.get('choices', [])) == 1:
                        response_message = res.get('choices', [])[0].get('message', {})

                        follow_ups_string = response_message.get('content') or response_message.get(
                            'reasoning_content', ''
                        )
                    else:
                        follow_ups_string = ''

                    try:
                        follow_ups = parse_follow_ups(follow_ups_string)
                        await event_emitter(
                            {
                                'type': 'chat:message:follow_ups',
                                'data': {
                                    'follow_ups': follow_ups,
                                },
                            }
                        )

                        if is_saved_chat_id(metadata.get('chat_id')):
                            await Chats.upsert_message_to_chat_by_id_and_message_id(
                                metadata['chat_id'],
                                metadata['message_id'],
                                {
                                    'followUps': follow_ups,
                                },
                                touch=False,
                            )

                    except Exception as e:
                        pass

            if is_saved_chat_id(metadata.get('chat_id')):  # Only update titles and tags for saved chats
                if TASKS.TITLE_GENERATION in tasks:
                    user_message = get_last_user_message(messages)
                    if user_message and len(user_message) > 100:
                        user_message = user_message[:100] + '...'

                    title = None
                    expected_title = None
                    if str(message['model']).startswith('agent:'):
                        first_user = next((m for m in messages if m.get('role') == 'user'), {})
                        title = (
                            replace_skill_mentions_with_labels(first_user.get('content', '')).strip()[:50] or 'New Chat'
                        )
                        updated = await Chats.update_chat_title_by_id(
                            metadata['chat_id'], title, expected_title='New Chat'
                        )
                        if not updated:
                            return  # The chat was deleted or already renamed.
                        await event_emitter({'type': 'chat:title', 'data': title})
                        expected_title = title
                    if tasks[TASKS.TITLE_GENERATION]:
                        res = await generate_title(
                            request,
                            {
                                'model': model_id,
                                'messages': messages,
                                'chat_id': metadata['chat_id'],
                            },
                            user,
                        )

                        if res and isinstance(res, dict):
                            if len(res.get('choices', [])) == 1:
                                response_message = res.get('choices', [])[0].get('message', {})

                                title_string = (
                                    response_message.get('content')
                                    or response_message.get(
                                        'reasoning_content',
                                    )
                                    or message.get('content', user_message)
                                )
                            else:
                                title_string = ''

                            title_string = title_string[title_string.find('{') : title_string.rfind('}') + 1]

                            try:
                                title = JSONCodec.loads(title_string).get('title', expected_title or user_message)
                            except Exception as e:
                                title = ''

                            if not title:
                                title = expected_title or replace_skill_mentions_with_labels(
                                    messages[0].get('content', user_message)
                                )

                            if expected_title is not None and (not isinstance(title, str) or not title.strip()):
                                title = expected_title
                            updated = await Chats.update_chat_title_by_id(
                                metadata['chat_id'], title, expected_title=expected_title
                            )

                            if updated:
                                await event_emitter(
                                    {
                                        'type': 'chat:title',
                                        'data': title,
                                    }
                                )

                    if title == None and len(messages) == 2 and (not messages_map or len(messages_map) <= 2):
                        title = replace_skill_mentions_with_labels(messages[0].get('content', user_message))

                        await Chats.update_chat_title_by_id(metadata['chat_id'], title)

                        await event_emitter(
                            {
                                'type': 'chat:title',
                                'data': title,
                            }
                        )

                if TASKS.TAGS_GENERATION in tasks and tasks[TASKS.TAGS_GENERATION]:
                    res = await generate_chat_tags(
                        request,
                        {
                            'model': model_id,
                            'messages': messages,
                            'chat_id': metadata['chat_id'],
                        },
                        user,
                    )

                    if res and isinstance(res, dict):
                        if len(res.get('choices', [])) == 1:
                            response_message = res.get('choices', [])[0].get('message', {})

                            tags_string = response_message.get('content') or response_message.get(
                                'reasoning_content', ''
                            )
                        else:
                            tags_string = ''

                        tags_string = tags_string[tags_string.find('{') : tags_string.rfind('}') + 1]

                        try:
                            tags = JSONCodec.loads(tags_string).get('tags', [])
                            await Chats.update_chat_tags_by_id(metadata['chat_id'], tags)

                            await event_emitter(
                                {
                                    'type': 'chat:tags',
                                    'data': tags,
                                }
                            )
                        except Exception as e:
                            pass

        try:
            await run_post_chat_memory_extractor(
                request=request,
                user=user,
                model=ctx.get('model') or {},
                metadata=metadata,
                messages=messages,
            )
        except Exception as e:
            log.debug(f'Post-chat memory extractor error: {e}')

        if messages and not is_temporary_chat_id(metadata.get('chat_id')):
            await review_memory_after_turn(
                request=request,
                user=user,
                model=ctx.get('model'),
                metadata=metadata,
                form_data=form_data,
                assistant_message=ctx.get('assistant_message') or {},
                messages=messages,
            )


async def outlet_filter_handler(ctx):
    """Run outlet filters inline after chat completion.

    Replaces the separate POST /api/chat/completed round-trip.
    Persists outlet-modified content to DB and emits a chat:outlet event
    so the frontend can sync its in-memory state. Returns immediately when
    the model has no filters.

    For temp/API chats, messages are built from form_data plus ctx['assistant_message'].
    """
    request = ctx['request']
    user = ctx['user']
    model = ctx['model']
    metadata = ctx['metadata']
    event_emitter = ctx.get('event_emitter')
    event_caller = ctx.get('event_caller')

    chat_id = metadata.get('chat_id', '')
    message_id = metadata.get('message_id')

    if not chat_id and not ctx.get('assistant_message'):
        return

    if not message_id:
        message_id = output_id('msg')

    is_unsaved_chat = not is_saved_chat_id(chat_id)
    try:
        filter_functions = (
            await get_filter_functions(request, model, metadata.get('filter_ids', [])) if ENABLE_FUNCTIONS else []
        )
        model_id = model.get('id') if isinstance(model, dict) else model
        models = request.app.state.MODELS
        has_pipeline_outlet_filters = bool(
            (isinstance(model, dict) and 'pipeline' in model) or get_sorted_filters(model_id, models)
        )
        if not filter_functions and not has_pipeline_outlet_filters:
            return

        messages_map = None

        if is_unsaved_chat:
            form_messages = ctx.get('form_data', {}).get('messages', [])
            assistant_message = ctx.get('assistant_message', {})

            message_list = [
                {
                    'role': m.get('role'),
                    'content': m.get('content') or get_output_text(m.get('output')),
                }
                for m in form_messages
            ]

            if assistant_message:
                message_list.append(
                    {
                        'id': message_id,
                        'role': 'assistant',
                        **assistant_message,
                    }
                )

            if not message_list:
                return
        else:
            messages_map = await Chats.get_messages_map_by_chat_id(chat_id)
            if not messages_map:
                return

            message_list = get_message_list(messages_map, message_id)
            if not message_list:
                return

        finish_reason = (ctx.get('assistant_message') or {}).get('finish_reason')
        outlet_data = {
            'model': model_id,
            'messages': [
                {
                    'id': m.get('id'),
                    'role': m.get('role'),
                    'content': m.get('content') or get_output_text(m.get('output')),
                    # Filters written for older versions read usage under `info`.
                    'info': m.get('info') or ({'usage': m['usage']} if m.get('usage') else None),
                    'timestamp': m.get('timestamp'),
                    # Deepcopy so in-place filter mutations do not alias messages_map's baseline
                    **({'output': copy.deepcopy(m['output'])} if m.get('output') else {}),
                    **({'usage': m['usage']} if m.get('usage') else {}),
                    **({'sources': m['sources']} if m.get('sources') else {}),
                    **({'finish_reason': finish_reason} if finish_reason and m.get('id') == message_id else {}),
                }
                for m in message_list
            ],
            'filter_ids': metadata.get('filter_ids', []),
            'chat_id': chat_id,
            'session_id': metadata.get('session_id'),
            'id': message_id,
        }

        # Pipeline outlet filters
        try:
            outlet_data = await process_pipeline_outlet_filter(request, outlet_data, user, models)
        except Exception as e:
            log.debug('Pipeline outlet filter error: %s', e)

        # Function outlet filters
        extra_params = {
            '__event_emitter__': event_emitter,
            '__event_call__': event_caller,
            '__user__': user.model_dump() if isinstance(user, UserModel) else {},
            '__metadata__': metadata,
            '__request__': request,
            '__model__': model,
        }

        if filter_functions:
            outlet_result, _ = await process_filter_functions(
                request=request,
                filter_context=None,
                filter_functions=filter_functions,
                filter_type='outlet',
                form_data=outlet_data,
                extra_params=extra_params,
            )
        else:
            outlet_result = outlet_data

        if outlet_result and outlet_result.get('messages'):
            if not is_unsaved_chat and messages_map:
                for message in outlet_result['messages']:
                    outlet_message_id = message.get('id')
                    if outlet_message_id and outlet_message_id in messages_map:
                        original_message = messages_map[outlet_message_id]
                        original_content = original_message.get('content') or get_output_text(
                            original_message.get('output')
                        )
                        message_content = message.get('content') or get_output_text(message.get('output'))
                        content_changed = original_content != message_content
                        output_changed = message.get('output') and message.get('output') != original_message.get(
                            'output'
                        )
                        if content_changed or output_changed:
                            message_update = {
                                'originalContent': original_content,
                                **({'output': message['output']} if output_changed else {}),
                            }
                            if content_changed:
                                message_update['content'] = message_content or ''
                            await Chats.upsert_message_to_chat_by_id_and_message_id(
                                chat_id,
                                outlet_message_id,
                                message_update,
                            )

            if event_emitter:
                await event_emitter(
                    {
                        'type': 'chat:outlet',
                        'data': {'messages': outlet_result['messages']},
                    }
                )
    except Exception as e:
        log.debug('Error running outlet filters: %s', e)


async def non_streaming_chat_response_handler(response, ctx):
    request = ctx['request']

    user = ctx['user']
    metadata = ctx['metadata']
    events = ctx['events']

    event_emitter = ctx['event_emitter']

    response, response_data = get_response_data(response)
    if response_data is None:
        return response

    log_model_usage(
        request,
        user,
        response_data.get('selected_model_id') or ctx['form_data']['model'],
        get_response_usage(response_data),
    )

    chat_id = metadata.get('chat_id') or ''
    save_to_chat = is_saved_chat_id(chat_id)
    continuing = bool(metadata.get('assistant_message_id'))

    if event_emitter:
        try:
            if 'error' in response_data:
                error = response_data.get('error')

                if isinstance(error, dict):
                    error = error.get('detail', error)
                else:
                    error = str(error)

                log.error('Provider returned error (non-streaming): %s', error)

                if save_to_chat:
                    await Chats.upsert_message_to_chat_by_id_and_message_id(
                        metadata['chat_id'],
                        metadata['message_id'],
                        {
                            'error': {'content': error},
                            'done': True,
                            'meta': {'response_ended_at': time.time()},
                        },
                    )
                if isinstance(error, str) or isinstance(error, dict):
                    await event_emitter(
                        {
                            'type': 'chat:message:error',
                            'data': {'error': {'content': error}, 'done': True},
                        }
                    )

            if 'selected_model_id' in response_data and save_to_chat:
                await Chats.upsert_message_to_chat_by_id_and_message_id(
                    metadata['chat_id'],
                    metadata['message_id'],
                    {
                        'selectedModelId': response_data['selected_model_id'],
                        'strategy': response_data.get('strategy'),
                    },
                    touch=False,
                )

            choices = response_data.get('choices', [])
            response_output = response_data.get('output')
            content = (choices[0].get('message', {}).get('content') or '') if choices else ''
            # Native tools only run on the streaming path; still finish the turn.
            tool_calls = choices[0].get('message', {}).get('tool_calls') if choices else None

            if (continuing and 'error' not in response_data) or (
                not continuing and choices and (content or response_output or tool_calls)
            ):
                if content or response_output or tool_calls or continuing:
                    if not continuing:
                        await event_emitter(
                            {
                                'type': 'chat:completion',
                                'data': response_data,
                            }
                        )

                    title = await Chats.get_chat_title_by_id(metadata['chat_id']) if save_to_chat else ''

                    # Use output from backend if provided (OR-compliant backends),
                    # otherwise generate from response content
                    if not response_output:
                        choice_message = choices[0].get('message', {}) if choices else {}
                        reasoning_content = choice_message.get('reasoning_content') or choice_message.get('reasoning')
                        reasoning_details = get_reasoning_details(choice_message)
                        response_output = []
                        if reasoning_content or reasoning_details:
                            reasoning_item = {
                                'type': 'reasoning',
                                'id': output_id('r'),
                                'status': 'completed',
                                'start_tag': '<think>',
                                'end_tag': '</think>',
                                'attributes': {'type': 'reasoning_content'},
                                'content': (
                                    [{'type': 'output_text', 'text': reasoning_content}] if reasoning_content else []
                                ),
                                'summary': None,
                            }
                            if reasoning_details:
                                reasoning_item['reasoning_details'] = (
                                    reasoning_details if isinstance(reasoning_details, list) else [reasoning_details]
                                )
                            response_output.append(reasoning_item)
                        response_output.append(
                            {
                                'type': 'message',
                                'id': output_id('msg'),
                                'status': 'completed',
                                'role': 'assistant',
                                'content': [{'type': 'output_text', 'text': content}],
                            }
                        )

                    if continuing:
                        message = ctx.get('assistant_message') or {}
                        previous = message.get('output') or []
                        if not previous and message.get('content'):
                            previous = [
                                {
                                    'type': 'message',
                                    'id': message.get('id') or output_id('msg'),
                                    'role': 'assistant',
                                    'content': [{'type': 'output_text', 'text': message['content']}],
                                }
                            ]
                        response_output = list(response_output)
                        if (
                            previous
                            and response_output
                            and previous[-1].get('type') == response_output[0].get('type') == 'message'
                            and previous[-1].get('role', 'assistant') == 'assistant'
                            and response_output[0].get('role', 'assistant') == 'assistant'
                        ):
                            response_output[0] = {
                                **previous[-1],
                                **response_output[0],
                                'id': previous[-1].get('id'),
                                'content': [*previous[-1].get('content', []), *response_output[0].get('content', [])],
                            }
                            previous = previous[:-1]
                        response_output = previous + response_output
                        content = get_output_text(response_output)

                    response_output = [*(metadata.get('initial_output') or []), *response_output]
                    from open_webui.utils.subagents import has_upcoming_reply

                    await event_emitter(
                        {
                            'type': 'chat:completion',
                            'data': {
                                **(response_data if continuing else {}),
                                'done': True,
                                'output': response_output,
                                'title': title,
                                'has_upcoming_reply': save_to_chat
                                and await has_upcoming_reply(
                                    request, user.id, metadata['chat_id'], metadata['message_id']
                                ),
                            },
                        }
                    )

                    # Save message in the database
                    usage = normalize_usage(response_data.get('usage', {}) or {})
                    if continuing:
                        usage = merge_usage(
                            (ctx.get('assistant_message') or {}).get('usage'), usage or {'incomplete': True}
                        )
                    finish_reason = choices[0].get('finish_reason') if choices else None

                    if save_to_chat:
                        await Chats.upsert_message_to_chat_by_id_and_message_id(
                            metadata['chat_id'],
                            metadata['message_id'],
                            {
                                'done': True,
                                'meta': {'response_ended_at': time.time()},
                                'role': 'assistant',
                                'output': response_output,
                                **({'usage': usage} if usage else {}),
                            },
                        )

                    await publish_chat_finished_event(request, user, metadata, title, content, response_output)

                    ctx['assistant_message'] = {
                        'content': content,
                        'output': response_output,
                        **({'usage': usage} if usage else {}),
                        **({'finish_reason': finish_reason} if finish_reason else {}),
                    }
                    await outlet_filter_handler(ctx)
                    await background_tasks_handler(ctx)

            response = build_response_object(response, merge_events_into_response(response_data, events))
        except Exception as e:
            log.debug('Error occurred while processing request: %s', e)
            await publish_chat_failed_event(request, user, metadata, str(e))
            pass

        return response

    choices = response_data.get('choices', [])
    output = response_data.get('output')
    content = choices[0].get('message', {}).get('content') if choices else ''
    if ENABLE_API_OUTLET_FILTERS and (content or output):
        usage = normalize_usage(response_data.get('usage', {}) or {})
        finish_reason = choices[0].get('finish_reason') if choices else None
        ctx['assistant_message'] = {
            **({'content': content} if content else {}),
            **({'output': output} if output else {}),
            **({'usage': usage} if usage else {}),
            **({'finish_reason': finish_reason} if finish_reason else {}),
        }
        await outlet_filter_handler(ctx)

    if isinstance(response, dict):
        response = merge_events_into_response(response_data, events)

    return response


async def streaming_chat_response_handler(response, ctx):
    request = ctx['request']

    form_data = ctx['form_data']

    user = ctx['user']
    model = ctx['model']

    metadata = ctx['metadata']
    events = ctx['events']

    event_emitter = ctx['event_emitter']
    event_caller = ctx['event_caller']
    chat_id = metadata.get('chat_id') or ''
    save_to_chat = is_saved_chat_id(chat_id)
    continuing = bool(metadata.get('assistant_message_id'))

    extra_params = {
        '__event_emitter__': event_emitter,
        '__event_call__': event_caller,
        '__user__': user.model_dump() if isinstance(user, UserModel) else {},
        '__metadata__': metadata,
        '__oauth_token__': await get_system_oauth_token(request, user),
        '__request__': request,
        '__model__': model,
        '__chat_id__': metadata.get('chat_id'),
        '__message_id__': metadata.get('message_id'),
    }

    filter_functions = (
        await get_filter_functions(request, model, metadata.get('filter_ids', [])) if ENABLE_FUNCTIONS else []
    )

    # Standard streaming response handler
    # event_caller is optional — only needed for direct (client-side) tools
    # and pyodide code interpreter. Server-side tools work without it.
    if event_emitter:
        task_id = str(uuid4())  # Create a unique task ID.

        # Handle as a background task
        async def response_handler(response, events):
            filter_context = FilterContext()
            tag_scan_positions = {}
            tag_boundary_positions = {}
            response_stream_task_id = metadata.get('task_id') or metadata.get('message_id')

            def tag_output_handler(content_type, tags, output):
                """
                Detect special tags (reasoning, solution, code_interpreter) in streaming
                content and create corresponding OR-aligned output items directly.
                Operates on output items instead of content_blocks.

                Uses the text from the output items themselves for tag detection,
                eliminating state divergence between accumulated content and items.

                Mutates output in place; returns the rewritten output (or None
                if no tag was consumed) and whether a block ended.
                """
                end_flag = False

                def extract_attributes(tag_content):
                    """Extract attributes from a tag if they exist."""
                    attributes = {}
                    if not tag_content:
                        return attributes
                    matches = re.findall(r'(\w+)\s*=\s*"([^"]+)"', tag_content)
                    for key, value in matches:
                        attributes[key] = value
                    return attributes

                def get_last_text(out):
                    """Get text from last message item, or empty string."""
                    if out and out[-1].get('type') == 'message':
                        parts = out[-1].get('content', [])
                        if parts and parts[-1].get('type') == 'output_text':
                            return parts[-1].get('text', '')
                    return ''

                def set_last_text(out, text):
                    """Set text on last message item's output_text."""
                    if out and out[-1].get('type') == 'message':
                        parts = out[-1].get('content', [])
                        if parts and parts[-1].get('type') == 'output_text':
                            parts[-1]['text'] = text

                def get_scanned_length(item, text):
                    item_id = item.get('id')
                    if not item_id:
                        return 0

                    scanned_length = tag_scan_positions.get((item_id, content_type), 0)
                    return scanned_length if scanned_length <= len(text) else 0

                def save_scanned_length(item, text):
                    item_id = item.get('id')
                    if item_id:
                        tag_scan_positions[(item_id, content_type)] = len(text)

                def clear_scanned_length(item):
                    item_id = item.get('id')
                    if item_id:
                        tag_scan_positions.pop((item_id, content_type), None)
                        tag_boundary_positions.pop((item_id, content_type), None)

                def get_tag_boundaries(item, text, scanned_length):
                    """Index of the last '<', and of the last '>' or newline, before scanned_length."""
                    key = (item.get('id'), content_type)
                    scanned, last_open, last_boundary = tag_boundary_positions.get(key, (0, -1, -1))
                    if scanned > scanned_length:  # the item was rewritten, so the cached positions are stale
                        scanned, last_open, last_boundary = 0, -1, -1

                    if scanned < scanned_length:
                        # only text added since the last call can move either position
                        open_tag = text.rfind('<', scanned, scanned_length)
                        if open_tag != -1:
                            last_open = open_tag
                        boundary = max(
                            text.rfind('>', scanned, scanned_length),
                            text.rfind('\n', scanned, scanned_length),
                        )
                        if boundary != -1:
                            last_boundary = boundary
                        tag_boundary_positions[key] = (scanned_length, last_open, last_boundary)

                    return last_open, last_boundary

                # Map content_type to output item type
                output_type_map = {
                    'reasoning': 'reasoning',
                    'solution': 'message',  # solution tags just produce text
                    'code_interpreter': 'open_webui:code_interpreter',
                }
                output_item_type = output_type_map.get(content_type, content_type)

                last_type = output[-1].get('type', '') if output else ''

                if last_type == 'message' and output[-1].get('_tag_type') != content_type:
                    # Use the output item's own text for tag detection
                    item = output[-1]
                    item_text = get_last_text(output)
                    scanned_length = get_scanned_length(item, item_text)
                    max_start_tag_length = max((len(start_tag) for start_tag, _ in tags), default=1)
                    search_start = max(0, scanned_length - max_start_tag_length + 1)

                    if scanned_length and any(
                        start_tag.startswith('<') and start_tag.endswith('>') for start_tag, _ in tags
                    ):
                        open_tag_start, last_tag_boundary = get_tag_boundaries(item, item_text, scanned_length)
                        if open_tag_start > last_tag_boundary:
                            search_start = min(search_start, open_tag_start)

                    for start_tag, end_tag in tags:
                        match = re.compile(_start_tag_pattern(start_tag)).search(item_text, search_start)
                        if match:
                            clear_scanned_length(item)
                            try:
                                attr_content = match.group(1) if match.group(1) else ''
                            except Exception:
                                attr_content = ''

                            attributes = extract_attributes(attr_content)

                            before_tag = item_text[: match.start()]
                            after_tag = item_text[match.end() :]

                            # Keep only text before the tag in the message
                            set_last_text(output, before_tag)

                            if not before_tag.strip():
                                # Remove empty message item
                                if output and output[-1].get('type') == 'message':
                                    output.pop()

                            # Append the new output item
                            if output_item_type == 'reasoning':
                                output.append(
                                    {
                                        'type': 'reasoning',
                                        'id': output_id('r'),
                                        'status': 'in_progress',
                                        'start_tag': start_tag,
                                        'end_tag': end_tag,
                                        'attributes': attributes,
                                        'content': [],
                                        'summary': None,
                                        'started_at': time.time(),
                                    }
                                )
                            elif output_item_type == 'open_webui:code_interpreter':
                                output.append(
                                    {
                                        'type': 'open_webui:code_interpreter',
                                        'id': output_id('ci'),
                                        'status': 'in_progress',
                                        'start_tag': start_tag,
                                        'end_tag': end_tag,
                                        'attributes': attributes,
                                        'lang': attributes.get('lang', 'python'),
                                        'code': '',
                                        'output': None,
                                        'started_at': time.time(),
                                    }
                                )
                            else:
                                # solution or other text-producing tag
                                output.append(
                                    {
                                        'type': 'message',
                                        'id': output_id('msg'),
                                        'status': 'in_progress',
                                        'role': 'assistant',
                                        'content': [{'type': 'output_text', 'text': ''}],
                                        '_tag_type': content_type,
                                        'start_tag': start_tag,
                                        'end_tag': end_tag,
                                        'attributes': attributes,
                                        'started_at': time.time(),
                                    }
                                )

                            if after_tag:
                                # Set the after_tag content on the new item
                                if output_item_type == 'reasoning':
                                    output[-1]['content'] = [{'type': 'output_text', 'text': after_tag}]
                                elif output_item_type == 'open_webui:code_interpreter':
                                    output[-1]['code'] = after_tag
                                else:
                                    set_last_text(output, after_tag)

                                _, recursive_end = tag_output_handler(content_type, tags, output)
                                if recursive_end:
                                    end_flag = True

                            return output, end_flag
                    else:
                        save_scanned_length(item, item_text)

                elif (
                    (last_type == 'reasoning' and content_type == 'reasoning')
                    or (last_type == 'open_webui:code_interpreter' and content_type == 'code_interpreter')
                    or (last_type == 'message' and output[-1].get('_tag_type') == content_type)
                ):
                    item = output[-1]
                    start_tag = item.get('start_tag', '')
                    end_tag = item.get('end_tag', '')

                    # Get the block content from the item itself
                    if last_type == 'reasoning':
                        parts = item.get('content', [])
                        block_content = ''
                        if parts and parts[-1].get('type') == 'output_text':
                            block_content = parts[-1].get('text', '')
                    elif last_type == 'open_webui:code_interpreter':
                        block_content = item.get('code', '')
                    else:
                        block_content = get_last_text(output)

                    scanned_length = get_scanned_length(item, block_content)
                    end_tag_search_start = max(0, scanned_length - max(len(end_tag), 1) + 1)

                    if block_content.find(end_tag, end_tag_search_start) != -1:
                        clear_scanned_length(item)
                        end_flag = True

                        # Strip start and end tags from content
                        start_tag_pattern = _start_tag_pattern(start_tag)
                        block_content = re.sub(start_tag_pattern, '', block_content)

                        end_tag_pattern = rf'{re.escape(end_tag)}'
                        end_tag_regex = re.compile(end_tag_pattern, re.DOTALL)
                        split_content = end_tag_regex.split(block_content, maxsplit=1)

                        block_content = split_content[0].strip() if split_content else ''
                        leftover_content = split_content[1].lstrip() if len(split_content) > 1 else ''

                        if block_content:
                            # Update the item with final content
                            if last_type == 'reasoning':
                                item['content'] = [{'type': 'output_text', 'text': block_content}]
                                item['ended_at'] = time.time()
                                item['duration'] = int(item['ended_at'] - item['started_at'])
                                item['status'] = 'completed'
                            elif last_type == 'open_webui:code_interpreter':
                                item['code'] = block_content
                                item['ended_at'] = time.time()
                                item['duration'] = int(item['ended_at'] - item['started_at'])
                            else:
                                set_last_text(output, block_content)
                                item['ended_at'] = time.time()

                            # Reset by appending a new message item for leftover
                            output.append(
                                {
                                    'type': 'message',
                                    'id': output_id('msg'),
                                    'status': 'in_progress',
                                    'role': 'assistant',
                                    'content': [
                                        {
                                            'type': 'output_text',
                                            'text': leftover_content,
                                        }
                                    ],
                                }
                            )
                        else:
                            # Remove the block if content is empty
                            output.pop()
                            output.append(
                                {
                                    'type': 'message',
                                    'id': output_id('msg'),
                                    'status': 'in_progress',
                                    'role': 'assistant',
                                    'content': [
                                        {
                                            'type': 'output_text',
                                            'text': leftover_content,
                                        }
                                    ],
                                }
                            )
                        return output, end_flag
                    else:
                        save_scanned_length(item, block_content)

                return None, False

            message = (
                ctx.get('assistant_message')
                if continuing
                else (
                    await Chats.get_message_by_id_and_message_id(metadata['chat_id'], metadata['message_id'])
                    if save_to_chat
                    else None
                )
            )

            tool_calls = []

            last_assistant_message = None
            try:
                if form_data['messages'][-1]['role'] == 'assistant':
                    last_assistant_message = get_last_assistant_message(form_data['messages'])
            except Exception as e:
                pass

            initial_content = (
                message.get('content', '') if message else last_assistant_message if last_assistant_message else ''
            )
            content_parts = [initial_content] if initial_content else []

            # Initialize output: use existing from message if continuing, else create new
            existing_output = message.get('output') if message else None
            prior_output = metadata.get('initial_output') or []
            if existing_output and metadata.get('assistant_message_id'):
                prior_output = list(existing_output)
                if (
                    prior_output
                    and prior_output[-1].get('type') == 'message'
                    and prior_output[-1].get('status') == 'in_progress'
                ):
                    msg_parts = prior_output[-1].get('content', [])
                    if not msg_parts or (len(msg_parts) == 1 and not msg_parts[0].get('text', '')):
                        prior_output.pop()
                output = []
                content_parts = []
            elif existing_output:
                output = existing_output
            else:
                # Only create an initial message item if there is content to initialize with
                if initial_content:
                    output = [
                        {
                            'type': 'message',
                            'id': output_id('msg'),
                            'status': 'in_progress',
                            'role': 'assistant',
                            'content': [{'type': 'output_text', 'text': initial_content}],
                        }
                    ]
                    if not continuing:
                        # the client needs this item before the first delta arrives
                        await event_emitter({'type': 'chat:completion', 'data': {'output': output}})
                else:
                    output = []

            if continuing and not prior_output:
                # Keep the prefix separate from provider output indices and tool follow-up messages.
                prior_output, output = output, []
                content_parts = []

            # The request messages already hold the output before this index (preloaded tool results, the reply
            # being continued, earlier tool rounds). A follow-up request adds only what comes after it.
            followup_start = len(prior_output)
            # This stream's part of a continued message, which full_output() folds into the item before it.
            followup_head = None
            # Prepared before the first request (memory recall, skill manifests): nothing the model produced.
            preloaded_output = [] if continuing else list(prior_output)

            def only_preloaded_output():
                return len(prior_output) == len(preloaded_output) and all(
                    item is preloaded for item, preloaded in zip(prior_output, preloaded_output)
                )

            usage = normalize_usage((message or {}).get('usage') or {}) if existing_output else None
            finish_reason = None
            last_response_id = None
            responses_web_search_status_signatures = {}
            latest_responses_stream_state = None
            current_usage = {}
            last_responses_retry_cursor = {}

            def is_message_continuation() -> bool:
                return bool(
                    continuing
                    and prior_output
                    and output
                    and prior_output[-1].get('type') == output[0].get('type') == 'message'
                    and prior_output[-1].get('role', 'assistant') == 'assistant'
                    and output[0].get('role', 'assistant') == 'assistant'
                )

            stored_generated_images = {}

            def full_output():
                for item in output:
                    set_tool_call_metadata(item, metadata.get('tools', {}))
                # Before joining: annotation offsets count from the start of their own part.
                current = link_citation_markers(output)
                if is_message_continuation():
                    return [
                        *prior_output[:-1],
                        {
                            **prior_output[-1],
                            **current[0],
                            'id': prior_output[-1].get('id'),
                            'content': [*prior_output[-1].get('content', []), *current[0].get('content', [])],
                        },
                        *current[1:],
                    ]
                return prior_output + current if prior_output else current

            def followup_output():
                return [*([followup_head] if followup_head else []), *output[followup_start:]]

            stream_response_backgrounds_completed = set()

            async def cleanup_stream_response(stream_response):
                if (
                    stream_response
                    and stream_response.background
                    and id(stream_response) not in stream_response_backgrounds_completed
                ):
                    stream_response_backgrounds_completed.add(id(stream_response))
                    await stream_response.background()

            def enrich_stream_error_with_cursor(error, include_saved_cursor=True, saved_cursor=None):
                if not isinstance(error, dict):
                    return error

                cursor_store = last_responses_retry_cursor if saved_cursor is None else saved_cursor
                cursor_payload = _responses_stream_cursor_from_error(
                    error,
                    latest_responses_stream_state,
                )

                if include_saved_cursor and cursor_store:
                    for key, value in cursor_store.items():
                        cursor_payload.setdefault(key, value)

                if (
                    cursor_payload.get('response_id')
                    and cursor_payload.get('response_sequence_number') is not None
                ):
                    cursor_store.clear()
                    cursor_store.update(cursor_payload)

                if cursor_payload.get('response_id') is not None and error.get('response_id') is None:
                    error['response_id'] = cursor_payload['response_id']

                if (
                    cursor_payload.get('response_sequence_number') is not None
                    and error.get('last_sequence_number') is None
                    and error.get('response_sequence_number') is None
                ):
                    error['last_sequence_number'] = cursor_payload['response_sequence_number']

                if cursor_payload.get('response_route_idx') is not None and error.get('response_route_idx') is None:
                    error['response_route_idx'] = cursor_payload['response_route_idx']

                if cursor_payload.get('response_route_url') is not None and error.get('response_route_url') is None:
                    error['response_route_url'] = cursor_payload['response_route_url']

                return error

            async def record_stream_error(error, saved_cursor=None, diagnostic_cursor=None):
                error = enrich_stream_error_with_cursor(error, saved_cursor=saved_cursor)
                log.error('Provider returned error (streaming): %s', error)
                current_output = full_output()
                cursor_payload = _responses_stream_cursor_from_error(
                    error,
                    latest_responses_stream_state,
                )
                cursor_store = last_responses_retry_cursor if saved_cursor is None else saved_cursor
                if cursor_store:
                    for key, value in cursor_store.items():
                        cursor_payload.setdefault(key, value)
                if diagnostic_cursor:
                    for key, value in diagnostic_cursor.items():
                        cursor_payload.setdefault(key, value)
                error_payload = {'content': error}
                message_update = {
                    'content': serialize_output(current_output),
                    'output': current_output,
                    'done': False,
                    'error': error_payload,
                }
                message_update.update(cursor_payload)
                try:
                    await Chats.upsert_message_to_chat_by_id_and_message_id(
                        metadata['chat_id'],
                        metadata['message_id'],
                        message_update,
                    )
                except Exception:
                    pass

                event_data = {
                    'content': serialize_output(full_output()),
                    'output': full_output(),
                    'done': False,
                    'error': error,
                }
                event_data.update(cursor_payload)
                await event_emitter(
                    {
                        'type': 'chat:completion',
                        'data': event_data,
                    }
                )

            async def try_resume_background_response(error, attempt):
                if not ENABLE_RESPONSES_API_BACKGROUND_RESUME:
                    return None

                if not isinstance(error, dict):
                    return None

                response_id = error.get('response_id')
                sequence_number = error.get('last_sequence_number')
                route_idx = error.get('response_route_idx')

                if not response_id or sequence_number is None:
                    return None

                if route_idx is None:
                    log.warning(
                        'Cannot resume background response without stored route '
                        '(chat_id=%s, message_id=%s, response_id=%s)',
                        metadata.get('chat_id'),
                        metadata.get('message_id'),
                        response_id,
                    )
                    return None

                model_id_for_resume = form_data.get('model')
                if not model_id_for_resume:
                    return None

                log.warning(
                    'Resuming background response stream '
                    '(attempt=%s, chat_id=%s, message_id=%s, response_id=%s, starting_after=%s, route_idx=%s)',
                    attempt,
                    metadata.get('chat_id'),
                    metadata.get('message_id'),
                    response_id,
                    sequence_number,
                    route_idx,
                )

                await event_emitter(
                    {
                        'type': 'status',
                        'data': {
                            'action': 'stream_resume',
                            'description': f'Upstream stream interrupted; resuming response {response_id}',
                            'done': False,
                            'hidden': True,
                        },
                    }
                )

                try:
                    return await resume_response_stream(
                        request=request,
                        model_id=model_id_for_resume,
                        response_id=response_id,
                        starting_after=sequence_number,
                        route_idx=route_idx,
                        user=user,
                    )
                except Exception as e:
                    log.warning(
                        'Background response resume setup failed; falling back '
                        '(chat_id=%s, message_id=%s, response_id=%s, route_idx=%s): %s',
                        metadata.get('chat_id'),
                        metadata.get('message_id'),
                        response_id,
                        route_idx,
                        e,
                        exc_info=True,
                    )
                    error['background_resume_error'] = {
                        'code': e.__class__.__name__,
                        'message': str(e),
                        'type': 'stream_resume_error',
                    }
                    return None

            async def prepare_contextual_stream_retry(error, attempt, max_attempts, base_form_data):
                nonlocal content_parts
                nonlocal usage
                nonlocal output
                nonlocal prior_output
                nonlocal last_response_id
                nonlocal followup_start
                nonlocal followup_head

                interrupted_output = full_output()
                retry_output = _clean_output_for_contextual_retry(interrupted_output)
                # Text the interrupted stream had already written stays after the index, so the next tool
                # follow-up still shows it to the model.
                followup_start = min(
                    len(_clean_output_for_contextual_retry(interrupted_output[:followup_start])),
                    len(retry_output),
                )
                followup_head = None
                retry_messages = convert_output_to_messages(
                    retry_output,
                    raw=True,
                    reasoning_format=get_reasoning_format(model),
                )

                web_search_resume_message = convert_web_search_output_to_resume_message(retry_output, interrupted=True)
                if web_search_resume_message:
                    retry_messages.append(web_search_resume_message)

                retry_messages.append(_build_stream_resume_instruction(error, retry_output))

                retry_form_data = copy.deepcopy(base_form_data)
                retry_form_data['stream'] = True
                retry_form_data['metadata'] = metadata
                retry_form_data.pop('previous_response_id', None)
                retry_form_data['messages'] = [
                    *base_form_data.get('messages', []),
                    *retry_messages,
                ]

                prior_output = retry_output
                content_parts[:] = [serialize_output(prior_output)] if prior_output else []
                usage = None
                output = []
                last_response_id = None
                responses_web_search_status_signatures.clear()
                tool_calls.clear()

                log.warning(
                    'Falling back to contextual response retry '
                    '(attempt %s/%s, chat_id=%s, message_id=%s): %s',
                    attempt,
                    max_attempts,
                    metadata.get('chat_id'),
                    metadata.get('message_id'),
                    error,
                )

                await event_emitter(
                    {
                        'type': 'status',
                        'data': {
                            'action': 'stream_retry',
                            'description': f'Could not resume upstream response; continuing from partial context ({attempt}/{max_attempts})',
                            'done': False,
                            'hidden': True,
                        },
                    }
                )

                current_output = full_output()
                if metadata.get('chat_id') and not metadata['chat_id'].startswith('channel:'):
                    try:
                        await Chats.upsert_message_to_chat_by_id_and_message_id(
                            metadata['chat_id'],
                            metadata['message_id'],
                            {
                                'content': serialize_output(current_output),
                                'output': current_output,
                                'error': None,
                            },
                        )
                    except Exception:
                        pass

                await event_emitter(
                    {
                        'type': 'chat:completion',
                        'data': {
                            'content': serialize_output(current_output),
                            'output': current_output,
                        },
                    }
                )

                return retry_form_data

            async def policy_restart(fallback, request_form_data):
                """Start the reply over on a model picked because a safety check stopped the last one.

                Everything the stopped model produced is dropped (text, searches, tool rounds); only what
                was prepared before the first request stays. Returns the request for the new model: the
                messages as they were before the tool rounds, with the new model's own system prompt in
                place of the stopped model's. Later tool rounds build on the same messages.
                """
                nonlocal content_parts
                nonlocal usage
                nonlocal output
                nonlocal prior_output
                nonlocal last_response_id
                nonlocal followup_start
                nonlocal followup_head
                nonlocal messages

                output = []
                prior_output = list(preloaded_output)
                followup_start = len(prior_output)
                followup_head = None
                content_parts[:] = []
                usage = None
                last_response_id = None
                responses_web_search_status_signatures.clear()
                form_data.pop('reasoning_effort_level', None)

                restart_messages = copy.deepcopy(form_data['messages'])
                if fallback['mode'] == 'model':
                    restored = restore_request_system(restart_messages, metadata)
                    if restored is None:
                        log.warning(
                            'No copy of the request system message; %s keeps the prompt of the model it replaces',
                            fallback['id'],
                        )
                    else:
                        info = fallback.get('info')
                        system = info.params.model_dump().get('system') if info and info.params else None
                        restart_messages = (
                            await apply_system_prompt_to_body(system, {'messages': restored}, metadata, user)
                        )['messages']
                form_data['messages'] = restart_messages
                messages = list(restart_messages)

                restart = copy.deepcopy(request_form_data)
                restart['messages'] = copy.deepcopy(restart_messages)
                restart['stream'] = True
                restart.pop('previous_response_id', None)
                return restart

            async def show_kept_output():
                """Save and show what is left of the reply after a model switch dropped part of it."""
                kept_output = full_output()
                kept_content = serialize_output(kept_output) if kept_output else ''
                if metadata.get('chat_id') and not metadata['chat_id'].startswith('channel:'):
                    try:
                        await Chats.upsert_message_to_chat_by_id_and_message_id(
                            metadata['chat_id'],
                            metadata['message_id'],
                            {'content': kept_content, 'output': kept_output, 'error': None},
                        )
                    except Exception:
                        pass
                await event_emitter(
                    {'type': 'chat:completion', 'data': {'content': kept_content, 'output': kept_output}}
                )

            async def start_model_fallback(error, base_form_data, bypass_system_prompt=False, followup=False):
                """Ask the next model on the fallback list when this one failed before answering.

                Returns (form_data, streaming response, restarted) for the new model, or None to keep
                the original error. Only reasoning and hosted searches may be discarded.

                followup: base_form_data is a tool follow-up request. It already carries the earlier
                rounds, so the next model continues from them and the reply so far is kept.

                A reply stopped by the provider's safety check starts over on the model's policy list
                instead, wherever it was stopped (restarted is then True); see policy_restart.
                """
                nonlocal content_parts
                nonlocal usage
                nonlocal output
                nonlocal prior_output
                nonlocal last_response_id

                kind = fallback_kind(error)
                if kind is None:
                    return None
                if kind == 'policy':
                    # A reply being continued keeps what it already has, so it cannot start over.
                    if continuing:
                        return None
                # Preloaded output is already in the request, so the next model gets it too.
                elif not (followup or only_preloaded_output()) or not output_allows_fallback(output):
                    return None

                while True:
                    fallback = await next_fallback(request, user, metadata, kind=kind)
                    if fallback is None:
                        return None
                    policy = kind == 'policy'
                    reason = fallback_reason(kind)
                    origin_id = fallback_state(metadata)['origin']
                    record_fallback(metadata, fallback, reason)
                    log.warning(
                        'Model %s %s (%s); answering with %s (%s) for chat_id=%s message_id=%s',
                        origin_id,
                        'was stopped by a safety check' if policy else 'failed before answering',
                        error,
                        fallback['id'],
                        fallback['mode'],
                        metadata.get('chat_id'),
                        metadata.get('message_id'),
                    )

                    tool_calls.clear()
                    if policy:
                        retry_form_data = apply_fallback_to_form_data(
                            await policy_restart(fallback, base_form_data), metadata, origin_id, fallback
                        )
                    else:
                        output = []
                        if not followup:
                            # Earlier rounds keep their text and usage.
                            content_parts[:] = []
                            usage = None
                        last_response_id = None
                        responses_web_search_status_signatures.clear()
                        # Later tool rounds reuse form_data; a level picked for the first model may not exist here.
                        form_data.pop('reasoning_effort_level', None)

                        retry_form_data = apply_fallback_to_form_data(
                            copy.deepcopy(base_form_data), metadata, origin_id, fallback
                        )
                        retry_form_data['stream'] = True
                        retry_form_data.pop('previous_response_id', None)

                    await show_kept_output()
                    await event_emitter(
                        {'type': 'status', 'data': fallback_status(request, origin_id, fallback, reason)}
                    )

                    try:
                        retry_response = await generate_chat_completion(
                            request,
                            retry_form_data,
                            user,
                            # A restarted request already carries the new model's prompt.
                            bypass_system_prompt=True if policy else bypass_system_prompt,
                        )
                    except Exception as e:
                        status_code = e.status_code if isinstance(e, HTTPException) else None
                        next_kind = fallback_kind(e.detail if isinstance(e, HTTPException) else str(e), status_code)
                    else:
                        if isinstance(retry_response, StreamingResponse):
                            return retry_form_data, retry_response, policy
                        next_kind = (
                            response_fallback_kind(retry_response)
                            if isinstance(retry_response, Response)
                            else fallback_kind(None, getattr(retry_response, 'status_code', None))
                        )
                    if next_kind is None or (next_kind == 'policy' and continuing):
                        return None
                    if next_kind == 'policy':
                        kind = 'policy'

            async def request_followup(followup_form_data):
                """Send a tool follow-up; when the model is unavailable, ask the next one on its fallback list.

                Returns (form_data, response); an error the list cannot help with comes back as it is.
                """
                while True:
                    failure = None
                    response = None
                    try:
                        response = await generate_chat_completion(
                            request,
                            followup_form_data,
                            user,
                            bypass_system_prompt=True,
                        )
                    except Exception as e:
                        status_code = e.status_code if isinstance(e, HTTPException) else None
                        kind = fallback_kind(e.detail if isinstance(e, HTTPException) else str(e), status_code)
                        if kind is None or (kind == 'policy' and continuing):
                            raise
                        failure = e
                    else:
                        status_code = getattr(response, 'status_code', 200)
                        if isinstance(response, StreamingResponse) or status_code < 400:
                            return followup_form_data, response
                        kind = (
                            response_fallback_kind(response)
                            if isinstance(response, Response)
                            else fallback_kind(None, status_code)
                        )
                        if kind is None or (kind == 'policy' and continuing):
                            return followup_form_data, response

                    fallback = await next_fallback(request, user, metadata, kind=kind)
                    if fallback is None:
                        if failure is not None:
                            raise failure
                        return followup_form_data, response
                    if response is not None and getattr(response, 'background', None):
                        # This response is dropped, so run its cleanup here.
                        try:
                            await response.background()
                        except Exception:
                            log.debug('Failed to clean up a dropped error response', exc_info=True)
                    origin_id = fallback_state(metadata)['origin']
                    reason = fallback_reason(kind)
                    record_fallback(metadata, fallback, reason)
                    log.warning(
                        'Model %s %s in a tool follow-up; answering with %s (%s) for chat_id=%s message_id=%s',
                        origin_id,
                        'was stopped by a safety check' if kind == 'policy' else 'unavailable',
                        fallback['id'],
                        fallback['mode'],
                        metadata.get('chat_id'),
                        metadata.get('message_id'),
                    )
                    if kind == 'policy':
                        # The caller takes the reply so far as the prefix of the next stream: by now, nothing
                        # but what was prepared before the first request.
                        followup_form_data = apply_fallback_to_form_data(
                            await policy_restart(fallback, followup_form_data), metadata, origin_id, fallback
                        )
                        await show_kept_output()
                    else:
                        form_data.pop('reasoning_effort_level', None)
                        followup_form_data = apply_fallback_to_form_data(
                            followup_form_data, metadata, origin_id, fallback
                        )
                        followup_form_data.pop('previous_response_id', None)
                    await event_emitter(
                        {'type': 'status', 'data': fallback_status(request, origin_id, fallback, reason)}
                    )

            async def emit_responses_web_search_statuses(items: list):
                for item in items or []:
                    status_data = build_responses_web_search_status(item)
                    if not status_data:
                        continue

                    status_key = status_data.get('id') or item.get('id')
                    if not status_key:
                        continue

                    signature = json.dumps(status_data, sort_keys=True, ensure_ascii=False)
                    if responses_web_search_status_signatures.get(status_key) == signature:
                        continue

                    responses_web_search_status_signatures[status_key] = signature
                    await event_emitter(
                        {
                            'type': 'status',
                            'data': status_data,
                        }
                    )
            stream_size = 0
            snapshot_size = 0

            async def save_current_response_stream():
                nonlocal stream_size, snapshot_size
                stream_size = snapshot_size = await save_response_stream(
                    request.app.state.redis,
                    response_stream_task_id,
                    chat_id,
                    metadata.get('message_id'),
                    full_output(),
                )

            async def save_response_delta(delta):
                nonlocal stream_size
                if not stream_size or not request.app.state.redis:
                    return
                # Code blocks write to `code`, not the event's text field.
                if not isinstance(delta.get('delta'), str) or any(
                    item.get('type') == 'open_webui:code_interpreter' for item in output
                ):
                    stream_size = 0
                    return
                line = dumps_bytes(delta) + b'\n'
                if stream_size + len(line) <= snapshot_size * 2 and await append_response_stream(
                    request.app.state.redis, response_stream_task_id, line, stream_size
                ):
                    stream_size += len(line)
                else:
                    # Snapshot after the whole provider chunk, which may update several items.
                    stream_size = 0

            def get_message_error_content(error):
                if isinstance(error, HTTPException):
                    error = error.detail
                elif isinstance(error, dict):
                    error = error.get('detail', error)
                else:
                    error = str(error)

                return error if isinstance(error, (str, dict)) else str(error)

            async def emit_message_error(error_content):
                if save_to_chat:
                    await Chats.upsert_message_to_chat_by_id_and_message_id(
                        metadata['chat_id'],
                        metadata['message_id'],
                        {'error': {'content': error_content}},
                    )
                await event_emitter(
                    {
                        'type': 'chat:message:error',
                        'data': {'error': {'content': error_content}},
                    }
                )

            reasoning_tags_param = metadata.get('params', {}).get('reasoning_tags')
            DETECT_REASONING_TAGS = reasoning_tags_param is not False

            # Legacy tool-calling only: native FC gets execute_code as a builtin tool.
            # Same five authz gates as utils/tools.py get_builtin_tools.
            features = metadata.get('features', {}) or {}
            model_capabilities = model.get('info', {}).get('meta', {}).get('capabilities') or {}
            builtin_tools_meta = model.get('info', {}).get('meta', {}).get('builtinTools', {})
            DETECT_CODE_INTERPRETER = (
                metadata.get('params', {}).get('function_calling') == 'legacy'
                and bool(features.get('code_interpreter'))
                and builtin_tools_meta.get('code_interpreter', True)
                and await Config.get('code_interpreter.enable')
                and model_capabilities.get('code_interpreter', True)
                and (
                    getattr(user, 'role', None) == 'admin'
                    or await has_permission(
                        getattr(user, 'id', ''),
                        'features.code_interpreter',
                        await Config.get('user.permissions'),
                    )
                )
            )

            reasoning_tags = []
            if DETECT_REASONING_TAGS:
                if isinstance(reasoning_tags_param, list) and len(reasoning_tags_param) == 2:
                    reasoning_tags = [(reasoning_tags_param[0], reasoning_tags_param[1])]
                else:
                    reasoning_tags = DEFAULT_REASONING_TAGS

            try:
                # deltas of a continued reply assume the client already holds the prior output
                if prior_output:
                    await event_emitter({'type': 'chat:completion', 'data': {'output': full_output()}})

                for event in events:
                    await event_emitter(
                        {
                            'type': 'chat:completion',
                            'data': event,
                        }
                    )

                    # Save message in the database
                    if save_to_chat:
                        await Chats.upsert_message_to_chat_by_id_and_message_id(
                            metadata['chat_id'],
                            metadata['message_id'],
                            {
                                **event,
                            },
                        )

                if (
                    not output
                    and form_data['model'].lower().startswith('gpt-5')
                    and not metadata.get("reasoning_placeholder_emitted")
                ):
                    output = [build_responses_reasoning_placeholder()]
                    await event_emitter(
                        {
                            "type": "chat:completion",
                            "data": {
                                "content": serialize_output(output),
                                "output": output,
                            },
                        }
                    )

                async def stream_body_handler(response, current_form_data):
                    nonlocal usage
                    nonlocal current_usage
                    nonlocal finish_reason
                    nonlocal output
                    nonlocal prior_output
                    nonlocal last_response_id
                    nonlocal latest_responses_stream_state
                    nonlocal stream_size

                    response_tool_calls = []
                    finish_reason = None
                    prior_usage = usage
                    current_usage = {}
                    form_data['model'] = current_form_data['model']

                    delta_count = 0
                    delta_chunk_size = max(
                        CHAT_RESPONSE_STREAM_DELTA_CHUNK_SIZE,
                        int(metadata.get('params', {}).get('stream_delta_chunk_size') or 1),
                    )
                    last_delta_data = None
                    last_delta_type = None
                    last_delta_key = None

                    def get_response_data_with_full_output_index(response_data: dict):
                        if prior_output and isinstance(response_data.get('output_index'), int):
                            if is_message_continuation():
                                output_index = response_data['output_index']
                                content_offset = len(prior_output[-1].get('content', [])) if output_index == 0 else 0
                                return {
                                    **response_data,
                                    'output_index': output_index + len(prior_output) - 1,
                                    'content_index': response_data.get('content_index', 0) + content_offset,
                                }
                            return {
                                **response_data,
                                'output_index': response_data['output_index'] + len(prior_output),
                            }
                        if prior_output and isinstance(response_data.get('response'), dict):
                            # response.output is this round only; the response.completed reducer drops earlier rounds
                            return {
                                **response_data,
                                'response': {
                                    key: value for key, value in response_data['response'].items() if key != 'output'
                                },
                            }
                        return response_data

                    response_route_idx = response.headers.get('x-openwebui-openai-url-idx') if response.headers else None
                    try:
                        response_route_idx = int(response_route_idx) if response_route_idx is not None else None
                    except ValueError:
                        response_route_idx = None

                    responses_stream_state = ResponsesStreamState(
                        route_idx=response_route_idx,
                        route_url=response.headers.get('x-openwebui-openai-base-url') if response.headers else None,
                    )
                    latest_responses_stream_state = responses_stream_state

                    async def flush_pending_delta_data(threshold: int = 0):
                        nonlocal delta_count
                        nonlocal last_delta_data
                        nonlocal last_delta_type
                        nonlocal last_delta_key

                        if delta_count >= threshold and last_delta_data:
                            await event_emitter({'type': 'response:completion', 'data': last_delta_data})
                            delta_count = 0
                            last_delta_data = None
                            last_delta_type = None
                            last_delta_key = None

                    async def queue_pending_delta_data(delta_data: dict, delta_type: str):
                        nonlocal delta_count
                        nonlocal last_delta_data
                        nonlocal last_delta_type
                        nonlocal last_delta_key

                        delta_data = get_response_data_with_full_output_index(delta_data)
                        await save_response_delta(delta_data)
                        delta_key = get_response_delta_key(delta_data)
                        if (
                            last_delta_data
                            and last_delta_key == delta_key
                            and isinstance(last_delta_data.get('delta'), str)
                            and isinstance(delta_data.get('delta'), str)
                        ):
                            append_to_text_field(last_delta_data, 'delta', delta_data['delta'])
                            delta_count += 1
                        else:
                            if last_delta_data and (last_delta_type != delta_type or last_delta_key != delta_key):
                                await flush_pending_delta_data()

                            delta_count += 1
                            last_delta_data = delta_data
                            last_delta_type = delta_type
                            last_delta_key = delta_key

                        if delta_count >= delta_chunk_size:
                            await flush_pending_delta_data(delta_chunk_size)

                    async def emit_response_completion_event(response_data: dict):
                        nonlocal stream_size
                        for item in [
                            response_data.get('item') or {},
                            *((response_data.get('response') or {}).get('output') or []),
                        ]:
                            set_tool_call_metadata(item, metadata.get('tools', {}))
                        if response_data.get('type', '').endswith('.delta'):
                            await queue_pending_delta_data(
                                response_data,
                                response_data.get('type', 'response.delta'),
                            )
                            return

                        # The page gets what is stored: file references for pictures, links for citations.
                        def as_stored(items: list) -> list:
                            return link_citation_markers(reference_stored_images(items, output))

                        if isinstance(response_data.get('item'), dict):
                            response_data = {**response_data, 'item': as_stored([response_data['item']])[0]}
                        provider_response = response_data.get('response')
                        if isinstance(provider_response, dict) and isinstance(provider_response.get('output'), list):
                            response_data = {
                                **response_data,
                                'response': {**provider_response, 'output': as_stored(provider_response['output'])},
                            }

                        response_data = get_response_data_with_full_output_index(response_data)
                        await flush_pending_delta_data()
                        await event_emitter(
                            {
                                'type': 'chat:completion' if continuing else 'response:completion',
                                'data': {'output': full_output()}
                                if continuing
                                else get_response_completion_event_data(response_data),
                            }
                        )
                        stream_size = 0

                    filter_extra_params = {'__body__': current_form_data, **extra_params} if filter_functions else None

                    async def iter_response_lines():
                        try:
                            async for line in response.body_iterator:
                                yield line
                        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                            stream_error = _responses_stream_error_from_exception(
                                e,
                                responses_stream_state,
                            )
                            if stream_error is None and responses_stream_state.completed:
                                log.warning(
                                    'Responses stream closed after response.completed; '
                                    'finalizing buffered output '
                                    '(chat_id=%s, message_id=%s, response_id=%s, sequence=%s)',
                                    metadata.get('chat_id'),
                                    metadata.get('message_id'),
                                    responses_stream_state.response_id,
                                    responses_stream_state.last_sequence_number,
                                )
                                return
                            raise

                    async for line in iter_response_lines():
                        line = line.decode('utf-8', 'replace') if isinstance(line, bytes) else line
                        data = line

                        # Skip empty lines
                        if not data or data.isspace():
                            continue

                        # "data:" is the prefix for each event
                        if not data.startswith('data:'):
                            # Some upstreams return plain JSON error lines in a streaming response
                            # (without SSE `data:` prefix). Try to normalize these into standard
                            # error events so frontend and DB paths still receive them.
                            try:
                                raw_obj = JSONCodec.loads(data)
                                raw_error = raw_obj.get('error') if isinstance(raw_obj, dict) else None
                                if raw_error:
                                    if save_to_chat:
                                        try:
                                            await Chats.upsert_message_to_chat_by_id_and_message_id(
                                                metadata['chat_id'],
                                                metadata['message_id'],
                                                {
                                                    'error': {'content': raw_error},
                                                },
                                            )
                                        except Exception:
                                            pass
                                    await event_emitter({'type': 'chat:completion', 'data': {'error': raw_error}})
                            except Exception:
                                pass
                            continue

                        # Remove the "data:" prefix
                        data = data[5:].strip()

                        try:
                            data = JSONCodec.loads(data)

                            if filter_functions:
                                data, _ = await process_filter_functions(
                                    request=request,
                                    filter_context=filter_context,
                                    filter_functions=filter_functions,
                                    filter_type='stream',
                                    form_data=data,
                                    extra_params=filter_extra_params,
                                )

                            if data:
                                if 'event' in data:
                                    await event_emitter(data.get('event', {}))

                                if 'selected_model_id' in data:
                                    form_data['model'] = data['selected_model_id']
                                    if save_to_chat:
                                        await Chats.upsert_message_to_chat_by_id_and_message_id(
                                            metadata['chat_id'],
                                            metadata['message_id'],
                                            {
                                                'selectedModelId': form_data['model'],
                                                'strategy': data.get('strategy'),
                                            },
                                            touch=False,
                                        )
                                    await event_emitter(
                                        {
                                            'type': 'chat:completion',
                                            'data': data,
                                        }
                                    )
                                # Check for Responses API events
                                elif data.get('type', '').startswith('response.') or data.get('type', '') == 'error':
                                    response_data_type = data.get('type', '')
                                    if response_data_type in {'response.incomplete', 'response.failed', 'error'}:
                                        finish_reason = 'incomplete'
                                    elif response_data_type == 'response.completed':
                                        finish_reason = data.get('response', {}).get('status', 'completed')
                                    response_data_is_delta = response_data_type.endswith('.delta')
                                    output, response_metadata = handle_responses_streaming_event(data, output)
                                    responses_stream_state.observe(data, output)

                                    # Fork: generated pictures go to file storage instead of the message row.
                                    if save_to_chat and response_data_type in {
                                        'response.output_item.done',
                                        'response.completed',
                                    }:
                                        generated_image_files = await externalize_generated_images(
                                            output, request, metadata, user, stored_generated_images
                                        )
                                        if generated_image_files:
                                            message_files = await Chats.add_message_files_by_id_and_message_id(
                                                metadata['chat_id'],
                                                metadata['message_id'],
                                                generated_image_files,
                                            )
                                            await event_emitter(
                                                {
                                                    'type': 'chat:message:files',
                                                    'data': {'files': message_files or generated_image_files},
                                                }
                                            )

                                    if not response_data_is_delta:
                                        await flush_pending_delta_data()

                                    # Emit citation sources from finalized output items
                                    # (mirrors Chat Completions annotation handling at delta level)
                                    if response_data_type == 'response.output_item.done':
                                        item = data.get('item', {})
                                        if item.get('type') == 'message':
                                            for part in item.get('content', []):
                                                for annotation in part.get('annotations', []):
                                                    if annotation.get('type') == 'url_citation':
                                                        # Handle both flat (Responses API) and nested (Chat Completions) formats
                                                        url_citation = annotation.get('url_citation', annotation)

                                                        url = url_citation.get('url', '')
                                                        title = url_citation.get('title', url)

                                                        if url:
                                                            await event_emitter(
                                                                {
                                                                    'type': 'source',
                                                                    'data': {
                                                                        'source': {
                                                                            'name': title,
                                                                            'url': url,
                                                                        },
                                                                        'document': [title],
                                                                        'metadata': [
                                                                            {
                                                                                'source': url,
                                                                                'name': title,
                                                                            }
                                                                        ],
                                                                    },
                                                                }
                                                            )

                                    await emit_responses_web_search_statuses(output)

                                    if (
                                        metadata.get('chat_id')
                                        and not metadata['chat_id'].startswith('channel:')
                                        and responses_stream_state.last_sequence_number is not None
                                        and data.get('type') in {
                                            'response.in_progress',
                                            'response.output_item.done',
                                            'response.completed',
                                            'response.failed',
                                        }
                                    ):
                                        try:
                                            await Chats.upsert_message_to_chat_by_id_and_message_id(
                                                metadata['chat_id'],
                                                metadata['message_id'],
                                                {
                                                    'response_id': responses_stream_state.response_id,
                                                    'response_sequence_number': responses_stream_state.last_sequence_number,
                                                    'response_route_idx': responses_stream_state.route_idx,
                                                    'response_route_url': responses_stream_state.route_url,
                                                },
                                            )
                                        except Exception:
                                            pass

                                    # print(data)
                                    # Merge any metadata (usage, etc.)
                                    # Strip 'done' — response.completed emits
                                    # it but we may still need to execute tool
                                    # calls. The outer middleware manages the
                                    # actual completion signal.
                                    if response_metadata:
                                        stream_error = response_metadata.get('error')
                                        if stream_error:
                                            if _is_retryable_stream_error(stream_error):
                                                raise RetryableStreamError(stream_error)
                                            raise StreamFatalError(stream_error)

                                        if ENABLE_RESPONSES_API_STATEFUL:
                                            response_id = response_metadata.pop('response_id', None)
                                            if response_id:
                                                last_response_id = response_id

                                        # Normalize and capture usage for DB persistence
                                        if response_metadata.get('usage'):
                                            current_usage = update_usage_snapshot(
                                                current_usage, response_metadata['usage']
                                            )
                                            usage = merge_usage(prior_usage, current_usage)
                                            response_metadata['usage'] = usage

                                        if response_metadata.get('error'):
                                            log.error(
                                                'Provider returned error (streaming): %s', response_metadata['error']
                                            )
                                            if save_to_chat:
                                                try:
                                                    await Chats.upsert_message_to_chat_by_id_and_message_id(
                                                        metadata['chat_id'],
                                                        metadata['message_id'],
                                                        {
                                                            'error': {'content': response_metadata['error']},
                                                        },
                                                    )
                                                except Exception:
                                                    pass
                                            await event_emitter(
                                                {
                                                    'type': 'chat:completion',
                                                    'data': {'error': response_metadata['error']},
                                                }
                                            )

                                    await emit_response_completion_event(data)

                                    if not response_data_is_delta:
                                        snapshot = full_output()
                                        await event_emitter(
                                            {
                                                'type': 'chat:completion',
                                                'data': {
                                                    'output': snapshot,
                                                    'content': serialize_output(snapshot),
                                                    'response_id': responses_stream_state.response_id,
                                                    'response_sequence_number': responses_stream_state.last_sequence_number,
                                                    'response_route_idx': responses_stream_state.route_idx,
                                                },
                                            }
                                        )

                                    if response_metadata and response_metadata.get('usage'):
                                        await event_emitter(
                                            {
                                                'type': 'chat:completion',
                                                'data': {'usage': usage},
                                            }
                                        )
                                    continue
                                else:
                                    choices = data.get('choices', [])

                                    # Normalize usage data to standard format
                                    raw_usage = data.get('usage', {}) or {}
                                    raw_usage.update(data.get('timings', {}))  # llama.cpp
                                    if raw_usage:
                                        current_usage = update_usage_snapshot(current_usage, raw_usage)
                                        usage = merge_usage(prior_usage, current_usage)
                                        await event_emitter(
                                            {
                                                'type': 'chat:completion',
                                                'data': {
                                                    'usage': usage,
                                                },
                                            }
                                        )

                                    if not choices:
                                        error = data.get('error', {})
                                        if error:
                                            if _is_retryable_stream_error(error):
                                                raise RetryableStreamError(error)

                                            raise StreamFatalError(error)
                                        continue

                                    if choices[0].get('finish_reason'):
                                        finish_reason = choices[0]['finish_reason']

                                    delta = choices[0].get('delta', {})
                                    delta_type = 'content'

                                    # Handle delta annotations
                                    annotations = delta.get('annotations')
                                    if annotations:
                                        for annotation in annotations:
                                            if (
                                                annotation.get('type') == 'url_citation'
                                                and 'url_citation' in annotation
                                            ):
                                                url_citation = annotation['url_citation']

                                                url = url_citation.get('url', '')
                                                title = url_citation.get('title', url)

                                                await event_emitter(
                                                    {
                                                        'type': 'source',
                                                        'data': {
                                                            'source': {
                                                                'name': title,
                                                                'url': url,
                                                            },
                                                            'document': [title],
                                                            'metadata': [
                                                                {
                                                                    'source': url,
                                                                    'name': title,
                                                                }
                                                            ],
                                                        },
                                                    }
                                                )

                                    delta_tool_calls = delta.get('tool_calls', None)
                                    if delta_tool_calls:
                                        for delta_tool_call in delta_tool_calls:
                                            tool_call_index = delta_tool_call.get('index')

                                            if tool_call_index is not None:
                                                # Check if the tool call already exists
                                                current_response_tool_call = None
                                                for response_tool_call in response_tool_calls:
                                                    if response_tool_call.get('index') == tool_call_index:
                                                        current_response_tool_call = response_tool_call
                                                        break

                                                if current_response_tool_call is None:
                                                    # Add the new tool call
                                                    delta_tool_call.setdefault('function', {})
                                                    if delta_tool_call['function'].get('name') is None:
                                                        delta_tool_call['function']['name'] = ''
                                                    delta_tool_call['id'] = delta_tool_call.get('id') or output_id('fc')
                                                    # Some providers restart tool call ids on every round
                                                    if any(
                                                        item.get('type') == 'function_call'
                                                        and item.get('call_id') == delta_tool_call['id']
                                                        for item in full_output()
                                                    ):
                                                        delta_tool_call['id'] = output_id('fc')
                                                    delta_arguments = delta_tool_call['function'].get('arguments')
                                                    if not isinstance(delta_arguments, str):
                                                        delta_tool_call['function']['arguments'] = (
                                                            ''
                                                            if delta_arguments is None
                                                            else JSONCodec.dumps(delta_arguments)
                                                        )
                                                    response_tool_calls.append(delta_tool_call)
                                                else:
                                                    # Update the existing tool call
                                                    delta_name = delta_tool_call.get('function', {}).get('name')
                                                    delta_arguments = delta_tool_call.get('function', {}).get(
                                                        'arguments'
                                                    )

                                                    if delta_name:
                                                        current_response_tool_call['function']['name'] = delta_name

                                                    if delta_arguments is not None:
                                                        if not isinstance(delta_arguments, str):
                                                            delta_arguments = JSONCodec.dumps(delta_arguments)
                                                        current_response_tool_call.setdefault('function', {})
                                                        if not isinstance(
                                                            current_response_tool_call['function'].get('arguments'),
                                                            str,
                                                        ):
                                                            current_response_tool_call['function']['arguments'] = ''
                                                        append_to_text_field(
                                                            current_response_tool_call['function'],
                                                            'arguments',
                                                            delta_arguments,
                                                        )

                                        # Emit pending tool calls in real-time as Responses events.
                                        if response_tool_calls:
                                            output_by_call_id = {
                                                item.get('call_id'): (idx, item)
                                                for idx, item in enumerate(output)
                                                if item.get('type') == 'function_call'
                                            }

                                            tool_name_changed = False
                                            for tc in response_tool_calls:
                                                call_id = tc.get('id') or output_id('fc')
                                                tc['id'] = call_id
                                                func = tc.get('function', {})
                                                if call_id in output_by_call_id:
                                                    output_index, item = output_by_call_id[call_id]
                                                    if func.get('name', item.get('name', '')) != item.get('name'):
                                                        stream_size = 0
                                                        tool_name_changed = True
                                                    item['name'] = func.get('name', item.get('name', ''))
                                                    item['arguments'] = func.get('arguments', item.get('arguments', ''))
                                                    item['status'] = 'in_progress'
                                                else:
                                                    output_index = len(output)
                                                    item = {
                                                        'type': 'function_call',
                                                        'id': call_id,
                                                        'call_id': call_id,
                                                        'name': func.get('name', ''),
                                                        'arguments': '',
                                                        'status': 'in_progress',
                                                    }
                                                    output.append(item)
                                                    output_by_call_id[call_id] = (output_index, item)
                                                    await emit_response_completion_event(
                                                        {
                                                            'type': 'response.output_item.added',
                                                            'output_index': output_index,
                                                            'item': item.copy(),
                                                        }
                                                    )
                                                    item['arguments'] = func.get('arguments', '')

                                            for delta_tool_call in delta_tool_calls:
                                                tool_call_index = delta_tool_call.get('index')
                                                current_response_tool_call = next(
                                                    (
                                                        tc
                                                        for tc in response_tool_calls
                                                        if tc.get('index') == tool_call_index
                                                    ),
                                                    None,
                                                )
                                                if not current_response_tool_call:
                                                    continue
                                                call_id = current_response_tool_call.get('id')
                                                output_index, _ = output_by_call_id.get(call_id, (len(output) - 1, {}))
                                                delta_arguments = delta_tool_call.get('function', {}).get('arguments')
                                                if delta_arguments is not None:
                                                    if not isinstance(delta_arguments, str):
                                                        delta_arguments = JSONCodec.dumps(delta_arguments)
                                                    await emit_response_completion_event(
                                                        {
                                                            'type': 'response.function_call_arguments.delta',
                                                            'item_id': call_id,
                                                            'output_index': output_index,
                                                            'delta': delta_arguments,
                                                        }
                                                    )

                                            if tool_name_changed:
                                                # A late tool name can select a native renderer. Flush deltas
                                                # before the full snapshot so arguments are not appended twice.
                                                await flush_pending_delta_data()
                                                await event_emitter(
                                                    {
                                                        'type': 'chat:completion',
                                                        'data': {'output': full_output(), 'flush': True},
                                                    }
                                                )

                                            data = None
                                            delta_type = 'tool_call'

                                    delta_images = delta.get('images')
                                    image_urls = (
                                        await get_image_urls(delta_images, request, metadata, user)
                                        if delta_images
                                        else []
                                    )
                                    if image_urls:
                                        image_file_list = [{'type': 'image', 'url': url} for url in image_urls]
                                        message_files = image_file_list
                                        if save_to_chat:
                                            message_files = await Chats.add_message_files_by_id_and_message_id(
                                                metadata['chat_id'],
                                                metadata['message_id'],
                                                image_file_list,
                                            )
                                            if message_files is None:
                                                message_files = image_file_list

                                        # 'files' would make the emitter save these again.
                                        await event_emitter(
                                            {
                                                'type': 'chat:message:files',
                                                'data': {'files': message_files},
                                            }
                                        )

                                    # content and reasoning deltas are raw JSON: a stream filter can make them any type
                                    value = delta.get('content')
                                    if value and not isinstance(value, str):
                                        value = f'{value}'

                                    reasoning_content = (
                                        delta.get('reasoning_content')
                                        or delta.get('reasoning')
                                        or delta.get('thinking')
                                    )
                                    if reasoning_content and not isinstance(reasoning_content, str):
                                        reasoning_content = f'{reasoning_content}'
                                    reasoning_details = get_reasoning_details(delta)
                                    reasoning_detail_items = (
                                        [item for item in reasoning_details if isinstance(item, dict)]
                                        if isinstance(reasoning_details, list)
                                        else [reasoning_details]
                                        if isinstance(reasoning_details, dict)
                                        else []
                                    )
                                    existing_reasoning_item = next(
                                        (item for item in reversed(output) if item.get('type') == 'reasoning'),
                                        None,
                                    )
                                    message_index = next(
                                        (i for i, item in enumerate(output) if item.get('type') == 'message'),
                                        None,
                                    )
                                    if reasoning_content or (
                                        reasoning_detail_items
                                        and (
                                            existing_reasoning_item
                                            or any(
                                                item.get('text') or item.get('summary') or item.get('data')
                                                for item in reasoning_detail_items
                                            )
                                        )
                                    ):
                                        reasoning_item = (
                                            existing_reasoning_item
                                            if (reasoning_detail_items and not reasoning_content)
                                            or message_index is not None
                                            else None
                                        )

                                        if reasoning_item is None:
                                            if not output or output[-1].get('type') != 'reasoning':
                                                reasoning_item = {
                                                    'type': 'reasoning',
                                                    'id': output_id('r'),
                                                    'status': 'in_progress',
                                                    'start_tag': '<think>',
                                                    'end_tag': '</think>',
                                                    'attributes': {'type': 'reasoning_content'},
                                                    'content': [],
                                                    'summary': None,
                                                    'started_at': time.time(),
                                                }
                                                if message_index is not None:
                                                    reasoning_item['ended_at'] = time.time()
                                                    reasoning_item['duration'] = 0
                                                    reasoning_item['status'] = 'completed'
                                                    output.insert(message_index, reasoning_item)
                                                else:
                                                    output.append(reasoning_item)
                                                await emit_response_completion_event(
                                                    {
                                                        'type': 'response.output_item.added',
                                                        'output_index': output.index(reasoning_item),
                                                        'item': reasoning_item.copy(),
                                                    }
                                                )
                                            else:
                                                reasoning_item = output[-1]

                                        if reasoning_content:
                                            # A GPT reasoning placeholder can also be followed by
                                            # Chat Completions deltas. Adopt that format before
                                            # appending text so the answer closes the reasoning
                                            # item instead of entering a tag block with empty tags.
                                            if is_transient_reasoning_placeholder(reasoning_item):
                                                reasoning_item.pop('_placeholder', None)
                                                reasoning_item.update(
                                                    {
                                                        'start_tag': '<think>',
                                                        'end_tag': '</think>',
                                                        'attributes': {'type': 'reasoning_content'},
                                                    }
                                                )
                                            # Append to reasoning content
                                            parts = reasoning_item.get('content', [])
                                            if parts and parts[-1].get('type') == 'output_text':
                                                append_to_text_field(parts[-1], 'text', reasoning_content)
                                            else:
                                                reasoning_item['content'] = [
                                                    {
                                                        'type': 'output_text',
                                                        'text': reasoning_content,
                                                    }
                                                ]

                                            reasoning_index = output.index(reasoning_item)
                                            data = {
                                                'type': 'response.reasoning_text.delta',
                                                'item_id': reasoning_item.get('id'),
                                                'output_index': reasoning_index,
                                                'content_index': max(
                                                    len(reasoning_item.get('content', [])) - 1,
                                                    0,
                                                ),
                                                'delta': reasoning_content,
                                            }
                                            await emit_response_completion_event(data)
                                            data = None

                                        if reasoning_detail_items:
                                            merge_streamed_reasoning_details(
                                                reasoning_item.setdefault('reasoning_details', []),
                                                reasoning_detail_items,
                                            )
                                            data = None

                                    if value:
                                        if (
                                            output
                                            and output[-1].get('type') == 'reasoning'
                                            and output[-1].get('attributes', {}).get('type') == 'reasoning_content'
                                        ):
                                            reasoning_item = output[-1]
                                            reasoning_item['ended_at'] = time.time()
                                            reasoning_item['duration'] = int(
                                                reasoning_item['ended_at'] - reasoning_item['started_at']
                                            )
                                            reasoning_item['status'] = 'completed'
                                            await emit_response_completion_event(
                                                {
                                                    'type': 'response.output_item.done',
                                                    'output_index': len(output) - 1,
                                                    'item': reasoning_item.copy(),
                                                }
                                            )

                                            output.append(
                                                {
                                                    'type': 'message',
                                                    'id': output_id('msg'),
                                                    'status': 'in_progress',
                                                    'role': 'assistant',
                                                    'content': [
                                                        {
                                                            'type': 'output_text',
                                                            'text': '',
                                                        }
                                                    ],
                                                }
                                            )

                                        if ENABLE_CHAT_RESPONSE_BASE64_IMAGE_URL_CONVERSION:
                                            value = await convert_markdown_base64_images(
                                                request,
                                                value,
                                                {
                                                    'chat_id': metadata.get('chat_id', None),
                                                    'message_id': metadata.get('message_id', None),
                                                },
                                                user,
                                            )

                                        # closure-cell str += recopies per chunk; append + join once at read is O(n)
                                        content_parts.append(value)

                                        # Continue the open tag block so its start tag is not re-detected on each chunk.
                                        last_item = output[-1] if output else None
                                        last_item_type = last_item.get('type', '') if last_item else ''
                                        inside_tag_block = (
                                            last_item is not None
                                            and last_item.get('status') == 'in_progress'
                                            and last_item.get('attributes', {}).get('type') != 'reasoning_content'
                                            and (
                                                last_item_type == 'reasoning'
                                                or last_item_type == 'open_webui:code_interpreter'
                                                or (
                                                    last_item_type == 'message'
                                                    and last_item.get('_tag_type') is not None
                                                )
                                            )
                                        )

                                        if inside_tag_block:
                                            # Append to the existing tag-based item
                                            if last_item_type == 'open_webui:code_interpreter':
                                                last_item['code'] = last_item.get('code', '') + value
                                            elif last_item_type == 'reasoning':
                                                parts = last_item.get('content', [])
                                                if parts and parts[-1].get('type') == 'output_text':
                                                    append_to_text_field(parts[-1], 'text', value)
                                                else:
                                                    last_item['content'] = [
                                                        {
                                                            'type': 'output_text',
                                                            'text': value,
                                                        }
                                                    ]
                                            else:
                                                # solution or other _tag_type message
                                                msg_parts = last_item.get('content', [])
                                                if msg_parts and msg_parts[-1].get('type') == 'output_text':
                                                    append_to_text_field(msg_parts[-1], 'text', value)
                                                else:
                                                    last_item['content'] = [
                                                        {
                                                            'type': 'output_text',
                                                            'text': value,
                                                        }
                                                    ]
                                        else:
                                            if not output or output[-1].get('type') != 'message':
                                                output.append(
                                                    {
                                                        'type': 'message',
                                                        'id': output_id('msg'),
                                                        'status': 'in_progress',
                                                        'role': 'assistant',
                                                        'content': [
                                                            {
                                                                'type': 'output_text',
                                                                'text': '',
                                                            }
                                                        ],
                                                    }
                                                )

                                            # Append value to last message item's text
                                            msg_parts = output[-1].get('content', [])
                                            if msg_parts and msg_parts[-1].get('type') == 'output_text':
                                                append_to_text_field(msg_parts[-1], 'text', value)
                                            else:
                                                output[-1]['content'] = [
                                                    {
                                                        'type': 'output_text',
                                                        'text': value,
                                                    }
                                                ]

                                        tag_output = None

                                        if DETECT_REASONING_TAGS:
                                            if not any(
                                                item.get('attributes', {}).get('type') == 'reasoning_content'
                                                for item in output
                                            ):
                                                tag_output, _ = tag_output_handler(
                                                    'reasoning',
                                                    reasoning_tags,
                                                    output,
                                                )

                                            solution_output, _ = tag_output_handler(
                                                'solution',
                                                DEFAULT_SOLUTION_TAGS,
                                                output,
                                            )
                                            if solution_output is not None:
                                                tag_output = solution_output

                                        if DETECT_CODE_INTERPRETER:
                                            code_output, end = tag_output_handler(
                                                'code_interpreter',
                                                DEFAULT_CODE_INTERPRETER_TAGS,
                                                output,
                                            )
                                            if code_output is not None:
                                                tag_output = code_output

                                            if end:
                                                break

                                        target_index = len(output) - 1
                                        target_item = output[target_index] if target_index >= 0 else {}
                                        target_content = target_item.get('content', [])
                                        content_index = max(len(target_content) - 1, 0)
                                        delta_event_type = (
                                            'response.reasoning_text.delta'
                                            if target_item.get('type') == 'reasoning'
                                            else 'response.output_text.delta'
                                        )
                                        data = {
                                            'type': delta_event_type,
                                            'item_id': target_item.get('id'),
                                            'output_index': target_index,
                                            'content_index': content_index,
                                            'delta': value,
                                        }
                                        delta_type = delta_event_type

                                        # the raw chunk still carries the tag text: resend the cleaned output instead
                                        if tag_output is not None:
                                            await flush_pending_delta_data()
                                            await event_emitter(
                                                {'type': 'chat:completion', 'data': {'output': full_output()}}
                                            )
                                            stream_size = 0
                                            data = None

                                if delta and data:
                                    await queue_pending_delta_data(data, delta_type)
                                elif data:
                                    await event_emitter(
                                        {
                                            'type': 'chat:completion',
                                            'data': data,
                                        }
                                    )
                        except RetryableStreamError:
                            raise
                        except StreamFatalError:
                            raise
                        except (asyncio.CancelledError, KeyboardInterrupt):
                            raise
                        except Exception as e:
                            done = 'data: [DONE]' in line
                            if done:
                                pass
                            else:
                                log.debug('Error: %s', e)
                                stream_size = 0
                                continue
                        finally:
                            if not stream_size or not request.app.state.redis:
                                await save_current_response_stream()
                    await flush_pending_delta_data()

                    incomplete_error = responses_stream_state.incomplete_error()
                    if incomplete_error:
                        log.warning(
                            'Responses stream ended without response.completed '
                            '(chat_id=%s, message_id=%s, response_id=%s, sequence=%s, route_idx=%s, last_event_type=%s, duration=%s, idle=%s)',
                            metadata.get('chat_id'),
                            metadata.get('message_id'),
                            incomplete_error.get('response_id'),
                            incomplete_error.get('last_sequence_number'),
                            incomplete_error.get('response_route_idx'),
                            incomplete_error.get('last_event_type'),
                            incomplete_error.get('duration'),
                            incomplete_error.get('idle'),
                        )
                        raise RetryableStreamError(incomplete_error)

                    if output:
                        # Clean up the last message item
                        if output[-1].get('type') == 'message' and not continuing:
                            parts = output[-1].get('content', [])
                            if parts and parts[-1].get('type') == 'output_text':
                                parts[-1]['text'] = parts[-1]['text'].strip()

                                if not parts[-1]['text']:
                                    output.pop()

                                    if not output:
                                        output.append(
                                            {
                                                'type': 'message',
                                                'id': output_id('msg'),
                                                'status': 'in_progress',
                                                'role': 'assistant',
                                                'content': [{'type': 'output_text', 'text': ''}],
                                            }
                                        )

                        if output[-1].get('type') == 'reasoning':
                            reasoning_item = output[-1]
                            if reasoning_item.get('ended_at') is None:
                                reasoning_item['ended_at'] = time.time()
                                if reasoning_item.get('started_at') is not None:
                                    reasoning_item['duration'] = int(
                                        reasoning_item['ended_at'] - reasoning_item['started_at']
                                    )
                                reasoning_item['status'] = 'completed'

                    incomplete = finish_reason in {'length', 'content_filter', 'incomplete', 'failed'}
                    if (
                        not response_tool_calls
                        and not incomplete
                        and current_form_data.get('tool_choice') != 'none'
                        and current_form_data.get('response_format') in (None, {'type': 'text'})
                    ):
                        text_items = [item for item in output if item.get('type') == 'message']
                        text = ''.join(
                            part.get('text', '')
                            for item in text_items
                            for part in item.get('content', [])
                            if part.get('type') == 'output_text'
                        )
                        allowed = {
                            spec.get('function', spec).get('name') for spec in current_form_data.get('tools') or []
                        }
                        choice = current_form_data.get('tool_choice')
                        if isinstance(choice, dict):
                            allowed &= {choice.get('function', choice).get('name')}
                        recovered = recover_tool_calls(text, allowed)
                        if recovered and not any(item.get('type') == 'function_call' for item in output):
                            response_tool_calls = recovered
                            output = [item for item in output if item not in text_items]
                            content_parts[:] = [get_output_text(full_output())]
                            for call in recovered:
                                output.append(
                                    {
                                        'type': 'function_call',
                                        'id': call['id'],
                                        'call_id': call['id'],
                                        **call['function'],
                                        'status': 'in_progress',
                                        'recovered_from_text': True,
                                    }
                                )
                            await event_emitter(
                                {
                                    'type': 'chat:completion',
                                    'data': {'output': full_output(), 'flush': True},
                                }
                            )

                    if response_tool_calls:
                        for tc in response_tool_calls:
                            call_id = tc.get('id', '')
                            arguments = tc.get('function', {}).get('arguments', '{}')
                            for output_index, item in enumerate(output):
                                if item.get('type') == 'function_call' and item.get('call_id') == call_id:
                                    item['arguments'] = arguments
                                    item['status'] = 'completed'
                                    await emit_response_completion_event(
                                        {
                                            'type': 'response.function_call_arguments.done',
                                            'item_id': item.get('id'),
                                            'output_index': output_index,
                                            'arguments': arguments,
                                        }
                                    )
                                    await emit_response_completion_event(
                                        {
                                            'type': 'response.output_item.done',
                                            'output_index': output_index,
                                            'item': item.copy(),
                                        }
                                    )
                                    break
                        calls = split_tool_calls(response_tool_calls) if not incomplete else response_tool_calls
                        if incomplete:
                            for call in calls:
                                call['execution_error'] = INCOMPLETE_CALL_ERROR
                        tool_calls.append(calls)

                    # Responses API path: extract function_call items from output
                    if not response_tool_calls and output:
                        # Collect call_ids that already have results,
                        # including those from prior_output so we don't
                        # re-process tool calls from a previous turn.
                        handled_call_ids = {
                            item.get('call_id')
                            for item in (prior_output + output)
                            if item.get('type') == 'function_call_output'
                        }
                        responses_api_tool_calls = []
                        for item in output:
                            call_id = item.get('call_id') or item.get('id') or output_id('fc')
                            if item.get('type') == 'function_call' and call_id not in handled_call_ids:
                                arguments = item.get('arguments', '{}')
                                responses_api_tool_calls.append(
                                    {
                                        'id': call_id,
                                        'index': len(responses_api_tool_calls),
                                        **(
                                            {'execution_error': INCOMPLETE_CALL_ERROR}
                                            if incomplete or item.get('status') != 'completed'
                                            else {}
                                        ),
                                        'function': {
                                            'name': item.get('name', ''),
                                            'arguments': (
                                                arguments if isinstance(arguments, str) else JSONCodec.dumps(arguments)
                                            ),
                                        },
                                    }
                                )
                        if responses_api_tool_calls:
                            tool_calls.append(split_tool_calls(responses_api_tool_calls))

                    await save_current_response_stream()
                    if not current_usage:
                        usage = {**(usage or {}), 'incomplete': True}
                    return normalize_usage(current_usage)

                output_start = len(prior_output)

                response_usage = {}

                async def stream_with_retries(
                    current_response,
                    current_form_data,
                    *,
                    bypass_system_prompt=False,
                    contextual_base_messages=None,
                ) -> bool:
                    nonlocal output
                    nonlocal prior_output
                    nonlocal output_start
                    nonlocal response_usage
                    nonlocal followup_head

                    base_form_data = copy.deepcopy(current_form_data)
                    # A tool follow-up: the request itself holds the earlier rounds, so a fallback model replays it.
                    replay_form_data = None
                    if contextual_base_messages is not None:
                        replay_form_data = copy.deepcopy(current_form_data)
                        base_form_data['messages'] = copy.deepcopy(contextual_base_messages)
                    # A contextual retry rewrites the reply so far; the follow-up request no longer matches it.
                    contextual_retried = False
                    retry_attempts = max(0, CHAT_RESPONSE_STREAM_RETRY_ATTEMPTS)
                    background_attempts_by_response_id = {}
                    contextual_attempt = 0
                    saved_retry_cursor = {}
                    diagnostic_retry_cursor = {}

                    async def switch_to_fallback_model(error) -> bool:
                        nonlocal current_response
                        nonlocal current_form_data
                        nonlocal base_form_data
                        nonlocal replay_form_data
                        nonlocal contextual_attempt
                        nonlocal bypass_system_prompt

                        # A reply a safety check stopped starts over; there is nothing to replay.
                        followup = (
                            replay_form_data is not None and not contextual_retried and not is_policy_error(error)
                        )
                        started = await start_model_fallback(
                            error,
                            replay_form_data if followup else base_form_data,
                            bypass_system_prompt,
                            followup=followup,
                        )
                        if started is None:
                            return False
                        current_form_data, current_response, restarted = started
                        if followup and not restarted:
                            replay_form_data = copy.deepcopy(current_form_data)
                            # A contextual retry still starts from the messages before the tool rounds.
                            base_form_data = {**copy.deepcopy(current_form_data), 'messages': base_form_data['messages']}
                        else:
                            base_form_data = copy.deepcopy(current_form_data)
                            if restarted:
                                # The restarted request carries the new model's prompt and no earlier rounds.
                                replay_form_data = None
                                bypass_system_prompt = True
                        contextual_attempt = 0
                        background_attempts_by_response_id.clear()
                        saved_retry_cursor.clear()
                        diagnostic_retry_cursor.clear()
                        return True

                    while True:
                        retry_error = None
                        fatal_error = None

                        try:
                            output_start = len(prior_output)
                            response_usage = await stream_body_handler(current_response, current_form_data)
                            if prior_output:
                                followup_head = (
                                    output[0]
                                    if is_message_continuation() and followup_start >= len(prior_output)
                                    else None
                                )
                                output = full_output()
                                prior_output = []
                            return True
                        except RetryableStreamError as e:
                            retry_error = e.error
                        except StreamFatalError as e:
                            fatal_error = e.error
                        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                            retry_error = _responses_stream_error_from_exception(
                                e,
                                latest_responses_stream_state,
                            )
                            if retry_error is None:
                                retry_error = {
                                    'code': 'stream_completed_finalize_interrupted',
                                    'message': (
                                        'Responses API stream closed after response.completed '
                                        'before handler finalization.'
                                    ),
                                    'type': 'upstream_error',
                                }
                                retry_error.update(
                                    _responses_stream_cursor_from_error(
                                        retry_error,
                                        latest_responses_stream_state,
                                    )
                                )
                                await record_stream_error(
                                    retry_error,
                                    saved_retry_cursor,
                                    diagnostic_retry_cursor,
                                )
                                return False
                        finally:
                            log_model_usage(request, user, current_form_data['model'], current_usage)
                            await cleanup_stream_response(current_response)

                        if fatal_error is not None:
                            # After cleanup, so the replacement stream is not closed with this one.
                            if await switch_to_fallback_model(fatal_error):
                                continue
                            await record_stream_error(fatal_error, saved_retry_cursor, diagnostic_retry_cursor)
                            return False

                        retry_error = enrich_stream_error_with_cursor(
                            retry_error,
                            saved_cursor=saved_retry_cursor,
                        )

                        background_attempt = None
                        if ENABLE_RESPONSES_API_BACKGROUND_RESUME:
                            background_attempt = _next_response_background_resume_attempt(
                                background_attempts_by_response_id,
                                retry_error,
                                max(0, RESPONSES_API_BACKGROUND_RESUME_ATTEMPTS),
                            )

                        if background_attempt is not None:
                            retry_response = await try_resume_background_response(
                                retry_error,
                                background_attempt,
                            )

                            if isinstance(retry_response, StreamingResponse):
                                current_response = retry_response
                                continue

                            if retry_response is not None:
                                log.warning(
                                    'Background response resume did not return a stream; falling back '
                                    '(chat_id=%s, message_id=%s)',
                                    metadata.get('chat_id'),
                                    metadata.get('message_id'),
                                )

                        if contextual_attempt >= retry_attempts or not _stream_retryable(full_output()):
                            if await switch_to_fallback_model(retry_error):
                                continue
                            await record_stream_error(
                                retry_error,
                                saved_retry_cursor,
                                diagnostic_retry_cursor,
                            )
                            return False

                        contextual_attempt += 1
                        contextual_retried = True
                        retry_form_data = await prepare_contextual_stream_retry(
                            retry_error,
                            contextual_attempt,
                            retry_attempts,
                            base_form_data,
                        )
                        # From here on, a no-cursor failure belongs to the new
                        # contextual response. Keep the original cursor for
                        # diagnostics/final persistence, but never use it as
                        # a background-resume target for the replacement response.
                        if saved_retry_cursor:
                            diagnostic_retry_cursor = dict(saved_retry_cursor)
                            saved_retry_cursor.clear()

                        if CHAT_RESPONSE_STREAM_RETRY_DELAY > 0:
                            await asyncio.sleep(CHAT_RESPONSE_STREAM_RETRY_DELAY)

                        retry_response = await generate_chat_completion(
                            request,
                            retry_form_data,
                            user,
                            bypass_system_prompt=bypass_system_prompt,
                        )

                        if not isinstance(retry_response, StreamingResponse):
                            await record_stream_error(
                                {
                                    'code': 'stream_retry_non_streaming_response',
                                    'message': 'Upstream retry returned a non-streaming response.',
                                    'type': 'upstream_error',
                                },
                                saved_retry_cursor,
                                diagnostic_retry_cursor,
                            )
                            return False

                        current_response = retry_response
                        current_form_data = retry_form_data

                stream_completed = await stream_with_retries(response, form_data)
                if not stream_completed:
                    return

                tool_history = [item for item in prior_output if item.get('type') == 'function_call']
                tool_call_iterations = 0
                max_tool_call_iterations = getattr(
                    request.state, 'max_tool_call_iterations', CHAT_RESPONSE_MAX_TOOL_CALL_ITERATIONS
                )
                final_answer_requested = form_data.get('tool_choice') == 'none'
                stop_reason = None
                citation_source_ids = metadata.setdefault('citation_source_ids', {})
                get_source_context(
                    (message or {}).get('sources') or metadata.get('sources', []),
                    citation_source_ids,
                    include_content=False,
                )
                user_message = get_last_user_message(form_data['messages'])
                messages = list(form_data['messages'])

                async def emit_output():
                    await save_current_response_stream()
                    # Channels publish whole messages; Continue can merge into the preceding item.
                    snapshot = continuing or (metadata.get('chat_id') or '').startswith('channel:')
                    frontend_output = []
                    for item in full_output() if snapshot else full_output()[output_start:]:
                        if item.get('type') == 'function_call_output':
                            # input_image parts are for the LLM only, via convert_output_to_messages
                            item = {
                                **item,
                                'output': [
                                    part for part in item.get('output', []) if part.get('type') != 'input_image'
                                ],
                            }
                        frontend_output.append(item)

                    if snapshot:
                        await event_emitter(
                            {
                                'type': 'chat:completion',
                                'data': {'output': frontend_output, 'flush': True},
                            }
                        )
                        return

                    for output_index, item in enumerate(frontend_output, start=output_start):
                        await event_emitter(
                            {
                                'type': 'response:completion',
                                'data': {
                                    'type': 'response.output_item.done',
                                    'output_index': output_index,
                                    'item': item,
                                },
                            }
                        )

                while tool_calls:
                    round_error = stop_reason
                    if max_tool_call_iterations is not None and tool_call_iterations >= max_tool_call_iterations:
                        round_error = 'Tool-call iteration limit reached.'
                    if final_answer_requested:
                        round_error = round_error or 'Tool calls are disabled for this response.'
                    if not round_error:
                        tool_call_iterations += 1

                    # Resolve dispatch before approvals and special handling such as ask_user.
                    response_tool_calls = []
                    output_by_call_id = {
                        item.get('call_id'): item for item in output if item.get('type') == 'function_call'
                    }
                    for tool_call in split_tool_call_batches(tool_calls.pop(0), metadata.get('tools', {})):
                        error = tool_call.get('execution_error') or resolve_tool_call(
                            tool_call, metadata.get('tools', {})
                        )
                        call_id = tool_call.get('id') or output_id('fc')
                        tool_call['id'] = call_id
                        function = tool_call.get('function', {})
                        item = output_by_call_id.get(call_id)
                        if item is None:
                            item = {'type': 'function_call', 'id': call_id, 'call_id': call_id}
                            output.append(item)
                            output_by_call_id[call_id] = item
                        item.update(
                            name=function.get('name', ''),
                            arguments=function.get('arguments', '{}'),
                            status='failed' if error else item.get('status', 'in_progress'),
                        )
                        tool = metadata.get('tools', {}).get(item['name'])
                        error = error or (
                            prepare_tool_call(
                                item,
                                tool.get('spec', {}).get('parameters'),
                                display_labels=tool.get('display_labels', False),
                                approval_review=tool.get('approval_review', False),
                            )
                            if tool
                            else f'Error: Tool "{item["name"]}" not found.'
                        )
                        blocked = tool_repetition_error(item, tool_history)
                        is_incomplete = tool_call.get('execution_error') == INCOMPLETE_CALL_ERROR
                        stop_reason = (
                            stop_reason or round_error or blocked or (INCOMPLETE_CALL_ERROR if is_incomplete else None)
                        )
                        error = f'Error: {round_error}' if round_error else error or blocked
                        if error:
                            tool_history.append(item)
                        function['arguments'] = item['arguments']
                        item['status'] = 'failed' if error else item['status']
                        if 'provider_function' in tool_call:
                            item['provider_function'] = tool_call['provider_function']
                            # The first resolved call reuses the hidden dispatcher's output item.
                            item['hidden'] = tool.get('hidden') is True if tool else False
                        if 'provider_batch' in tool_call:
                            item['provider_batch'] = tool_call['provider_batch']
                        if error:
                            output.append(
                                {
                                    'type': 'function_call_output',
                                    'id': output_id('fco'),
                                    'call_id': call_id,
                                    'output': [{'type': 'input_text', 'text': error}],
                                    'status': 'failed',
                                }
                            )
                        else:
                            response_tool_calls.append(tool_call)

                    ask_user_staged, ask_user_error = stage_ask_user_tool_calls(response_tool_calls, output, output_id)
                    if ask_user_error:
                        response_tool_calls = [
                            tool_call
                            for tool_call in response_tool_calls
                            if tool_call.get('function', {}).get('name') != 'ask_user'
                        ]
                    elif ask_user_staged and save_to_chat:
                        if is_saved_chat_id(metadata.get('chat_id')) and metadata.get('message_id'):
                            await pause_for_tool_approval(
                                metadata['chat_id'],
                                metadata['message_id'],
                                full_output(),
                                form_data,
                                metadata,
                            )
                        await event_emitter({'type': 'chat:completion', 'data': {'output': full_output()}})
                        return
                    elif ask_user_staged:
                        # Live questions await the socket callback, not the saved-chat resolver.
                        for item in output:
                            if item.get('name') == 'ask_user' and item.get('status') == 'pending':
                                item['status'] = 'in_progress'

                    tool_approval_mode = metadata.get('params', {}).get('tool_approval_mode', 'full')
                    if (
                        response_tool_calls
                        and tool_approval_mode == 'ask'
                        and is_saved_chat_id(metadata.get('chat_id'))
                        and metadata.get('message_id')
                    ):
                        await pause_for_tool_approval(
                            metadata['chat_id'],
                            metadata['message_id'],
                            full_output(),
                            form_data,
                            metadata,
                        )
                        await event_emitter(
                            {
                                'type': 'chat:completion',
                                'data': {
                                    'output': full_output(),
                                },
                            }
                        )
                        return

                    await emit_output()

                    results = []

                    # Provider calls have been resolved and staged; execute their saved items directly.
                    response_tool_calls = [output_by_call_id[call['id']] for call in response_tool_calls]
                    tool_results = {}
                    if tool_approval_mode != 'auto':
                        delegate_calls = [call for call in response_tool_calls if call.get('name') == 'delegate_task']
                        for tool_call in response_tool_calls:
                            if tool_call.get('name') != 'delegate_task':
                                tool_results[tool_call['call_id']] = await execute_tool_call(
                                    form_data, metadata, event_caller, tool_call, tool_history
                                )
                        tool_results.update(
                            zip(
                                [tool_call['call_id'] for tool_call in delegate_calls],
                                await asyncio.gather(
                                    *(
                                        execute_tool_call(form_data, metadata, event_caller, tool_call, tool_history)
                                        for tool_call in delegate_calls
                                    )
                                ),
                            )
                        )

                    for tool_call in response_tool_calls:
                        tool_call_id = tool_call['call_id']
                        tool_function_name = tool_call.get('name', '')
                        if tool_approval_mode == 'auto':
                            try:
                                tool_results[tool_call_id] = await execute_tool_call(
                                    form_data, metadata, event_caller, tool_call, tool_history
                                )
                            except ToolApprovalRequired:
                                break
                        tool_function_params, tool_result, tool, tool_type = tool_results[tool_call['call_id']]
                        if tool_result is None:
                            results.append(
                                {
                                    'tool_call_id': tool_call_id,
                                    'content': (
                                        'Error: Tool call arguments could not be parsed. The model generated '
                                        f'malformed or incomplete JSON for `{tool_function_name}`. Please try again.'
                                    ),
                                }
                            )
                            continue

                        machine_file_result = build_machine_file_tool_result(
                            tool_function_name,
                            tool_function_params,
                            tool_result,
                            tool,
                            metadata,
                        )
                        if machine_file_result:
                            tool_result = machine_file_result

                        tool_result, tool_result_files, tool_result_embeds = await process_tool_result(
                            request,
                            tool_function_name,
                            tool_result,
                            tool_type,
                            metadata,
                            user,
                        )

                        await machine_event_handler(
                            tool_function_name,
                            tool_function_params,
                            tool_result,
                            event_emitter,
                        )

                        results.append(
                            {
                                'tool_call_id': tool_call_id,
                                'content': await tool_result_with_citations(
                                    tool_function_name,
                                    tool_function_params,
                                    tool_result,
                                    tool,
                                    model,
                                    citation_source_ids,
                                    user_message,
                                    event_emitter,
                                ),
                                **({'files': tool_result_files} if tool_result_files else {}),
                                **({'embeds': tool_result_embeds} if tool_result_embeds else {}),
                            }
                        )

                    result_status_by_call_id = {}
                    for result in results:
                        output_parts = [{'type': 'input_text', 'text': result.get('content', '')}]
                        local_output_status = (
                            'failed' if _is_tool_result_error(result.get('content', '')) else 'completed'
                        )
                        result_status_by_call_id[result.get('tool_call_id', '')] = local_output_status

                        # Data-URI images: LLM only. File-URL images: LLM and frontend. Other files: frontend.
                        display_files = []
                        for file_item in result.get('files', []):
                            if file_item.get('type') == 'image' and file_item.get('url', '').startswith('data:'):
                                # LLM-only: add as input_image part, not frontend display output.
                                image_url = await store_tool_result_image(request, file_item['url'], metadata, user)
                                output_parts.append({'type': 'input_image', 'image_url': image_url})
                            else:
                                display_files.append(file_item)
                                if file_item.get('type') == 'image' and file_item.get('url'):
                                    output_parts.append({'type': 'input_image', 'image_url': file_item['url']})

                        output.append(
                            {
                                'type': 'function_call_output',
                                'id': output_id('fco'),
                                'call_id': result.get('tool_call_id', ''),
                                'output': output_parts,
                                'status': local_output_status,
                                **({'files': display_files} if display_files else {}),
                                **({'embeds': result.get('embeds')} if result.get('embeds') else {}),
                            }
                        )

                    for item in response_tool_calls:
                        if item['call_id'] in result_status_by_call_id:
                            item['status'] = result_status_by_call_id[item['call_id']]

                    if any(call.get('status') == 'pending' for call in response_tool_calls):
                        # Include all completed results before pausing the remaining calls.
                        await pause_for_tool_approval(
                            metadata['chat_id'], metadata['message_id'], full_output(), form_data, metadata
                        )
                        await event_emitter({'type': 'chat:completion', 'data': {'output': full_output()}})
                        return

                    await emit_output()
                    if final_answer_requested:
                        await emit_message_error(round_error or 'The provider requested tools after tool use stopped.')
                        break
                    # The user sent a message meanwhile: stop here, and it is answered next with these results.
                    if is_saved_chat_id(metadata.get('chat_id')) and await ChatMessages.has_queued_message(
                        metadata['chat_id'], metadata['message_id']
                    ):
                        break

                    try:
                        new_form_data = {
                            **form_data,
                            'stream': True,
                            'metadata': metadata,
                        }

                        if ENABLE_RESPONSES_API_STATEFUL and last_response_id:
                            new_form_data['messages'] = convert_output_to_messages(
                                strip_tool_images(followup_output(), model),
                                raw=True,
                                reasoning_format=get_reasoning_format(model),
                            )
                            new_form_data['previous_response_id'] = last_response_id
                        else:
                            # `output` holds the whole reply so far and `messages` every earlier round, so converting
                            # all of `output` here would send each earlier tool call again on every round.
                            tool_messages = convert_output_to_messages(
                                strip_tool_images(followup_output(), model),
                                raw=True,
                                reasoning_format=get_reasoning_format(model),
                                flatten_tool_images=True,
                            )

                            # Chat Completions providers don't support multimodal
                            # tool messages.  Extract images into a user message.
                            image_urls = []
                            for message in tool_messages:
                                if message.get('role') == 'tool' and isinstance(message.get('content'), list):
                                    text_parts = []
                                    for part in message['content']:
                                        if part.get('type') == 'input_text':
                                            text_parts.append(part.get('text', ''))
                                        elif part.get('type') == 'input_image':
                                            image_urls.append(part.get('image_url', ''))
                                    message['content'] = ''.join(text_parts)

                            if current_usage and tool_messages:
                                tool_messages[0]['usage'] = current_usage

                            user_prompt = get_last_user_message_item(form_data['messages'])
                            messages = [*messages, *tool_messages]

                            if image_urls:
                                messages.append(
                                    {
                                        'role': 'user',
                                        'content': [
                                            {
                                                'type': 'text',
                                                'text': 'Here are the images from the tool results above. Please analyze them.',
                                            },
                                            *[{'type': 'image_url', 'image_url': {'url': url}} for url in image_urls],
                                        ],
                                    }
                                )

                            # Use the existing checkpoint format internally and strip it from the provider payload.
                            def get_request_messages(messages: list[dict]) -> list[dict]:
                                request_messages = process_messages_with_output(messages)
                                context_summary = next(
                                    (
                                        message['contextSummary']
                                        for message in messages
                                        if message.get('contextSummary')
                                    ),
                                    None,
                                )
                                if context_summary:
                                    request_messages.insert(
                                        1 if request_messages and request_messages[0].get('role') == 'system' else 0,
                                        {'role': 'system', 'content': f'[CONVERSATION SUMMARY]\n{context_summary}'},
                                    )
                                return request_messages

                            new_form_data['messages'] = get_request_messages(messages)
                            item = None
                            try:
                                user_messages = [
                                    (message, message.get('content'))
                                    for message in messages
                                    if user_prompt
                                    and message.get('role') == 'user'
                                    and message.get('content') == user_prompt.get('content')
                                ]
                                summary_form_data = None
                                if not filter_functions:
                                    summary_form_data = normalize_messages_for_model(
                                        await convert_url_images_to_base64({**new_form_data}, user=user)
                                    )
                                try:
                                    # Summarize the user's text, then restore source context for the model.
                                    for message, _ in user_messages:
                                        message['content'] = copy.deepcopy(message.get('content'))
                                        set_last_user_message_content(
                                            metadata.get('base_user_prompt') or user_message, [message]
                                        )
                                    split = await split_messages(messages, metadata)
                                    if split.compacted:
                                        item = {
                                            'type': 'open_webui:context_compaction',
                                            'id': output_id('cc'),
                                            'status': 'in_progress',
                                        }
                                        output.append(item)
                                        await emit_output()
                                    messages, context_summary, compacted = await compact_messages(
                                        request,
                                        summary_form_data,
                                        user,
                                        split,
                                        metadata,
                                        form_data['model'],
                                        request.app.state.MODELS,
                                        bypass_system_prompt=True,
                                    )
                                finally:
                                    for message, content in user_messages:
                                        message['content'] = content
                                if compacted:
                                    if user_prompt is not None:
                                        messages = [message for message in messages if message != user_prompt]
                                        messages.insert(
                                            1 if messages and messages[0].get('role') == 'system' else 0,
                                            dict(user_prompt),
                                        )
                                    checkpoint = next(
                                        idx for idx, message in enumerate(messages) if message.get('role') != 'system'
                                    )
                                    messages[checkpoint] = {**messages[checkpoint], 'contextSummary': context_summary}
                                    new_form_data['messages'] = get_request_messages(messages)
                                    # The progress item becomes the checkpoint later turns resume from.
                                    item.update(
                                        status='completed',
                                        call_id=next(
                                            message['tool_calls'][0]['id']
                                            for message in messages
                                            if message.get('tool_calls')
                                        ),
                                        summary=context_summary,
                                    )
                                    await emit_output()
                            except Exception:
                                if item:
                                    item['status'] = 'failed'
                                    await emit_output()
                                log.exception('Tool loop context compaction failed; keeping the current context')

                        new_form_data = await convert_url_images_to_base64(new_form_data, user=user)

                        if filter_functions:
                            new_form_data, _ = await process_filter_functions(
                                request=request,
                                filter_context=filter_context,
                                filter_functions=filter_functions,
                                filter_type='request',
                                form_data=new_form_data,
                                extra_params=extra_params,
                            )

                        final_answer_requested = bool(stop_reason) or (
                            max_tool_call_iterations is not None and tool_call_iterations >= max_tool_call_iterations
                        )
                        if final_answer_requested:
                            new_form_data = final_answer_payload(new_form_data)
                        new_form_data = normalize_messages_for_model(new_form_data)

                        new_form_data, res = await request_followup(new_form_data)

                        if isinstance(res, StreamingResponse):
                            # Reset response-relative output indices; keep prior output as the UI history prefix.
                            prior_output = list(full_output())
                            # Trim the trailing empty placeholder message
                            # so it doesn't persist as a ghost item once
                            # the new stream produces real content.
                            if (
                                prior_output
                                and prior_output[-1].get('type') == 'message'
                                and prior_output[-1].get('status') == 'in_progress'
                            ):
                                msg_parts = prior_output[-1].get('content', [])
                                if not msg_parts or (len(msg_parts) == 1 and not msg_parts[0].get('text', '').strip()):
                                    prior_output.pop()
                            output = []
                            output_start = len(prior_output)
                            followup_start = len(prior_output)
                            followup_head = None
                            stream_completed = await stream_with_retries(
                                res,
                                new_form_data,
                                bypass_system_prompt=True,
                                contextual_base_messages=form_data['messages'],
                            )
                            if not stream_completed:
                                return
                            output = full_output()
                            prior_output = []
                        elif getattr(res, 'status_code', 200) >= 400:
                            await emit_message_error(get_message_error_content(get_response_error_detail(res)))
                            break
                        else:
                            break
                    except Exception as e:
                        error_content = get_message_error_content(e)
                        log.exception('Tool-call continuation failed: %s', error_content)
                        await emit_message_error(error_content)
                        break

                if DETECT_CODE_INTERPRETER:
                    MAX_RETRIES = 5
                    retries = 0

                    while output and output[-1].get('type') == 'open_webui:code_interpreter' and retries < MAX_RETRIES:
                        await event_emitter(
                            {
                                'type': 'chat:completion',
                                'data': {
                                    'output': full_output(),
                                },
                            }
                        )

                        retries += 1
                        log.debug('Attempt count: %s', retries)

                        ci_item = output[-1]
                        ci_output = ''
                        try:
                            if ci_item.get('attributes', {}).get('type') == 'code':
                                code = ci_item.get('code', '')
                                # Sanitize code (strips ANSI codes and markdown fences)
                                code = sanitize_code(code)

                                if CODE_INTERPRETER_BLOCKED_MODULES:
                                    blocking_code = textwrap.dedent(f"""
                                        import builtins
    
                                        BLOCKED_MODULES = {CODE_INTERPRETER_BLOCKED_MODULES}
    
                                        _real_import = builtins.__import__
                                        def restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
                                            if name.split('.')[0] in BLOCKED_MODULES:
                                                importer_name = globals.get('__name__') if globals else None
                                                if importer_name == '__main__':
                                                    raise ImportError(
                                                        f"Direct import of module {{name}} is restricted."
                                                    )
                                            return _real_import(name, globals, locals, fromlist, level)
    
                                        builtins.__import__ = restricted_import
                                    """)
                                    code = blocking_code + '\n' + code

                                ci_engine = await Config.get('code_interpreter.engine')
                                if ci_engine == 'pyodide':
                                    ci_output = await event_caller(
                                        {
                                            'type': 'execute:python',
                                            'data': {
                                                'id': str(uuid4()),
                                                'code': code,
                                                'session_id': metadata.get('session_id', None),
                                                'files': metadata.get('files', []),
                                            },
                                        }
                                    )
                                elif ci_engine == 'jupyter':
                                    ci_output = await execute_code_jupyter(
                                        await Config.get('code_interpreter.jupyter.url'),
                                        code,
                                        (
                                            await Config.get('code_interpreter.jupyter.auth_token')
                                            if await Config.get('code_interpreter.jupyter.auth') == 'token'
                                            else None
                                        ),
                                        (
                                            await Config.get('code_interpreter.jupyter.auth_password')
                                            if await Config.get('code_interpreter.jupyter.auth') == 'password'
                                            else None
                                        ),
                                        await Config.get('code_interpreter.jupyter.timeout'),
                                    )
                                else:
                                    ci_output = {'stdout': 'Code interpreter engine not configured.'}

                                log.debug('Code interpreter output: %s', ci_output)

                                # Handle error responses from event_caller
                                # (e.g. session disconnected, timeout)
                                if isinstance(ci_output, dict) and ci_output.get('error'):
                                    ci_output = {'stderr': ci_output['error']}

                                if isinstance(ci_output, dict):
                                    stdout = ci_output.get('stdout', '')

                                    if isinstance(stdout, str):
                                        stdoutLines = stdout.split('\n')
                                        for idx, line in enumerate(stdoutLines):
                                            if re.match(r'data:image/\w+;base64', line):
                                                image_url = await get_image_url_from_base64(
                                                    request,
                                                    line,
                                                    metadata,
                                                    user,
                                                )
                                                if image_url:
                                                    stdoutLines[idx] = f'![Output Image]({image_url})'

                                        ci_output['stdout'] = '\n'.join(stdoutLines)

                                    result = ci_output.get('result', '')

                                    if isinstance(result, str):
                                        resultLines = result.split('\n')
                                        for idx, line in enumerate(resultLines):
                                            if re.match(r'data:image/\w+;base64', line):
                                                image_url = await get_image_url_from_base64(
                                                    request,
                                                    line,
                                                    metadata,
                                                    user,
                                                )
                                                resultLines[idx] = f'![Output Image]({image_url})'
                                        ci_output['result'] = '\n'.join(resultLines)
                        except Exception as e:
                            ci_output = str(e)

                        ci_item['output'] = ci_output
                        ci_item['status'] = 'completed'

                        output.append(
                            {
                                'type': 'message',
                                'id': output_id('msg'),
                                'status': 'in_progress',
                                'role': 'assistant',
                                'content': [{'type': 'output_text', 'text': ''}],
                            }
                        )

                        await event_emitter(
                            {
                                'type': 'chat:completion',
                                'data': {
                                    'output': full_output(),
                                },
                            }
                        )

                        try:
                            new_form_data = {
                                **form_data,
                                'stream': True,
                                'metadata': metadata,
                                'messages': [
                                    *messages,
                                    *convert_output_to_messages(
                                        strip_tool_images(followup_output(), model),
                                        raw=True,
                                        reasoning_format=get_reasoning_format(model),
                                        flatten_tool_images=True,
                                    ),
                                ],
                            }

                            if filter_functions:
                                new_form_data, _ = await process_filter_functions(
                                    request=request,
                                    filter_context=filter_context,
                                    filter_functions=filter_functions,
                                    filter_type='request',
                                    form_data=new_form_data,
                                    extra_params=extra_params,
                                )

                            new_form_data = normalize_messages_for_model(new_form_data)

                            res = await generate_chat_completion(
                                request,
                                new_form_data,
                                user,
                                bypass_system_prompt=True,
                            )

                            if isinstance(res, StreamingResponse):
                                stream_completed = await stream_with_retries(
                                    res,
                                    new_form_data,
                                    bypass_system_prompt=True,
                                    contextual_base_messages=form_data['messages'],
                                )
                                if not stream_completed:
                                    return
                            elif getattr(res, 'status_code', 200) >= 400:
                                await emit_message_error(get_message_error_content(get_response_error_detail(res)))
                                break
                            else:
                                break
                        except Exception as e:
                            error_content = get_message_error_content(e)
                            log.exception('Code interpreter continuation failed: %s', error_content)
                            await emit_message_error(error_content)
                            break

                # Mark all in-progress items as completed
                for item in [*prior_output, *output]:
                    if item.get('status') == 'in_progress':
                        item['status'] = 'completed'

                current_output = full_output()
                title = await Chats.get_chat_title_by_id(metadata['chat_id']) if save_to_chat else ''
                data = {
                    'done': True,
                    'output': current_output,
                    'title': title,
                    **({'usage': usage} if usage else {}),
                }

                if save_to_chat:
                    # Save final output once. The delta path keeps in-progress
                    # state in response_streams instead of writing tokens to DB.
                    await Chats.upsert_message_to_chat_by_id_and_message_id(
                        metadata['chat_id'],
                        metadata['message_id'],
                        {
                            'done': True,
                            'meta': {'response_ended_at': time.time()},
                            'output': current_output,
                            **({'usage': usage} if usage else {}),
                        },
                    )

                await clear_response_stream(request.app.state.redis, response_stream_task_id)
                await publish_chat_finished_event(
                    request,
                    user,
                    metadata,
                    title,
                    get_output_text(current_output) if continuing else ''.join(content_parts),
                    current_output,
                )

                from open_webui.utils.subagents import has_upcoming_reply

                # The page shows no notification until the last reply.
                data['has_upcoming_reply'] = save_to_chat and await has_upcoming_reply(
                    request, user.id, metadata['chat_id'], metadata['message_id']
                )
                await event_emitter(
                    {
                        'type': 'chat:completion',
                        'data': data,
                    }
                )

                ctx['assistant_message'] = {
                    'content': get_output_text(current_output)
                    if continuing
                    else ''.join(content_parts) or get_output_text(current_output),
                    'output': current_output,
                    **({'usage': usage} if usage else {}),
                    **({'finish_reason': finish_reason} if finish_reason else {}),
                }
                await outlet_filter_handler(ctx)
                await background_tasks_handler(ctx)
            except asyncio.CancelledError:
                log.warning('Task was cancelled!')

                # Close the iterator so stream_wrapper's finally block releases the upstream connection.
                if hasattr(response, 'body_iterator') and hasattr(response.body_iterator, 'aclose'):
                    try:
                        await asyncio.shield(response.body_iterator.aclose())
                    except (asyncio.CancelledError, Exception):
                        pass

                async def save_cancelled_state():
                    cancelled_output = full_output()
                    result_call_ids = {
                        item.get('call_id')
                        for item in cancelled_output
                        if item.get('type') == 'function_call_output' and item.get('call_id')
                    }
                    for item in cancelled_output:
                        # A tool call is stamped completed when its arguments finish, before the tool runs
                        is_running_tool_call = (
                            item.get('type') == 'function_call'
                            and item.get('status') == 'completed'
                            and (item.get('call_id') or item.get('id')) not in result_call_ids
                        )
                        if item.get('status') == 'in_progress' or is_running_tool_call:
                            item['status'] = 'incomplete'

                    await event_emitter({'type': 'chat:tasks:cancel', 'data': {'output': cancelled_output}})
                    if save_to_chat:
                        await Chats.upsert_message_to_chat_by_id_and_message_id(
                            metadata['chat_id'],
                            metadata['message_id'],
                            {
                                'done': True,
                                'output': cancelled_output,
                                **({'usage': {**usage, 'incomplete': True}} if usage else {}),
                            },
                        )
                    await clear_response_stream(request.app.state.redis, response_stream_task_id)

                try:
                    await asyncio.shield(save_cancelled_state())
                except (asyncio.CancelledError, Exception):
                    pass
                raise  # re-raise CancelledError for proper propagation

            if response.background is not None:
                await response.background()

        return await response_handler(response, events)

    else:
        # Fallback to the original response
        async def stream_wrapper(original_generator, events):
            def wrap_item(item):
                return f'data: {item}\n\n'

            audit_enabled = bool(getattr(request.state, 'audit_request_id', None))
            current_usage = None
            try:
                message = {}
                outlet_task = None
                filter_context = FilterContext()
                outlet_enabled = ENABLE_API_OUTLET_FILTERS and bool(filter_functions)
                if ENABLE_API_OUTLET_FILTERS and not outlet_enabled:
                    try:
                        outlet_enabled = bool(
                            (isinstance(model, dict) and 'pipeline' in model)
                            or get_sorted_filters(
                                model.get('id') if isinstance(model, dict) else model, request.app.state.MODELS
                            )
                        )
                    except Exception:
                        outlet_enabled = True

                for event in events:
                    event, _ = await process_filter_functions(
                        request=request,
                        filter_context=filter_context,
                        filter_functions=filter_functions,
                        filter_type='stream',
                        form_data=event,
                        extra_params=extra_params,
                    )

                    if event:
                        yield wrap_item(JSONCodec.dumps(event))

                async for data in original_generator:
                    if filter_functions or audit_enabled:
                        line = data.decode('utf-8', 'replace') if isinstance(data, bytes) else data
                        if isinstance(line, str) and line.startswith('data:'):
                            payload = line.removeprefix('data:').strip()
                            if payload and payload != '[DONE]':
                                try:
                                    event = JSONCodec.loads(payload)
                                except JSONCodec.JSONDecodeError:
                                    event = None

                                if isinstance(event, dict):
                                    if audit_enabled:
                                        form_data['model'] = event.get('selected_model_id') or form_data['model']
                                        payload = (
                                            event.get('response') if isinstance(event.get('response'), dict) else event
                                        )
                                        current_usage = get_response_usage(payload) or current_usage
                                    if filter_functions:
                                        event, _ = await process_filter_functions(
                                            request=request,
                                            filter_context=filter_context,
                                            filter_functions=filter_functions,
                                            filter_type='stream',
                                            form_data=event,
                                            extra_params=extra_params,
                                        )
                                        data = wrap_item(JSONCodec.dumps(event)) if event else None

                    if data:
                        if outlet_enabled:
                            done = update_assistant_message_from_stream(message, data)
                            if done and message and outlet_task is None:
                                ctx['assistant_message'] = message
                                # Start before yielding [DONE], which may trigger a disconnect.
                                outlet_task = asyncio.create_task(outlet_filter_handler(ctx))
                        yield data

                if outlet_task is not None:
                    await asyncio.shield(outlet_task)
                elif outlet_enabled and message:
                    ctx['assistant_message'] = message
                    await outlet_filter_handler(ctx)
            except Exception as e:
                log.exception('Chat completion stream failed mid-response: %s', e)
                # Separate the error frame from any unfinished upstream event.
                yield f'\n\ndata: {JSONCodec.dumps({"error": {"message": "Chat completion stream failed"}})}\n\n'
                yield 'data: [DONE]\n\n'
            finally:
                log_model_usage(request, user, form_data['model'], current_usage)

        return StreamingResponse(
            convert_responses_stream_to_chat_completions(stream_wrapper(response.body_iterator, events)),
            headers=dict(response.headers),
            background=response.background,
        )


async def process_chat_response(response, ctx):
    # Non-streaming response
    if not isinstance(response, StreamingResponse):
        return await non_streaming_chat_response_handler(response, ctx)

    # Non standard response
    if not any(
        content_type in response.headers['Content-Type']
        for content_type in ['text/event-stream', 'application/x-ndjson']
    ):
        return response

    # Streaming response
    return await streaming_chat_response_handler(response, ctx)
