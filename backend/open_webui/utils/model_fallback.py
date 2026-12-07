"""Per-model fallback.

A model lists other models in ``meta.fallback_model_ids``. When it cannot answer, they
are tried in order: before the request when the model or its base model is not in the
model list, and after an upstream "unavailable" error that arrives before any answer
text.

- Falling back to another workspace model uses that model as it is.
- Falling back from a workspace model to a bare provider model keeps the workspace
  model (prompt, tools, memory, params) and only swaps its base model.

A reply the provider's safety check refused or stopped (``cyber_policy``) is a case of its
own: another model of that provider would be stopped the same way, so the model names the
models for it in ``meta.policy_fallback_model_ids``. The reply then starts over on that
model, at any point of the reply, and nothing the stopped model produced is passed on.
"""

import copy
import json
import logging
from typing import Any

from open_webui.config import BYPASS_ADMIN_ACCESS_CONTROL
from open_webui.env import BYPASS_MODEL_ACCESS_CONTROL
from open_webui.models.models import Models

log = logging.getLogger(__name__)

MAX_FALLBACK_MODELS = 8
MAX_FALLBACK_DEPTH = 3
MAX_FALLBACK_ID_LENGTH = 256

# Metadata the OpenAI router reads to swap a workspace model's base model:
# {workspace model id: replacement base model id}. Keyed by model so a multi-model
# chat never applies one model's swap to another.
FALLBACK_BASE_MODELS_KEY = 'fallback_base_models'
# Per-reply record of what was tried; kept in the reply's own metadata.
FALLBACK_STATE_KEY = 'model_fallback'
# The request's system message before any model's own prompt was added to it.
REQUEST_SYSTEM_KEY = 'request_system_message'
POLICY_REASON = 'policy'

_RETRY_STATUSES = {404, 408, 429, 500, 502, 503, 504, 529}
_UNAVAILABLE_MARKERS = (
    'server_is_overloaded',
    'overloaded',
    'at capacity',
    'capacity',
    'auth_unavailable',
    'no auth available',
    'model_not_found',
    'model not found',
    'does not exist',
    'service_unavailable',
    'temporarily unavailable',
    'rate_limit',
    'rate limit',
    'too many requests',
    'server_error',
)
# Errors that another model would hit just the same, or that concern the request itself.
_REQUEST_MARKERS = (
    'context_length',
    'context length',
    'maximum context',
    'too long',
    'invalid_request',
    'invalid_prompt',
    'content_policy',
    'content_filter',
    'safety',
    'cyber_policy',
    'insufficient_quota',
    'billing',
    'unauthorized',
    'invalid_api_key',
)
# Refused or stopped by the provider's safety check; see meta.policy_fallback_model_ids.
_POLICY_MARKERS = ('cyber_policy', 'flagged for possible cybersecurity risk')


def normalize_fallback_model_ids(value: Any, self_id: str | None = None) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    ids: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        item = item.strip()
        if not item or item == self_id or item in ids or len(item) > MAX_FALLBACK_ID_LENGTH:
            continue
        ids.append(item)
    return ids[:MAX_FALLBACK_MODELS]


def get_fallback_model_ids(meta: Any, self_id: str | None = None) -> list[str]:
    if meta is None:
        return []
    if hasattr(meta, 'model_dump'):
        meta = meta.model_dump()
    if not isinstance(meta, dict):
        return []
    return normalize_fallback_model_ids(meta.get('fallback_model_ids'), self_id)


def get_policy_fallback_model_ids(meta: Any, self_id: str | None = None) -> list[str]:
    if meta is None:
        return []
    if hasattr(meta, 'model_dump'):
        meta = meta.model_dump()
    if not isinstance(meta, dict):
        return []
    return normalize_fallback_model_ids(meta.get('policy_fallback_model_ids'), self_id)


def _model_base_id(model: dict | None) -> str | None:
    info = (model or {}).get('info') or {}
    return info.get('base_model_id') if isinstance(info, dict) else None


def model_unavailable_reason(models, model_id: str, _depth: int = 0) -> str | None:
    """Why `model_id` cannot be used right now, or None when it can."""
    model = models.get(model_id)
    if model is None:
        return 'model_missing'
    if model.get('pipe') or model.get('owned_by') in ('router', 'arena') or model.get('agent'):
        return None
    base_id = _model_base_id(model)
    if not base_id:
        return None
    if base_id not in models:
        return 'base_missing'
    if _depth < MAX_FALLBACK_DEPTH and model_unavailable_reason(models, base_id, _depth + 1):
        return 'base_missing'
    return None


async def fallback_candidates(model_id: str, model_info=None, kind: str = 'unavailable') -> list[str]:
    """The model's own fallback list first, then the lists of the models it names.

    kind 'policy': only the model's own list for replies its provider's safety check stopped.
    """
    if kind == 'policy':
        if model_info is None:
            model_info = await Models.get_model_by_id(model_id)
        return get_policy_fallback_model_ids(getattr(model_info, 'meta', None), model_id)
    seen = {model_id}
    ordered: list[str] = []
    queue: list[tuple[str, int]] = [(model_id, 0)]
    while queue and len(ordered) < MAX_FALLBACK_MODELS:
        current, depth = queue.pop(0)
        if current == model_id and model_info is not None:
            info = model_info
        else:
            info = await Models.get_model_by_id(current)
        for candidate in get_fallback_model_ids(getattr(info, 'meta', None), current):
            if candidate in seen:
                continue
            seen.add(candidate)
            ordered.append(candidate)
            if depth + 1 < MAX_FALLBACK_DEPTH:
                queue.append((candidate, depth + 1))
    return ordered[:MAX_FALLBACK_MODELS]


def _is_openai_model(model: dict | None) -> bool:
    return bool(
        model
        and model.get('owned_by') == 'openai'
        and not model.get('pipe')
        and not model.get('agent')
        and not model.get('router')
    )


def fallback_mode(origin_model: dict | None, origin_info, candidate_model: dict, candidate_info) -> str:
    """'base' keeps the workspace model and swaps its base; 'model' switches to the candidate."""
    origin_is_preset = bool(origin_info and getattr(origin_info, 'base_model_id', None))
    candidate_is_bare = not (candidate_info and getattr(candidate_info, 'base_model_id', None))
    if origin_is_preset and candidate_is_bare and _is_openai_model(origin_model) and _is_openai_model(candidate_model):
        return 'base'
    return 'model'


async def can_use_fallback(user, mode: str, origin_info, candidate_model: dict, candidate_info) -> bool:
    if BYPASS_MODEL_ACCESS_CONTROL or (user.role == 'admin' and BYPASS_ADMIN_ACCESS_CONTROL):
        return True
    try:
        if mode == 'base':
            from open_webui.utils.access_control import has_base_model_access

            # The workspace model reaches the new base the way it reaches its own.
            swapped = origin_info.model_copy(update={'base_model_id': candidate_model['id']})
            return await has_base_model_access(user.id, swapped, user_role=user.role)

        from open_webui.utils.models import check_model_access

        await check_model_access(user, candidate_model, model_info=candidate_info)
        return True
    except Exception:
        return False


async def pick_fallback(
    request, user, model_id: str, model_info=None, tried=(), kind: str = 'unavailable'
) -> dict | None:
    """The first listed model that is in the model list and that the user may use."""
    models = request.app.state.MODELS
    origin_model = models.get(model_id)
    if model_info is None:
        model_info = await Models.get_model_by_id(model_id)
    skip = set(tried) | {model_id}
    for candidate_id in await fallback_candidates(model_id, model_info, kind):
        if candidate_id in skip or candidate_id.startswith('agent:'):
            continue
        if model_unavailable_reason(models, candidate_id):
            continue
        candidate_model = models.get(candidate_id)
        if candidate_model is None or candidate_model.get('agent'):
            continue
        candidate_info = await Models.get_model_by_id(candidate_id)
        mode = fallback_mode(origin_model, model_info, candidate_model, candidate_info)
        if not await can_use_fallback(user, mode, model_info, candidate_model, candidate_info):
            continue
        return {
            'id': candidate_id,
            'mode': mode,
            'model': candidate_model,
            'info': candidate_info,
            'name': candidate_model.get('name') or candidate_id,
        }
    return None


def fallback_state(metadata: dict, origin_id: str | None = None) -> dict:
    """This reply's fallback record: the model the user picked and what was tried since."""
    state = metadata.get(FALLBACK_STATE_KEY)
    if not isinstance(state, dict):
        state = {'origin': origin_id or metadata.get('model_id'), 'tried': [], 'active': None}
        metadata[FALLBACK_STATE_KEY] = state
    return state


def record_fallback(metadata: dict, fallback: dict, reason: str) -> None:
    state = fallback_state(metadata)
    if fallback['id'] not in state['tried']:
        state['tried'].append(fallback['id'])
    state['active'] = {'id': fallback['id'], 'mode': fallback['mode'], 'reason': reason}
    if reason == POLICY_REASON:
        state['policy'] = True


async def next_fallback(
    request, user, metadata: dict, current_model_id: str | None = None, kind: str = 'unavailable'
) -> dict | None:
    """The next model to try for this reply, or None when the list is used up.

    Once a reply has left its model over a safety check, it only moves along that model's policy list:
    the ordinary list would hand it back to the provider that stopped it.
    """
    state = fallback_state(metadata)
    if state.get('policy'):
        kind = 'policy'
    origin_id = state.get('origin')
    if not origin_id:
        return None
    tried = {*state.get('tried', []), origin_id}
    if current_model_id:
        tried.add(current_model_id)
    return await pick_fallback(request, user, origin_id, tried=tried, kind=kind)


def model_display_name(request, model_id: str) -> str:
    model = request.app.state.MODELS.get(model_id) if model_id else None
    return (model or {}).get('name') or model_id or ''


def _error_text(error: Any = None, status: int | None = None) -> tuple[str, int | None]:
    if isinstance(error, dict) and isinstance(error.get('error'), dict):
        error = error['error']
    text = ''
    if isinstance(error, dict):
        parts = [error.get('code'), error.get('type'), error.get('message'), error.get('detail')]
        text = ' '.join(str(part) for part in parts if part is not None).lower()
        if status is None:
            for key in ('status', 'status_code', 'http_status'):
                value = error.get(key)
                if isinstance(value, int):
                    status = value
                    break
    elif error is not None:
        text = str(error).lower()
    return text, status


def is_fallback_error(error: Any = None, status: int | None = None) -> bool:
    """True for errors that mean "this model cannot answer now", not "this request is bad"."""
    text, status = _error_text(error, status)
    if any(marker in text for marker in _REQUEST_MARKERS):
        return False
    if status is not None and status in _RETRY_STATUSES:
        return True
    return any(marker in text for marker in _UNAVAILABLE_MARKERS)


def is_policy_error(error: Any = None, status: int | None = None) -> bool:
    """True when the provider's safety check refused the request or stopped the reply."""
    text, _ = _error_text(error, status)
    return any(marker in text for marker in _POLICY_MARKERS)


def fallback_kind(error: Any = None, status: int | None = None) -> str | None:
    """'policy', 'unavailable', or None for an error no other model should be asked about."""
    if is_policy_error(error, status):
        return 'policy'
    if is_fallback_error(error, status):
        return 'unavailable'
    return None


def response_fallback_kind(response: Any) -> str | None:
    """fallback_kind for an error response. Its error code is in the body, not in the message."""
    from open_webui.utils.misc import get_response_error_detail

    status = getattr(response, 'status_code', None)
    try:
        body = response.body
        body = json.loads(body if isinstance(body, str) else body.decode('utf-8', 'replace'))
    except Exception:
        body = None
    if isinstance(body, dict) and is_policy_error(body, status):
        return 'policy'
    return fallback_kind(get_response_error_detail(response), status)


def fallback_reason(kind: str | None) -> str:
    return POLICY_REASON if kind == 'policy' else 'upstream_error'


def remember_request_system(form_data: dict, metadata: dict) -> None:
    """Keep the request's system message as it is before a model's own prompt is added to it."""
    if REQUEST_SYSTEM_KEY in metadata:
        return
    message = next(
        (m for m in form_data.get('messages') or [] if isinstance(m, dict) and m.get('role') == 'system'),
        None,
    )
    metadata[REQUEST_SYSTEM_KEY] = {'message': copy.deepcopy(message)}


def restore_request_system(messages: list, metadata: dict) -> list | None:
    """A copy of `messages` without any model's own prompt, or None when the original was not kept."""
    kept = metadata.get(REQUEST_SYSTEM_KEY)
    if not isinstance(kept, dict):
        return None
    original = copy.deepcopy(kept.get('message'))
    messages = copy.deepcopy(messages)
    index = next((i for i, m in enumerate(messages) if isinstance(m, dict) and m.get('role') == 'system'), None)
    if index is None:
        if original:
            messages.insert(0, original)
    elif original:
        messages[index] = original
    else:
        del messages[index]
    return messages


def output_allows_fallback(output: list | None) -> bool:
    """Only reasoning and hosted web searches were produced, and no answer text yet."""
    for item in output or []:
        if not isinstance(item, dict):
            return False
        item_type = item.get('type')
        if item_type in ('reasoning', 'web_search_call'):
            continue
        if item_type == 'message':
            for part in item.get('content') or []:
                if isinstance(part, dict) and str(part.get('text') or '').strip():
                    return False
            continue
        return False
    return True


def fallback_status(request, origin_id: str, fallback: dict, reason: str) -> dict:
    return {
        'action': 'model_fallback',
        'description': (
            '{{from}} was stopped by a safety check; {{to}} answered instead'
            if reason == POLICY_REASON
            else '{{from}} is unavailable; {{to}} answered instead'
        ),
        'from': model_display_name(request, origin_id),
        'to': fallback['name'],
        'from_id': origin_id,
        'to_id': fallback['id'],
        'mode': fallback['mode'],
        'reason': reason,
        'done': True,
    }


def apply_fallback_to_form_data(form_data: dict, metadata: dict, origin_id: str, fallback: dict) -> dict:
    """Point a prepared request at the fallback; returns the updated form data."""
    form_data = {**form_data}
    # A reasoning level picked for the first model may not exist on the next one.
    form_data.pop('reasoning_effort_level', None)
    if fallback['mode'] == 'base':
        form_data['model'] = origin_id
        metadata[FALLBACK_BASE_MODELS_KEY] = {origin_id: fallback['id']}
    else:
        form_data['model'] = fallback['id']
        metadata.pop(FALLBACK_BASE_MODELS_KEY, None)
    form_data['metadata'] = metadata
    return form_data
