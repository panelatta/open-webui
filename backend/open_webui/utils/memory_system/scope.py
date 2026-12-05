"""Memory scopes.

A scope is a private namespace of memories that only some models may read or write.
Everything else lives in the global scope.

- A memory's scope is the first segment of its ``path`` when that segment starts with
  ``@`` (``@pastor`` or ``@pastor/family``). No such segment means global. The path is
  shown and editable in the memory manager, so the scope of every memory is visible.
- A model's scope comes from its own configuration: ``meta.memory_system.scope``.
- A model reads the global scope plus its own scope, and writes only to its own scope.
- ``profile`` as the first segment after the scope marks a section of the distilled user
  profile (``profile/work`` or ``@pastor/profile/faith``) rather than a single memory.

Unknown scopes need no registry: a memory under ``@foo`` is simply invisible to every
model that is not configured with scope ``foo``.
"""

from __future__ import annotations

import re

GLOBAL_SCOPE = 'global'
SCOPE_MARKER = '@'
PROFILE_SEGMENT = 'profile'
MODEL_META_KEY = 'memory_system'
INVALID_SCOPE = '_invalid'

_SCOPE_RE = re.compile(r'^[a-z0-9][a-z0-9_-]{0,31}$')


def is_memory_excluded(meta) -> bool:
    # Fork: JSON true and numeric 1 both exclude a source.
    return isinstance(meta, dict) and meta.get('memory_excluded') == 1


def normalize_scope(value) -> str:
    """Scope name from model configuration. Anything unusable falls back to global."""
    text = str(value or '').strip().lower().lstrip(SCOPE_MARKER)
    if not text or text == GLOBAL_SCOPE or not _SCOPE_RE.match(text):
        return GLOBAL_SCOPE
    return text


def split_memory_path(path: str | None) -> tuple[str, bool, str]:
    """Return ``(scope, is_profile, rest)`` for a memory path."""
    parts = [part for part in (path or '').split('/') if part.strip()]
    scope = GLOBAL_SCOPE
    if parts and parts[0].startswith(SCOPE_MARKER):
        # A marked segment is never global, even when malformed: fail closed.
        name = parts[0][len(SCOPE_MARKER) :].strip().lower()
        scope = name if _SCOPE_RE.match(name) and name != GLOBAL_SCOPE else INVALID_SCOPE
        parts = parts[1:]
    is_profile = bool(parts) and parts[0].strip().lower() == PROFILE_SEGMENT
    rest = '/'.join(parts[1:] if is_profile else parts)
    return scope, is_profile, rest


def memory_scope(memory) -> str:
    return split_memory_path(getattr(memory, 'path', None))[0]


def is_profile_memory(memory) -> bool:
    return split_memory_path(getattr(memory, 'path', None))[1]


def scope_root_path(scope: str) -> str | None:
    """Path to give a new memory written in this scope."""
    return None if scope == GLOBAL_SCOPE else f'{SCOPE_MARKER}{scope}'


def profile_path(scope: str, section: str) -> str:
    section = re.sub(r'/+', '/', (section or '').strip().strip('/'))
    parts = [part for part in (scope_root_path(scope), PROFILE_SEGMENT, section) if part]
    return '/'.join(parts)


def model_memory_config(model: dict | None) -> dict:
    meta = ((model or {}).get('info') or {}).get('meta') or {}
    config = meta.get(MODEL_META_KEY) if isinstance(meta, dict) else None
    return config if isinstance(config, dict) else {}


def model_scope(model: dict | None) -> str:
    return normalize_scope(model_memory_config(model).get('scope'))


def visible_scopes(scope: str) -> frozenset[str]:
    return frozenset({GLOBAL_SCOPE, scope})


def model_layer_enabled(model: dict | None, name: str, default: bool = True) -> bool:
    layers = model_memory_config(model).get('layers')
    if isinstance(layers, dict) and name in layers:
        return bool(layers[name])
    return default


def model_extractor_config(model: dict | None) -> dict | None:
    """Post-chat extractor settings of a model, or None when it is off.

    ``meta.memory_system.extractor`` may be ``true`` or an object such as
    ``{"enabled": true, "scene": "牧养对话", "max_per_turn": 3}``.
    """
    value = model_memory_config(model).get('extractor')
    if value is True:
        return {}
    if isinstance(value, dict) and value.get('enabled', True):
        return value
    return None


def memory_label(memory) -> str:
    """Memory text for prompts: the path without its scope marker, then the content."""
    _, _, rest = split_memory_path(getattr(memory, 'path', None))
    content = (getattr(memory, 'content', '') or '').strip()
    return f'{rest}: {content}' if rest else content
