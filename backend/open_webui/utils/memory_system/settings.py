"""Editable instance settings; only these keys may be passed to Config.upsert."""

import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

ENABLE_KEY = 'memories.personal_context.enable'
# Fork: conversations of the current folder come first in recent content and in history search.
FOLDER_PRIORITY_KEY = 'memories.personal_context.folder_priority.enable'
GUIDANCE_CHAR_LIMIT = 2000
# Fork: each account may write its own memory guidance. It is kept with the account's other settings,
# at settings.ui[USER_GUIDANCE_KEY], and replaces the instance guidance for that account.
USER_GUIDANCE_KEY = 'memoryGuidance'

SYSTEM_KEYS = {
    'enabled': ENABLE_KEY,
    'user_char_limit': 'memories.user_char_limit',
    'profile_enabled': 'memories.personal_context.profile.enable',
    'profile_char_limit': 'memories.personal_context.profile.char_limit',
    'recent_enabled': 'memories.personal_context.recent.enable',
    'recent_max_chats': 'memories.personal_context.recent.max_chats',
    'recent_days': 'memories.personal_context.recent.days',
    'recent_char_limit': 'memories.personal_context.recent.char_limit',
    'recent_message_chars': 'memories.personal_context.recent.message_chars',
    'context_char_limit': 'memories.context_char_limit',
    'history_search_enabled': 'memories.personal_context.history_search.enable',
    'folder_priority_enabled': FOLDER_PRIORITY_KEY,
    'bio_guidance': 'memories.personal_context.bio.guidance',
}

DREAM_DEFAULTS = {
    'dream_model': 'claude-opus-5-5', 'dream_digest_model': 'gpt-6.2-sol', 'dream_fallback_model': '',
    'dream_profile_chars': 10000, 'dream_no_sensitive': False,
    'schedule_enable': False, 'schedule_time': '04:00', 'schedule_timezone': 'Asia/Singapore',
    'schedule_scopes': ['global'], 'schedule_consolidate': False, 'schedule_auto_apply': False,
    'schedule_user_id': '',
    # Fork: the daily run can also keep the profile of every other account. Off, nothing changes.
    'schedule_all_users': False, 'schedule_user_max_calls': 6,
}
DREAM_KEYS = {
    field: 'memories.dreaming.' + (field[6:] if field.startswith('dream_') else 'schedule.' + field[9:])
    for field in DREAM_DEFAULTS
}
SYSTEM_KEYS.update(DREAM_KEYS)
SCOPE_PATTERN = r'[a-z0-9][a-z0-9_-]{0,31}'

LIMITS = {
    'dream_profile_chars': (2000, 30000),
    'profile_char_limit': (1000, 50000),
    'recent_max_chats': (1, 100),
    'recent_days': (1, 90),
    'recent_char_limit': (500, 30000),
    'recent_message_chars': (50, 2000),
    'schedule_user_max_calls': (1, 50),
    'user_char_limit': (250, 100000),
    'context_char_limit': (250, 20000),
}


def user_guidance_update(value):
    """What to store for an account's own guidance: the text as written, or None, which clears it."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError('Memory guidance must be text')
    if len(value) > GUIDANCE_CHAR_LIMIT:
        raise ValueError(f'Memory guidance is limited to {GUIDANCE_CHAR_LIMIT} characters')
    # A blank text says nothing; stored as absent, so the account is back on the instance guidance.
    return value if value.strip() else None


def system_config_updates(fields: dict) -> dict:
    updates = {}
    for field, value in fields.items():
        if field not in SYSTEM_KEYS:
            raise ValueError(f'Unknown memory setting: {field}')
        if field in LIMITS:
            if type(value) is not int:
                raise ValueError(f'{field} must be an integer')
            minimum, maximum = LIMITS[field]
            value = max(minimum, min(value, maximum))
        elif field == 'bio_guidance':
            if not isinstance(value, str):
                raise ValueError(f'{field} must be a string')
            value = value.strip()[:GUIDANCE_CHAR_LIMIT]
        elif field == 'schedule_scopes':
            if not isinstance(value, list) or not value or not all(
                isinstance(scope, str) and re.fullmatch(SCOPE_PATTERN, scope) for scope in value
            ):
                raise ValueError('Select at least one valid scope')
            value = list(dict.fromkeys(value))
        elif isinstance(DREAM_DEFAULTS.get(field), str):
            if not isinstance(value, str) or len(value) > 256:
                raise ValueError(f'Invalid {field}')
            value = value.strip()
            if field == 'schedule_time' and not re.fullmatch(r'(?:[01][0-9]|2[0-3]):[0-5][0-9]', value):
                raise ValueError('Expected HH:MM')
            if field == 'schedule_timezone':
                try:
                    ZoneInfo(value)
                except (ValueError, ZoneInfoNotFoundError):
                    raise ValueError('Unknown timezone') from None
            if field in ('dream_model', 'dream_digest_model') and not value:
                raise ValueError(f'{field} is required')
        elif not isinstance(value, bool):
            raise ValueError(f'{field} must be a boolean')
        updates[SYSTEM_KEYS[field]] = value
    return updates
