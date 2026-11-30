"""Editable instance settings; only these keys may be passed to Config.upsert."""

ENABLE_KEY = 'memories.personal_context.enable'
GUIDANCE_CHAR_LIMIT = 2000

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
    'bio_guidance': 'memories.personal_context.bio.guidance',
}

LIMITS = {
    'profile_char_limit': (1000, 50000),
    'recent_max_chats': (1, 100),
    'recent_days': (1, 90),
    'recent_char_limit': (500, 30000),
    'recent_message_chars': (50, 2000),
    'user_char_limit': (250, 100000),
    'context_char_limit': (250, 20000),
}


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
        elif not isinstance(value, bool):
            raise ValueError(f'{field} must be a boolean')
        updates[SYSTEM_KEYS[field]] = value
    return updates
