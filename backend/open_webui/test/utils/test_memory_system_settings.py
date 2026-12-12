from unittest import TestCase

from open_webui.utils.memory_system.settings import SYSTEM_KEYS, system_config_updates


class MemorySystemSettingsTest(TestCase):
    def test_integer_limits(self):
        for field, low, high in (
            ('user_char_limit', 250, 100000),
            ('context_char_limit', 250, 20000),
            ('profile_char_limit', 1000, 50000),
            ('recent_max_chats', 1, 100),
            ('recent_days', 1, 90),
            ('recent_char_limit', 500, 30000),
            ('recent_message_chars', 50, 2000),
        ):
            for value, expected in ((low - 1, low), (low + 1, low + 1), (high + 1, high)):
                with self.subTest(field=field, value=value):
                    self.assertEqual(system_config_updates({field: value}), {SYSTEM_KEYS[field]: expected})

    def test_partial_update(self):
        self.assertEqual(system_config_updates({}), {})
        self.assertEqual(
            system_config_updates({'enabled': False, 'profile_enabled': True, 'bio_guidance': '  keep this  '}),
            {
                'memories.personal_context.enable': False,
                'memories.personal_context.profile.enable': True,
                'memories.personal_context.bio.guidance': 'keep this',
            },
        )
        self.assertEqual(
            system_config_updates({'folder_priority_enabled': False}),
            {'memories.personal_context.folder_priority.enable': False},
        )
        guidance = system_config_updates({'bio_guidance': ' ' + '字' * 2001})
        self.assertEqual(guidance[SYSTEM_KEYS['bio_guidance']], '字' * 2000)

    def test_rejects_unknown_keys_and_wrong_json_types(self):
        for field, value in (
            ('memories.enable', True), ('enabled', 1), ('recent_enabled', 'false'), ('folder_priority_enabled', 1), ('bio_guidance', None),
            ('recent_days', True), ('recent_days', 2.5), ('recent_days', '14'),
        ):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                system_config_updates({field: value})
