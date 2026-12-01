import unittest

from open_webui.utils.automations import (
    DEFAULT_SUGGESTION_GUIDANCE,
    SCHEDULED_RUN_EXCLUDED_TOOLS,
    automation_tool_notes,
    tools_for_run,
)
from open_webui.utils.subagents import MUTATING_MEMORY_TOOLS


class AutomationToolNotes(unittest.TestCase):
    def test_states_the_time_zone_and_the_default_rule(self):
        notes = automation_tool_notes('Asia/Singapore', True, '')
        self.assertIn('(Asia/Singapore)', notes)
        self.assertIn('do not ask for a time zone', notes)
        self.assertTrue(notes.endswith(DEFAULT_SUGGESTION_GUIDANCE))

    def test_custom_guidance_replaces_the_default(self):
        notes = automation_tool_notes(None, True, '  Offer only for news digests.  ')
        self.assertNotIn('DTSTART', notes)
        self.assertNotIn(DEFAULT_SUGGESTION_GUIDANCE, notes)
        self.assertTrue(notes.endswith('Offer only for news digests.'))

    def test_switched_off_forbids_offers(self):
        notes = automation_tool_notes('Asia/Singapore', False, 'Offer often.')
        self.assertNotIn('Offer often.', notes)
        self.assertIn('do not offer one yourself', notes)


class ScheduledRunTools(unittest.TestCase):
    @staticmethod
    def named(*names):
        return [type('Tool', (), {'__name__': name})() for name in names]

    def test_a_chat_keeps_every_tool(self):
        tools = self.named('update_automation', 'bio', 'ask_user', 'search_web')
        self.assertEqual(tools_for_run(tools, {'chat_id': 'c'}), tools)
        self.assertEqual(tools_for_run(tools, None), tools)

    def test_a_scheduled_run_cannot_edit_automations_save_memories_or_ask(self):
        tools = self.named(
            'create_automation', 'update_automation', 'list_automations', 'toggle_automation', 'delete_automation',
            'ask_user', 'bio', 'update_memory', 'search_memories', 'get_current_timestamp', 'personal_context_search',
        )
        kept = [tool.__name__ for tool in tools_for_run(tools, {'automation_id': 'a'})]
        self.assertEqual(kept, ['search_memories', 'get_current_timestamp', 'personal_context_search'])

    def test_every_memory_writing_tool_is_excluded(self):
        self.assertLessEqual(MUTATING_MEMORY_TOOLS, SCHEDULED_RUN_EXCLUDED_TOOLS)


if __name__ == '__main__':
    unittest.main()
