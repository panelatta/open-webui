import unittest

from open_webui.utils.automations import DEFAULT_SUGGESTION_GUIDANCE, automation_tool_notes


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

    def test_switched_off_or_inside_a_scheduled_run_forbids_offers(self):
        for notes in (
            automation_tool_notes('Asia/Singapore', False, 'Offer often.'),
            automation_tool_notes('Asia/Singapore', True, 'Offer often.', scheduled_run=True),
        ):
            self.assertNotIn('Offer often.', notes)
            self.assertIn('do not offer one yourself', notes)


if __name__ == '__main__':
    unittest.main()
