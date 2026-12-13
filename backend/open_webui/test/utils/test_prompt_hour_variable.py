import asyncio
from datetime import datetime

from open_webui.utils.task import prompt_template, prompt_variables_template

LINE = 'Today is {{CURRENT_DATE}}, about {{CURRENT_HOUR}} o\'clock.'


def test_hour_comes_from_the_client_clock_and_stays_the_same_within_the_hour():
    def render(time):
        return prompt_variables_template(LINE, {'{{CURRENT_DATE}}': '2026-12-13', '{{CURRENT_TIME}}': time})

    assert render('16:18:51') == 'Today is 2026-12-13, about 16 o\'clock.'
    assert render('16:18:51') == render('16:59:07')
    assert render('9:05:00') == 'Today is 2026-12-13, about 09 o\'clock.'
    assert render('00:00:01').endswith('about 00 o\'clock.')


def test_hour_given_by_the_client_is_used_as_is():
    variables = {'{{CURRENT_TIME}}': '16:18:51', '{{CURRENT_HOUR}}': '4 PM'}
    assert prompt_variables_template('{{CURRENT_HOUR}}', variables) == '4 PM'


def test_hour_falls_back_to_the_server_clock_without_a_client_time():
    assert prompt_variables_template(LINE, {'{{CURRENT_DATE}}': '2026-12-13'}) == 'Today is 2026-12-13, about {{CURRENT_HOUR}} o\'clock.'
    before = datetime.now().strftime('%H')
    rendered = asyncio.run(prompt_template('{{CURRENT_HOUR}}'))
    assert rendered in {before, datetime.now().strftime('%H')}


def test_prompts_without_the_hour_variable_are_untouched():
    variables = {'{{CURRENT_TIME}}': '16:18:51'}
    assert prompt_variables_template('Now {{CURRENT_TIME}}.', variables) == 'Now 16:18:51.'
