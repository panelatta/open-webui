"""A share holds a projection of the conversation: nothing its owner did not see on the page leaves."""

import json
from copy import deepcopy

import pytest

from open_webui.models import shared_chats
from open_webui.utils import chat_privacy
from open_webui.utils.chat_privacy import ERROR_TEXT, shareable_chat, shareable_text

CANARY = 'CANARY-7f3a'


def recall(call_id='fc_1', name='recall_memories', hidden=True, text=None):
    return [
        {'type': 'function_call', 'id': call_id, 'call_id': call_id, 'name': name, 'hidden': hidden,
         'arguments': json.dumps({'query': CANARY}), 'status': 'completed'},
        {'type': 'function_call_output', 'id': 'fco_' + call_id, 'call_id': call_id, 'status': 'completed',
         'output': [{'type': 'input_text', 'text': text or f'<memory_context scope="global">\n# Model Set Context\n{CANARY}\n</memory_context>'}]},
    ]


def chat():
    assistant_output = [
        *recall(),
        *recall('fc_2', 'bio', hidden=False, text=CANARY),
        *recall('fc_3', 'personal_context_search', hidden=False, text=CANARY),
        *recall('fc_4', 'execute_code', hidden=False, text=CANARY),
        *recall('fc_5', 'some_custom_tool', hidden=False, text=CANARY),
        {'type': 'function_call_output', 'id': 'orphan', 'call_id': 'missing', 'output': [{'type': 'input_text', 'text': CANARY}]},
        {'type': 'reasoning', 'id': 'rs_1', 'status': 'completed', 'encrypted_content': CANARY, 'duration': 3,
         'summary': [{'type': 'summary_text', 'text': 'thinking it over'}], 'content': []},
        {'type': 'web_search_call', 'id': 'ws_1', 'status': 'completed',
         'action': {'type': 'search', 'query': 'cheap couriers', 'queries': ['cheap couriers'], 'internal': CANARY,
                    'sources': [{'type': 'url', 'url': 'https://example.com/a', 'note': CANARY}, {'type': 'url', 'url': 'file:///etc/passwd'}]}},
        {'type': 'image_generation_call', 'id': 'ig_1', 'status': 'completed', 'output_format': 'webp', 'revised_prompt': 'a cat',
         'file': {'id': 'f1', 'url': '/api/v1/files/f1/content', 'content_type': 'image/webp', 'size': 9, 'path': CANARY}},
        {'type': 'unknown_future_item', 'text': CANARY},
        {'type': 'message', 'id': 'msg_1', 'role': 'assistant', 'status': 'completed', 'phase': 'final_answer',
         'content': [{'type': 'output_text', 'text': 'The answer.', 'logprobs': [CANARY],
                      'annotations': [{'type': 'url_citation', 'url': 'https://example.com/a', 'title': 'A', 'start_index': 0, 'end_index': 3, 'x': CANARY},
                                      {'type': 'file_citation', 'file_id': CANARY}]}]},
    ]
    details = (
        f'<details type="tool_calls" done="true" id="fc_1" name="recall_memories" arguments="&quot;{{}}&quot;">\n'
        f'<summary>Tool Executed</summary>\n&quot;&lt;memory_context scope=&quot;global&quot;&gt;{CANARY}&lt;/memory_context&gt;&quot;\n</details>\n'
    )
    messages = {
        'u1': {'id': 'u1', 'parentId': None, 'childrenIds': ['a1'], 'role': 'user', 'content': 'How do I send a parcel?',
               'timestamp': 1, 'models': ['gpt-daily-sol'], 'user': {'id': 'owner', 'name': 'Owner', 'email': CANARY},
               'files': [{'type': 'file', 'id': 'f0', 'name': 'list.txt', 'url': '/api/v1/files/f0', 'size': 3, 'status': 'uploaded',
                          'error': CANARY, 'file': {'data': {'content': CANARY}, 'user_id': 'owner'}}],
               'variables': {'x': CANARY}},
        'a1': {'id': 'a1', 'parentId': 'u1', 'childrenIds': [], 'role': 'assistant', 'model': 'gpt-daily-sol', 'modelName': 'Daily',
               'modelIdx': 0, 'timestamp': 2, 'done': True,
               'content': details + f'The answer.\n<memory_context>{CANARY}</memory_context>',
               'output': assistant_output,
               'sources': [
                   {'source': {'name': 'A', 'url': 'https://example.com/a'}, 'document': [CANARY, 'page text', 'second page'],
                    'metadata': [{'source': 'memory', 'name': CANARY}, {'source': 'https://example.com/a', 'name': 'A'},
                                 {'source': 'https://example.com/b', 'name': 'B'}],
                    'citation_ids': [4, 5, 'x']},
                   {'source': {'name': 'notes'}, 'document': [CANARY], 'metadata': [{'source': 'note-1', 'name': 'private'}]},
               ],
               'statusHistory': [{'action': 'memory', 'description': CANARY, 'base_model': 'gpt-6.2-sol'}],
               'contextSummary': CANARY, 'context_summary': CANARY, 'usage': {'note': CANARY}, 'embeds': [CANARY],
               'response_id': 'resp_' + CANARY, 'response_route_url': 'https://upstream.example/' + CANARY,
               'meta': {'task_id': CANARY}, 'error': {'content': {'message': CANARY, 'response_route_url': CANARY}}},
    }
    return {
        'title': 'Parcels', 'models': ['gpt-daily-sol'], 'timestamp': 5, 'share_mode': 'continue',
        'history': {'currentId': 'a1', 'messages': messages},
        'messages': [deepcopy(messages['u1']), deepcopy(messages['a1'])],
        'params': {'system': CANARY}, 'variables': {'k': CANARY}, 'tool_ids': [CANARY], 'tool_servers': [CANARY],
        'filter_ids': [CANARY], 'files': [{'name': CANARY}], 'tags': [CANARY], 'system': CANARY, 'id': CANARY,
    }


def test_nothing_private_survives_and_the_page_still_has_what_it_shows():
    original = chat()
    before = deepcopy(original)
    shared = shareable_chat(original)
    assert original == before  # the owner's own conversation is not touched
    assert CANARY not in json.dumps(shared, ensure_ascii=False)

    assert set(shared) == {'title', 'timestamp', 'models', 'history', 'messages', 'share_mode'}
    assert shared['history']['currentId'] == 'a1' and shared['title'] == 'Parcels' and shared['models'] == ['gpt-daily-sol']
    user, reply = shared['history']['messages']['u1'], shared['history']['messages']['a1']
    assert user['parentId'] is None and user['childrenIds'] == ['a1'] and user['user'] == {'id': 'owner', 'name': 'Owner'}
    assert user['files'] == [{'type': 'file', 'id': 'f0', 'url': '/api/v1/files/f0', 'name': 'list.txt', 'size': 3, 'status': 'uploaded'}]
    assert reply['content'].startswith('The answer.') and reply['error'] == {'content': ERROR_TEXT}
    assert [item['type'] for item in reply['output']] == ['reasoning', 'web_search_call', 'image_generation_call', 'message']
    assert reply['output'][0]['summary'] == [{'type': 'summary_text', 'text': 'thinking it over'}]
    assert reply['output'][1]['action']['sources'] == [{'type': 'url', 'url': 'https://example.com/a'}]
    assert reply['output'][2]['file'] == {'id': 'f1', 'url': '/api/v1/files/f1/content', 'content_type': 'image/webp', 'size': 9}
    assert reply['output'][3]['content'][0]['annotations'] == [
        {'type': 'url_citation', 'url': 'https://example.com/a', 'title': 'A', 'start_index': 0, 'end_index': 3}
    ]
    # The cited pages keep the numbers the reply cites them by; the private document between them is gone.
    assert reply['sources'] == [
        {'source': {'name': 'A', 'url': 'https://example.com/a'}, 'document': ['page text', 'second page'],
         'metadata': [{'source': 'https://example.com/a', 'name': 'A'}, {'source': 'https://example.com/b', 'name': 'B'}],
         'citation_ids': [5, 0]}
    ]
    assert len(shared['messages']) == 2 and shared['messages'][1]['output'] == reply['output']


def test_projection_is_stable_and_takes_any_input():
    once = shareable_chat(chat())
    assert shareable_chat(once) == once
    assert shareable_chat(None) == {'models': [], 'messages': []}
    # A conversation kept only as a flat list gets no history made up: the page builds it from the list.
    legacy = shareable_chat({'title': 'old', 'messages': [{'id': 'm', 'role': 'user', 'content': 'hi', 'output': [{'type': 'function_call', 'name': 'bio'}]}]})
    assert 'history' not in legacy and legacy['messages'] == [{'id': 'm', 'role': 'user', 'parentId': None, 'childrenIds': [], 'content': 'hi'}]
    assert shareable_chat({'history': {'messages': {'x': 'not a message', 'y': {'role': 'user', 'content': ['bad', {'type': 'text', 'text': 'hi'}]}}}})[
        'history'
    ]['messages'] == {'y': {'role': 'user', 'parentId': None, 'childrenIds': [], 'content': [{'type': 'text', 'text': 'hi'}]}}


@pytest.mark.parametrize(
    'text',
    [
        f'<memory_context scope="pastor">{CANARY}</memory_context>',
        f'&lt;memory_context&gt;{CANARY}&lt;/memory_context&gt;',
        f'&amp;lt;memory_context&amp;gt;{CANARY}&amp;lt;/memory_context&amp;gt;',
        f'<details type="tool_calls" done="true" id="x" name="bio" arguments="{CANARY}">\n<summary>Tool Executed</summary>\n{CANARY}\n</details>',
        f'<details type="code_interpreter" done="true" output="{CANARY}">\n<summary>Analyzed</summary>\n{CANARY}\n</details>',
    ],
)
def test_text_loses_embedded_tool_blocks_and_memory_contexts(text):
    cleaned = shareable_text('before ' + text + ' after')
    assert CANARY not in cleaned and cleaned.startswith('before ') and cleaned.endswith('after')


def test_a_reply_whose_text_is_not_in_a_kept_item_still_shows_its_text():
    reasoning = {'type': 'reasoning', 'id': 'r', 'status': 'completed', 'summary': [{'type': 'summary_text', 'text': 'thought'}], 'content': []}
    tool = {'type': 'function_call', 'id': 'c', 'call_id': 'c', 'name': 'some_tool', 'arguments': '{}'}
    plain = '<details type="reasoning" done="true">\n<summary>Thought</summary>\nthought\n</details>\nThe plain answer.'

    def reply(output, content=plain):
        return chat_privacy.shareable_message({'id': 'a', 'role': 'assistant', 'content': content, 'output': output})

    # Structured items are kept but none carries the text: the cleaned plain text stands in, once, without the reasoning block.
    shown = reply([reasoning, tool])
    assert [item['type'] for item in shown['output']] == ['reasoning', 'message']
    assert shown['output'][1]['content'] == [{'type': 'output_text', 'text': 'The plain answer.', 'annotations': []}]
    # A text item of a type the page reads although it is not the usual one is kept as it is.
    odd = reply([reasoning, {'type': 'message', 'id': 'm', 'role': 'assistant', 'content': [{'type': 'refusal_text', 'text': 'Declined.'}]}])
    assert odd['output'][1]['content'] == [{'type': 'refusal_text', 'text': 'Declined.'}] and len(odd['output']) == 2
    # A text item that is there but blank does not count as text.
    blank = reply([reasoning, {'type': 'message', 'id': 'm', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': '  '}]}])
    assert blank['output'][-1]['content'][0]['text'] == 'The plain answer.'
    # Nothing structured is kept at all: the page shows the plain text itself, nothing is added.
    assert 'output' not in reply([tool])
    # No text anywhere: nothing is made up.
    assert [item['type'] for item in reply([reasoning], content='')['output']] == ['reasoning']


def test_reasoning_block_in_text_is_kept():
    text = '<details type="reasoning" done="true" duration="2">\n<summary>Thought</summary>\nsteps\n</details>\nanswer'
    assert shareable_text(text) == text


def test_a_share_others_can_continue_needs_collaboration_switched_on(monkeypatch):
    monkeypatch.setattr(shared_chats, 'ENABLE_CHAT_COLLABORATION', True)
    assert shared_chats.allowed_share_mode('continue') == 'continue'
    assert shared_chats.allowed_share_mode(None) is None
    monkeypatch.setattr(shared_chats, 'ENABLE_CHAT_COLLABORATION', False)
    assert shared_chats.allowed_share_mode('continue') is None
    assert chat_privacy.shareable_chat({'share_mode': 'anything'})['share_mode'] is None
