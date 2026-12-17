import base64
import copy

import pytest

from open_webui.test.utils.test_generated_images import _png
from open_webui.test.utils.test_model_fallback_stream import _form, _setup
from open_webui.test.utils.test_responses_background_resume import _run_streaming_handler, _sse_response
from open_webui.utils import middleware
from open_webui.utils.citation_markers import link_citation_markers

MARKER = '\ue200cite\ue202turn4view0\ue201'


def _cite(text, url, marker=MARKER, after=0):
    start = text.index(marker, after)
    return {'type': 'url_citation', 'start_index': start, 'end_index': start + len(marker), 'url': url, 'title': 'T'}


def _message(text, *annotations, **item):
    part = {'type': 'output_text', 'text': text, 'annotations': list(annotations)}
    return {'type': 'message', 'id': 'msg_1', 'role': 'assistant', 'content': [part], **item}


def _link(text, url):
    return link_citation_markers([_message(text, _cite(text, url))])[0]['content'][0]['text']


def test_marker_becomes_the_usual_link_and_annotations_follow():
    text = f'😀 甲{MARKER}\n\n乙{MARKER}，丙'
    second = text.index(MARKER) + 1
    source = [_message(text, _cite(text, 'https://www.a.jp/1'), _cite(text, 'https://b.jp/2', after=second))]
    before = copy.deepcopy(source)

    part = link_citation_markers(source)[0]['content'][0]

    assert part['text'] == '😀 甲([a.jp](https://www.a.jp/1))\n\n乙([b.jp](https://b.jp/2))，丙'
    assert [part['text'][a['start_index'] : a['end_index']] for a in part['annotations']] == [
        '([a.jp](https://www.a.jp/1))',
        '([b.jp](https://b.jp/2))',
    ]
    assert source == before  # Copied, not changed in place.
    again = link_citation_markers([_message(part['text'], *part['annotations'])])
    assert again[0]['content'][0] == part


def test_several_sources_nested_annotations_and_unknown_addresses():
    marker = '\ue200cite\ue202turn1view0\ue202turn2search3\ue201'
    text = f'A{marker} B{MARKER}'
    flat, other = _cite(text, 'https://a.jp/', marker), _cite(text, 'https://b.jp/', marker)
    nested = {'type': 'url_citation', 'url_citation': {k: v for k, v in other.items() if k != 'type'}}
    part = link_citation_markers([_message(text, flat, nested, flat)])[0]['content'][0]
    assert part['text'] == 'A([a.jp](https://a.jp/))([b.jp](https://b.jp/)) B'


def test_addresses_cannot_break_the_link():
    assert _link(MARKER, 'https://a.jp/x_(1) y?q=%20') == '([a.jp](https://a.jp/x_%281%29%20y?q=%20))'
    for url in ('javascript:alert(1)', 'https://', 'https://[bad', '', None):
        assert _link(MARKER, url) == ''


def test_other_text_is_returned_as_it_is():
    items = [
        _message('plain ([a.jp](https://a.jp/))'),
        _message('icon \ue200 \ue201 and an unfinished \ue200cite\ue202turn4'),
        {'type': 'function_call', 'arguments': MARKER},
        {'type': 'message', 'content': None},
    ]
    assert all(new is old for new, old in zip(link_citation_markers(items), items))


@pytest.mark.anyio
async def test_commentary_before_a_picture_is_saved_and_sent_with_links(monkeypatch):
    """The reply that showed this: a cited commentary message, then a picture from the hosted tool."""
    from open_webui.routers import images

    _setup(monkeypatch)
    picture = base64.b64encode(_png()).decode()

    async def upload_image(request, data, content_type, metadata, user, **kwargs):
        return None, {'id': 'file_1', 'url': '/api/v1/files/file_1/content'}

    async def add_files(chat_id, message_id, files):
        return files

    monkeypatch.setattr(images, 'upload_image', upload_image)
    monkeypatch.setattr(middleware.Chats, 'add_message_files_by_id_and_message_id', add_files)

    text = f'找到了。{MARKER}'
    message = _message(text, _cite(text, 'https://www.a.jp/1'), phase='commentary', status='completed')
    image = {'type': 'image_generation_call', 'id': 'ig_1', 'status': 'completed', 'result': picture}
    stream = [
        {'type': 'response.in_progress', 'response': {'id': 'resp_1'}},
        {'type': 'response.output_item.added', 'output_index': 0, 'item': {**message, 'content': []}},
        {'type': 'response.output_text.delta', 'output_index': 0, 'content_index': 0, 'item_id': 'msg_1', 'delta': text},
        {'type': 'response.output_item.done', 'output_index': 0, 'item': message},
        {'type': 'response.output_item.added', 'output_index': 1, 'item': {**image, 'status': 'in_progress', 'result': None}},
        {'type': 'response.output_item.done', 'output_index': 1, 'item': image},
        {'type': 'response.completed', 'response': {'id': 'resp_1', 'status': 'completed', 'output': [message, image]}},
    ]
    events, upserts = await _run_streaming_handler(
        monkeypatch,
        _sse_response([{**event, 'sequence_number': i} for i, event in enumerate(stream, 1)], route_idx=2),
        form_data=_form(),
    )

    saved = upserts[-1]['output']
    assert upserts[-1]['done'] is True
    assert [item['type'] for item in saved] == ['message', 'image_generation_call']
    assert saved[0]['content'][0]['text'] == '找到了。([a.jp](https://www.a.jp/1))'
    assert saved[1]['file']['id'] == 'file_1' and 'result' not in saved[1]

    # The page never gets the picture's data, nor the marker once its address is known.
    finished = [e['data'] for e in events if e['type'] in ('response:completion', 'chat:completion')]
    finished = [data for data in finished if data.get('type') != 'response.output_text.delta']
    assert {'response.output_item.done', 'response.completed'} <= {data.get('type') for data in finished}
    assert picture not in str(finished)
    done = [data['item'] for data in finished if data.get('type') == 'response.output_item.done']
    assert MARKER not in str(done) and done[1]['file']['id'] == 'file_1'
