from open_webui.routers.openai import convert_to_responses_payload


def test_responses_keeps_hosted_files_proxy_file_data_and_image_detail():
    payload = convert_to_responses_payload({
        'model': 'gpt-5',
        'messages': [{'role': 'user', 'content': [
            {'type': 'input_file', 'file_id': 'file-hosted'},
            {'type': 'file', 'file': {'file_data': 'data:text/plain;base64,aGk=', 'filename': 'test.txt'}},
            {'type': 'image_url', 'image_url': {'url': 'https://example.com/image.png', 'detail': 'high'}},
        ]}],
    })
    assert payload['input'][0]['content'] == [
        {'type': 'input_file', 'file_id': 'file-hosted'},
        {'type': 'input_file', 'file_data': 'data:text/plain;base64,aGk=', 'filename': 'test.txt'},
        {'type': 'input_image', 'image_url': 'https://example.com/image.png', 'detail': 'high'},
    ]


def test_convert_to_responses_payload_moves_developer_prompt_to_instructions():
    payload = {
        "model": "gpt-5.5",
        "messages": [
            {
                "role": "developer",
                "content": "Use web search for current documentation questions.",
            },
            {
                "role": "user",
                "content": "Find the current Codex documentation.",
            },
        ],
        "tools": [{"type": "web_search"}],
        "tool_choice": "auto",
        "include": ["web_search_call.action.sources"],
    }

    result = convert_to_responses_payload(payload)

    assert result["instructions"] == "Use web search for current documentation questions."
    assert result["input"] == [
        {
            "type": "message",
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": "Find the current Codex documentation.",
                }
            ],
        }
    ]
    assert result["tools"] == [{"type": "web_search"}]
    assert result["tool_choice"] == "auto"
    assert result["include"] == ["web_search_call.action.sources"]


def test_convert_to_responses_payload_moves_developer_text_parts_to_instructions():
    payload = {
        "messages": [
            {
                "role": "developer",
                "content": [
                    {"type": "text", "text": "A"},
                    {"type": "input_text", "text": "B"},
                ],
            }
        ]
    }

    assert convert_to_responses_payload(payload)["instructions"] == "A\nB"


def _image_turn(image_id, result="aGk="):
    return {
        "role": "assistant",
        "content": "",
        "output": [
            {"type": "image_generation_call", "id": image_id, "status": "completed", "action": "generate", "result": result},
        ],
    }


def test_newest_generated_images_are_picked_within_count_and_size_budget():
    from open_webui.utils.misc import get_replay_image_ids

    history = []
    for n in range(1, 6):
        history += [{"role": "user", "content": f"draw {n}"}, _image_turn(f"ig_{n}", "x" * 10)]

    assert get_replay_image_ids(history) == {"ig_3", "ig_4", "ig_5"}
    assert get_replay_image_ids(history, limit=1) == {"ig_5"}
    # 25 characters fit two pictures of 10; the third would go over.
    assert get_replay_image_ids(history, max_chars=25) == {"ig_4", "ig_5"}
    # The newest picture goes back even when it alone is over the budget.
    assert get_replay_image_ids(history, max_chars=5) == {"ig_5"}
    assert get_replay_image_ids([{"role": "user", "content": "hi"}]) == set()


def test_last_generated_image_goes_back_to_the_hosted_image_tool():
    from open_webui.utils.middleware import process_messages_with_output, sanitize_tool_pairs
    from open_webui.utils.misc import get_replay_image_ids

    history = [
        {"role": "user", "content": "draw a cat"},
        _image_turn("ig_1", "b2xk"),
        {"role": "user", "content": "make it black"},
        _image_turn("ig_2", "bmV3"),
        {"role": "user", "content": "add a cup"},
    ]
    assert get_replay_image_ids(history, limit=1) == {"ig_2"}

    messages = sanitize_tool_pairs(process_messages_with_output(history, replay_image_ids={"ig_2"}))
    payload = convert_to_responses_payload({"model": "gpt-5", "messages": messages, "tools": [{"type": "image_generation"}]})

    images = [item for item in payload["input"] if item.get("type") == "image_generation_call"]
    assert images == [{"type": "image_generation_call", "id": "ig_2", "status": "completed", "result": "bmV3"}]
    # The picture sits between the request that produced it and the follow-up, with no empty assistant text.
    assert [item.get("role") or item["type"] for item in payload["input"]] == ["user", "user", "image_generation_call", "user"]

    # With both picked, each picture keeps its place in the conversation.
    both = sanitize_tool_pairs(process_messages_with_output(history, replay_image_ids={"ig_1", "ig_2"}))
    payload = convert_to_responses_payload({"model": "gpt-5", "messages": both, "tools": [{"type": "image_generation"}]})
    assert [item.get("id") or item.get("role") for item in payload["input"]] == ["user", "ig_1", "user", "ig_2", "user"]


def test_generated_images_stay_out_of_requests_without_the_hosted_image_tool():
    from open_webui.utils.middleware import process_messages_with_output, uses_hosted_image_generation

    history = [{"role": "user", "content": "draw a cat"}, _image_turn("ig_1"), {"role": "user", "content": "thanks"}]

    assert uses_hosted_image_generation([{"type": "web_search"}, {"type": "image_generation"}])
    assert not uses_hosted_image_generation([{"type": "web_search"}])
    assert not uses_hosted_image_generation(None)

    # Not asked to replay: nothing about the picture reaches the provider.
    plain = process_messages_with_output(history)
    assert all("replay_items" not in message for message in plain)

    # Replay prepared, but the final request has no image tool (e.g. another model answered): dropped.
    prepared = process_messages_with_output(history, replay_image_ids={"ig_1"})
    payload = convert_to_responses_payload({"model": "gpt-5", "messages": prepared, "tools": [{"type": "web_search"}]})
    assert [item.get("role") or item["type"] for item in payload["input"]] == ["user", "user"]
