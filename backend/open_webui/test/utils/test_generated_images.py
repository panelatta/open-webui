import asyncio
import base64
import io
import random

from PIL import Image

from open_webui.utils import generated_images
from open_webui.utils.generated_images import _to_lossless_webp, externalize_generated_images, restore_generated_images
from open_webui.utils.misc import get_replay_image_ids


def _png(seed=1, size=(96, 64), mode="RGB") -> bytes:
    # A smooth gradient with a little noise: compressible, like a real picture.
    rng = random.Random(seed)
    image = Image.new(mode, size)
    image.putdata(
        [tuple((x * 2 + y + channel * 40 + rng.randrange(3)) % 256 for channel in range(len(mode))) for y in range(size[1]) for x in range(size[0])]
    )
    buffer = io.BytesIO()
    image.save(buffer, "PNG", compress_level=0)
    return buffer.getvalue()


def test_webp_is_pixel_identical_and_smaller():
    for mode in ("RGB", "RGBA"):
        raw = _png(mode=mode)
        data, content_type = _to_lossless_webp(raw)
        assert content_type == "image/webp" and len(data) < len(raw)
        assert Image.open(io.BytesIO(data)).convert(mode).tobytes() == Image.open(io.BytesIO(raw)).tobytes()


def test_unreadable_data_is_kept_as_it_is():
    assert _to_lossless_webp(b"not a picture") == (b"not a picture", "image/png")


def _uploads(monkeypatch, fail=False):
    saved = []

    async def upload_image(request, data, content_type, metadata, user, **kwargs):
        if fail:
            raise RuntimeError("disk full")
        saved.append((data, content_type))
        file_id = f"file-{len(saved)}"
        return None, {"id": file_id, "url": f"/api/v1/files/{file_id}/content"}

    import open_webui.routers.images as images

    monkeypatch.setattr(images, "upload_image", upload_image)
    return saved


def test_picture_moves_to_a_file_once(monkeypatch):
    saved = _uploads(monkeypatch)
    raw = _png()
    item = {"type": "image_generation_call", "id": "ig_1", "status": "completed", "result": base64.b64encode(raw).decode()}
    output = [{"type": "message", "content": []}, item]
    stored = {}

    files = asyncio.run(externalize_generated_images(output, None, {}, None, stored))
    assert files == [{"type": "image", "url": "/api/v1/files/file-1/content", "id": "file-1", "content_type": "image/webp"}]
    assert "result" not in item and item["file"]["id"] == "file-1" and item["file"]["original_size"] == len(raw)

    # response.completed carries the payload again: same file, nothing new attached
    again = [{"type": "image_generation_call", "id": "ig_1", "result": base64.b64encode(raw).decode()}]
    assert asyncio.run(externalize_generated_images(again, None, {}, None, stored)) == []
    assert "result" not in again[0] and again[0]["file"]["id"] == "file-1" and len(saved) == 1


def test_picture_stays_inline_when_it_cannot_be_saved(monkeypatch):
    _uploads(monkeypatch, fail=True)
    item = {"type": "image_generation_call", "id": "ig_1", "result": base64.b64encode(_png()).decode()}
    assert asyncio.run(externalize_generated_images([item], None, {}, None, {})) == []
    assert item["result"] and "file" not in item


def test_newest_stored_pictures_get_their_data_back_for_editing(monkeypatch):
    import open_webui.utils.files as files

    async def read(file_id, user=None):
        return None if file_id == "gone" else f"data:image/webp;base64,DATA-{file_id}"

    monkeypatch.setattr(files, "get_image_base64_from_file_id", read)

    def turn(image_id, file_id):
        return {"role": "assistant", "output": [{"type": "image_generation_call", "id": image_id, "file": {"id": file_id}}]}

    history = [turn("ig_1", "f1"), {"role": "user", "content": "x"}, turn("ig_2", "gone"), turn("ig_3", "f3"), turn("ig_4", "f4")]
    kept = [message.get("output") for message in history]

    asyncio.run(restore_generated_images(history, object(), limit=3))

    assert history[4]["output"][0]["result"] == "DATA-f4" and history[3]["output"][0]["result"] == "DATA-f3"
    assert "result" not in history[2]["output"][0]  # unreadable: skipped, not an error
    assert "result" not in history[0]["output"][0]  # beyond the newest three
    # the stored items themselves were not changed
    assert all("result" not in output[0] for output in kept if output)
    assert get_replay_image_ids(history) == {"ig_4", "ig_3"}
