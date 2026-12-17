"""Keep images produced by an upstream image tool out of the chat database.

The Responses API hands a generated image back as base64 inside an ``image_generation_call`` output
item. Stored as is, every picture adds several megabytes of JSON to the message row. Here the picture
is re-encoded as lossless WebP, saved through the ordinary upload path (no extraction, no embedding)
and attached to the message as a file; the output item keeps only a reference.

The hosted image tool can only edit a picture it is handed back, so the newest pictures are read
from their files again when the history of a request is prepared (restore_generated_images).
"""

import asyncio
import base64
import io
import logging

log = logging.getLogger(__name__)

IMAGE_ITEM_TYPE = 'image_generation_call'


def _to_lossless_webp(raw: bytes) -> tuple[bytes, str]:
    """Return (bytes, content type): lossless WebP when it is smaller and decodes to identical pixels."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            source_type = Image.MIME.get(image.format or '', 'image/png')
            if image.mode not in ('RGB', 'RGBA'):
                image = image.convert('RGBA' if 'A' in image.getbands() or 'transparency' in image.info else 'RGB')
            buffer = io.BytesIO()
            image.save(buffer, 'WEBP', lossless=True, quality=100, method=4, exact=True)
            encoded = buffer.getvalue()
            with Image.open(io.BytesIO(encoded)) as check:
                check.load()
                same = check.size == image.size and check.convert(image.mode).tobytes() == image.tobytes()
        if same and len(encoded) < len(raw):
            return encoded, 'image/webp'
        return raw, source_type
    except Exception as e:
        log.warning('Generated image kept in its original encoding: %s', e)
        return raw, 'image/png'


async def externalize_generated_images(output: list, request, metadata: dict, user, stored: dict) -> list[dict]:
    """Move base64 results of image_generation_call items in ``output`` into files, in place.

    ``stored`` maps item id -> file reference for this response, so an item that comes back again
    with its payload (for example in response.completed) is not saved twice.
    Returns the file entries that were newly created, ready to be attached to the message.
    """
    new_files = []
    for item in output or []:
        if not isinstance(item, dict) or item.get('type') != IMAGE_ITEM_TYPE:
            continue
        result = item.get('result')
        if not isinstance(result, str) or not result:
            continue
        key = item.get('id') or str(len(stored))
        reference = stored.get(key)
        if reference is None:
            try:
                raw = base64.b64decode(result.split(',', 1)[1] if result.startswith('data:') else result)
                data, content_type = await asyncio.to_thread(_to_lossless_webp, raw)
                from open_webui.routers.images import upload_image

                _, image_file = await upload_image(request, data, content_type, metadata, user)
                reference = {
                    'id': image_file['id'],
                    'url': image_file['url'],
                    'content_type': content_type,
                    'size': len(data),
                    'original_size': len(raw),
                }
                stored[key] = reference
                new_files.append(
                    {'type': 'image', 'url': image_file['url'], 'id': image_file['id'], 'content_type': content_type}
                )
                log.info('Generated image stored as file %s: %d -> %d bytes (%s)', image_file['id'], len(raw), len(data), content_type)
            except Exception as e:
                # Keeping the inline payload is always safe: the picture still shows, it is just large.
                log.warning('Could not store generated image as a file, keeping it inline: %s', e)
                continue
        item.pop('result', None)
        item['file'] = reference
    return new_files


def reference_stored_images(items: list, output: list) -> list:
    """``items`` of a provider event, with pictures already stored from ``output`` referenced instead of inline."""
    stored = {
        item['id']: item
        for item in output
        if isinstance(item, dict) and item.get('type') == IMAGE_ITEM_TYPE and item.get('id') and item.get('file')
    }
    return [stored.get(item.get('id'), item) if isinstance(item, dict) else item for item in items]


async def restore_generated_images(messages: list, user, limit: int) -> None:
    """Give the newest ``limit`` stored pictures in a request's history their data back, in place.

    Only the request being built is touched: items are replaced by copies, the stored chat keeps
    its file references. A picture that cannot be read (deleted file, no access) is left as it is
    and simply not handed back to the provider.
    """
    from open_webui.utils.files import get_image_base64_from_file_id

    restored = 0
    for message in reversed(messages or []):
        output = message.get('output') if isinstance(message, dict) else None
        if not isinstance(output, list) or message.get('role') != 'assistant':
            continue
        for index in range(len(output) - 1, -1, -1):
            item = output[index]
            if not isinstance(item, dict) or item.get('type') != IMAGE_ITEM_TYPE:
                continue
            if restored >= limit:
                return
            restored += 1
            file_id = (item.get('file') or {}).get('id') if isinstance(item.get('file'), dict) else None
            if item.get('result') or not file_id:
                continue
            data_url = await get_image_base64_from_file_id(file_id, user=user)
            if not data_url or ',' not in data_url:
                log.warning('Stored picture %s could not be read back for editing', file_id)
                continue
            if output is message['output']:
                output = message['output'] = list(output)
            output[index] = {**item, 'result': data_url.split(',', 1)[1]}
