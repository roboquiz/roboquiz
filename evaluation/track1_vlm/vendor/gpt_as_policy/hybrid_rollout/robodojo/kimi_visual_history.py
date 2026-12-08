"""Deterministic outbound visual-window projection; never edit conversation history."""
from __future__ import annotations

import base64
import copy
import hashlib
import json
from pathlib import Path


VISUAL_REVISION = 'kimi-original-images-last-three-batches-v1'
VISUAL_BATCH_LIMIT = 3
IMAGES_PER_BATCH = 3
# A conservative local bound, NOT a claimed/documented provider limit.
MAX_WIRE_BYTES = 80 * 1024 * 1024


def image_reference(attachment, source, *, camera=None, step_id=None,
                    tool=None, tool_call_id=None, view_path=None):
    """Bind a reference to the actual attached bytes, not a guessed path/hash."""
    source = Path(source)
    url = attachment['image_url']['url']
    prefix, payload = url.split(',', 1)
    if not prefix.startswith('data:image/') or not prefix.endswith(';base64'):
        raise ValueError('Visual history requires original image data URLs')
    data = base64.b64decode(payload, validate=True)
    if source.read_bytes() != data:
        raise ValueError('Image source differs from the bytes being attached')
    if view_path is not None and Path(view_path).read_bytes() != data:
        raise ValueError('Archived image differs from the bytes being attached')
    return dict(original_path=str(source), view_path=str(view_path or source),
        camera=camera, step_id=step_id, source_tool=tool, tool_call_id=tool_call_id,
        image_sha256=hashlib.sha256(data).hexdigest(), image_bytes=len(data),
        data_url_sha256=hashlib.sha256(url.encode('ascii')).hexdigest(),
        data_url_bytes=len(url))


class VisualHistory:
    """Keep the last three attachment batches; all non-image content stays intact."""
    def __init__(self):
        self.batches = []

    def append(self, messages, attachments, references):
        if len(attachments) != len(references):
            raise ValueError('Every image needs an exact source reference')
        # One service's images stay one batch unless it returned more than three.
        # In the latter case preserve their order in consecutive bounded batches.
        for start in range(0, len(attachments), IMAGES_PER_BATCH):
            images = attachments[start:start + IMAGES_PER_BATCH]
            refs = references[start:start + IMAGES_PER_BATCH]
            batch_id = len(self.batches)
            message_index = len(messages)
            messages.append(dict(role='user', content=[dict(type='text', text=(
                'Images from the preceding tool result, in its descriptor order. '
                'These original image bytes belong to visual attachment batch '
                + str(batch_id) + '. Use the observations for the next decision.')), *images]))
            self.batches.append(dict(batch_id=batch_id, message_index=message_index,
                                     references=copy.deepcopy(refs)))

    def project(self, messages):
        """Return fresh outbound containers plus public provenance; no IO or mutation."""
        projected = list(messages)
        retained = self.batches[-VISUAL_BATCH_LIMIT:]
        retained_ids = {item['batch_id'] for item in retained}
        known_messages = {item['message_index'] for item in self.batches}
        # Fail closed if a future code path inserts images without provenance/windowing.
        for index, message in enumerate(messages):
            content = message.get('content')
            if isinstance(content, list) and any(item.get('type') == 'image_url' for item in content):
                if index not in known_messages:
                    raise ValueError('Unregistered visual message cannot bypass the history window')
        for batch in self.batches:
            message = messages[batch['message_index']]
            content = message.get('content')
            refs = iter(batch['references'])
            rewritten, image_count = [], 0
            for item in content:
                if item.get('type') != 'image_url':
                    rewritten.append(item)
                    continue
                reference = next(refs)
                image_count += 1
                url = item['image_url']['url']
                if hashlib.sha256(url.encode('ascii')).hexdigest() != reference['data_url_sha256']:
                    raise ValueError('Registered original image bytes were changed in memory')
                if batch['batch_id'] in retained_ids:
                    rewritten.append(item)
                else:
                    rewritten.append(dict(type='text', text=(
                        'Historical image reference (image bytes omitted from this request by '
                        + VISUAL_REVISION + '; use view_image with view_path to inspect again): '
                        + json.dumps(reference, ensure_ascii=False, separators=(',', ':')))))
            if image_count != len(batch['references']) or not 1 <= image_count <= IMAGES_PER_BATCH:
                raise ValueError('Visual batch image/reference count changed')
            projected[batch['message_index']] = dict(message, content=rewritten)
        retired = [item for item in self.batches if item['batch_id'] not in retained_ids]
        audit = dict(revision=VISUAL_REVISION, batch_limit=VISUAL_BATCH_LIMIT,
            max_images_per_batch=IMAGES_PER_BATCH, total_batches=len(self.batches),
            retained_batches=copy.deepcopy(retained), retired_batches=copy.deepcopy(retired),
            retained_image_count=sum(len(item['references']) for item in retained),
            retired_image_count=sum(len(item['references']) for item in retired),
            text_history_truncation=False, original_conversation_mutated=False,
            original_image_bytes_preserved=True)
        return projected, audit
