# SPDX-License-Identifier: AGPL-3.0-only
"""Request-size limits and prompt accounting shared by both HTTP stacks.

The OpenAI server and the standalone DeepSeek server accept the same message and
tool shapes. Keeping the character walk here means a new template field or image
part rule cannot make one stack tokenize a hostile prompt before the other
rejects it.
"""
MAX_TOKENIZE_CHARS = 1_000_000
MAX_DETOKENIZE_IDS = 100_000

# One wording for every route: the OpenAI envelope carries it in `param: messages`.
PROMPT_TOO_LARGE = ("messages content is too large to tokenize (max %d characters of message/tool text)"
                    % MAX_TOKENIZE_CHARS)
CONTENT_TOO_LARGE = "content is too large to tokenize (max %d characters)" % MAX_TOKENIZE_CHARS

IMAGE_PART_TYPES = ("image_url", "image", "input_image")
# Fields that hold an image's bytes or URL. They are skipped only inside a message's
# content, where the payload is not prompt text; the same `type` in a tool schema is a
# JSON Schema property name and its values are still rendered.
IMAGE_PAYLOAD_KEYS = frozenset(("image_url", "image", "input_image", "source", "data", "url"))


def prompt_chars(req):
    """The characters of every string a chat template can render from a request.

    A recursive walk over `messages`, `tools` and `chat_template_kwargs` counts the
    fields an explicit list missed (`reasoning_content`, tool function and property
    names) and cannot drift when a template learns a new one. Only the payload keys of
    an image part inside `messages[*].content` are skipped: there the type tag names a
    binary/URL part, while the same tag in a tool schema is a JSON Schema property
    whose description is prompt text. `system` and `prompt` are counted after the
    route translates them into messages (Ollama and the Anthropic bridge do); a chat
    request's ignored copies are not.
    """
    if not isinstance(req, dict):
        return 0
    total = 0
    stack = []
    messages = req.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                stack.append((message, False))
                continue
            for key, value in message.items():
                total += len(key)
                stack.append((value, key == "content"))
    else:
        stack.append((messages, False))
    stack.append((req.get("tools"), False))
    stack.append((req.get("chat_template_kwargs"), False))
    while stack:
        value, image_part = stack.pop()
        if isinstance(value, str):
            total += len(value)
        elif isinstance(value, list):
            stack.extend((item, image_part) for item in value)
        elif isinstance(value, dict):
            is_image = image_part and (value.get("type") in IMAGE_PART_TYPES
                                       or "image_url" in value or "image" in value)
            for key, item in value.items():
                total += len(key)             # tool property names are rendered too
                if is_image and key in IMAGE_PAYLOAD_KEYS:
                    continue
                stack.append((item, False))
    return total


def prompt_too_large(req):
    """True when the request's rendered-text fields exceed the tokenizer cap."""
    return prompt_chars(req) > MAX_TOKENIZE_CHARS


def token_ids(value):
    """Validate a detokenize `tokens` value and return a plain list of ints.

    `int(i)` is deliberately not used: it accepts strings and floats, so a
    malformed or hostile body is silently reinterpreted. Bool is an int in
    Python and is refused too. The cap bounds the decode work in both servers.
    """
    if not isinstance(value, list):
        raise ValueError("send tokens: a list of token ids")
    if len(value) > MAX_DETOKENIZE_IDS:
        raise ValueError("too many token ids (max %d)" % MAX_DETOKENIZE_IDS)
    if any(isinstance(i, bool) or not isinstance(i, int) for i in value):
        raise ValueError("send tokens: a list of integer token ids")
    return list(value)
