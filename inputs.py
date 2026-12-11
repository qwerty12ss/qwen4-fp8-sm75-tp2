"""Prepare an exact image + text budget with the checkpoint's own chat encoder."""
import ast
import base64
import hashlib
import io
import json
import sys

import tiktoken
from PIL import Image
from tiktoken.load import load_tiktoken_bpe


def digest(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def prepare(args):
    model = args.target
    sys.path.insert(0, str(model))
    from encoding_qwen4 import Qwen4ChatEncoder
    sys.path.pop(0)
    source = ast.parse((model / "tokenization_qwen4.py").read_text())
    pattern = next(ast.literal_eval(n.value) for n in ast.walk(source)
                   if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "pat_str")
    added = json.loads((model / "tokenizer_config.json").read_text())["added_tokens_decoder"]
    enc = tiktoken.Encoding("q4", pat_str=pattern,
                             mergeable_ranks=load_tiktoken_bpe(str(model / "tiktoken.model")),
                             special_tokens={v["content"]: int(k) for k, v in added.items()})

    class Tok:
        def tokenize_segment(self, text, *, allow_special):
            return enc.encode(text, allowed_special="all" if allow_special else set(), disallowed_special=())

    chat = Qwen4ChatEncoder(Tok())
    image_id = enc.encode_single_token("<|image_pad|>")
    task = args.task.read_text(encoding="utf-8").strip()
    if not task:
        raise ValueError("Empty task")

    def messages(text, url):
        return [
            dict(role="system", content="Ответь по-русски. Используй материалы как справочный источник."),
            dict(role="user", content=[
                dict(type="text", text="<материалы>\n" + text + "\n</материалы>\nИллюстрация\n"),
                dict(type="image_url", image_url=dict(url=url)),
                dict(type="text", text="\n\nЗадание\n" + task),
            ]),
        ]

    def render(text):
        ids = chat.render_tokens(messages(text, "placeholder"), reasoning_effort="high",
                                 add_generation_prompt=True)
        if ids.count(image_id) != 1:
            raise ValueError("Unexpected image placeholder count")
        pos = ids.index(image_id)
        return ids[:pos] + [image_id] * 1024 + ids[pos + 1:]

    target = args.context * 1024
    wanted = target - len(render(""))
    chunks = enc.encode_ordinary(args.corpus.read_text(encoding="utf-8"))
    if wanted < 1 or len(chunks) < wanted:
        raise ValueError(f"Need {wanted} corpus tokens, got {len(chunks)}")
    for margin in range(12):
        text = enc.decode(chunks[:wanted - margin], errors="ignore")
        ids = render(text)
        if len(ids) == target:
            break
        if len(ids) < target:
            # A handful of separators can repair an incomplete UTF-8 boundary.
            text += " ." * (target - len(ids))
            ids = render(text)
            if len(ids) == target:
                break
    if len(ids) != target:
        raise ValueError("Cannot align the prompt. Change the last few words of the task.")
    buf = io.BytesIO()
    with Image.open(args.image) as im:
        if im.width != im.height:
            raise ValueError("Supply a square image")
        pixels = im.convert("RGB").resize((1254, 1254), Image.Resampling.LANCZOS)
        pixels.info.clear()
        pixels.save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return messages(text, url), digest(ids)
