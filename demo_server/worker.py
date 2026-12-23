"""Runs both models from a read-only folder; models.sha256 beside this file says
which files are accepted. Talks only to its parent: a 4-byte length and UTF-8 text on
stdin, two big-endian doubles (how positive model A and model B find it) on stdout.

It has no network code and never opens a file after start-up."""
import hashlib
import os
import re
import struct
import sys

reply = os.fdopen(os.dup(1), "wb", buffering=0)
os.dup2(2, 1)  # a library that prints must not end up in the answers

import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from transformers import AutoModelForSequenceClassification  # noqa: E402

BREAK = re.compile(r"<br ?/?>", re.I)  # as in training; the server already joined runs of spaces
START, END, BUDGET, HEAD = 0, 2, 510, 128  # RoBERTa: 512 word pieces, the first 128 and the last 382 of long texts
LIMIT = 64 * 1024


def check(folder):
    """The models are mounted data, not part of the image: accept only the known files."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "models.sha256")) as known:
        for line in known:
            want, name = line.split()
            with open(os.path.join(folder, name), "rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != want:
                    sys.exit(f"{name} is not the expected file")


def load(folder):
    tokenizer = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
    tokenizer.no_truncation()
    # Safetensors holds numbers only; unlike a pickle it cannot run code.
    model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True, use_safetensors=True)
    return tokenizer, model.float().eval()


@torch.inference_mode()
def positive(pair, text):
    tokenizer, model = pair
    ids = tokenizer.encode(BREAK.sub(" ", text), add_special_tokens=False).ids
    if len(ids) > BUDGET:
        ids = ids[:HEAD] + ids[HEAD - BUDGET:]
    return torch.softmax(model(input_ids=torch.tensor([[START, *ids, END]])).logits, -1)[0, 1].item()


def main():
    torch.set_num_threads(int(sys.argv[2]))
    check(sys.argv[1])
    pairs = [load(os.path.join(sys.argv[1], name)) for name in ("roberta_A", "roberta_B")]
    ask = sys.stdin.buffer
    while head := ask.read(4):
        size = struct.unpack(">I", head)[0]
        if size > LIMIT:
            sys.exit("text too large")
        text = ask.read(size).decode("utf-8")
        reply.write(struct.pack(">dd", *(positive(p, text) for p in pairs)))


main()
