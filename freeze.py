"""Rebuild the exact benchmark from a pinned public validation shard."""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

REV = "1908d6afbbead072334abe2965f91bd2709910ab"
URL = f"https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/{REV}/distractor/validation-00000-of-00001.parquet"
SHA = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
TARGET = Path(__file__).with_name("b1_multihop_120.jsonl")


def eligible(row):
    ctx, facts = row["context"], row["supporting_facts"]
    docs = dict(zip(ctx["title"], ctx["sentences"], strict=True))
    refs = list(zip(facts["title"], facts["sent_id"], strict=True))
    return (
        len(docs) == len(ctx["title"]) == 10
        and all(docs.values())
        and len(set(facts["title"])) >= 2
        and len(set(refs)) == len(refs)
        and all(
            t in docs and 0 <= i < len(docs[t]) and docs[t][i].strip() for t, i in refs
        )
    )


if __name__ == "__main__":
    data = (
        Path(sys.argv[1]).read_bytes()
        if len(sys.argv) > 1
        else urllib.request.urlopen(URL, timeout=120).read()
    )
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Source checksum mismatch")
    rows = pq.read_table(pa.BufferReader(data)).to_pylist()
    pool = sorted(
        filter(eligible, rows),
        key=lambda r: hashlib.sha256(("b1-v1/" + r["id"]).encode()).digest(),
    )
    sample = pool[:120]
    assert len({r["id"] for r in sample}) == 120
    payload = "".join(
        json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in sample
    ).encode()
    print(
        len(rows),
        len(pool),
        sum(r["type"] == "bridge" for r in sample),
        hashlib.sha256(payload).hexdigest(),
    )
    if TARGET.exists() and TARGET.read_bytes() != payload:
        raise ValueError("Existing freeze differs")
    TARGET.write_bytes(payload)
