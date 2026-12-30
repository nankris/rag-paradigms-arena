"""Run alongside b1_multihop_120.jsonl. See README for the protocol."""

import argparse
import hashlib
import importlib.metadata
import itertools
import json
import os
import platform
import re
import string
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np
import regex
from rank_bm25 import BM25Okapi

HERE = Path(__file__).resolve()
DATA = HERE.with_name("b1_multihop_120.jsonl")
SHA = "8c0abd94e67f7f0d91f2c301ee5ee5a9b46ccd43b3b691e2251e9db9df579c57"
ARMS = ("dense", "hybrid", "tree", "grep", "graph")
BGE = "BAAI/bge-small-en-v1.5"
REVS = {
    BGE: "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
}
SEED = 317
DRAWS = 10000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset():
    if digest(DATA) != SHA:
        raise ValueError("Benchmark checksum mismatch")
    rows = list(map(json.loads, DATA.read_text(encoding="utf8").splitlines()))
    if len({r["id"] for r in rows}) != len(rows) or len(rows) != 120:
        raise ValueError("Invalid IDs")
    return rows


def documents(row):
    c = row["context"]
    return [
        {"id": i, "title": t, "sentences": s}
        for i, (t, s) in enumerate(zip(c["title"], c["sentences"], strict=True))
    ]


def passage(d):
    return d["title"] + "\n" + "".join(d["sentences"])


def words(s):
    return re.findall(r"\w+", s.casefold())


def normalize(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def score(pred, gold):
    a, b = map(normalize, (pred, gold))
    if a == b:
        return 1, 1.0
    if {a, b} & {"yes", "no", "noanswer"}:
        return 0, 0.0
    x, y = a.split(), b.split()
    return 0, 2 * sum((Counter(x) & Counter(y)).values()) / (len(x) + len(y))


class GPU:
    def __init__(self, name):
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            set_seed,
        )

        if not torch.cuda.is_available():
            raise RuntimeError("Select a CUDA runtime")
        set_seed(SEED)
        self.sync = torch.cuda.synchronize
        self.tok = AutoTokenizer.from_pretrained(name, revision=REVS[name])
        opts = {}
        if name.endswith("8B"):
            opts["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        self.model = AutoModelForCausalLM.from_pretrained(
            name,
            revision=REVS[name],
            torch_dtype=torch.float16,
            device_map={"": 0},
            **opts,
        ).eval()
        self.encoder = SentenceTransformer(BGE, revision=REVS[BGE], device="cuda")
        self.encoder.max_seq_length = 512
        self.encoder.eval()

    def embed(self, texts):
        batch = self.encoder.tokenize(texts)
        count = int(batch["attention_mask"].sum().item())
        return self.encoder.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        ), count

    def generate(self, prompt, limit):
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        x = self.tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
        n = x.input_ids.shape[1]
        if n + limit > self.model.config.max_position_embeddings:
            raise ValueError("Context overflow")
        import torch

        with torch.inference_mode():
            ids = self.model.generate(
                **x,
                do_sample=False,
                num_beams=1,
                max_new_tokens=limit,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.tok.eos_token_id,
            )[0, n:]
        return self.tok.decode(ids, skip_special_tokens=True).strip(), n, len(ids)


def ranked(scores):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def fusion(*lists):
    scores = [0.0] * len(lists[0])
    for order in lists:
        for rank, i in enumerate(order, 1):
            scores[i] += 1 / (60 + rank)
    return ranked(scores)


def parse(text):
    try:
        obj = json.loads(text[text.index("{") : text.rindex("}") + 1])
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    return {}


def select(obj, allowed, k):
    ids = obj.get("ids", [])
    if not isinstance(ids, list):
        return []
    return list(dict.fromkeys(i for i in ids if type(i) is int and i in allowed))[:k]


def tree_index(docs):
    # Root -> title -> two-sentence sections with extractive lead summaries.
    return {
        d["id"]: {
            "title": d["title"],
            "sections": [
                {"start": j, "summary": s.strip()[:180]}
                for j, s in enumerate(d["sentences"])
                if j % 2 == 0
            ],
        }
        for d in docs
    }


def navigate(tree, q, k, ask, trace):
    base = f'Question: {q}\nSelect evidence for both hops. Return only JSON {{"ids":[0,1]}} with ranked integer document IDs. '
    titles = {i: d["title"] for i, d in tree.items()}
    width = min(2 * k, len(tree))
    obj = parse(
        ask("titles", base + f"Choose {width} candidate titles. " + json.dumps(titles))
    )
    branches = select(obj, tree, width)
    trace["branches"] = branches
    if not branches:
        return []
    return select(
        parse(
            ask(
                "sections",
                base
                + f"Choose {k} documents using section summaries. "
                + json.dumps({i: tree[i] for i in branches}),
            )
        ),
        branches,
        k,
    )


def search(docs, cmd):
    term = cmd.get("pattern")
    if not isinstance(term, str) or not 0 < len(term) <= 100:
        return [], "bad pattern"
    try:
        rx = regex.compile(
            term if cmd.get("regex") is True else regex.escape(term), regex.I
        )
        hits = []
        for d in docs:
            body = passage(d)
            m = rx.search(body, timeout=0.025)
            if m:
                hits.append(
                    {
                        "id": d["id"],
                        "title": d["title"],
                        "snippet": body[max(0, m.start() - 55) : m.start() + 130],
                    }
                )
        return hits, None
    except (regex.error, TimeoutError, OverflowError):
        return [], "invalid or expensive regex"


def agent(docs, q, k, ask, trace):
    history = []
    read = []
    trace["tools"] = history
    for hop in range(3):
        state = (
            f"Question: {q}\nRound {hop + 1}/3. Previous tool results: "
            + json.dumps(history, ensure_ascii=False)
        )
        cmd = parse(
            ask(
                "grep",
                state
                + '\nCall grep for a distinctive name or bridge entity. Return only {"pattern":"keyword","regex":false}. For alternatives use regex true and |.',
            )
        )
        hits, error = search(docs, cmd)
        entry = {"grep": cmd, "hits": hits, "error": error, "read_doc": []}
        history.append(entry)
        if not hits:
            continue
        choice = parse(
            ask(
                "read_doc",
                state
                + "\nMatches: "
                + json.dumps(hits)
                + f'\nCall read_doc for up to {k - len(read)} new relevant matches. Return only {{"ids":[0]}} or {{"ids":[]}} if irrelevant.',
            )
        )
        allowed = {h["id"] for h in hits} - set(read)
        ids = select(choice, allowed, k - len(read))
        entry["read_doc"] = [{"id": i, "text": passage(docs[i])} for i in ids]
        read.extend(ids)
        if len(read) == k:
            break
    return read


ENTITY = re.compile(
    r"\b(?:[A-Z][\w’'-]*|\d{4})(?:\s+(?:(?:of|and|the|de)\s+)?[A-Z][\w’'-]*){0,5}"
)
STOP = {
    "the",
    "this",
    "that",
    "he",
    "she",
    "it",
    "his",
    "her",
    "they",
    "its",
    "in",
    "on",
    "at",
    "a",
    "an",
    "and",
    "for",
    "by",
    "of",
    "to",
    "from",
    "is",
    "was",
    "are",
    "were",
    "who",
    "what",
    "where",
    "when",
    "which",
    "how",
    "did",
    "does",
    "as",
    "with",
}


def entity(s):
    return " ".join(w for w in words(s) if w not in STOP)


def graph_index(docs):
    graph = nx.Graph()
    triples = []
    for d in docs:
        title = entity(d["title"]) or d["title"].casefold()
        root = ("doc", d["id"])
        graph.add_edge(root, title)
        for j, s in enumerate(d["sentences"]):
            prev = None
            for m in ENTITY.finditer(s):
                name = entity(m.group())
                if not name:
                    continue
                graph.add_edge(root, name)
                if name != title:
                    triples.append((title, "mentions", name, d["id"], j))
                    graph.add_edge(title, name)
                if prev:
                    left, end = prev
                    phrase = s[end : m.start()].strip(" ,.:;()")
                    if (
                        left != name
                        and 0 < len(phrase) <= 65
                        and re.search("[a-z]", phrase)
                    ):
                        triples.append((left, phrase, name, d["id"], j))
                        graph.add_edge(left, name)
                prev = name, m.end()
    # Preserve multiple predicates and sentence provenance on a shared edge.
    for left, predicate, right, doc_id, sent_id in triples:
        graph[left][right].setdefault("facts", []).append(
            (left, predicate, right, doc_id, sent_id)
        )
    return graph, triples


def expand(index, q, k, trace):
    g, triples = index
    query = set(entity(q).split())
    scores = Counter()
    seeds = {}
    for n in g:
        if not isinstance(n, str):
            continue
        tokens = set(n.split())
        common = len(tokens & query)
        if common:
            seeds[n] = common**2 / len(tokens)
    for seed, w in seeds.items():
        for node, dist in nx.single_source_shortest_path_length(
            g, seed, cutoff=2
        ).items():
            if isinstance(node, tuple):
                scores[node[1]] += w / (dist * g.degree(seed))
    trace.update(seeds=seeds, triples=triples, scores=dict(scores))
    return sorted(scores, key=lambda i: (-scores[i], i))[:k]


def evaluate(row, arm, k, backend):
    docs = documents(row)
    q = row["question"]
    trace = {"calls": []}

    def ask(stage, prompt):
        answer, p, c = backend.generate(prompt, 64 if stage == "answer" else 96)
        trace["calls"].append(
            {
                "stage": stage,
                "prompt": prompt,
                "response": answer,
                "prompt_tokens": p,
                "completion_tokens": c,
            }
        )
        return answer

    backend.sync()
    start = perf_counter()
    index_tokens = query_tokens = 0
    if arm in ("dense", "hybrid"):
        texts = [passage(d) for d in docs]
        matrix, index_tokens = backend.embed(texts)
        if arm == "hybrid":
            bm = BM25Okapi(list(map(words, texts)))
    elif arm == "tree":
        tree = tree_index(docs)
    elif arm == "graph":
        graph = graph_index(docs)
    elif arm != "grep":
        raise ValueError(arm)
    backend.sync()
    built = perf_counter()
    if arm in ("dense", "hybrid"):
        vec, query_tokens = backend.embed(
            ["Represent this sentence for searching relevant passages: " + q]
        )
        order = ranked(matrix @ vec[0])
        trace["dense"] = order
        if arm == "hybrid":
            trace["bm25"] = ranked(bm.get_scores(words(q)))
            order = fusion(order, trace["bm25"])
        ids = order[:k]
    elif arm == "tree":
        ids = navigate(tree, q, k, ask, trace)
    elif arm == "grep":
        ids = agent(docs, q, k, ask, trace)
    else:
        ids = expand(graph, q, k, trace)
    selected = [docs[i] for i in ids]
    backend.sync()
    retrieved = perf_counter()
    context = "\n\n".join(map(passage, selected))
    pred = ask(
        "answer",
        "Answer the question using the evidence. Output only the shortest exact answer span or yes/no. If insufficient output noanswer.\nEvidence:\n"
        + context
        + "\nQuestion: "
        + q,
    )
    backend.sync()
    end = perf_counter()
    facts = row["supporting_facts"]
    titles = {d["title"] for d in selected}
    covered = sum(t in titles for t in facts["title"])
    em, f1 = score(pred, row["answer"])
    calls = trace["calls"]
    return {
        "id": row["id"],
        "arm": arm,
        "k": k,
        "question": q,
        "gold": row["answer"],
        "prediction": pred,
        "retrieved_docs": selected,
        "supporting_facts": facts,
        "covered_facts": covered,
        "supporting_fact_recall_at_k": covered / len(facts["title"]),
        "em": em,
        "f1": f1,
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "index_build_tokens": index_tokens,
        "query_encoder_tokens": query_tokens,
        "index_build_s": 0.0 if arm == "grep" else built - start,
        "retrieval_s": retrieved - built,
        "answer_s": end - retrieved,
        "total_s": end - start,
        "trace": trace,
    }


METRICS = (
    "em",
    "f1",
    "supporting_fact_recall_at_k",
    "prompt_tokens",
    "completion_tokens",
    "index_build_tokens",
    "query_encoder_tokens",
    "index_build_s",
    "retrieval_s",
    "answer_s",
    "total_s",
)


def summarize(results, ids):
    n = len(ids)
    x = np.array(
        [[[results[i, a][m] for m in METRICS] for a in ARMS] for i in ids], dtype=float
    )
    weights = np.random.default_rng(SEED).multinomial(n, [1 / n] * n, size=DRAWS)
    boot = (weights @ x.reshape(n, -1) / n).reshape(DRAWS, len(ARMS), -1)
    means = x.mean(axis=0)

    def report(mean, draws):
        lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
        return {
            m: {"mean": float(v), "ci95": [float(l), float(h)]}
            for m, v, l, h in zip(METRICS, mean, lo, hi)
        }

    return {
        "n": n,
        "question_ids": ids,
        "draws": DRAWS,
        "seed": SEED,
        "arms": {a: report(means[i], boot[:, i]) for i, a in enumerate(ARMS)},
        "paired": {
            a + "-minus-" + b: report(means[i] - means[j], boot[:, i] - boot[:, j])
            for (i, a), (j, b) in itertools.combinations(enumerate(ARMS), 2)
        },
    }


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def run(rows, out, k, name, mock=False, quiet=False):
    out.mkdir(parents=True, exist_ok=True)
    packages = ["numpy", "networkx", "rank-bm25", "regex"]
    hardware = "mock"
    if not mock:
        import torch

        hardware = torch.cuda.get_device_name()
        packages += ["torch", "transformers", "accelerate", "sentence-transformers"]
        if name.endswith("8B"):
            packages.append("bitsandbytes")
    config = {
        "generator": name,
        "precision": "nf4" if name.endswith("8B") else "fp16",
        "mock": mock,
        "k": k,
        "source": digest(HERE),
        "dataset": SHA,
        "revisions": REVS,
        "seed": SEED,
        "gpu": hardware,
        "python": platform.python_version(),
        "packages": {p: importlib.metadata.version(p) for p in packages},
    }
    manifest = out / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError("Run configuration changed. Use a separate --out.")
    elif any(out.glob("*/*.json")):
        raise ValueError("Missing run manifest")
    else:
        save(manifest, config)
    run_id = digest(manifest)
    backend = None
    results = {}
    for j, row in enumerate(rows):
        i = row["id"]
        order = ARMS[j % 5 :] + ARMS[: j % 5]
        for arm in order:
            path = out / arm / (i + ".json")
            if path.exists():
                record = json.loads(path.read_text())
                if (record["id"], record["arm"], record["run_id"]) != (i, arm, run_id):
                    raise ValueError(f"Wrong checkpoint {path}")
            else:
                if backend is None:
                    backend = Mock() if mock else GPU(name)
                    if not mock:
                        backend.embed(["warmup"])
                        backend.generate("Say OK", 4)
                record = evaluate(row, arm, k, backend)
                record["run_id"] = run_id
                path.parent.mkdir(exist_ok=True)
                save(path, record)
            results[i, arm] = record
        if not quiet:
            print(f"{j + 1}/{len(rows)} {i} complete", flush=True)
    report = summarize(results, [r["id"] for r in rows])
    report.update(run_id=run_id, k=k, mock=mock)
    save(out / f"summary_{len(rows)}.json", report)
    return report


class Mock:
    def sync(self):
        pass

    def embed(self, texts):
        x = np.zeros((len(texts), 256))
        for row, text in zip(x, texts):
            for token in words(text):
                row[hashlib.sha256(token.encode()).digest()[0]] += 1
        return x / np.maximum(1, np.linalg.norm(x, axis=1, keepdims=True)), int(x.sum())

    def generate(self, prompt, limit):
        if prompt.startswith("Answer the question"):
            s = "yes"
        elif "Call grep" in prompt:
            s = '{"pattern":"the"}'
        elif "Call read_doc" in prompt:
            s = json.dumps({"ids": [prompt.count('"read_doc":')]})
        else:
            s = '{"ids":[0,1,2,3,4,5,6,7,8,9]}'
        return s, len(words(prompt)), len(words(s))


def self_test(rows):
    assert score("The U.S.", "us") == (1, 1.0)
    assert score("yes", "yes indeed") == (0, 0.0)
    assert score("blue blue", "blue red") == (0, 0.5)
    assert fusion([0, 1, 2], [1, 2, 0])[0] == 1
    assert select({"ids": [True, 2, 2, 5]}, [2], 3) == [2]
    assert not parse("invalid")
    assert search(documents(rows[0]), {"pattern": "[", "regex": True})[1]
    toy = [
        {"id": 0, "title": "Alpha", "sentences": ["Alpha founded Beta."]},
        {"id": 1, "title": "Beta", "sentences": ["Beta opened."]},
    ]
    g, t = graph_index(toy)
    assert ("alpha", "founded", "beta", 0, 0) in t and 1 in expand(
        (g, t), "Alpha", 2, {}
    )
    assert ("alpha", "founded", "beta", 0, 0) in g["alpha"]["beta"]["facts"]
    actions = iter(
        ['{"pattern":"Alpha"}', '{"ids":[0]}', '{"pattern":"Beta"}', '{"ids":[1]}']
    )

    def scripted(stage, prompt):
        if stage == "grep" and "Round 2" in prompt:
            assert "Alpha founded Beta." in prompt
        return next(actions)

    assert agent(toy, "Who?", 2, scripted, {}) == [0, 1]
    fixture = {
        (i, a): dict.fromkeys(METRICS, float(i) + (a == "dense"))
        for i in range(3)
        for a in ARMS
    }
    delta = summarize(fixture, range(3))["paired"]["dense-minus-graph"]["f1"]
    assert np.allclose(delta["ci95"], [1, 1])
    by_id = {r["id"]: r for r in rows}
    for row in rows:
        docs = {d["title"]: d["sentences"] for d in documents(row)}
        f = row["supporting_facts"]
        assert len(docs) == 10 and len(set(f["title"])) >= 2
        assert all(
            0 <= j < len(docs[t]) and docs[t][j].strip()
            for t, j in zip(f["title"], f["sent_id"], strict=True)
        )
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)

        def execute(sample, k=3):
            return run(sample, out, k, "mock", True, True)

        execute(rows[:6])
        first = out / "tree" / (rows[0]["id"] + ".json")
        saved = first.stat().st_mtime_ns
        (out / "grep" / first.name).unlink()
        report = execute(rows)
        assert first.stat().st_mtime_ns == saved
        assert len(report["paired"]) == 10 and report["draws"] == 10000
        assert report["paired"]["dense-minus-tree"]["em"]["ci95"] == [0, 0]
        assert len(list(out.glob("*/*.json"))) == 600
        counts = Counter()
        for p in out.glob("*/*.json"):
            r = json.loads(p.read_text())
            assert all(np.isfinite(r[m]) and r[m] >= 0 for m in METRICS)
            assert (
                len({d["id"] for d in r["retrieved_docs"]})
                == len(r["retrieved_docs"])
                <= 3
            )
            original = by_id[r["id"]]
            source = documents(original)
            assert all(d == source[d["id"]] for d in r["retrieved_docs"])
            gold = original["supporting_facts"]["title"]
            found = {d["title"] for d in r["retrieved_docs"]}
            assert r["supporting_fact_recall_at_k"] == sum(
                t in found for t in gold
            ) / len(gold)
            assert (r["index_build_tokens"] > 0) == (r["arm"] in ("dense", "hybrid"))
            calls = r["trace"]["calls"]
            assert calls[-1]["stage"] == "answer"
            assert r["prompt_tokens"] == sum(c["prompt_tokens"] for c in calls)
            if r["arm"] == "tree":
                assert len(calls) == 3
            if r["arm"] == "grep":
                assert len(r["trace"]["tools"]) <= 3
            counts[r["arm"]] += len(r["retrieved_docs"])
        assert all(counts[a] > 0 for a in ARMS)
        try:
            execute(rows, 2)
        except ValueError:
            pass
        else:
            raise AssertionError("mixed configurations")
    print(
        "PASS: 120 questions, 600 mock checkpoints, pilot/resume, 10 paired comparisons, 10000 draws"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--model", choices=["4b", "8b"], default="4b")
    parser.add_argument("--out", type=Path, default=Path("/content/b1_out"))
    parser.add_argument("--k", type=int, choices=range(1, 11), default=3)
    args = parser.parse_args()
    rows = dataset()
    if args.self_test:
        self_test(rows)
    else:
        name = "Qwen/Qwen3-" + args.model.upper()
        report = run(rows[:6] if args.pilot else rows, args.out, args.k, name)
        for arm, stats in report["arms"].items():
            print(arm, {m: stats[m] for m in METRICS[:3]})
