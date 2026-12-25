"""Goal compiler for bounded factual relations per checkpoint, with byte-token outputs."""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import torch as t

from . import adapter, realize
from . import network as d


def single(brief):
    s = brief.casefold().strip().rstrip(".")
    m = re.fullmatch(
        r"track ([a-z0-9]+) using cues ([a-z0-9]+(?:\s*,\s*[a-z0-9]+)*)", s
    )
    if m:
        field = m[1]
        cues = sorted(set([field] + re.split(r"\s*,\s*", m[2])))
        if len(cues) > 64:
            raise ValueError("At most 64 cues")
        if set(cues) & set(
            "not no never if whether might where what which same different".split()
        ):
            raise ValueError("A cue conflicts with an operator")
        return dict(field=field, cues=cues, kind="custom")
    if s in [
        "residence",
        "track residence",
        "track where people live",
        "compare where people live",
        "answer questions about where people live",
    ]:
        return dict(field="residence", kind="home", cues=[])
    raise ValueError(
        'Unsupported brief. Try "Track where people live" or "Track mascot using cues mascot,represents".'
    )


def plan(brief):
    items = [single(p) for p in brief.split(";")]
    if len(items) == 1 and items[0]["kind"] == "home":
        return items[0]
    if len(items) > 16 or any(i["kind"] != "custom" for i in items):
        raise ValueError("Use residence alone or 1-16 explicit fields.")
    flat = [w for item in items for w in item["cues"]]
    if len(set(flat)) != len(flat):
        raise ValueError("A cue belongs to multiple fields")
    return dict(kind="custom", fields=items, cues=flat)


def make_graph(spec):
    words = sorted(set(d.vocab()[1:]) | set(spec["cues"]))
    words = ["<other>"] + words
    graph = d.Graph(words)
    if spec["kind"] == "custom":
        graph.depth = 4
        graph.fields = t.zeros(len(words) + 128, len(spec["fields"]))
        for j, item in enumerate(spec["fields"]):
            for word in item["cues"]:
                graph.fields[words.index(word), j] = 1
        # Remove generic write signals, then give only declared relation
        # words the positive channel. Leave question and veto masks intact.
        for tag in ["residence", "relocation", "rel", "leave", "fix"]:
            graph.embedding[:, d.TAGS.index(tag)] = 0
        for word in spec["cues"]:
            row = graph.embedding[words.index(word)]
            row[d.TAGS.index("residence")] = 1
            for tag in ["work", "visiting", "report", "old", "uncertain"]:
                row[d.TAGS.index(tag)] = 0
    return graph, words


inputs = adapter.encode


class ByteOutput(t.nn.Module):
    def __init__(self, graph, spec):
        super().__init__()
        self.graph = graph
        home = spec["kind"] == "home"
        labels = ["residence"] if home else [i["field"] for i in spec["fields"]]
        constants = t.full((3 + len(labels), 129), 256, dtype=t.long)
        for i, text in enumerate(["unknown", "yes", "no"] + labels):
            b = text.encode("utf8")
            if len(b) > 128:
                raise ValueError("Field name too long")
            constants[i, : len(b)] = t.tensor(list(b))
        self.register_buffer("constants", constants)
        # Rows 0-3 are the queried subjects and their terminal values.
        # Rows 4 onward are subject/field/value groups selected by the graph.
        patterns = [
            ["I could not establish an answer from the supplied facts."],
            ["Yes. ", 0, " and ", 1, " both resolve to ", 2, "."],
            ["No. ", 0, " resolves to ", 2, " and ", 1, " resolves to ", 3, "."],
        ]
        line = []
        for j in range(graph.depth):
            if home:
                line = [4, " lives in ", 6, "."]
            else:
                line = (
                    line
                    + ([" "] if line else [])
                    + [4 + 3 * j, "’s ", 5 + 3 * j, " is ", 6 + 3 * j, "."]
                )
            patterns.append(line)
        self.realize = realize.create(patterns, max_bytes=1800)

    def forward(self, ids, bank):
        answer, path, meta = self.graph(ids)
        memory = t.cat([self.constants[:1], bank[1:], self.constants[1:]], dim=0)
        out = memory.index_select(0, answer.reshape(1))[0]
        route = t.stack([path[:, 0], path[:, 1] + 131, path[:, 2]], 1).reshape(-1)
        slots = memory.index_select(0, t.cat([meta[:4], route]))
        index = t.where(
            answer == 0,
            0,
            t.where(
                answer == 129,
                1,
                t.where(answer == 130, 2, 2 + meta[4].clamp(1, self.graph.depth)),
            ),
        )
        response = self.realize(index, slots)
        return out, response, path


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build(brief, dest):
    start = time.perf_counter()
    spec = plan(brief)
    dest = Path(dest)
    graph, words = make_graph(spec)
    graph = ByteOutput(graph, spec).eval()
    sample = inputs("Ada lives in Lima. Where does Ada live?", words)
    compiled = t.jit.trace(graph, sample)
    dest.mkdir(exist_ok=False, parents=True)
    compiled.save(str(dest / "model.pt"))
    (dest / "vocab.json").write_text(json.dumps(words))
    m = dict(
        brief=brief,
        spec=spec,
        engine="Quill tensor graph V6",
        max_tokens=512,
        max_slots=128,
        buffer_scalars=sum(b.numel() for b in graph.buffers()),
        bytes=(dest / "model.pt").stat().st_size,
        sha256={k: digest(dest / k) for k in ["model.pt", "vocab.json"]},
        build_ms=round(1000 * (time.perf_counter() - start), 3),
    )
    (dest / "manifest.json").write_text(json.dumps(m, indent=2))
    return m


class Runner:
    def __init__(self, dest):
        p = Path(dest)
        self.manifest = json.loads((p / "manifest.json").read_text())
        for k, v in self.manifest["sha256"].items():
            if digest(p / k) != v:
                raise ValueError("Build hash mismatch")
        self.model = t.jit.load(str(p / "model.pt"), map_location="cpu").eval()
        self.words = json.loads((p / "vocab.json").read_text())

    def __call__(self, text, explain=False):
        out, spoken, path = self.model(*inputs(text, self.words))
        a = (spoken if explain else out).tolist()
        return bytes(a[: a.index(256)]).decode("utf8")


def main():
    t.set_num_threads(1)
    p = argparse.ArgumentParser()
    cmd = p.add_subparsers(required=True, dest="action")
    for name in ["build", "ask"]:
        a = cmd.add_parser(name)
        a.add_argument("folder")
        a.add_argument("text")
        if name == "ask":
            a.add_argument("--explain", action="store_true")
    a = p.parse_args()
    if a.action == "build":
        print(json.dumps(build(a.text, a.folder), indent=2))
    else:
        print(Runner(a.folder)(a.text, a.explain))
