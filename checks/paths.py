"""Independent natural-language relation path tests."""

import random
import re

BRIEF = (
    "Track manager using cues manager,boss; Track city using cues city,town; "
    "Track editor using cues editor,copyeditor"
)
CUES = {
    "manager": ("manager", "boss"),
    "city": ("city", "town"),
    "editor": ("editor", "copyeditor"),
}


def walk(graph, subject, path):
    for field in path:
        subject = graph.get((subject, field))
        if subject is None:
            return "unknown"
    return subject


def cases():
    rng = random.Random(553199)
    used = set()

    def name():
        parts = (
            "vel",
            "zir",
            "qen",
            "mox",
            "dor",
            "nex",
            "kiv",
            "taz",
            "pra",
            "bex",
            "xel",
            "vun",
            "qir",
            "zun",
        )
        while True:
            word = "".join(rng.choices(parts, k=3)).capitalize()
            if word not in used:
                used.add(word)
                return word

    def render(graph):
        rows = [f"{s}'s {rng.choice(CUES[f])} is {v}." for (s, f), v in graph.items()]
        rng.shuffle(rows)
        return " ".join(rows)

    def chain(subject, path):
        graph = {}
        for field in path:
            value = name()
            graph[subject, field] = value
            subject = value
        return graph

    def possessive(subject, path):
        return subject + "".join("'s " + rng.choice(CUES[f]) for f in path)

    def of_phrase(subject, path):
        phrase = subject
        for field in path:
            phrase = f"the {rng.choice(CUES[field])} of {phrase}"
        return phrase

    for group in range(60):
        subject = name()
        path = [rng.choice(tuple(CUES)) for _ in range(1 + group % 4)]
        graph = chain(subject, path)
        answer = walk(graph, subject, path)
        base = render(graph)
        yield dict(
            group=group,
            case="possessive",
            prompt=base + f" What is {possessive(subject, path)}?",
            expected=answer,
        )
        yield dict(
            group=group,
            case="of",
            prompt=f"What is {of_phrase(subject, path)}? " + base,
            expected=answer,
        )

        # Correct the terminal edge, preserving every earlier link.
        prior = walk(graph, subject, path[:-1]) if len(path) > 1 else subject
        replacement = name()
        corrected = dict(graph)
        corrected[prior, path[-1]] = replacement
        cue = rng.choice(CUES[path[-1]])
        yield dict(
            group=group,
            case="correction",
            prompt=base + f" Correction: {prior}'s {cue} is {replacement}. "
            f"What is {possessive(subject, path)}?",
            expected=walk(corrected, subject, path),
        )

        missing = dict(graph)
        del missing[prior, path[-1]]
        yield dict(
            group=group,
            case="missing",
            prompt=render(missing) + " What is " + possessive(subject, path) + "?",
            expected=walk(missing, subject, path),
        )

        # Comparisons always use two explicit subjects and a two-hop path.
        left, right, m, n, city, different = [name() for _ in range(6)]
        comparison = {
            (left, "manager"): m,
            (right, "manager"): n,
            (m, "city"): city,
            (n, "city"): city,
        }
        mode = group % 3
        if mode == 1:
            comparison[n, "city"] = different
        elif mode == 2:
            del comparison[n, "city"]
        first, second = (left, right) if group % 2 else (right, left)
        lval = walk(comparison, first, ["manager", "city"])
        rval = walk(comparison, second, ["manager", "city"])
        result = (
            "unknown" if "unknown" in (lval, rval) else "yes" if lval == rval else "no"
        )
        yield dict(
            group=group,
            case="compare",
            prompt=render(comparison)
            + f" Do {first} and {second} have the same manager's city?",
            expected=result,
        )

        # Add an unrelated field for the same subject and query the path in
        # a different surface form.
        extra = dict(graph)
        extra_field = next(f for f in CUES if f != path[0])
        extra[subject, extra_field] = name()
        phrase = of_phrase(subject, path)
        yield dict(
            group=group,
            case="recorded",
            prompt=render(extra) + f" Which value is listed for {phrase}?",
            expected=walk(extra, subject, path),
        )


def validate():
    rows = list(cases())
    assert len(rows) == 360
    assert len({(r["group"], r["case"]) for r in rows}) == 360
    assert len({r["prompt"] for r in rows}) == 360
    assert rows == list(cases())
    assert all(re.fullmatch(r"[A-Z][a-z]+|unknown|yes|no", r["expected"]) for r in rows)
    assert (
        walk({("A", "manager"): "B", ("B", "city"): "C"}, "A", ["manager", "city"])
        == "C"
    )
    assert walk({("A", "manager"): "B"}, "A", ["manager", "city"]) == "unknown"
    assert {r["expected"] for r in rows if r["case"] == "compare"} == {
        "yes",
        "no",
        "unknown",
    }
    return len(rows)


if __name__ == "__main__":
    print(f"Validated {validate()} cases")
