"""Independent transfer suites for user-declared fields."""

import re


def suites():
    # All identifiers are intentionally distinct from ordinary vocabulary.
    specs = (
        (
            "Mascot",
            ("mascot", "talisman", "emblem"),
            ("Velnor", "Zuqien", "Praxil"),
            ("Mirox", "Qivara", "Zeluno"),
        ),
        (
            "Editor",
            ("editor", "copyeditor", "redactor"),
            ("Nexora", "Kivren", "Tazuli"),
            ("Jovren", "Fizara", "Ruqelo"),
        ),
        (
            "Codename",
            ("codename", "alias", "callsign"),
            ("Dovrix", "Yazeno", "Bexari"),
            ("Wexon", "Sivara", "Oqreno"),
        ),
    )
    for name, cues, subjects, values in specs:
        a, b, c = subjects
        x, y, z = values
        u, v, w = cues
        brief = f"Track {name} using cues {u},{v},{w}"
        examples = []

        def add(prompt, expected):
            examples.append(dict(prompt=prompt, expected=expected))

        add(f"The {u} of {a} is {x}. What is the {u} of {a}?", x)
        add(f"{a} has {y} as its {v}. Which {v} belongs to {a}?", y)
        add(f"For {b}, the {w} is {z}. What is the {w} of {b}?", z)
        add(
            f"What is the {u} of {a}? {b} has {y} as its {u}. {a} has {x} as its {u}.",
            x,
        )
        add(
            f"{a}'s {u} was {x}. Correction: {a}'s {u} is now {z}. "
            f"What is the {u} of {a} now?",
            z,
        )
        add(f"{a}'s {v} is {x}. {b}'s {v} is {y}. Which {v} belongs to {b}?", y)
        add(
            f"{a}'s {u} is {x}. {b}'s {u} is {x}. Do {a} and {b} have the same {u}?",
            "yes",
        )
        add(
            f"{a}'s {u} is {x}. {b}'s {u} is {y}. Do {b} and {a} have the same {u}?",
            "no",
        )
        add(
            f"{a}'s {u} is {x}. {b}'s {u} is not known. "
            f"Do {a} and {b} have the same {u}?",
            "unknown",
        )
        add(
            f"{a}'s {u} is {x}. A rumor says {a}'s {u} is {y}, "
            f"but it is unverified. What is the {u} of {a}?",
            x,
        )
        add(
            f"{a}'s {u} is {x}. {b} might get {y} as its {u} next year. "
            f"What is the {u} of {b} now?",
            "unknown",
        )
        add(
            f"{a}'s {u} is {x}. {b}'s {u} is {y}. "
            f"Correction: {b}'s {u} is {x}. Do {a} and {b} have the same {u}?",
            "yes",
        )
        add(
            f"{a}'s {u} is {x}. {b}'s {u} is {x}. "
            f"Correction: {b}'s {u} is {y}. Do {a} and {b} have the same {u}?",
            "no",
        )
        add(
            f"Which {u} belongs to {c}? {a} has {x} as its {u}. "
            f"{b} has {z} as its {u}.",
            "unknown",
        )
        add(
            f"{a}'s {u} is {x}. Does {b}'s {u} equal {y}? What is the {u} of {b}?",
            "unknown",
        )
        add(
            f"{a}'s {u} is {x}. {b}'s {u} is {y}. "
            f"{c}'s {u} is {z}. Which {u} belongs to {a}?",
            x,
        )
        yield brief, examples


def validate():
    data = list(suites())
    assert len(data) == 3
    for brief, examples in data:
        assert re.fullmatch(r"Track [A-Za-z]+ using cues [a-z]+,[a-z]+,[a-z]+", brief)
        assert len(examples) == 16
        assert len({row["prompt"] for row in examples}) == len(examples)
        assert all(re.fullmatch(r"[A-Za-z0-9]+", row["expected"]) for row in examples)
        assert {"yes", "no", "unknown"} <= {row["expected"] for row in examples}
    assert data == list(suites())
    return sum(len(examples) for _, examples in data)


if __name__ == "__main__":
    print(f"Validated {validate()} cases")
