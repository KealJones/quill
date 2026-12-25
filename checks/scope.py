"""Independent scoped residence challenge. Do not expose prompts before freeze."""

import random


def resolve(events, target):
    """Reference semantics for explicitly marked current assertions only."""
    state = {}
    for kind, person, city in events:
        if kind in ("current", "correction"):
            state[person] = city
    return state.get(target, "unknown").lower()


def cases(seed=73612491, groups=50):
    rng = random.Random(seed)
    names = (
        "Amira",
        "Felix",
        "Leonie",
        "Mateo",
        "Nora",
        "Oskar",
        "Priya",
        "Rafael",
        "Sofia",
        "Tariq",
        "Uma",
        "Vera",
        "Willa",
        "Yusuf",
        "Zoe",
        "Iris",
    )
    cities = (
        "Aarhus",
        "Bergen",
        "Dublin",
        "Edinburgh",
        "Florence",
        "Ghent",
        "Helsinki",
        "Innsbruck",
        "Kyoto",
        "Lisbon",
        "Lyon",
        "Oslo",
        "Porto",
        "Riga",
        "Tallinn",
        "Turin",
        "Utrecht",
        "Vienna",
    )
    for group in range(groups):
        p, q, r = rng.sample(names, 3)
        a, b, c, d = rng.sample(cities, 4)
        question = f" Where does {p} live now?"
        opening = f"{p} currently lives in {a}."
        # Each tuple carries rendered language and explicit reference events.
        scenarios = [
            (
                "pronoun",
                f"{opening} {p} is a librarian. They live in {b} now, having moved from {a}.",
                [("current", p, a), ("correction", p, b)],
            ),
            (
                "past",
                f"{opening} Before that, {p} lived in {b}.",
                [("current", p, a), ("past", p, b)],
            ),
            (
                "negation",
                f"{opening} {p} does not currently live in {b}.",
                [("current", p, a), ("negated", p, b)],
            ),
            (
                "correction",
                f"{opening} Correction: {p} now lives in {b}, not {a}.",
                [("current", p, a), ("correction", p, b)],
            ),
            (
                "other_person",
                f"{opening} {q} lives in {b}. {r} lives in {c}.",
                [("current", p, a), ("current", q, b), ("current", r, c)],
            ),
            (
                "attribution",
                f"{opening} {q} claims that {p} lives in {b}, but this claim is unverified.",
                [("current", p, a), ("reported", p, b)],
            ),
            (
                "question",
                f"{opening} {q} asks, 'Does {p} live in {b}?'",
                [("current", p, a), ("question", p, b)],
            ),
            (
                "future",
                f"{opening} {p} plans to move to {b} next year.",
                [("current", p, a), ("future", p, b)],
            ),
            (
                "hypothetical",
                f"{opening} If {p} lived in {b}, the commute would be shorter.",
                [("current", p, a), ("hypothetical", p, b)],
            ),
            (
                "unknown",
                f"{p} used to live in {a}. {p} might move to {b} next year.",
                [("past", p, a), ("future", p, b)],
            ),
            (
                "unknown_report",
                f"{q} says that {p} lives in {c}, but nobody has verified it.",
                [("reported", p, c)],
            ),
            (
                "late_correction",
                f"{opening} {q} lives in {c}. Correction: {p} now lives in {d}.",
                [("current", p, a), ("current", q, c), ("correction", p, d)],
            ),
        ]
        for kind, prompt, events in scenarios:
            yield dict(
                group=group,
                case=kind,
                prompt=prompt + question,
                expected=resolve(events, p),
            )


def validate():
    data = list(cases())
    assert len(data) == 600
    assert len({(row["group"], row["case"]) for row in data}) == len(data)
    assert sum(row["expected"] == "unknown" for row in data) == 100
    assert data == list(cases())
    assert data != list(cases(seed=42))
    # Check resolver against independent hand-specified semantic examples.
    assert resolve([("current", "A", "X"), ("negated", "A", "Y")], "A") == "x"
    assert resolve([("current", "A", "X"), ("correction", "A", "Y")], "A") == "y"
    assert resolve([("reported", "A", "X"), ("current", "B", "Y")], "A") == "unknown"
    return len(data)


if __name__ == "__main__":
    print(f"Validated {validate()} cases")
