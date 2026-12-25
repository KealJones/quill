"""Independent M4 transfer cases for same-city residence comparisons."""

import random


def compare(residences, a, b):
    if a not in residences or b not in residences:
        return "unknown"
    return "yes" if residences[a] == residences[b] else "no"


def cases():
    rng = random.Random(412885)
    people = (
        "Amira",
        "Basil",
        "Clara",
        "Daria",
        "Elias",
        "Freya",
        "Gareth",
        "Hana",
        "Inez",
        "Jonas",
        "Keira",
        "Lena",
        "Marek",
        "Nora",
        "Oskar",
        "Priya",
        "Rafael",
        "Sofia",
    )
    cities = (
        "Aarhus",
        "Bergen",
        "Dublin",
        "Florence",
        "Ghent",
        "Helsinki",
        "Kyoto",
        "Lisbon",
        "Lyon",
        "Oslo",
        "Porto",
        "Riga",
        "Tallinn",
        "Turin",
        "Vienna",
    )
    for group in range(25):
        a, b, c = rng.sample(people, 3)
        x, y, z = rng.sample(cities, 3)
        if group % 2:
            first, second = b, a
        else:
            first, second = a, b
        question = f" Do {first} and {second} live in the same city now?"
        if group % 3 == 0:
            question = (
                f" Are {first} and {second} currently residents of the same city?"
            )
        elif group % 3 == 1:
            question = f" Is {first}'s current city the same as {second}'s?"
        for kind in ("yes", "no", "unknown"):
            city_b = x if kind == "yes" else y
            if group % 5 == 0:
                start = f"Ava: {a} lives in {x}. Ben: {c} lives in {z}."
                end = (
                    f" Ava: {b} lives in {city_b} now."
                    if kind != "unknown"
                    else f" Ava: {b} used to live in {x}. I don't know where {b} lives now."
                )
            elif group % 5 == 1:
                start = f"Lea: {a}'s home is in {x}. Omar: I heard {c} lives in {z}."
                end = (
                    f" Lea: {b}'s current home is in {city_b}."
                    if kind != "unknown"
                    else f" Lea: There is a rumor that {b} lives in {x}, but it is unconfirmed."
                )
            elif group % 5 == 2:
                start = f"Rae: {b} lives in {z}. Kit: Correction, {b} does not live in {z} anymore."
                end = (
                    f" Kit: {b} now lives in {city_b}. {a} lives in {x}."
                    if kind != "unknown"
                    else f" Kit: I don't know where {b} lives now. {a} lives in {x}."
                )
            elif group % 5 == 3:
                start = f"Hal: Does {b} live in {x}? Jo: {a} currently lives in {x}."
                end = (
                    f" Jo: {b} lives in {city_b} now."
                    if kind != "unknown"
                    else f" Jo: I can't confirm {b}'s current city."
                )
            else:
                start = f"Mia: {a} moved from {z} to {x} and still lives there."
                end = (
                    f" Paz: {b} makes a home in {city_b} now."
                    if kind != "unknown"
                    else f" Paz: {b} plans to move to {x} next year. Their present city is unknown."
                )
            known = {a: x}
            if kind != "unknown":
                known[b] = city_b
            expected = compare(known, first, second)
            assert expected == kind
            yield dict(
                group=group, case=kind, prompt=start + end + question, expected=expected
            )


def validate():
    rows = list(cases())
    assert len(rows) == 75
    assert len({r["prompt"] for r in rows}) == 75
    for group in range(25):
        triple = [r for r in rows if r["group"] == group]
        assert {r["expected"] for r in triple} == {"yes", "no", "unknown"}
    assert compare({"A": "X", "B": "X"}, "A", "B") == "yes"
    assert compare({"A": "X", "B": "Y"}, "A", "B") == "no"
    assert compare({"A": "X"}, "A", "B") == "unknown"
    return len(rows)


if __name__ == "__main__":
    print(f"Validated {validate()} cases")
