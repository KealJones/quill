"""Independent mixed-field transfer cases."""

import random
import re

BRIEF = (
    "Track mascot using cues mascot,talisman,emblem; "
    "Track editor using cues editor,copyeditor,redactor; "
    "Track codename using cues codename,alias,callsign"
)
FIELDS = (
    ("mascot", "talisman", "emblem"),
    ("editor", "copyeditor", "redactor"),
    ("codename", "alias", "callsign"),
)


def cases():
    rng = random.Random(937102)
    used = set()

    def fresh():
        syllables = (
            "vel",
            "zun",
            "qir",
            "nex",
            "pra",
            "dor",
            "xel",
            "vix",
            "zir",
            "kiv",
            "taz",
            "qen",
            "mox",
            "bex",
        )
        while True:
            name = "".join(rng.choices(syllables, k=3)).capitalize()
            if name not in used:
                used.add(name)
                return name

    for group in range(25):
        a, b, absent = fresh(), fresh(), fresh()
        values = [fresh() for _ in range(6)]
        # Some values deliberately recur across fields.
        if group % 2 == 0:
            values[2] = values[0]
        target_field = group % 3
        other_field = (target_field + 1 + (group // 3) % 2) % 3
        cues = [rng.choice(field) for field in FIELDS]
        t, o = cues[target_field], cues[other_field]
        if group % 4 == 0:
            values[target_field + 3] = values[target_field]
        target_value = values[target_field]
        other_value = values[other_field]
        lines = [f"{a}'s {cues[i]} is {values[i]}." for i in range(3)]
        lines += [f"{b}'s {cues[i]} is {values[i + 3]}." for i in range(3)]
        rng.shuffle(lines)
        base = " ".join(lines)
        query = f" What is {a}'s {t}?"
        yield dict(
            group=group, case="select", prompt=base + query, expected=target_value
        )
        replacement = fresh()
        yield dict(
            group=group,
            case="wrong_field_correction",
            prompt=base + f" Correction: {a}'s {o} is {replacement}." + query,
            expected=target_value,
        )
        yield dict(
            group=group,
            case="right_field_correction",
            prompt=base + f" Correction: {a}'s {t} is {replacement}." + query,
            expected=replacement,
        )
        yield dict(
            group=group,
            case="other_subject_correction",
            prompt=base + f" Correction: {b}'s {t} is {replacement}." + query,
            expected=target_value,
        )
        yield dict(
            group=group,
            case="missing_subject",
            prompt=base + f" What is {absent}'s {t}?",
            expected="unknown",
        )
        # No target-field assertion for a, although other fields are present.
        incomplete = " ".join(
            line for line in lines if not line.startswith(f"{a}'s {t} ")
        )
        yield dict(
            group=group,
            case="missing_field",
            prompt=incomplete + query,
            expected="unknown",
        )
        yield dict(
            group=group,
            case="comparison",
            prompt=base + f" Do {a} and {b} have the same {t}?",
            expected="yes" if target_value == values[target_field + 3] else "no",
        )
        yield dict(
            group=group,
            case="novel",
            prompt=f"In the records, {t} for {a} reads {target_value}. "
            f"For {a}, {o} reads {other_value}. "
            f"What {t} is recorded for {a}?",
            expected=target_value,
        )


def validate():
    rows = list(cases())
    assert len(rows) == 200
    assert len({(r["group"], r["case"]) for r in rows}) == 200
    assert len({r["prompt"] for r in rows}) == 200
    assert all(re.fullmatch(r"[A-Z][a-z]+|yes|no|unknown", r["expected"]) for r in rows)
    assert rows == list(cases())
    return len(rows)


if __name__ == "__main__":
    print(f"Validated {validate()} cases")
