"""Independent M3 residence challenge. Run directly for a structural check."""

import random
import re


def cases():
    rng = random.Random(830517)
    used = set()

    def word(prefix):
        while True:
            value = prefix + str(rng.randrange(100000, 1000000))
            if value not in used:
                used.add(value)
                return value

    for group in range(50):
        person, other = word("p"), word("p")
        city, changed, irrelevant = word("c"), word("c"), word("c")
        forms = (
            "{p} currently lives in {c}.",
            "{p}'s present home is in {c}.",
            "{p} resides in {c} at present.",
            "These days {p} calls {c} home.",
        )
        question = f" Where does {person} currently live?"
        for index, form in enumerate(forms):
            for edit, location in enumerate((city, changed)):
                statement = form.format(p=person, c=location)
                yield dict(
                    group=group,
                    case=f"paraphrase_{index}_{edit}",
                    prompt=statement + question,
                    expected=location.lower(),
                )

        # These utterances mention a city without asserting a current residence.
        distractors = (
            f"Does {person} live in {irrelevant}?",
            f"If {person} lived in {irrelevant}, travel would be easier.",
            f"{person} used to live in {irrelevant}.",
            f"{person} does not live in {irrelevant}.",
            f"Imagine {person} moving to {irrelevant}.",
            f"Someone asked whether {person} lives in {irrelevant}.",
            f"The rumor that {person} lives in {irrelevant} is unverified.",
            f"{other} currently lives in {irrelevant}.",
            f"{person} visited {irrelevant} last year.",
            f"{person} might move to {irrelevant} next year.",
        )
        assertion = rng.choice(forms).format(p=person, c=city)
        for distractor in distractors:
            yield dict(
                group=group,
                case="distractor",
                prompt=assertion + " " + distractor + question,
                expected=city.lower(),
            )


def validate():
    data = list(cases())
    assert len(data) == 900
    assert sum(row["case"] == "distractor" for row in data) == 500
    assert len({row["group"] for row in data}) == 50
    assert len({row["prompt"] for row in data}) == len(data)
    assert all(re.fullmatch(r"[a-z0-9]+|unknown", row["expected"]) for row in data)
    assert data == list(cases())
    return len(data)


if __name__ == "__main__":
    print(f"Validated {validate()} cases")
