"""Independent M3 challenge. Keep generated prompts private until model freeze."""

import random


def cases(seed=92741683, groups=50):
    rng = random.Random(seed)
    people = (
        "Mara",
        "Elias",
        "Nina",
        "Jonas",
        "Leona",
        "Arun",
        "Tessa",
        "Iris",
        "Dario",
        "Freya",
        "Owen",
        "Sana",
        "Rafael",
        "Mina",
        "Felix",
        "Alma",
        "Noel",
        "Priya",
        "Emil",
        "Clara",
    )
    cities = (
        "Bergen",
        "Lisbon",
        "Ghent",
        "Kyoto",
        "Turin",
        "Lyon",
        "Tallinn",
        "Seville",
        "Dublin",
        "Oslo",
        "Lima",
        "Riga",
        "Prague",
        "Bristol",
        "Zurich",
        "Florence",
        "Helsinki",
        "Porto",
        "Nantes",
        "Perth",
    )
    for group in range(groups):
        person, other = rng.sample(people, 2)
        city, new_city, decoy = rng.sample(cities, 3)
        question = f" Where does {person} live now?"
        forms = (
            "{p} currently lives in {c}.",
            "{p}'s home is now in {c}.",
            "{p} presently resides in {c}.",
            "These days {p} calls {c} home.",
        )
        for i, form in enumerate(forms):
            yield dict(
                group=group,
                case=f"paraphrase_{i}",
                prompt=form.format(p=person, c=city) + question,
                expected=city.lower(),
            )
        yield dict(
            group=group,
            case="location_change",
            prompt=forms[0].format(p=person, c=new_city) + question,
            expected=new_city.lower(),
        )
        assertion = forms[0].format(p=person, c=city)
        baseline = assertion + question
        distractions = (
            f"Does {person} live in {decoy}?",
            f"If {person} lived in {decoy}, the commute would be shorter.",
            f"{person} lived in {decoy} years ago.",
            f"{person} does not live in {decoy}.",
            f"Imagine {person} moving to {decoy}.",
            f"Someone asked whether {person} lives in {decoy}.",
            f"The rumor that {person} lives in {decoy} is unverified.",
            f"{other} currently lives in {decoy}.",
            f"{person} visited {decoy} last summer.",
            f"{person} might move to {decoy} next year.",
        )
        for distractor in distractions:
            yield dict(
                group=group,
                case="distractor",
                prompt=assertion + " " + distractor + question,
                baseline=baseline,
                expected=city.lower(),
            )


def validate():
    data = list(cases())
    assert len(data) == 750
    assert sum(row["case"] == "distractor" for row in data) == 500
    assert len({row["group"] for row in data}) == 50
    assert all(row["expected"].isalpha() and row["expected"].islower() for row in data)
    assert all("baseline" in row for row in data if row["case"] == "distractor")
    assert data == list(cases())
    assert data != list(cases(seed=11))
    return len(data)


if __name__ == "__main__":
    print(f"Validated {validate()} cases")
