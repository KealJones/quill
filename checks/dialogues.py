"""Hand-designed paired residence dialogues. Keep private until model freeze."""

import re

# Each row contains a dialogue and its two minimally different slot values.
# The answer slot is a city in each variant. Some variants change the subject
# or a correction marker instead, with labels supplied independently.
ROWS = [
    (
        "Ava: Where does Milo live now? Ben: Milo lives in {slot}.",
        ("Riga", "Oslo"),
        ("riga", "oslo"),
    ),
    (
        "Leah: Iris has moved to {slot}. Omar: Where is Iris living now?",
        ("Turin", "Lyon"),
        ("turin", "lyon"),
    ),
    (
        "Nina: Ezra used to live in Porto. Vic: He lives in {slot} now. Nina: Where does Ezra live now?",
        ("Lima", "Ghent"),
        ("lima", "ghent"),
    ),
    (
        "Ada: Did Finn stay in Bergen? Sol: No, he lives in {slot} now. Ada: Where does Finn live?",
        ("Kyoto", "Dublin"),
        ("kyoto", "dublin"),
    ),
    (
        "Rae: Alma lives in Oslo. Kit: Correction, Alma lives in {slot}. Rae: Where does Alma live now?",
        ("Paris", "Riga"),
        ("paris", "riga"),
    ),
    (
        "Hal: Where is Vera based now? Jo: Vera calls {slot} home these days.",
        ("Lima", "Porto"),
        ("lima", "porto"),
    ),
    (
        "Mia: Hugo is in the directory. Paz: His current city of residence is {slot}. Mia: Where does Hugo live now?",
        ("Perth", "Ghent"),
        ("perth", "ghent"),
    ),
    (
        "Eli: Where does Rosa live now? Liv: Not Bristol anymore. She lives in {slot}.",
        ("Nantes", "Turin"),
        ("nantes", "turin"),
    ),
    (
        "Uma: Noor lives in {slot} now. Ray: So where is Noor's home today?",
        ("Oslo", "Riga"),
        ("oslo", "riga"),
    ),
    (
        "Ida: Lena lives in Ghent. Max: That was her old address. Lena lives in {slot}. Ida: Where does Lena live now?",
        ("Porto", "Lyon"),
        ("porto", "lyon"),
    ),
    (
        "Bea: Evan left Riga. Ari: Yes, he moved to {slot} and lives there now. Bea: Where does Evan live?",
        ("Lyon", "Oslo"),
        ("lyon", "oslo"),
    ),
    (
        "Zoe: Where does Kai live now? Ira: He moved from Milan to {slot} and still lives there.",
        ("Kyoto", "Riga"),
        ("kyoto", "riga"),
    ),
    (
        "Pia: I heard Emma lives in Oslo. Dan: No, Emma actually lives in {slot}. Pia: Where does Emma live now?",
        ("Turin", "Bergen"),
        ("turin", "bergen"),
    ),
    (
        "Cal: Luca lives in {slot}. Joy: Is that his current home? Cal: Yes. Joy: Where does Luca live now?",
        ("Dublin", "Prague"),
        ("dublin", "prague"),
    ),
    (
        "Fay: Nia lives in Helsinki. Bo: What about Leo? Fay: Leo lives in {slot}. Bo: Where does Leo live now?",
        ("Prague", "Vienna"),
        ("prague", "vienna"),
    ),
    (
        "Ren: Tia's home is in {slot} now. Val: Wasn't she in Bergen before? Ren: Yes. Val: Where does Tia live now?",
        ("Lisbon", "Oslo"),
        ("lisbon", "oslo"),
    ),
    (
        "May: Omar lives in Athens, doesn't he? Lee: No, Omar lives in {slot}. May: Where does Omar live now?",
        ("Vienna", "Riga"),
        ("vienna", "riga"),
    ),
    (
        "Gia: I wonder whether Ruth lives in Lyon. Ned: Ruth lives in {slot}. Gia: Where does Ruth live now?",
        ("Oslo", "Porto"),
        ("oslo", "porto"),
    ),
    (
        "Ash: Where does Mila live now? Luz: Mila's sister lives in Porto. Mila herself lives in {slot}.",
        ("Rome", "Lima"),
        ("rome", "lima"),
    ),
    (
        "Ivy: I gave you the wrong city for Adil. He lives in {slot}, not Dublin. Sam: Where does Adil live now?",
        ("Ghent", "Lyon"),
        ("ghent", "lyon"),
    ),
    (
        "Ada: Where does {slot} live now? Sol: Milo lives in Riga; Finn lives in Oslo.",
        ("Milo", "Finn"),
        ("riga", "oslo"),
    ),
    (
        "Rae: Iris and Theo both used to live in Lima. Kit: Iris lives in Porto now. Theo lives in Turin now. Rae: Where does {slot} live?",
        ("Iris", "Theo"),
        ("porto", "turin"),
    ),
    (
        "Hal: Vera lives in Oslo. Jo: That was incorrect. {slot} Hal: Where does Vera live now?",
        ("Vera lives in Riga.", "Vera lives in Lyon."),
        ("riga", "lyon"),
    ),
    (
        "Mia: Where does Hugo live now? Paz: Hugo lives in {slot} now. He lived in Bergen years ago.",
        ("Oslo", "Lima"),
        ("oslo", "lima"),
    ),
    (
        "Eli: Where does Rosa live now? Liv: Rosa used to live in Bristol. {slot}",
        ("She lives in Nantes now.", "I don't know where she lives now."),
        ("nantes", "unknown"),
    ),
    (
        "Uma: Is Noor living in Oslo? Ray: {slot} Uma: Where does Noor live now?",
        (
            "Yes, Noor lives in Oslo.",
            "No, Noor does not live in Oslo. I don't know her current city.",
        ),
        ("oslo", "unknown"),
    ),
    (
        "Ida: Lena lives in Ghent, I think. Max: {slot} Ida: Where does Lena live now?",
        (
            "That's right. Her current home is in Ghent.",
            "I don't know her current home. Ghent was her old address.",
        ),
        ("ghent", "unknown"),
    ),
    (
        "Bea: Evan is moving to Riga next year. Ari: {slot} Bea: Where does Evan live now?",
        (
            "He currently lives in Lyon.",
            "I have no information about his current home.",
        ),
        ("lyon", "unknown"),
    ),
    (
        "Zoe: Kai lives in Milan. Ira: Correction, Kai now lives in Kyoto. Zoe: Where does {slot} live now? Ira: Leo lives in Turin.",
        ("Kai", "Leo"),
        ("kyoto", "turin"),
    ),
    (
        "Pia: Where does Emma live now? Dan: Emma lives in {slot}. Pia: And Luca? Dan: Luca lives in Dublin.",
        ("Oslo", "Turin"),
        ("oslo", "turin"),
    ),
]


def cases():
    for group, (template, slots, answers) in enumerate(ROWS):
        for variant, (slot, answer) in enumerate(zip(slots, answers)):
            yield dict(
                group=group,
                case=f"dialogue_{variant}",
                prompt=template.format(slot=slot),
                expected=answer,
            )


def validate():
    rows = list(cases())
    assert len(ROWS) == 30 and len(rows) == 60
    assert len({r["prompt"] for r in rows}) == 60
    assert all(re.fullmatch(r"[a-z]+", r["expected"]) for r in rows)
    assert sum(r["expected"] == "unknown" for r in rows) == 4
    assert sum(answers[0] != answers[1] for _, _, answers in ROWS) == 30
    return len(rows)


if __name__ == "__main__":
    print(f"Validated {validate()} cases")
