"""Independent paired V6 residence holdout."""

import unicodedata

# Each pair changes one decisive span. Labels preserve the stated spelling.
PAIRS = [
    (
        "Ava: Where does Mara Bell live now? Ben: Mara Bell lives in {s}.",
        ("New York City", "Mexico City"),
        ("New York City", "Mexico City"),
    ),
    (
        "Leah: Theo Moss works in London. Omar: His home is in {s}. Leah: Where does Theo Moss live?",
        ("Cape Town", "Hong Kong"),
        ("Cape Town", "Hong Kong"),
    ),
    (
        "Nina: Is Ezra Lane still in Oslo? Vic: No, he now lives in {s}. Nina: Where does Ezra Lane live now?",
        ("San Diego", "New Orleans"),
        ("San Diego", "New Orleans"),
    ),
    (
        "Ada: Finn Reed used to live in Rome. Sol: Finn Reed {s} now. Ada: Where does Finn Reed live now?",
        ("lives in Buenos Aires", "lives in Kuala Lumpur"),
        ("Buenos Aires", "Kuala Lumpur"),
    ),
    (
        "Rae: Alma Rose is visiting Dublin. Kit: Her permanent home is in {s}. Rae: Where does Alma Rose live?",
        ("São Paulo", "Rio de Janeiro"),
        ("São Paulo", "Rio de Janeiro"),
    ),
    (
        "Hal: Where is Vera North based as a resident? Jo: Vera North moved from Madrid to {s} and lives there now.",
        ("San José", "Santa Fe"),
        ("San José", "Santa Fe"),
    ),
    (
        "Mia: Hugo West lives in Dublin. Paz: Correction, Hugo West lives in {s} now. Mia: Where does Hugo West live?",
        ("Québec City", "Mexico City"),
        ("Québec City", "Mexico City"),
    ),
    (
        "Eli: Where does Rosa Green live now? Liv: Not Bristol anymore. Rosa Green has settled in {s}.",
        ("Saint Louis", "Las Vegas"),
        ("Saint Louis", "Las Vegas"),
    ),
    (
        "Uma: Niko Blue, who goes by Nick, lives in {s}. Ray: where does nick blue live now?",
        ("New Delhi", "Cape Town"),
        ("New Delhi", "Cape Town"),
    ),
    (
        "Ida: Lena Park's old address was in Ghent. Max: She lives in {s} now. Ida: Where does Lena Park live?",
        ("Ho Chi Minh City", "Addis Ababa"),
        ("Ho Chi Minh City", "Addis Ababa"),
    ),
    (
        "Bea: Evan Shore left Paris. Ari: He now lives in {s}. Bea: Where does Evan Shore live now?",
        ("Montréal", "Québec City"),
        ("Montréal", "Québec City"),
    ),
    (
        "Zoe: Where does Kai Wood live now? Ira: Kai Wood moved to {s} in June and still lives there.",
        ("Las Palmas", "San José"),
        ("Las Palmas", "San José"),
    ),
    (
        "Pia: I heard Emma Lake lives in Oslo. Dan: That was a rumor. Emma Lake actually lives in {s}. Pia: Where does Emma Lake live?",
        ("Port of Spain", "Kuala Lumpur"),
        ("Port of Spain", "Kuala Lumpur"),
    ),
    (
        "Cal: Luca Hill plans to move to Dublin. Joy: His current home {s}. Cal: Where does Luca Hill live now?",
        ("is in New York City", "is in San Diego"),
        ("New York City", "San Diego"),
    ),
    (
        "Fay: Nia Lake lives in Helsinki. Bo: What about Leo Stone? Fay: Leo Stone lives in {s}. Bo: Where does Leo Stone live?",
        ("Ho Chi Minh City", "Hong Kong"),
        ("Ho Chi Minh City", "Hong Kong"),
    ),
    (
        "Ren: Tia Reed's home is in {s} now. Val: Wasn't she in Bergen before? Ren: Yes. Val: Where does Tia Reed live now?",
        ("Rio de Janeiro", "Buenos Aires"),
        ("Rio de Janeiro", "Buenos Aires"),
    ),
    (
        "May: Omar Vale lives in Athens, doesn't he? Lee: No, Omar Vale lives in {s}. May: Where does Omar Vale live now?",
        ("Cape Town", "New Orleans"),
        ("Cape Town", "New Orleans"),
    ),
    (
        "Gia: I wonder whether Ruth Moss lives in Lyon. Ned: Ruth Moss lives in {s}. Gia: Where does Ruth Moss live now?",
        ("Abu Dhabi", "New York City"),
        ("Abu Dhabi", "New York City"),
    ),
    (
        "Ash: Where does Mila Crane live now? Luz: Mila Crane's sister lives in Porto. Mila Crane {s}.",
        ("lives in Santa Fe", "lives in Las Vegas"),
        ("Santa Fe", "Las Vegas"),
    ),
    (
        "Ivy: Adil Vale's workplace is in San Francisco. Sam: He lives in {s}. Ivy: Where does Adil Vale live now?",
        ("San José", "San Diego"),
        ("San José", "San Diego"),
    ),
    (
        "Ada: Where does Milo Lake live now? Sol: Milo Lake lived in Paris years ago. He {s}.",
        ("now lives in New Orleans", "now lives in New York City"),
        ("New Orleans", "New York City"),
    ),
    (
        "Rae: Iris Lane and Theo Lane work in Lima. Kit: Iris Lane lives in {s}. Rae: Where does Iris Lane live now?",
        ("Port of Spain", "Mexico City"),
        ("Port of Spain", "Mexico City"),
    ),
    (
        "Hal: Vera Bell lives in Oslo. Jo: That entry is outdated. Vera Bell {s}. Hal: Where does Vera Bell live now?",
        ("lives in São Paulo", "lives in Montréal"),
        ("São Paulo", "Montréal"),
    ),
    (
        "Mia: Where does Hugo Reed live now? Paz: Hugo Reed, known as Hugh, lives in {s}.",
        ("New Delhi", "Cape Town"),
        ("New Delhi", "Cape Town"),
    ),
    (
        "Eli: Where does Rosa Moss live now? Liv: Rosa Moss used to live in Bristol. {s}",
        ("She now lives in New Orleans.", "I don't know where she lives now."),
        ("New Orleans", "unknown"),
    ),
]


def cases():
    for group, (template, variants, answers) in enumerate(PAIRS):
        for variant, (span, answer) in enumerate(zip(variants, answers)):
            yield dict(
                group=group,
                case=f"pair_{variant}",
                prompt=template.format(s=span),
                expected=answer,
            )


def validate():
    rows = list(cases())
    assert len(PAIRS) == 25 and len(rows) == 50
    assert len({r["prompt"] for r in rows}) == 50
    assert all(a != b for _, _, (a, b) in PAIRS)
    assert all(r["expected"] == "unknown" or r["expected"][0].isupper() for r in rows)
    assert any(
        unicodedata.normalize("NFD", r["expected"]) != r["expected"] for r in rows
    )
    return len(rows)


if __name__ == "__main__":
    print(f"Validated {validate()} cases")
