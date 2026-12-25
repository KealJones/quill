"""Fresh independent residence audit. Expected strings preserve source spelling."""

ITEMS = [
    (
        "Residence record for Ada Vale: New York. Where does Ada Vale reside?",
        "New York",
    ),
    (
        "Dr. Lena Reed has her permanent residence in St. Louis. Where is Dr. Lena Reed based?",
        "St. Louis",
    ),
    (
        "Question for the register: Where does Amir Shah live? Entry: Montréal is home to Amir Shah.",
        "Montréal",
    ),
    (
        "Ms. Nora Kent maintains her home in Washington, D.C. Where does Ms. Nora Kent live?",
        "Washington, D.C.",
    ),
    (
        "Ivo Cruz sleeps at his own place in San Juan. His legal residence is San Juan. Where does Ivo Cruz live?",
        "San Juan",
    ),
    (
        "Dr. Eva Moss works in Boston and makes her home in St. Paul. Where does Dr. Eva Moss reside?",
        "St. Paul",
    ),
    ("Where is Omar Bell's household? It is in Rio de Janeiro.", "Rio de Janeiro"),
    (
        "The address book lists Bogotá as the home city of Pia Lane. Where does Pia Lane live?",
        "Bogotá",
    ),
    (
        "What city does Prof. Theo Park call home? His residence is in São Luís.",
        "São Luís",
    ),
    ("Jae Hill's residence: Hong Kong. where does jae hill live?", "Hong Kong"),
    (
        "Where does Ruth Pike have her home? Home: Salt Lake City, according to her residence record.",
        "Salt Lake City",
    ),
    (
        "Leo Fox lives within the city limits of El Paso. Where is Leo Fox's home city?",
        "El Paso",
    ),
    (
        "Ami West used to live in Oslo. Her current residential city is Québec. Where does Ami West live?",
        "Québec",
    ),
    (
        "For Ben Lake, the current home is Mexico City; the office is in Lima. Where does Ben Lake live?",
        "Mexico City",
    ),
    ("Where's Mara Vale's home? The residence directory says: Cape Town.", "Cape Town"),
    (
        "Jules Snow has a flat in Nice for visits. His full-time residence is in Aix-en-Provence. Where does Jules Snow live full-time?",
        "Aix-en-Provence",
    ),
    (
        "Home city for Ms. Ava Cole is St. John's. What city does Ms. Ava Cole reside in?",
        "St. John's",
    ),
    (
        "Noel Gray is registered as living in Fort Worth. office in Austin. where does Noel Gray live?",
        "Fort Worth",
    ),
    (
        "Name: Iris Moon\nResidence: Chiang Mai\nWhere does Iris Moon live?",
        "Chiang Mai",
    ),
    (
        "Rafi Stone's usual residence lies in Ulaanbaatar. In which city does Rafi Stone live?",
        "Ulaanbaatar",
    ),
    (
        "Is Lea Brook still living in Dallas? No. Her home is in San Antonio. Where does Lea Brook live?",
        "San Antonio",
    ),
    (
        "Where does Eli Ford live? Note from Eli Ford: I grew up in Paris, but my home is now in Porto Alegre.",
        "Porto Alegre",
    ),
    (
        "Dr. Lina Ford lives in Gqeberha. Dr. Max Pine lives in Durban. where's Dr. Lina Ford's home?",
        "Gqeberha",
    ),
    (
        "According to the housing entry, Esme Shaw resides in Baden-Baden. Where is Esme Shaw's residence?",
        "Baden-Baden",
    ),
    (
        "city of residence for Oren Day = La Paz; city of employment = Sucre. where does Oren Day live?",
        "La Paz",
    ),
    (
        "Mina Page moved from York to Newcastle upon Tyne, where she now resides. Where does Mina Page live?",
        "Newcastle upon Tyne",
    ),
    (
        "What's the home city of Prof. Ana Vale? Prof. Ana Vale lives in Santiago de Compostela.",
        "Santiago de Compostela",
    ),
    (
        "Kian Lake works in Paris. His residence has not been recorded. Where does Kian Lake live?",
        "unknown",
    ),
    (
        "Where does Alia Reed live now? Her old home was in Delhi. No current residence is known.",
        "unknown",
    ),
    (
        "Where's the home of Dev Moss? A report puts him in Oslo, but it has not been verified. His current city is unknown.",
        "unknown",
    ),
]


def cases():
    for group, (prompt, expected) in enumerate(ITEMS):
        yield dict(group=group, case="residence", prompt=prompt, expected=expected)


def validate():
    rows = list(cases())
    assert len(rows) == 30
    assert len({r["prompt"] for r in rows}) == 30
    assert sum(r["expected"] == "unknown" for r in rows) == 3
    assert all(r["expected"] == "unknown" or r["expected"] in r["prompt"] for r in rows)
    return len(rows)


if __name__ == "__main__":
    print(f"Validated {validate()} cases")
