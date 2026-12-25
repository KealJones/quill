"""Handwritten transfer set for a frozen residence model."""


def cases():
    items = [
        (
            "correction",
            "Ava: Where is Milo based these days? Ben: I said Oslo earlier. I was mistaken. Milo now lives in Riga. Ava: Where does Milo live now?",
            "riga",
        ),
        (
            "switch",
            "Leah: Iris lives in Ghent. Omar: And Theo? Leah: Theo makes his home in Turin. Omar: Where does Iris live now?",
            "ghent",
        ),
        (
            "negation",
            "Nina: Is Ezra living in Porto? Vic: No. Ezra lives in Lyon. Nina: Where does Ezra live now?",
            "lyon",
        ),
        (
            "unknown",
            "Ada: Did Finn settle in Bergen? Sol: I have no idea. He used to live in Bergen. Ada: Where does Finn live now?",
            "unknown",
        ),
        (
            "order",
            "Rae: Where does Alma live now? Kit: Alma lives in Kyoto. Rae: I thought she was in Oslo last year.",
            "kyoto",
        ),
        (
            "correction",
            "Hal: Where does Vera live now? Jo: I have her down as a resident of Lima. Wait, that entry is outdated. Vera lives in Riga now.",
            "riga",
        ),
        (
            "switch",
            "Mia: Where does Hugo live now? Paz: Ada lives in Dublin. Hugo, meanwhile, lives in Perth.",
            "perth",
        ),
        (
            "negation",
            "Eli: Where does Rosa live now? Liv: Rosa is no longer in Bristol. Her home is in Nantes.",
            "nantes",
        ),
        (
            "unknown",
            "Uma: Where does Noor live now? Ray: Noor does not live in Oslo. I cannot tell you her current city.",
            "unknown",
        ),
        (
            "attribution",
            "Ida: Lena lives in Ghent, according to an unconfirmed message. Max: Her confirmed home is in Porto. Ida: Where does Lena live now?",
            "porto",
        ),
        (
            "time",
            "Bea: When did Evan leave Riga? Ari: Evan left Riga in May. His home these days is Lyon. Bea: Where does Evan live now?",
            "lyon",
        ),
        (
            "pronoun",
            "Zoe: Where does Kai live now? Ira: Kai moved from Milan to Kyoto in June. He still lives there.",
            "kyoto",
        ),
        (
            "correction",
            "Pia: I heard that Emma lives in Oslo. Dan: That is false. Emma lives in Turin. Pia: Where does Emma live now?",
            "turin",
        ),
        (
            "unknown",
            "Cal: Will Luca live in Dublin? Joy: Luca hopes to move there next year. I do not know his present address. Cal: Where does Luca live now?",
            "unknown",
        ),
        (
            "switch",
            "Fay: Nia lives in Helsinki. Bo: What about Leo? Fay: His home is in Prague. Bo: Where does Leo live now?",
            "prague",
        ),
        (
            "order",
            "Ren: Tia's home is in Lisbon now. Val: Wasn't Tia in Bergen before? Ren: Yes. Val: Where does Tia live now?",
            "lisbon",
        ),
        (
            "negation",
            "May: Omar lives in Athens, doesn't he? Lee: No, Omar lives in Vienna. May: Where does Omar live now?",
            "vienna",
        ),
        (
            "attribution",
            "Gia: I wonder whether Ruth lives in Lyon. Ned: Ruth lives in Oslo. Gia: Where does Ruth live now?",
            "oslo",
        ),
        (
            "unknown",
            "Ash: Where does Mila live now? Luz: Mila's sister lives in Porto. I have no information about Mila's home.",
            "unknown",
        ),
        (
            "correction",
            "Ivy: I gave you the wrong city for Adil. He lives in Ghent, not Dublin. Sam: Where does Adil live now?",
            "ghent",
        ),
    ]
    for group, (kind, prompt, expected) in enumerate(items):
        yield dict(group=group, case=kind, prompt=prompt, expected=expected)


def validate():
    rows = list(cases())
    assert len(rows) == 20
    assert len({r["prompt"] for r in rows}) == 20
    assert all(r["expected"].isalpha() and r["expected"].islower() for r in rows)
    assert sum(r["expected"] == "unknown" for r in rows) == 4
    return len(rows)


if __name__ == "__main__":
    print(f"Validated {validate()} cases")
