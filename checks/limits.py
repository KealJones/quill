"""Qualitative probes outside the synthetic grammar. Results are diagnostic."""

import json

import torch

from quill import compiler as compile_model

torch.set_num_threads(1)


def run():
    out = []
    for folder, examples in [
        (
            "residence",
            [
                ("Mira lives in New York. Where does Mira live?", "New York"),
                ("mira lives in oslo. where does mira live?", "oslo"),
                ("Mira lives in Riga but works in Oslo. Where does Mira live?", "Riga"),
                (
                    "Ada lives in London. Bea lives in Paris. Where does she live?",
                    "Paris",
                ),
                (
                    "Mira used to live in Rome but now lives in Lyon. Where does Mira live?",
                    "Lyon",
                ),
                (
                    "Mira lives in Rome. She is planning a trip to Paris. Where does Mira live?",
                    "Rome",
                ),
                ("Mira visits Lima every year. Where does Mira live?", "unknown"),
                (
                    "Mira lives in Rome. Mira no longer lives in Rome. Where does Mira live?",
                    "unknown",
                ),
                (
                    "The last time I asked, Mira told me she lives in York. Where does Mira live?",
                    "unknown",
                ),
                ("May lives in Oslo. Where does May live?", "Oslo"),
            ],
        ),
        (
            "linked",
            [
                (
                    "Ada’s boss is Leo. Leo’s city is Bern. Which city is Ada’s manager in?",
                    "Bern",
                ),
                (
                    "Ada’s boss is Leo. Leo’s city is Bern. Where is Ada’s manager based?",
                    "unknown",
                ),
                (
                    "Ada’s manager is Leo. Leo’s city is Bern. Give me Ada’s manager’s city.",
                    "Bern",
                ),
                (
                    "Ada's manager is Leo. Leo's city is Bern. What is the city of Ada's manager?",
                    "Bern",
                ),
                (
                    "Ada's manager is Leo. Leo's city is Bern. What is Ada's manager's city?",
                    "Bern",
                ),
                (
                    "Ada's manager is Leo. Leo's city is Bern. What is Ada's manager's city and name?",
                    "unknown",
                ),
                (
                    "Ada's editor is Leo. Leo's boss is Nova. Nova's city is Bonn. What is Ada's editor's boss's city?",
                    "Bonn",
                ),
                ("Ada's manager is Leo. What is Ada's editor?", "unknown"),
            ],
        ),
    ]:
        m = compile_model.Runner(folder)
        for prompt, y in examples:
            out.append(dict(folder=folder, prompt=prompt, expected=y, actual=m(prompt)))
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
