"""Check each emitted claim against independent records, and test a missing edge."""

import json
import random

import torch

from quill.compiler import Runner

torch.set_num_threads(1)


def run():
    rng = random.Random(44325)
    m = Runner("linked")
    summary = {"seed": 44325, "checked": 0, "correct": 0, "examples": []}
    for i in range(240):
        n = 1 + i % 4
        roles = rng.choices(["manager", "editor", "city"], k=n)
        names = rng.sample(["X" + str(k) for k in range(200)], n + 4)
        if i % 3 == 0:
            names[0] = "Lina Gómez"
            names[n] = "São Paulo"
        facts = [f"{names[j]}'s {roles[j]} is {names[j + 1]}." for j in range(n)]
        q = "What is " + names[0] + "".join("'s " + role for role in roles) + "?"
        stale = f"{names[n - 1]}'s {roles[-1]} is {names[-1]}."
        for variant in ("original", "change", "missing"):
            expected = names[: n + 1]
            rows = facts.copy()
            if variant == "original":
                rows.insert(0, stale)
            if variant == "change":
                rows.append(stale)
                expected[-1] = names[-1]
            if variant == "missing":
                rows.pop(rng.randrange(n))
            prompt = " ".join(rows + [q])
            out = m(prompt, True)
            target = " ".join(
                f"{expected[j]}’s {roles[j]} is {expected[j + 1]}." for j in range(n)
            )
            if variant == "missing":
                target = "I could not establish an answer from the supplied facts."
            summary["checked"] += 1
            summary["correct"] += int(out == target)
            if out != target and len(summary["examples"]) < 3:
                summary["examples"].append([prompt, out, target])
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))
