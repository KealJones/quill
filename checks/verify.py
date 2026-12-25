"""Rebuild in an empty directory. Reproduce every reported denominator."""

import json
import os
import tempfile
from pathlib import Path

import torch

from quill import compiler, lexicon, realize, tool_model

from . import (
    blind,
    cli_final,
    cli_holdout,
    cold6,
    compare_cases,
    dialogues,
    evidence,
    held6,
    limits,
    mixedfields,
    newfields,
    paths,
    scope,
    tool_tasks,
    unseen,
    wild,
)


def grade(model, cases, folded=False):
    matched = 0
    total = 0
    for item in cases:
        actual = model(item["prompt"])
        expected = item["expected"]
        total += 1
        matched += int(
            actual.casefold() == expected.casefold() if folded else actual == expected
        )
    return [matched, total]


def tools():
    tool_model.build("cli.pt")
    solver = torch.jit.load("cli.pt")
    counts = {}
    for label, seed, form in [
        ("manual", 37972, None),
        ("variants", 332810, cli_holdout),
        ("fresh", 37972, cli_final),
        ("missing", 37972, None),
    ]:
        n = correct = 0
        for case in tool_tasks.cases(seed, 100):
            req = form.rewrite(case, case["group"] % 4) if form else case["request"]
            if label == "missing":
                req = req.replace(next(iter(case["oracle"]["arguments"].values())), "")
            argv = tool_model.predict(solver, case["help"], req)
            n += 1
            correct += int(
                not argv
                if label == "missing"
                else tool_tasks.validate(case, argv)["ok"]
            )
        counts[label] = [correct, n]
    return counts


def verify():
    torch.set_num_threads(1)
    lexicon._self_test()
    realize._self_test()
    results = {}
    for dest, brief, suites in [
        (
            "residence",
            "Track where people live",
            [blind, scope, unseen, wild, dialogues, compare_cases, held6, cold6],
        ),
        ("linked", paths.BRIEF, [paths]),
        ("bundle", mixedfields.BRIEF, [mixedfields]),
    ]:
        compiler.build(brief, dest)
        model = compiler.Runner(dest)
        for suite in suites:
            results[suite.__name__.split(".")[-1]] = grade(
                model, suite.cases(), suite in [blind, scope, unseen, wild, dialogues]
            )
    for i, (brief, examples) in enumerate(newfields.suites()):
        dest = "custom" + str(i)
        compiler.build(brief, dest)
        results[brief] = grade(compiler.Runner(dest), examples)
    rows = limits.run()
    results["limits"] = [sum(r["actual"] == r["expected"] for r in rows), len(rows)]
    check = evidence.run()
    results["explanations"] = [check["correct"], check["checked"]]
    results["cli"] = tools()
    return results


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so all assertions are active")
    here = Path(__file__).resolve().parent
    old = Path.cwd()
    with tempfile.TemporaryDirectory() as temp:
        try:
            os.chdir(temp)
            actual = verify()
        finally:
            os.chdir(old)
    print(json.dumps(actual, indent=2))
    expected = json.loads((here / "expected.json").read_text())
    if actual != expected:
        raise AssertionError(
            "Results changed. Inspect misses and update the evidence after review."
        )
    print("Reproduced the recorded counts, including known failures.")


if __name__ == "__main__":
    main()
