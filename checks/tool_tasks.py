"""Generate fictional CLI manuals and validate argv in a read-only simulator.

Pass only help and request to a solver. Expected commands, semantic labels,
and the mock world are evaluator data. Argument vectors are never executed.
"""

import argparse
import json
import random
from collections import Counter
from itertools import product

OPERATIONS = {
    "stock": {
        "purpose": (
            "Report available units of a product at one warehouse.",
            "Look up the on-hand inventory count for a warehouse and product.",
            "Show how many pieces of one product are in stock at a warehouse.",
        ),
        "options": {
            "product": (
                "Select the product.",
                "Product whose units should be counted.",
                "Item code to look up.",
            ),
            "warehouse": (
                "Select the warehouse.",
                "Warehouse holding the inventory.",
                "Storage location that holds the units.",
            ),
        },
        "requests": (
            "How many units of product {product} are available at warehouse {warehouse}?",
            "At warehouse {warehouse}, check the on-hand count for product {product}.",
            "Tell me what is in stock for item {product} at storage location {warehouse}.",
            "For {warehouse} warehouse, I need the available quantity of {product}.",
        ),
        "result_key": "units",
    },
    "route": {
        "purpose": (
            "Find the duration of a journey between an origin and destination.",
            "Report travel time in minutes for a directed route.",
            "Look up how long a trip from its starting place to its endpoint takes.",
        ),
        "options": {
            "origin": (
                "Origin where travel begins.",
                "Departure point for the journey.",
                "Place to travel from.",
            ),
            "destination": (
                "Destination where travel ends.",
                "Arrival point for the journey.",
                "Place to travel to.",
            ),
        },
        "requests": (
            "How many minutes does it take to travel from {origin} to {destination}?",
            "I'm heading to {destination} and starting at {origin}. How long does the trip take?",
            "Find the journey time with destination {destination} and origin {origin}.",
            "Depart {origin} and arrive at {destination}. Give me the travel time in minutes.",
        ),
        "result_key": "minutes",
    },
    "alerts": {
        "purpose": (
            "Count service alerts by severity and status.",
            "Report the number of alerts matching a service, urgency, and lifecycle state.",
            "Find how many notifications meet the service alert filters.",
        ),
        "options": {
            "service": (
                "Service whose alerts should be counted.",
                "Service identifier to filter by.",
                "Component that issued the alerts.",
            ),
            "severity": (
                "Alert severity: low, medium, or high.",
                "Urgency filter: low, medium, or high.",
                "Importance level: low, medium, or high.",
            ),
            "status": (
                "Alert status: open or closed.",
                "Lifecycle state: open or closed.",
                "Whether alerts are open or closed.",
            ),
        },
        "requests": (
            "How many {status} alerts of {severity} severity belong to service {service}?",
            "For {service}, count the {severity}-severity alerts that are {status}.",
            "Count alerts whose status is {status} and severity is {severity} for {service} service.",
            "Use {severity} urgency and {status} status when tallying alerts from service {service}.",
        ),
        "result_key": "count",
    },
    "hours": {
        "purpose": (
            "Report the opening time for a branch on a weekday.",
            "Look up when a site opens on the specified day of the week.",
            "Show the start of business hours at one branch on one day.",
        ),
        "options": {
            "branch": (
                "Branch whose opening time is requested.",
                "Site where business hours apply.",
                "Office location you want to visit.",
            ),
            "weekday": (
                "Day of the week for the visit.",
                "Weekday whose scheduled opening applies.",
                "Day on which to check business hours.",
            ),
        },
        "requests": (
            "What time does branch {branch} open on {weekday}?",
            "On {weekday}, when is the site {branch} open for the day?",
            "Find the opening time for {weekday} at {branch} branch.",
            "I plan to visit {branch} on {weekday}. Tell me when it opens.",
        ),
        "result_key": "opens",
    },
}

SYLLABLES = (
    "ba",
    "del",
    "fer",
    "gi",
    "han",
    "jo",
    "ke",
    "lun",
    "mi",
    "nor",
    "ou",
    "per",
    "qua",
    "ri",
    "sa",
    "tor",
    "ul",
    "ve",
    "wi",
    "xe",
    "yal",
    "zen",
)
WEEKDAYS = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)


def _invent(rng, used, kind):
    while True:
        parts = rng.choices(
            SYLLABLES, k=rng.randint(2, 5) if kind == "value" else rng.randint(3, 5)
        )
        if kind == "flag":
            separator = rng.choice(("-", ""))
            candidate = "--" + separator.join(parts)
        elif kind == "value":
            candidate = "".join(parts) + str(rng.randrange(10, 100))
        else:
            candidate = "".join(parts)
        if candidate not in used:
            used.add(candidate)
            return candidate


def _manual(rng, used):
    commands = list(OPERATIONS)
    rng.shuffle(commands)
    schema = {}
    blocks = []
    for operation in commands:
        spec = OPERATIONS[operation]
        command = _invent(rng, used, "command")
        roles = list(spec["options"])
        rng.shuffle(roles)
        flags = {role: _invent(rng, used, "flag") for role in roles}
        schema[operation] = {"command": command, "flags": flags}
        lines = [f"Command: {command}", f"Purpose: {rng.choice(spec['purpose'])}"]
        for role, flag in flags.items():
            description = rng.choice(spec["options"][role])
            lines.append(f"  {flag} VALUE  {description}")
        blocks.append("\n".join(lines))
    preamble = "Supply every listed option once with one value. Options may appear in any order."
    return preamble + "\n\n" + "\n\n".join(blocks), schema


def _world(rng, used):
    identifiers = [_invent(rng, used, "value") for _ in range(12)]
    products, warehouses = identifiers[:2], identifiers[2:4]
    places, services, branches = identifiers[4:7], identifiers[7:9], identifiers[9:12]
    times = [
        f"{hour:02d}:{minute:02d}"
        for hour in range(6, 12)
        for minute in (0, 15, 30, 45)
    ]
    return {
        "stock": [
            dict(product=item, warehouse=warehouse, units=units)
            for (item, warehouse), units in zip(
                product(products, warehouses), rng.sample(range(80), 4)
            )
        ],
        "route": [
            dict(origin=origin, destination=destination, minutes=minutes)
            for (origin, destination), minutes in zip(
                ((a, b) for a, b in product(places, places) if a != b),
                rng.sample(range(12, 140), 6),
            )
        ],
        "alerts": [
            dict(service=service, severity=severity, status=status, count=count)
            for (service, severity, status), count in zip(
                product(services, ("low", "medium", "high"), ("open", "closed")),
                rng.sample(range(25), 12),
            )
        ],
        "hours": [
            dict(branch=branch, weekday=weekday, opens=opens)
            for (branch, weekday), opens in zip(
                product(branches, WEEKDAYS), rng.sample(times, 21)
            )
        ],
    }


def cases(seed=917426, groups=32):
    """Yield four independent command/request fixtures per group."""
    rng = random.Random(seed)
    used = set()
    for group in range(groups):
        order = list(OPERATIONS)
        rng.shuffle(order)
        for operation in order:
            help_text, schema = _manual(rng, used)
            world = _world(rng, used)
            row = rng.choice(world[operation])
            flags = schema[operation]["flags"]
            arguments = {role: row[role] for role in flags}
            request = rng.choice(OPERATIONS[operation]["requests"]).format(**arguments)
            expected = [schema[operation]["command"]]
            for role, flag in flags.items():
                expected.extend((flag, arguments[role]))
            result_key = OPERATIONS[operation]["result_key"]
            yield {
                "group": group,
                "case": operation,
                "help": help_text,
                "request": request,
                "expected": expected,
                "oracle": {
                    "operation": operation,
                    "arguments": arguments,
                    "result": {result_key: row[result_key]},
                },
                "simulation": {"schema": schema, "world": world},
            }


def _parse(fixture, argv):
    if (
        not isinstance(argv, (list, tuple))
        or not argv
        or any(not isinstance(word, str) for word in argv)
    ):
        raise ValueError("Provide a nonempty argv list of strings")
    schema = fixture["simulation"]["schema"]
    operation = next(
        (op for op, command in schema.items() if command["command"] == argv[0]), None
    )
    if operation is None:
        raise ValueError("Command is not listed in this manual")
    if len(argv) % 2 != 1:
        raise ValueError("Every option needs exactly one value")
    flag_to_role = {flag: role for role, flag in schema[operation]["flags"].items()}
    arguments = {}
    for flag, value in zip(argv[1::2], argv[2::2]):
        if flag not in flag_to_role:
            raise ValueError(f"Unknown option {flag}")
        role = flag_to_role[flag]
        if role in arguments:
            raise ValueError(f"Repeated option {flag}")
        if not value or value.startswith("--"):
            raise ValueError(f"Missing value for {flag}")
        arguments[role] = value
    missing = set(flag_to_role.values()) - arguments.keys()
    if missing:
        raise ValueError("Missing required options")
    return operation, arguments


def _result(fixture, operation, arguments):
    key = OPERATIONS[operation]["result_key"]
    for row in fixture["simulation"]["world"][operation]:
        if all(row[role] == value for role, value in arguments.items()):
            return {key: row[key]}
    return {key: None}


def simulate(fixture, argv):
    """Parse argv and report the read-only result from the synthetic world."""
    operation, arguments = _parse(fixture, argv)
    return {
        "operation": operation,
        "arguments": arguments,
        "result": _result(fixture, operation, arguments),
    }


def validate(fixture, argv):
    """Require the correct operation and arguments, independent of flag order."""
    try:
        outcome = simulate(fixture, argv)
    except ValueError as exc:
        return {"ok": False, "reason": "invalid_argv", "detail": str(exc)}
    oracle = fixture["oracle"]
    if outcome["operation"] != oracle["operation"]:
        return {"ok": False, "reason": "wrong_operation", **outcome}
    if outcome["arguments"] != oracle["arguments"]:
        return {"ok": False, "reason": "wrong_arguments", **outcome}
    if outcome["result"] != oracle["result"]:
        return {"ok": False, "reason": "wrong_result", **outcome}
    return {"ok": True, "reason": "correct", **outcome}


def _self_test(seed, groups):
    counts = Counter()
    for fixture in cases(seed, groups):
        expected = fixture["expected"]
        operation = fixture["oracle"]["operation"]
        other = next(name for name in OPERATIONS if name != operation)
        schema = fixture["simulation"]["schema"]
        other_command = schema[other]["command"]
        other_row = fixture["simulation"]["world"][other][0]
        other_argv = [other_command]
        for role, flag in schema[other]["flags"].items():
            other_argv.extend((flag, other_row[role]))
        reordered = [expected[0]]
        for flag, value in reversed(list(zip(expected[1::2], expected[2::2]))):
            reordered.extend((flag, value))
        assert validate(fixture, expected)["ok"]
        assert validate(fixture, reordered)["ok"]
        assert validate(fixture, other_argv)["reason"] == "wrong_operation"
        wrong_value = [*expected[:-1], "unlisted99"]
        assert validate(fixture, wrong_value)["reason"] == "wrong_arguments"
        for rejected in (
            list(expected[:-2]),
            expected + expected[1:3],
            ["not-a-command", *expected[1:]],
        ):
            assert validate(fixture, rejected)["reason"] == "invalid_argv"
        counts[operation] += 1
    return {
        "seed": seed,
        "fixtures": sum(counts.values()),
        "by_operation": dict(counts),
        "negative_controls": 5 * sum(counts.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=917426)
    parser.add_argument("--groups", type=int, default=32)
    parser.add_argument(
        "--export", action="store_true", help="Print labeled fixtures as JSONL"
    )
    args = parser.parse_args()
    if args.export:
        for fixture in cases(args.seed, args.groups):
            print(json.dumps(fixture))
    else:
        print(json.dumps(_self_test(args.seed, args.groups), indent=2))
