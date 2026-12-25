"""Independent request paraphrases for the fictional CLI task fixtures."""

FORMS = {
    "stock": (
        "For product {product}, report the available units in warehouse {warehouse}.",
        "I need the inventory quantity at {warehouse} for {product}.",
        "What is the on-hand unit count for {product}, stored at {warehouse}?",
        "Check warehouse {warehouse} for how many units of {product} are available.",
    ),
    "route": (
        "Give the travel duration from {origin} to {destination}.",
        "With {destination} as the endpoint and {origin} as the start, how long is the journey?",
        "How many minutes would the trip from {origin} to {destination} take?",
        "Check the journey time: leave {origin}, arrive at {destination}.",
    ),
    "alerts": (
        "For service {service}, how many alerts have {severity} severity and {status} status?",
        "Tally the {status} notifications from {service} at {severity} severity.",
        "I need the count for service {service} with status {status} and urgency {severity}.",
        "Among the alerts from {service}, count those marked {severity} and {status}.",
    ),
    "hours": (
        "Give the opening time at branch {branch} for {weekday}.",
        "I need to know when {branch} starts business on {weekday}.",
        "For {weekday}, what is the opening time of site {branch}?",
        "Check when the branch opens, using {branch} as the branch and {weekday} as the day.",
    ),
}


def rewrite(fixture, variant: int) -> str:
    if variant not in range(4):
        raise ValueError("variant must be 0 through 3")
    oracle = fixture["oracle"]
    return FORMS[oracle["operation"]][variant].format(**oracle["arguments"])
