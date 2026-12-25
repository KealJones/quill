"""Fresh role-binding requests for fictional CLI fixtures."""

REQUESTS = {
    "stock": (
        "The storage site is {warehouse}; the item to count is {product}. "
        "I need the number of units available there.",
        "How much of {product} is on hand? Use warehouse {warehouse}.",
        "For the inventory report, check the product named {product}. "
        "Restrict the count to warehouse {warehouse}.",
        "Warehouse {warehouse} is the location for this lookup. "
        "What available unit count does it have for product {product}?",
    ),
    "route": (
        "The journey starts at {origin}. Its endpoint is {destination}. "
        "How many minutes does that take?",
        "I need the travel time to {destination}; the departure point is {origin}.",
        "For the route lookup, use {origin} as the departure and "
        "{destination} as the arrival. Report the duration.",
        "The destination is {destination}, not the departure point. "
        "Starting from {origin}, how long is the trip?",
    ),
    "alerts": (
        "The service is {service}. Count alerts with {severity} severity "
        "and {status} status.",
        "How many alerts are marked {status}? Restrict the count to service "
        "{service} and severity {severity}.",
        "For the alert tally, filter by severity {severity}, then by status "
        "{status}. The service to inspect is {service}.",
        "I need a service alert count. Use {service} for the service, "
        "{status} for the lifecycle state, and {severity} for severity.",
    ),
    "hours": (
        "The branch to check is {branch}. On {weekday}, when does it open?",
        "For {weekday}, I need the opening time at the site called {branch}.",
        "Check the business schedule for branch {branch}; "
        "the day of interest is {weekday}. When does it start?",
        "I'm asking about opening time, not closing time. "
        "Use {weekday} as the day and {branch} as the branch.",
    ),
}


def rewrite(fixture, variant: int) -> str:
    if variant not in range(4):
        raise ValueError("variant must be 0 through 3")
    oracle = fixture["oracle"]
    return REQUESTS[oracle["operation"]][variant].format(**oracle["arguments"])
