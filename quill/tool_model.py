"""One generated graph maps structured manual lines and request words to argv token pointers.
No system calls. Inputs are the displayed manual and the task request only.
"""

import re

import torch as t

# Each row defines operation evidence, including manual and request synonyms.
operations = [
    "stock units inventory available pieces product item warehouse store quantity storage goods",
    "route time duration journey trip travel minutes long take heading depart arrive origin destination",
    "service alerts alert notifications urgency severity status component",
    "opening opens hours visit branch weekday office site business week monday tuesday wednesday thursday friday saturday sunday",
]
roles = [
    "product item goods sku quantity",
    "warehouse storage depot location stored",
    "origin departure begins starting from leave depart leaving start source",
    "destination arrival ends endpoint to arrive going target",
    "service component",
    "severity urgency importance high medium low",
    "status lifecycle state closed open",
    "branch site office",
    "weekday day week monday tuesday wednesday thursday friday saturday sunday",
]
closed = [
    "",
    "",
    "",
    "",
    "",
    "low medium high",
    "open closed",
    "",
    "monday tuesday wednesday thursday friday saturday sunday",
]


def vocabulary():
    return ["<pad>", "<other>", "<id>"] + sorted(
        set(" ".join(operations + roles + closed).split())
        | {"at", "as", "for", "in", "of", "unit"}
    )


class Solver(t.nn.Module):
    def __init__(self):
        super().__init__()

        def table(sets):
            return t.tensor(
                [[float(w in desc.split()) for desc in sets] for w in vocabulary()]
            )

        self.register_buffer("intent", table(operations))
        role = table(roles)
        role[vocabulary().index("to"), 3] = 0.3
        role[vocabulary().index("location"), 1] = 0.5
        self.register_buffer("role", role)
        self.register_buffer("literal", table(closed))
        usage = table(
            ["for of quantity unit units", "at in stored", "", "", "", "", "", "", ""]
        )
        self.register_buffer("usage", usage)
        self.register_buffer("after", table(["as"])[:, 0])
        self.register_buffer(
            "perm",
            t.tensor(
                [[0, 1, 2], [1, 0, 2], [0, 2, 1], [1, 2, 0], [2, 0, 1], [2, 1, 0]]
            ),
        )

    def forward(self, purpose, desc, request, mask):
        purpose_score = self.intent[purpose].sum(1)
        req = self.intent[request].sum(0)
        # Each purpose votes for one intent before matching the request.
        intent = purpose_score.argmax(1)
        action = req[intent].argmax()
        flags = self.role[desc[action]].sum(1)
        target = flags.argmax(1)
        literal = self.literal[request]
        present = mask[action]
        # Closed-class literals count as argument candidates only when
        # the selected command actually takes that argument type.
        visible = (literal[:, target] * present).sum(1) > 0
        cand = (request == 2) | visible
        pos = t.arange(request.size(0))
        loc = t.topk(cand.long() * (request.size(0) - pos), 3).indices
        delta = loc[:, None] - pos[None, :]
        distance = t.where(
            delta > 0,
            1 / (delta.float().abs() ** 2 + 0.25),
            0.39 / (delta.float().abs() ** 2 + 0.25),
        )
        # Split contexts at the next candidate. A postposed role following
        # 'as' belongs to the current item rather than to the following item.
        segment = cand.long().cumsum(0)
        preceding = (segment[None, :] == (segment[loc] - 1)[:, None]) & (delta > 0)
        following = (segment[None, :] == segment[loc, None]) & (delta < 0)
        post = (following.float() @ self.after[request]) > 0
        near = t.where(following & post[:, None], 3.0 * distance, distance)
        near = near * (preceding | following)
        before = (segment[None, :] == (segment[loc] - 1)[:, None]) & (delta > 0)
        shifted = (before.float() @ self.after[request]) > 0
        near = t.where(before & shifted[:, None], 0.0, near)
        meanings = (
            near @ (self.role[request] + 0.28 * self.usage[request]) + 20 * literal[loc]
        )
        # Use the maximum scoring one-to-one assignment, including
        # permuted options and inverted travel directions.
        costs = meanings[:, target].T
        present = mask[action]
        valid = (self.perm < present.sum()) == present[None, :]
        scores = (costs[t.arange(3), self.perm] * present).sum(1)
        scores = scores.masked_fill(~valid.all(1), -1000)
        best = scores.argmax()
        args = loc[self.perm[best]]
        enough = (cand.sum() == present.sum()) & (req[intent[action]] > 0)
        unique = (scores == scores.max()).sum() == 1
        return action, args, enough & unique


def tokenize(manual, request):
    ids = {w: i for i, w in enumerate(vocabulary())}

    def tokens(s):
        return re.findall(r"[a-zA-Z0-9]+", s)

    def encode(xs):
        return [ids.get(w.lower(), 2 if any(c.isdigit() for c in w) else 1) for w in xs]

    commands = []
    flags = []
    purposes = []
    desc = []
    masks = []
    for block in manual.split("\n\n"):
        if not block.startswith("Command: "):
            continue
        lines = block.splitlines()
        commands.append(lines[0].split()[1])
        flags.append([])
        purposes.append(encode(tokens(lines[1])))
        group = []
        for line in lines[2:]:
            flag, _, description = line.split(None, 2)
            flags[-1].append(flag)
            group.append(encode(tokens(description)))
        if not 2 <= len(group) <= 3:
            raise ValueError("Use two or three options")
        masks.append([True] * len(group) + [False] * (3 - len(group)))
        desc.extend(group + [[]] * (3 - len(group)))

    def pad(rows):
        return t.nn.utils.rnn.pad_sequence(
            [t.tensor(r, dtype=t.long) for r in rows], batch_first=True
        )

    values = tokens(request)
    if not commands or len(values) < 3:
        raise ValueError("Unsupported manual or request")
    data = (
        pad(purposes),
        pad(desc).reshape(len(commands), 3, -1),
        t.tensor(encode(values)),
        t.tensor(masks),
    )
    return data, commands, flags, values


def build(path):
    sample = (
        t.tensor([[3, 4], [7, 9]]),
        t.ones((2, 3, 5), dtype=t.long),
        t.tensor([2, 4, 5, 2, 3]),
        t.tensor([[True, True, False], [True] * 3]),
    )
    t.jit.trace(Solver().eval(), sample).save(str(path))


def predict(model, manual, request):
    tensors, cmds, flags, values = tokenize(manual, request)
    action, args, ok = model(*tensors)
    if not bool(ok):
        return []
    k = int(action)
    return [cmds[k]] + [
        word for flag, j in zip(flags[k], args.tolist()) for word in (flag, values[j])
    ]


if __name__ == "__main__":
    build("tools_v2.pt")
