"""Tensor graph for bounded relation lookup, traversal and comparison.
Only lexical IDs enter the graph. The graph can be traced at a variable input length.
"""

import torch as t
from torch import nn

from . import lexicon

extra = {
    "boundary": ". ? ! ; but whereas however although",
    "request": "give show find tell list",
    "extra": "and",
    "nameword": "name",
    "placeask": "where",
    "implied": "based located",
    "split": "but whereas however although",
    "filler": "give please more only confirmed back across currently when now really kind last month every definitely meanwhile there primary records hello regarding latest since next first right born originally no just current currently previous correct home",
    "question": "?",
    "speaker": ":",
    "ask": "where which what",
    "ref": "he she his her their they",
    "rel": "hometown residency apartment place dwelling residing roots located stays staying lives housing housed resident settles domiciled dwelling",
    "old": "used formerly previous previously former prior once was were lived resided",
    "uncertain": "imagine imagining suppose maybe perhaps planning planned hopes wants considering wishes dreams rumor rumors hearsay rumour unconfirmed unverified supposedly allegedly false hypothetical possible possibly wondering asked asks thought thinks wish plans intend intends may might rumored potentially hears mention going intends probably guess wants",
    "fix": "corrected correction update instead actually",
    "leave": "left vacated departed leaves",
    "family": "sister brother mother father friend cousin coworker",
    "quoted": '" “ ”',
    "ignore": "an a the this these those that as these those and for all other currently please just by of per question rumor fact truth answer correction update actually today according right now there new city country place about again long longer capital since most recent again permanent primary address main these days ago last year years next home town name does called calls made makes back fact true imagine before after without still lives previously moved recently day current updated quick info record note it yes wait sorry hey hello hi well okay alright no wrong now when where how both first second given thanks finally confirmed confirmed earlier rumor confirmation until finally fact lately someone apparently tell sure no neither fine",
    "slot": "",
    "neg": "not never no longer n't",
    "there": "there here",
    "comma": ",",
    "reply": "no",
    "connector": "so then",
    "same": "same share both together identical common cohabit roommates city neighbors neighbouring",
    "other": "different apart",
    "topic": "who anyone any can is does do are has would did",
}
TAGS = sorted(set(extra) | set(lexicon.WORDS_BY_TAG))


def vocab():
    return ["<other>"] + sorted(
        set(lexicon.vocabulary()) | set(" ".join(extra.values()).split())
    )


def weights(**coeff):
    return t.tensor([float(coeff.get(k, 0)) for k in TAGS])


class Graph(nn.Module):
    def __init__(self, words):
        super().__init__()
        self.register_buffer("neg_selector", weights(neg=1))
        self.register_buffer("fields", t.ones(len(words) + 128, 1))
        self.register_buffer(
            "of", t.tensor([float(w in ("of", "for")) for w in words] + [0.0] * 128)
        )
        self.depth = 1
        self.register_buffer(
            "reverse", t.tensor([float(w == "of") for w in words] + [0.0] * 128)
        )
        self.base = len(words) - 1
        emb = t.tensor(
            [
                [
                    float(k in lexicon.features(w) or w in extra.get(k, "").split())
                    for k in TAGS
                ]
                for w in words
            ]
        )
        self.register_buffer("embedding", t.cat([emb, weights(slot=1).repeat(128, 1)]))
        self.register_buffer(
            "role",
            weights(
                location=3,
                source=-7,
                destination=4,
                residence=1,
                relocation=1,
                neg=-1,
                leave=1,
            ),
        )
        self.register_buffer(
            "write",
            weights(
                residence=2,
                relocation=2,
                rel=2,
                leave=2,
                fix=2,
                old=-16,
                question=-16,
                report=-16,
                conditional=-16,
                uncertain=-16,
                future=-16,
                quoted=-16,
                visiting=-16,
                work=-16,
                family=-16,
                ask=-16,
            ),
        )

    def forward(self, ids):
        x = self.embedding[ids]
        pos = t.arange(ids.shape[0], device=ids.device)
        # Discourse-initial 'No,' answers a previous question. Its scope
        # terminates at the comma, unlike the 'no' in 'no longer'.
        reply = x[:, TAGS.index("reply")] * x[:, TAGS.index("comma")].roll(-1, 0)
        x = x - reply[:, None] * self.neg_selector
        prior = pos[:, None] > pos[None, :]
        end = x[:, TAGS.index("boundary")]
        sentence = end.cumsum(0) - end
        same = sentence[:, None] == sentence[None, :]
        # A speaker prefix has no argument role. Ignore it before name scoring.
        speaker = x[:, TAGS.index("speaker")].roll(-1, 0) > 0
        name = (x[:, TAGS.index("slot")] > 0) & ~speaker
        code = (ids - self.base).clamp_min(0) * name.long()
        pool = (same.float() @ x).clamp_max(1)
        # Attention over cues between a name and its predecessor.
        number = name.long().cumsum(0) - name.long()
        region = (number[:, None] == number[None, :]) & same & prior
        cues = (region.float() @ x).clamp_max(1)
        # In 'the field of X is Y', X is the address and Y the value.
        score = (cues @ self.role - 4 * self.of[ids].roll(1, 0)) * 1024 + pos.float()
        valid = same & name[None, :]
        dest = score[None, :].expand_as(same).masked_fill(~valid, -1e7).argmax(1)
        value = code[dest]
        count = valid.long().sum(1)
        # Earliest explicit name other than destination.
        first = valid.long().argmax(1)
        rest = valid & (pos[None, :] != dest[:, None])
        other = rest.long().argmax(1)
        ref = x[:, TAGS.index("ref")] > 0
        linked = (same & ref[None, :] & (pos[None, :] < first[:, None])).any(1)
        previous_end = (end > 0) & (x[:, TAGS.index("split")] > 0)
        follows_split = (
            same.float() @ (previous_end.roll(1, 0).float() * (pos > 0))
        ) > 0
        linked = linked | ((count == 1) & follows_split)
        namesub = t.where(count >= 2, code[other], code[first])
        fragment = (
            (count == 1)
            & (pool[:, TAGS.index("neg")] > 0)
            & (pool[:, TAGS.index("question")] == 0)
        )
        topic = (count > 0) & ~linked & ~fragment
        latest = (prior & topic[None, :]).long() * (pos + 1)
        focus = t.where(latest.max(1).values > 0, namesub[latest.argmax(1)], 0)
        subject = t.where(
            linked | ((count == 0) & (pool[:, TAGS.index("ref")] > 0)), focus, namesub
        )
        # Resolve the last explicit wh-question even when evidence follows it.
        pair = (
            (count == 2)
            & ((pool[:, TAGS.index("same")] + pool[:, TAGS.index("other")]) > 0)
            & (pool[:, TAGS.index("question")] > 0)
        )
        query = (
            ((pool[:, TAGS.index("ask")] > 0) | pair)
            & (pool[:, TAGS.index("question")] > 0)
            & (subject > 0)
        )
        query = query | (
            (pool[:, TAGS.index("request")] > 0)
            & (subject > 0)
            & (pool[:, TAGS.index("report")] == 0)
        )
        qidx = (query.long() * (pos + 1)).argmax()
        q = t.where(query.any(), subject[qidx], 0)
        active = (
            ~query
            & (pool @ self.write > 0)
            & ((count >= 2) | (linked & (count > 0)))
            & (subject > 0)
        )
        field_matrix = (same.float() @ self.fields[ids]).clamp_max(1)
        unambiguous = field_matrix.sum(1) == 1
        denied = (cues[dest, TAGS.index("neg")] > 0) | (
            pool[:, TAGS.index("leave")] > 0
        )
        # Resolve pronoun and entity once. Traverse the field slots at
        # inference time. The loop is unrolled into the exported graph.
        answers = t.stack([q, value[qidx]])
        signals = self.fields[ids]
        roles = same[qidx] & (signals.sum(1) > 0)
        total = roles.long().sum()
        reverse = ((self.reverse[ids] > 0) & same[qidx]).any()
        indices = roles.long().cumsum(0)
        # Fronted 'which <field> is ...' is resolved after the subject path.
        front = (roles & (pos < first[qidx])).long().sum()
        move = (front == 1) & (total > 1) & ~reverse
        rank = t.where(reverse, total - indices + 1, indices)
        rank = t.where(move, t.where(indices == 1, total, indices - 1), rank)
        provenance = []
        for stage in range(self.depth):
            if self.depth == 1:
                selected = field_matrix[qidx]
            else:
                selected = (roles & (rank == stage + 1)).float() @ signals
            mask = (field_matrix @ selected) > 0
            match = (active & mask & unambiguous)[None, :] & (
                subject[None, :] == answers[:, None]
            )
            writes = (match & ~denied).long() * (pos + 1)
            last = writes.argmax(1)
            invalid = (
                match & denied & (value == value[last, None]) & (pos > last[:, None])
            ).any(1)
            next_id = t.where((writes.max(1).values > 0) & ~invalid, value[last], 0)
            provenance.append(
                t.stack(
                    [
                        answers[0],
                        selected.argmax(),
                        next_id[0],
                        sentence[last[0]].long() + 1,
                    ]
                )
            )
            answers = t.where(total > stage, next_id, answers)
        if self.depth > 1:
            missing = (pool[qidx, TAGS.index("implied")] > 0) & (
                pool[qidx, TAGS.index("placeask")] > 0
            )
            compound = (
                (pool[qidx, TAGS.index("nameword")] > 0)
                & (pool[qidx, TAGS.index("extra")] > 0)
                & ~pair[qidx]
            )
            answers = t.where(
                (total >= 1) & (total <= self.depth) & ~missing & ~compound, answers, 0
            )
        yes = (answers[0] == answers[1]) ^ (pool[qidx, TAGS.index("other")] > 0)
        compare = t.where((answers > 0).all(), t.where(yes, 129, 130), 0)
        answer = t.where(pair[qidx], compare, answers[0])
        return (
            answer,
            t.stack(provenance),
            t.stack([q, value[qidx], answers[0], answers[1], total]),
        )
