"""Lexical front end. Host groups contiguous title-case unknown words into local symbols."""

import torch as t

from . import lexicon


def encode(text, words):
    vocab = {w: i for i, w in enumerate(words)}
    toks = lexicon.tokenize(text)
    lower = not any(tok[0].isupper() and tok.casefold() not in vocab for tok in toks)

    def candidate(s):
        if not s or not s[0].isalnum():
            return False
        if (
            s.casefold()
            in {
                "may",
                "june",
                "august",
                "april",
                "march",
                "january",
                "february",
                "july",
                "september",
                "october",
                "november",
                "december",
            }
            and s[0].isupper()
            and toks.count(s) > 1
        ):
            return True
        if s.casefold() in vocab:
            return False
        return s[0].isupper() or any(c.isdigit() for c in s) or lower

    names = ["unknown"]
    lookup = {}
    seq = []
    i = 0
    while i < len(toks):
        s = toks[i]
        i += 1
        title_start = (
            s.casefold()
            in {
                "new",
                "north",
                "south",
                "west",
                "east",
                "upper",
                "lower",
                "old",
                "great",
                "little",
            }
            and s[0].isupper()
            and i < len(toks)
            and toks[i][0].isupper()
        )
        if not candidate(s) and not title_start:
            seq.append(vocab.get(s.casefold().replace("’", "'"), 0))
            continue
        while i < len(toks):
            nxt = toks[i]
            if nxt[0].isupper() and (
                candidate(nxt)
                or nxt.casefold()
                in {
                    "city",
                    "town",
                    "park",
                    "island",
                    "village",
                    "bay",
                    "hills",
                    "county",
                    "square",
                    "beach",
                    "valley",
                    "harbor",
                    "lake",
                    "falls",
                    "heights",
                    "springs",
                    "port",
                    "ridge",
                    "mountain",
                }
            ):
                s += " " + nxt
                i += 1
            elif (
                nxt in ("-", "‑", "–") and i + 1 < len(toks) and candidate(toks[i + 1])
            ):
                s += nxt + toks[i + 1]
                i += 2
            elif (
                nxt in ("of", "de", "del", "van", "von", "la", "da", "dos")
                and i + 1 < len(toks)
                and candidate(toks[i + 1])
            ):
                s += " " + nxt + " " + toks[i + 1]
                i += 2
            else:
                break
        key = s.casefold()
        if key not in lookup:
            lookup[key] = len(names)
            names.append(s)
        seq.append(len(words) - 1 + lookup[key])
    if len(names) > 129 or not 1 <= len(seq) <= 512:
        raise ValueError("Limit 128 symbols and 1 to 512 tokens")
    bank = t.full((129, 129), 256, dtype=t.long)
    for i, s in enumerate(names):
        raw = s.encode()
        if len(raw) > 128:
            raise ValueError("Limit 128 bytes per symbol")
        bank[i, : len(raw)] = t.tensor(list(raw))
    return t.tensor(seq, dtype=t.long), bank
