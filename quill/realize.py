"""Compile literal and slot patterns to a traced byte-token realizer.

A slot is a row of 129 int64 tokens. Its first EOS ends its spelling.
Provided spellings must be valid UTF-8 bytes. The result contains up to
max_bytes data tokens followed by a single EOS. If the cap overlaps a code
point, the complete prefix before that code point is returned.
"""

import torch
from torch import nn

EOS = 256
SLOT_WIDTH = 129


class PhraseRealizer(nn.Module):
    def __init__(self, slot_indices, literal_tokens, max_bytes):
        super().__init__()
        self.register_buffer("slot_indices", slot_indices)
        self.register_buffer("literal_tokens", literal_tokens)
        self.register_buffer(
            "empty_slot", torch.full((1, SLOT_WIDTH), EOS, dtype=torch.int64)
        )
        self.register_buffer("eos", torch.full((1,), EOS, dtype=torch.int64))
        extra_width = literal_tokens.shape[-1] - SLOT_WIDTH
        self.register_buffer(
            "slot_padding", torch.full((1, extra_width), EOS, dtype=torch.int64)
        )
        self.max_bytes = max_bytes

    def forward(self, pattern_index, slots):
        """Accept a scalar int64 pattern index and an [N, 129] int64 slot bank."""
        pattern = pattern_index.reshape(1)
        indices = self.slot_indices.index_select(0, pattern).squeeze(0)
        constants = self.literal_tokens.index_select(0, pattern).squeeze(0)
        spellings = torch.cat((self.empty_slot, slots), dim=0).index_select(0, indices)
        spelling_padding = self.slot_padding.expand_as(constants[:, SLOT_WIDTH:])
        spellings = torch.cat((spellings, spelling_padding), dim=1)
        tokens = torch.where(indices.unsqueeze(1) == 0, constants, spellings)
        before_eos = (tokens == EOS).cumsum(dim=1) == 0

        # The sentinel serves as a code-point boundary even for all-empty input.
        data = torch.cat((tokens[before_eos], self.eos))
        positions = torch.ones_like(data).cumsum(dim=0) - 1
        continuation = (data >= 0x80) & (data <= 0xBF)
        boundaries = (positions <= self.max_bytes) & ~continuation
        end = torch.where(boundaries, positions, 0).amax()
        return torch.cat((data[positions < end], self.eos))


def create(patterns, max_bytes=384):
    """Compile string literals and nonnegative slot indices to fixed tensors."""
    if not patterns:
        raise ValueError("At least one pattern is required")
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("max_bytes must be a nonnegative integer")

    encoded = []
    width = SLOT_WIDTH
    for pattern in patterns:
        segments = []
        for segment in pattern:
            if isinstance(segment, str):
                spelling = segment.encode("utf-8")
                width = max(width, len(spelling))
                segments.append(spelling)
            elif type(segment) is int and segment >= 0:
                segments.append(segment)
            else:
                raise ValueError(
                    "Segments must be strings or nonnegative integer slot indices"
                )
        encoded.append(segments)

    segment_count = max(1, max(map(len, encoded)))
    slot_indices = torch.zeros((len(encoded), segment_count), dtype=torch.int64)
    literal_tokens = torch.full(
        (len(encoded), segment_count, width), EOS, dtype=torch.int64
    )
    for pattern_id, pattern in enumerate(encoded):
        for segment_id, segment in enumerate(pattern):
            if isinstance(segment, bytes):
                literal_tokens[pattern_id, segment_id, : len(segment)] = torch.tensor(
                    list(segment), dtype=torch.int64
                )
            else:
                slot_indices[pattern_id, segment_id] = segment + 1
    return PhraseRealizer(slot_indices, literal_tokens, max_bytes)


def _self_test():
    from random import Random

    def slot_bank(spellings):
        rows = torch.full((len(spellings), SLOT_WIDTH), EOS, dtype=torch.int64)
        for row, text in zip(rows, spellings):
            raw = text.encode()
            row[: len(raw)] = torch.tensor(list(raw), dtype=torch.int64)
        return rows

    def reference(pattern, spellings, cap):
        text = "".join(
            spellings[item] if isinstance(item, int) else item for item in pattern
        )
        prefix = text.encode()[:cap].decode(errors="ignore")
        return [*prefix.encode(), EOS]

    def verify(module, traced, patterns, pattern_id, spellings, cap):
        index = torch.tensor(pattern_id, dtype=torch.int64)
        bank = slot_bank(spellings)
        target = reference(patterns[pattern_id], spellings, cap)
        assert module(index, bank).tolist() == target
        assert traced(index, bank).tolist() == target

    fixed = [[], [1, "→", 0], [0, 1, 0], ["a" * 135, 1], ["🧭", 2]]
    for cap in (0, 2, 6, 135, 384):
        module = create(fixed, cap)
        traced = torch.jit.trace(module, (torch.tensor(0), slot_bank([])))
        for pattern_id in range(len(fixed)):
            verify(module, traced, fixed, pattern_id, ["東京", "", "🙂" * 32], cap)
        verify(module, traced, fixed, 0, [], cap)

    rng = Random(593311)
    alphabet = ("a", "Z", " ", "é", "東京", "→", "e\u0301", "🧭", "\0")
    segment_pool = [0, 1, 2, 3, 4, "", " ", ", ", "é", "→", "東京", "🧭", "x" * 65]
    patterns = [rng.choices(segment_pool, k=rng.randrange(12)) for _ in range(100)]
    cap = 79
    module = create(patterns, cap)
    traced = torch.jit.trace(module, (torch.tensor(0), slot_bank([""] * 5)))
    for _ in range(1000):
        pattern_id = rng.randrange(len(patterns))
        spellings = [
            "".join(rng.choices(alphabet, k=rng.randrange(18)))
            for _ in range(rng.randrange(5, 12))
        ]
        verify(module, traced, patterns, pattern_id, spellings, cap)
    print(
        "Phrase realizer checks passed (30 fixed and 1,000 generated cases, eager and traced)."
    )


if __name__ == "__main__":
    _self_test()
