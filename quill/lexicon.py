"""Case-preserving word tokens and an English semantic feature lexicon.

Each recognized word has an authored, potentially multi-tag feature vector.
A tag can offer evidence for a construction without settling its meaning in
context. In particular, a possessive and a contraction can both use "'s".
"""

import re
import unicodedata

# Keep Unicode words whole, including internally apostrophized names. Split
# recognized grammatical suffixes separately after identifying a word.
NEGATIVE_SUFFIX = re.compile(r"(?i)n['’]t$")
APOSTROPHE_SUFFIX = re.compile(r"(?i)['’](?:s|m|re|ve|d|ll)$")

WORDS_BY_TAG = {
    "residence": """
        live lives lived living reside resides resided residing resident residents
        residence residences home homes base based address addresses domicile domiciled inhabits inhabit
        inhabited dwelling dwell dwells dwelt
    """,
    "relocation": """
        move moves moved moving relocate relocates relocated relocating relocation
        settle settles settled settling immigrate immigrates immigrated immigrating
        emigrate emigrates emigrated emigrating transfer transfers transferred
        transferring resettle resettles resettled resettling
    """,
    "visiting": """
        visit visits visited visiting visitor visitors tour tours toured touring
        vacation vacations vacationed vacationing holiday holidays holidayed
        holidaying trip trips travelled traveled traveling travelling travel travels
        commute commutes commuted commuting
    """,
    "work": """
        work works worked working employee employees employed employment job jobs
        office offices commute commutes commuted commuting employer employers
    """,
    "negation": "no not never n't neither nor without nowhere nobody nothing cannot",
    "temporal": """
        before after ago since until during while then now currently formerly
        previously recently yesterday today tomorrow tonight later earlier soon
        already still once last next present former current formerly presently
        meanwhile subsequently immediately eventually time times year years month
        months week weeks day days morning evening night january february march
        april may june july august september october november december
    """,
    "past": """
        did was were had former formerly previously yesterday earlier ago last
        lived resided dwelt inhabited relocated settled immigrated emigrated
        transferred resettled visited toured vacationed holidayed travelled traveled
        commuted worked employed said told reported claimed stated mentioned wrote
        written heard believed thought understood indicated noted announced
    """,
    "present": """
        am is are do does has have currently now today present current presently
        live lives reside resides dwell dwells inhabit inhabits work works
        visits visit travels travel commute commutes
    """,
    "future": "will shall 'll wo sha tomorrow next soon later upcoming",
    "conditional": "if unless provided supposing assuming whether would 'd could might",
    "report": """
        say says said tell tells told report reports reported reporting claim claims
        claimed claiming state states stated stating mention mentions mentioned write
        writes wrote written hear hears heard believe believes believed think thinks
        thought understand understood indicate indicates indicated note notes noted
        announce announces announced according alleged allegedly reportedly
    """,
    "location": "in at on near around within inside outside from to into out there here",
    "source": "from out",
    "destination": "to into toward towards onto",
    "conjunction": "and or nor but yet while whereas although though then",
    "contrast": "but yet while whereas although though however nevertheless instead",
    "possessive": "'s ' my your his her its our their whose mine yours hers ours theirs",
    "contraction": "n't 's 'm 're 've 'd 'll",
    "pronoun": "i me you he him she her it we us they them who whom somebody someone nobody",
    "person_ref": "i me you he him she her we us they them who whom somebody someone nobody",
    "auxiliary": """
        am is are was were be being been do does did have has had can ca could may
        might shall sha should will wo would must 's 'm 're 've 'd 'll
    """,
}


def _key(word):
    return word.casefold().replace("’", "'")


def _build_lexicon():
    table = {}
    for tag, entries in WORDS_BY_TAG.items():
        for word in entries.split():
            table.setdefault(word, set()).add(tag)
    return {word: frozenset(tags) for word, tags in table.items()}


LEXICON = _build_lexicon()


def _word_end(text, start):
    end = start + 1
    while end < len(text):
        char = text[end]
        if char.isalnum() or unicodedata.category(char).startswith("M"):
            end += 1
        elif char in "'’" and end + 1 < len(text) and text[end + 1].isalnum():
            end += 1
        else:
            break
    return end


def tokenize(text):
    """Split words, punctuation and English suffixes, retaining original case."""
    tokens = []
    cursor = 0
    while cursor < len(text):
        char = text[cursor]
        end = _word_end(text, cursor) if char.isalnum() else cursor + 1
        if not char.isspace():
            tokens.append(text[cursor:end])
        cursor = end

    split_tokens = []
    for token in tokens:
        suffix = NEGATIVE_SUFFIX.search(token) or APOSTROPHE_SUFFIX.search(token)
        if suffix and suffix.start():
            split_tokens.extend((token[: suffix.start()], token[suffix.start() :]))
        else:
            split_tokens.append(token)
    return split_tokens


def vocabulary():
    """Return canonical lowercase spellings in stable order."""
    return sorted(LEXICON)


def features(word):
    """Return a fresh set of the word's case-insensitive semantic tags."""
    return set(LEXICON.get(_key(word), ()))


def _self_test():
    assert tokenize("MAYA’s home isn’t in Oslo, is it?") == [
        "MAYA",
        "’s",
        "home",
        "is",
        "n’t",
        "in",
        "Oslo",
        ",",
        "is",
        "it",
        "?",
    ]
    assert tokenize("They’ll say O'Neill WON'T move.") == [
        "They",
        "’ll",
        "say",
        "O'Neill",
        "WO",
        "N'T",
        "move",
        ".",
    ]
    assert tokenize("E\u0301va and 你们 both worked.") == [
        "E\u0301va",
        "and",
        "你们",
        "both",
        "worked",
        ".",
    ]
    assert tokenize("workers’ offices ('closed')") == [
        "workers",
        "’",
        "offices",
        "(",
        "'",
        "closed",
        "'",
        ")",
    ]
    assert tokenize("") == []
    assert features("ReLoCaTeD") == {"relocation", "past"}
    assert features("moved") == {"relocation"}
    assert "resident" in vocabulary() and "address" in vocabulary()
    assert features("’S") == {"possessive", "contraction", "auxiliary"}
    sentence = "If she moved last year, Jo reported she wouldn't work or visit."
    expected = {
        "conditional",
        "pronoun",
        "person_ref",
        "relocation",
        "past",
        "temporal",
        "report",
        "auxiliary",
        "negation",
        "contraction",
        "work",
        "conjunction",
        "visiting",
        "present",
    }
    assert set().union(*(features(token) for token in tokenize(sentence))) == expected
    assert features("Oslo") == set()
    features("work").clear()
    assert "work" in features("work")
    print(f"Lexicon checks passed ({len(LEXICON)} entries, {len(WORDS_BY_TAG)} tags).")


if __name__ == "__main__":
    _self_test()
