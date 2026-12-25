# Quill

Quill compiles a small factual question-answering model from a controlled English brief. It writes a vocabulary, numeric weights and a TorchScript graph without fitting data, running an optimizer or importing pretrained parameters.

The experiment asks how far deliberately written weights can go. V6 can follow up to four relationships, compare two subjects and generate a short explanation from the facts it selected. It uses authored language features and sentence patterns. General conversation, open-ended writing and coding remain research goals.

## Try it

Run from the repository root. Tested on CPU with Python 3.12 and PyTorch 2.8.0. After installing dependencies, the examples and tests work offline.

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m quill build artifacts/teams "Track manager using cues manager,boss; Track city using cues city,town"
python -m quill ask artifacts/teams "Mira's boss is Dylan. Mira's city is Paris. Dylan's city is London. What is Mira's manager's city?" --explain
~~~

> Mira’s manager is Dylan. Dylan’s city is London.

Without `--explain` the answer is `London`. Change Dylan’s city or remove the fact to test the dependency. Each invocation reads a fresh prompt.

~~~sh
python -m quill build artifacts/home "Track where people live"
python -m quill ask artifacts/home "Where does Lina Gómez live? Lina Gómez moved from Riga to São Paulo."
~~~

The answer is `São Paulo`. Build into a new directory each time. Each directory contains `model.pt`, `vocab.json` and `manifest.json`. Only load models you trust.

## What the compiler writes

- **Brief.** Choose the residence preset or declare up to 16 fields. Each field follows `Track FIELD using cues WORD,WORD`. Separate declarations with a semicolon. Use distinct single-word cues. Unsupported briefs raise an error.
- **Tokenizer.** The build generates a vocabulary. Shared host code splits words, groups likely names and allocates local IDs with UTF-8 spellings. This heuristic can mistake ordinary words for names or split a place incorrectly.
- **Weights and graph.** The compiler creates lexical feature vectors, role scores, field indicators and output patterns. The graph groups clauses, resolves a limited set of references, scores assertions, suppresses some non-assertions and follows the requested fields. The custom graph unrolls four reads. The residence preset uses one.
- **Output.** The graph selects a spelling or an answer such as unknown. A tensor module combines fixed phrases and selected slots into UTF-8 byte tokens. These explanations describe the selected path. They can inherit interpretation errors.

The authored program supplies much of the behavior. Vocabulary size, graph bytes and buffer counts are different measurements. This is a custom tensor architecture. It does not claim equivalence to a general-purpose trained language model or a speedup at matched quality.

## Reproduce the results

~~~sh
python -m checks.verify
~~~

The verifier builds from scratch inside a temporary directory. It checks observed counts against [the recorded results](checks/expected.json), including known failures. No checkpoints or datasets need to be downloaded. A successful run means the counts reproduced. It does not mean every answer was right.

| Probe | Result | Interpretation |
| --- | ---: | --- |
| Multi-word names and places | 27/50 initially, 48/50 after revision | Tokenizer regression suite |
| Additional handwritten residence questions | 12/30 | Fresh wording exposed remaining gaps |
| Relationship paths | 360/360 | Generated one-to-four-step cases |
| Multiple fields | 200/200 | Repeated forms with randomized identifiers |
| Explanation strings | 720/720 | Expected path, correction or missing link |
| Simulated CLI requests, revised model | 375/400 | Previously inspected paraphrase family |
| Simulated CLI requests, new paraphrases | 400/400 | Four operation families with randomized commands and flags |

The fixtures share patterns. Counts are internal diagnostics. See [the experiment notes](EXPERIMENTS.md) for failure examples and measurement boundaries.

## Limits

Use short English statements, distinct names and one explicit question. Each call accepts up to 512 input tokens after grouping, 128 local identifiers and 128 UTF-8 bytes per identifier. The system can return an incomplete or wrong answer without warning. Nicknames, unusual punctuation, competing references and questions with multiple intents are particularly fragile.

The CLI experiment is separate. It maps synthetic manuals and requests to argument vectors in an in-memory simulator. It never runs commands. It does not demonstrate real shell use.
