# V6 experiment notes

## Why two residence results differ

The first multi-word build treated “New” and “City” as reserved words. It sometimes returned “York” for “New York City”. Revising the lexical grouping rules improved the 50-prompt suite from 27 correct to 48. Both remaining failures involve a nickname and lowercase reference. The verifier runs the revised code. The initial count is historical.

A separate 30-prompt check then returned 12 correct. For example, “Dr. Lena Reed has her permanent residence in St. Louis. Where is Dr. Lena Reed based?” returned unknown. The model also cut off a hyphenated geographic name. These failures matter more for transfer than another run with new names in familiar sentences.

## Where to inspect the mechanism

- [compiler.py](quill/compiler.py) parses the brief and assembles the traced model.
- [adapter.py](quill/adapter.py) and [lexicon.py](quill/lexicon.py) implement the shared tokenizer and authored language features.
- [network.py](quill/network.py) constructs the tensor operations for role selection, reference, memory and comparison.
- [realize.py](quill/realize.py) emits byte strings. Its checks include 1,000 randomized Unicode and slot-order cases.
- [evidence.py](checks/evidence.py) checks 240 paths under three conditions. Replacing the terminal fact must change the explanation. Removing a required fact must trigger an insufficient-evidence response.
- [cold6.py](checks/cold6.py) contains the harder residence prompts. The fixtures are now public development data. Use new independently authored structures to assess future transfer.

## CLI study

The host parses a fixed help layout and provides token IDs for commands, option descriptions and the request. The solver uses generated role weights to score intents, select values and assign them to options. The host turns the selected indices into strings. The simulator checks the operation and arguments independently, allowing different flag orders. Only help text and request text reach the solver.

The four operation types concern inventory, travel duration, service alerts and opening hours. Commands and flags change every fixture. When “open” served as a time-related verb the first version sometimes interpreted it as an alert status. The revision restricts literal values to roles offered by the selected command. The first model scored 353/400 on the original forms and 285/400 on alternate forms. The revised solver scored 400/400 and 375/400 respectively. It also passed 400 new paraphrases and abstained on 400 requests with one argument removed. These controlled tasks use a small family of authored meanings, vocabulary and manual layouts.

## Next experiments

1. Separate abbreviations from sentence boundaries, and measure both newly solved and newly broken cases.
2. Require the system to retain alternative entity bindings when a nickname or pronoun could refer to multiple people.
3. Test command selection with unfamiliar operations, missing manual sections and semantically similar distractors.
4. Compare against conventional code and named small models under the same evidence, latency and memory budgets.
