# OcamlGPT

A command-line program for training small character-level language models
from scratch in OCaml. You give it a plain-text file, it fits a model on that
text, and it generates new text from a starting prompt.

There are two models to choose from: a character n-gram model (the default),
which counts which character follows each context, and a one-layer neural
model, which learns weights by gradient descent and reports its training loss.
A trained neural model can be saved to a file and loaded again later.

Authors:

Matheo Muecke (mem572)
Matt Zhu (hz754)
Nicholas Arana (nea43)
Alejandro Lilienthal-Gerson (al2594)

## Setup

Needs OCaml 5 and dune. Install the test libraries with:

```bash
opam install ounit2 qcheck-core qcheck-ounit
```

Then build from the repository root:

```bash
dune build
```

## Running

```bash
dune exec ocamlgpt -- <training-file> [-model ngram|neural] [-k CONTEXT] [-n LENGTH] [-seed SEED] [-prompt TEXT]
```

| Option | Meaning | Default |
|--------|---------|---------|
| `-model` | `ngram` or `neural` | `ngram` |
| `-k` | Context length: how many previous characters the model looks at | 3 |
| `-n` | Number of characters to generate | 200 |
| `-seed` | Random seed. The same seed always gives the same text | 3110 |
| `-prompt` | Starting text. Must be at least `-k` characters, using only characters from the training file | The first `-k` characters of the file |

Example:

```bash
dune exec ocamlgpt -- data/sample.txt -k 3 -n 200 -seed 3110 -prompt "the"
```

prints a line with the settings, then the prompt followed by 200 generated
characters:

```
n-gram model: context 3, vocabulary 29, seed 3110

the lazy dog from the dog fox runs the quick brown fox and the quick fox runs to the fox runs the dog fox and the fox jumps in the dog.
the fox jumps in the fox and the old stone wall cat wall.
fbpcqvtuk
```

The random characters at the end happen when the model reaches a context it
never saw in training (see `docs/NGRAM_MODEL.md`).

### Neural model

```bash
dune exec ocamlgpt -- data/alice.txt -model neural -k 3 -epochs 5 -lr 0.05 -n 200 -prompt "Alice" -save alice.model
```

trains the neural model for 5 passes over the text (a few seconds), printing
the average loss after each pass, then generates text. These options only
apply to the neural model:

| Option | Meaning | Default |
|--------|---------|---------|
| `-epochs` | Number of passes over the training text | 10 |
| `-lr` | Learning rate: how big each training step is. Large texts need smaller rates (0.05 for `alice.txt`); too large a rate makes the loss stall | 0.1 |
| `-save` | Save the trained model to this file | not saved |
| `-load` | Load a saved model instead of training (give no training file) | |

A saved model keeps its vocabulary and context length, so it can generate
without the training file. A prompt is required, since there is no training
text to take one from:

```bash
dune exec ocamlgpt -- -model neural -load alice.model -prompt "Alice" -n 200
```

With the same `-seed` and `-prompt`, this prints the same text as the run
that saved the model. See `docs/NEURAL_MODEL.md` for how the model works.

If something is wrong with the input, such as a missing file, a prompt that is
too short, or a character the training text never uses, the program prints
`Error: ...` and exits with code 1. Giving no training file, a bad option, or
`-save`/`-load` without `-model neural` exits with code 2. `-help` lists the
options.

## Testing

```bash
dune test
```

runs every test suite:

| File | What it tests |
|------|---------------|
| `test/test_ocamlgpt.ml` | Text processing: `Vocab` and `Corpus` |
| `test/test_ngram.ml` | The n-gram model: counts, probabilities, sampling, generation |
| `test/test_neural.ml` | `Matrix` and the neural model |
| `test/test_cli.ml` | End to end: runs the `ocamlgpt` program with both models and checks its output and exit code |

The neural model benchmark is separate:

```bash
dune exec bench/neural_bench.exe
```

## Design docs

- `docs/TEXT_PROCESSING.md`: `Vocab` and `Corpus`
- `docs/NGRAM_MODEL.md`: the n-gram model
- `docs/NEURAL_MODEL.md`: `Matrix` and the neural model
