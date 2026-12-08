# OcamlGPT

A command-line program for training small character-level language models
from scratch in OCaml. You give it a plain-text file, it fits a model on that
text, and it generates new text from a starting prompt.

It has two models: an n-gram model that counts which character usually comes
next, and a small neural network that learns it through training. A trained
neural model can be saved to a file and loaded again later.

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
dune exec ocamlgpt -- <training-file> [-model ngram|neural] [-k CONTEXT] [-n LENGTH] [-seed SEED] [-prompt TEXT | -interactive] [-epochs N] [-lr RATE] [-save FILE]
```

| Option | Meaning | Default |
|--------|---------|---------|
| `-model` | Which model to use: `ngram` or `neural` | `ngram` |
| `-k` | Context length: how many previous characters the model looks at | 3 |
| `-n` | Number of characters to generate | 200 |
| `-seed` | Random seed. The same seed always gives the same text | 3110 |
| `-prompt` | Starting text. Must be at least `-k` characters, using only characters from the training file | The first `-k` characters of the file |
| `-interactive` | Type prompts one at a time. Cannot be used with `-prompt` | off |
| `-epochs` | Neural model only: how many times it goes through the text | 10 |
| `-lr` | Neural model only: learning rate, or how big each adjustment is. Large texts need smaller rates (0.05 for `alice.txt`) | 0.1 |
| `-save` | Neural model only: save the trained model to this file | not saved |
| `-load` | Neural model only: load a saved model instead of training (give no training file) | |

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
a small.
```

If the model reaches a context it never saw in training, it uses shorter
contexts instead (see `docs/NGRAM_MODEL.md`).

To use the neural model:

```bash
dune exec ocamlgpt -- data/alice.txt -model neural -epochs 5 -lr 0.05 -prompt "Alice" -save alice.model
```

It prints the loss after each epoch, then the generated text. This takes a few
seconds. To use the saved model without training again:

```bash
dune exec ocamlgpt -- -model neural -load alice.model -prompt "Alice"
```

With the same `-seed` and `-prompt`, this prints the same text as the run that
saved the model. A saved model has no training text, so it needs `-prompt` or
`-interactive`.

To type your own prompts:

```bash
dune exec ocamlgpt -- data/alice.txt -k 5 -interactive
```

The model trains once, then continues each prompt you type. Prompts can be
shorter than `-k`. Press Ctrl-D to quit. This works with `-model neural` and
`-load` too.

If something is wrong with the input, such as a file that does not exist, a
prompt that is too short, or a character the training text never uses, the
program prints `Error: ...` and exits with code 1. Leaving out the training
file, using an unknown option, or combining options that do not go together
exits with code 2. `-help` lists the options.

## Testing

```bash
dune test
```

runs every test suite:

| File | What it tests |
|------|---------------|
| `test/test_ocamlgpt.ml` | Text processing: `Vocab` and `Corpus` |
| `test/test_ngram.ml` | The n-gram model: counts, probabilities, interpolation, loss, sampling, generation |
| `test/test_neural.ml` | `Matrix` and the neural model |
| `test/test_cli.ml` | End to end: runs the `ocamlgpt` program with both models and in interactive mode, and checks its output and exit code |

The benchmarks are separate. The first compares the two models on
`data/alice.txt`. The second prints the n-gram model's validation loss for each
context length and choice of interpolation weights:

```bash
dune exec bench/neural_bench.exe
dune exec bench/ngram_eval.exe
```

## Design docs

- `docs/TEXT_PROCESSING.md`: `Vocab` and `Corpus`
- `docs/NGRAM_MODEL.md`: the n-gram model
- `docs/NEURAL_MODEL.md`: `Matrix` and the neural model
