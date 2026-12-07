# OcamlGPT

A command-line program for training small character-level language models
from scratch in OCaml. You give it a plain-text file, it fits a model on that
text, and it generates new text from a starting prompt.

It has two models: an n-gram model that counts which character usually comes
next, and a small neural network that learns it through training.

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
dune exec ocamlgpt -- <training-file> [-model ngram|neural] [-k CONTEXT] [-n LENGTH] [-seed SEED] [-prompt TEXT] [-epochs EPOCHS] [-lr RATE] [-interactive]
```

| Option | Meaning | Default |
|--------|---------|---------|
| `-model` | Which model to use: `ngram` or `neural` | `ngram` |
| `-k` | Context length: how many previous characters the model looks at | 3 |
| `-n` | Number of characters to generate | 200 |
| `-seed` | Random seed. The same seed always gives the same text | 3110 |
| `-prompt` | Starting text. Must be at least `-k` characters, using only characters from the training file | The first `-k` characters of the file |
| `-epochs` | Neural model only: how many times it goes through the text | 5 |
| `-lr` | Neural model only: learning rate, or how big each adjustment is | 0.05 |
| `-interactive` | Type prompts one at a time. Cannot be used with `-prompt` | off |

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
dune exec ocamlgpt -- data/alice.txt -model neural -prompt "Alice "
```

It prints the loss after each epoch, then the generated text. This takes about
a minute.

To type your own prompts:

```bash
dune exec ocamlgpt -- data/alice.txt -k 5 -interactive
```

The model trains once, then continues each prompt you type. Prompts can be
shorter than `-k`. Press Ctrl-D to quit.

If something is wrong with the input, such as a file that does not exist, a
prompt that is too short, or a character the training text never uses, the
program prints `Error: ...` and exits with code 1. Leaving out the training
file or using an unknown option exits with code 2. `-help` lists the options.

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

The benchmarks are separate. The first trains the neural model and prints its
loss. The second prints the n-gram model's validation loss on `data/alice.txt`
for each context length:

```bash
dune exec bench/neural_bench.exe
dune exec bench/ngram_eval.exe
```

## Design docs

- `docs/TEXT_PROCESSING.md`: `Vocab` and `Corpus`
- `docs/NGRAM_MODEL.md`: the n-gram model
- `docs/NEURAL_MODEL.md`: `Matrix` and the neural model
