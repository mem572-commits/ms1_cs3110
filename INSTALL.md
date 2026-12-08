# Installing OcamlGPT

This guide takes you from a fresh download to training a model and generating
text. It takes about 15 minutes; most of that is opam compiling OCaml in step 2.

## Supported setup

| | |
|---|---|
| Operating systems | Linux and macOS. On Windows, use WSL2 (Ubuntu) and run every command in the WSL terminal. |
| OCaml | 5.3.0 |
| Packages | `dune` (3.0 or newer), `ounit2`, `qcheck-core`, `qcheck-ounit`. `bisect_ppx` is optional (only for coverage). |
| No system libraries, network access, or external services are needed. | |

Setup we tested these instructions on: Windows 11 with WSL2 running Ubuntu
26.04 LTS, opam 2.5.0, OCaml 5.3.0, dune 3.24.2, ounit2 2.2.7, qcheck 0.91.

## 1. Get the code

Either unzip `source.zip`, or clone the repository:

```bash
git clone https://github.com/mem572-commits/ms1_cs3110.git
```

Then move into the project root, the folder that contains `dune-project`.
**Run every command in this guide from that folder.**

```bash
cd ms1_cs3110
```

## 2. Create an opam switch

You need opam 2.1 or newer. If `opam --version` fails, install opam first
(https://opam.ocaml.org/doc/Install.html) and run `opam init`.

Create a fresh switch named `ocamlgpt` with OCaml 5.3.0, and activate it in
this terminal:

```bash
opam switch create ocamlgpt 5.3.0
```

```bash
eval $(opam env --switch=ocamlgpt)
```

The `eval` line only affects the current terminal. Run it again in any new
terminal before building.

## 3. Install the OCaml packages

```bash
opam install -y dune ounit2 qcheck-core qcheck-ounit
```

Optional, only needed to measure test coverage:

```bash
opam install -y bisect_ppx
```

## 4. Build and run the tests

```bash
dune build
```

```bash
dune test
```

`dune build` should print nothing. `dune test` runs four test suites and
prints a line of dots and a summary for each, all ending in `OK`:

```
Ran: 40 tests in: ... seconds.      (test_cli: the ocamlgpt program end to end)
OK
Ran: 47 tests in: ... seconds.      (test_ngram: the n-gram model)
OK
Ran: 94 tests in: ... seconds.      (test_neural: matrices and the neural model)
OK
Ran: 116 tests in: ... seconds.     (test_ocamlgpt: text processing)
OK
```

The suites run in parallel, so they can print in any order.

## 5. Try it

The training texts are included in `data/`, so nothing needs to be
downloaded:

- `data/sample.txt`: four short lines (195 characters), handy for quick checks.
- `data/alice.txt`: *Alice's Adventures in Wonderland* by Lewis Carroll
  (about 145,000 characters), a public-domain text from Project Gutenberg.

**Generate text from the small sample.** This trains a model that looks at
the last 3 characters, then writes 120 characters after the prompt `the`:

```bash
dune exec ocamlgpt -- data/sample.txt -k 3 -n 120 -seed 3110 -prompt "the"
```

You should see exactly:

```
n-gram model: context 3, vocabulary 29, seed 3110

the lazy dog from the dog fox runs the quick brown fox and the quick fox runs to the fox runs the dog fox and the fox jumps
```

The same seed always gives the same text. Change `-seed` to get different
text.

**Generate text from a whole book.** With a longer context (6 characters)
and much more training text, the output looks like English:

```bash
dune exec ocamlgpt -- data/alice.txt -k 6 -n 300 -prompt "Alice "
```

The output starts with:

```
n-gram model: context 6, vocabulary 71, seed 3110

Alice could see how the Dodo
said, just sugar my hair."
```

**Train the neural model.** `-model neural` trains a one-layer neural
network instead of counting. It prints the average loss after each pass over
the text (`-epochs`, default 10), which should go down every time, then the
generated text:

```bash
dune exec ocamlgpt -- data/sample.txt -model neural -k 3 -n 120 -prompt "the"
```

The output starts with:

```
neural model: context 3, vocabulary 29, seed 3110
epoch 1: average loss 2.4501
epoch 2: average loss 2.0639
...
epoch 10: average loss 0.9858
```

On the whole book, use a smaller learning rate and save the trained model
(this takes a few seconds):

```bash
dune exec ocamlgpt -- data/alice.txt -model neural -k 3 -epochs 5 -lr 0.05 -prompt "Alice" -save alice.model
```

The loss goes from about 2.21 to 2.13. The saved model can then generate
without training again. With the same prompt and seed it prints the same
text as the run that saved it:

```bash
dune exec ocamlgpt -- -model neural -load alice.model -prompt "Alice"
```

**Type your own prompts.** The model trains once, then continues each prompt
you type. Press Ctrl-D to quit:

```bash
dune exec ocamlgpt -- data/alice.txt -k 5 -interactive
```

**See an error message.** Bad input gives a one-line error and exit code 1,
not a crash:

```bash
dune exec ocamlgpt -- nope.txt
```

prints `Error: File not found: nope.txt`.

Run `dune exec ocamlgpt -- -help` to list every option. `README.md` explains
them.

### Using your own text

Any plain-text file works (`.txt`, saved as UTF-8 or ASCII), with Windows or
Unix line endings. The program converts curly quotes, dashes and accented
letters to plain ASCII. A file with other characters, such as emoji or
Chinese text, is rejected with the line and column of the first one. For
example, `dune exec ocamlgpt -- test/fixtures/cjk.txt` reports line 2,
column 1. A few kilobytes of text is the minimum for interesting output.

## 6. Other checks (optional)

The neural-model benchmark (about 15 seconds) times matrix multiplication,
then trains the neural model on 90% of `data/alice.txt` with context lengths
1 to 4 and prints a table comparing the validation loss and accuracy of the
neural and n-gram models (see `docs/NEURAL_MODEL.md`):

```bash
dune exec bench/neural_bench.exe
```

The n-gram evaluation prints the n-gram model's validation loss for each
context length and choice of interpolation weights:

```bash
dune exec bench/ngram_eval.exe
```

Test coverage (needs `bisect_ppx` from step 3) writes an HTML report to
`_coverage/index.html`:

```bash
dune test --force --instrument-with bisect_ppx
```

```bash
bisect-ppx-report html --coverage-path _build/default/test
```

## Troubleshooting

- **`dune: command not found`, or `Unbound module OUnit2`.** The switch is not
  active in this terminal. Run `eval $(opam env --switch=ocamlgpt)` again.
- **`Error: File not found: data/sample.txt`.** You are not in the project
  root. `cd` to the folder that contains `dune-project`.
- **`opam switch create` says the switch already exists.** Use it with
  `opam switch ocamlgpt`, then continue from the `eval` line.

## Installation check

These instructions were followed from a fresh clone and a fresh opam switch.

| | Author's check | Teammate check |
|---|---|---|
| Name | Matt Zhu (hz754), the author | Nicholas Arana (nea43), tester|
| Operating system | Windows 11, WSL2 Ubuntu 26.04 LTS | macOS 26.6.2, Apple M1 (arm64) |
| OCaml version | 5.3.0 | 5.3.0 |
| Date | 2026-12-06 | 2026-12-06 |
| Result | All steps worked as written | All steps worked |
| Changes made to these instructions | None | None |
