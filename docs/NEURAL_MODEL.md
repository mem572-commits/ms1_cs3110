# Neural model and numerical operations

Owner: Matheo Muecke (mem572). Backup: Alejandro Lilienthal (al2594).

This layer is the neural language model in OcamlGPT. It takes the
`(context, target)` examples from `Corpus`, learns to predict the next
character id, and generates new ids that `Vocab` turns back into text. From
the command line it is `-model neural`. The full specs are in
`lib/matrix.mli` and `lib/neural.mli`; this page is the short version.

## Status

| Part | State |
|------|-------|
| `Matrix`: vector and matrix operations | Implemented and tested |
| `Neural`: one-layer model, training, generation | Implemented and tested |
| `Neural.fit`: train from a `Corpus.t`, like `Ngram.fit` | Implemented and tested (MS3) |
| `Neural.save` / `Neural.load` | Implemented and tested (MS3) |
| CLI: `-model neural`, `-epochs`, `-lr`, `-save`, `-load`, `-interactive` | Implemented and tested end to end (MS3) |
| `bench/neural_bench.ml`: speed and training experiments | Implemented, results below |
| Hidden-layer model | Not implemented; see "Limitations" |

## Trying it

```bash
dune exec ocamlgpt -- data/alice.txt -model neural -k 3 -epochs 5 -lr 0.05 -n 200 -prompt "Alice" -save alice.model
dune exec ocamlgpt -- -model neural -load alice.model -prompt "Alice" -n 200
```

The first command trains for 5 passes over `alice.txt` (about 4 seconds),
prints the average loss after each pass, saves the model, and prints the
prompt and 200 generated characters. The second loads the saved model and,
with the same seed and prompt, prints the same text without training again.

## The two modules

| Module | What it is | Main functions |
|--------|------------|----------------|
| `Matrix` | `vec = float array`, `mat = float array array` (row by row) | `zeros`, `random`, `one_hot`, `mat_vec`, `mat_mul`, `add_vec`, `dot`, `softmax`, `argmax` |
| `Neural` | A model that maps a fixed-length context of ids to next-id probabilities | `create`, `of_params`, `fit`, `predict`, `example_loss`, `average_loss`, `train_step`, `train`, `sample_next`, `generate`, `save`, `load` |

### How the model works

With vocabulary size `V` and context length `k`:

1. **Input.** Each of the `k` context ids becomes a one-hot vector of length
   `V`. They are joined end to end into `x`, of length `k * V`
   (`Neural.input_of_context`).
2. **Scores.** `W x + b`, where `W` is `V × (k*V)` and `b` has length `V`.
   Because `x` is one-hot, this is `b` plus one column of `W` per context
   position: column `i*V + ctx.(i)` for position `i`. `Neural.predict` adds
   those `k` columns directly instead of multiplying by all `k*V` entries of
   `x`.
3. **Prediction.** `p = softmax (W x + b)`: one probability per next id
   (`Neural.predict`).
4. **Loss.** `-log p.(target)` (`Neural.example_loss`). A uniform guess
   scores `ln V`.
5. **Training.** Stochastic gradient descent, one example at a time
   (`Neural.train_step`). The gradient of score `j` is `p.(j) - 1` for the
   target and `p.(j)` otherwise. The weight gradient multiplies that by
   `x.(k)`, so only the `k` selected columns of `W` change.

`k = 0` works too: then the model predicts from the bias alone, as a
unigram model.

### Data flow

```
 text file ──Corpus.load──▶ Corpus.t ──Neural.fit ~context ~learning_rate ~epochs ~seed──▶ (model, losses)
                                                                                         │
     saved file ◀──Neural.save──┤                                                        ▼
     saved file ──Neural.load──▶ (model, vocab) ──▶ Neural.generate ──▶ Vocab.decode ──▶ text
```

`bin/main.ml` follows this flow in `train_neural` (train, print losses,
optionally save) and `run_loaded` (generate with a loaded model).

## Rules other parts can rely on

- **Sizes come from `Corpus`.** `Neural.fit` uses
  `Vocab.size (Corpus.vocab c)` as the vocabulary size. Code that calls
  `create` directly should do the same, with the same `k` for
  `Corpus.examples ~context:k`.
- **Two kinds of errors.** User-input problems (missing file, empty text,
  bad context length) are `Corpus.error` results from `fit`. Problems
  reading or writing a model file are `string` results from `save` and
  `load`. `Matrix` and `Neural` raise `Invalid_argument` only for caller
  mistakes: wrong context length, an id out of range, a prompt shorter than
  the context, negative epochs, or mismatched sizes. The CLI checks the
  prompt, length, epochs, and learning rate before training, so a user never
  sees an exception and a mistake is reported right away.
- **Only training changes a model.** `train_step`, `train`, and `fit`
  update weights in place. Everything else, including `weights` and `bias`
  (which return copies), leaves the model unchanged.
- **Seeded and reproducible.** The same seed gives the same initial model,
  and the same `Random.State` gives the same generated text. Saving keeps
  every weight exactly, so a loaded model generates the same text.
- **`generate` returns only the new ids**, not the prompt.

### Saved-model format

A saved model is a text file (spec in `lib/neural.ml`, above `format_tag`):

```
ocamlgpt-neural-1
context <k>
vocab <V> <char code> ... <char code>
<V lines of k*V weights>
<one line of V biases>
```

Characters are stored as their codes (`10` for a newline) and floats in
OCaml's hexadecimal `%h` notation, which reads back to exactly the same
value. `load` checks every part and returns an `Error` naming the problem,
for example `data/sample.txt is not a saved neural model: expected
"ocamlgpt-neural-1"`.

## Design choices

- **The matrix representation is plain and visible.** `float array array`
  is easy to read, test, and print. The model hides its own weights behind
  the abstract `Neural.t`, so other code cannot change them without going
  through training.
- **Weights are updated in place.** Copying a `V × kV` matrix on every
  example would be slow and add nothing. The specs say exactly which
  functions change a model.
- **`of_params` builds a model from exact weights.** Tests use it to check
  predictions against hand-computed values.
- **The model is separate from the CLI.** Everything here can be tested
  without running the program, and `test/test_cli.ml` checks the program
  itself.

## What changed since MS2, and why

- **Prediction and training skip the zeros in `x` (sparse one-hot).** At
  MS2, `predict` built the full `x` and called `Matrix.mat_vec`, and
  `train_step` looped over all `k*V` columns of every row. On `alice.txt`
  (V = 71, k = 3, 144,864 examples), one training pass took **3.27 s** with
  the MS2 code and takes **0.39 s** now, about 8× faster. (Measured by
  timing one pass of `Neural.train_step` over the same examples with the
  MS2 `lib/` and the current `lib/`.) This is what made training on a real
  book practical. `input_of_context` is kept: the tests use it to compute
  the dense formula and check that the fast version gives the same answer.
- **`Neural.fit` mirrors `Ngram.fit`.** At MS2 the CLI would have had to
  call `Corpus.examples`, `create`, and `train` itself. Once Nicholas's
  `Ngram.fit : Corpus.t -> context:int -> (t, Corpus.error) result`
  existed, giving `Neural` a function with the same shape let `bin/main.ml`
  handle both models the same way and report the same `Corpus.error`
  messages. `fit` also takes an optional `on_epoch` function, which the CLI
  uses to print each loss as soon as it is known.
- **Save/load stores character codes, not `Vocab.serialize`.** The MS2
  proposal was to store the `Vocab.serialize` string. That string can
  contain a newline or a space, which would break a line-based format, so
  the file stores each character's code and rebuilds the vocabulary with
  `Vocab.of_chars`. `load` returns `string` errors rather than adding
  model-file cases to `Corpus.error`, which is about training text.
- **The default learning rate went from 0.5 to 0.1.** 0.5 was chosen on
  the 195-character `sample.txt`. On `alice.txt` it makes the loss stall at
  about 2.7. 0.05 reaches 2.13. 0.1 is the default because it works on
  both texts. The README recommends `-lr 0.05` for large texts.

## Results (`bench/neural_bench.ml`)

Run with `dune exec bench/neural_bench.exe` (about 12 seconds). It trains
on the first 90% of `data/alice.txt` and validates on the last 10%, for
5 epochs at learning rate 0.05. Timings are CPU time on an Apple M4
MacBook Pro (OCaml 5.3.0) and will vary by machine.

Baselines: uniform guess `ln 71 = 4.263`; always predicting the character
frequencies (unigram entropy of the training part) `3.154`.

| k | neural train loss | neural validation loss | n-gram validation loss | neural accuracy | n-gram accuracy | time per epoch |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2.500 | 2.467 | 2.538 | 29.6% | 30.4% | 0.46 s |
| 2 | 2.247 | 2.219 | 2.016 | 37.5% | 44.5% | 0.53 s |
| 3 | 2.144 | 2.132 | 1.662 | 39.8% | 54.0% | 0.61 s |
| 4 | 2.101 | 2.102 | 1.512 | 40.3% | 57.6% | 0.68 s |

The n-gram loss uses interpolation with the default weights (see
`docs/NGRAM_MODEL.md`). Accuracy is how often the most likely next character
is the right one on the validation text.

`mat_mul` timings (unchanged from MS2): n = 50 / 100 / 200 / 400 takes
0.0001 / 0.0011 / 0.0135 / 0.103 s, about 8× per doubling, as expected for
n³.

What we learned:

- **The model learns patterns that carry over to new text.** Validation
  loss is far below both baselines and close to the training loss. At MS2,
  on `sample.txt`, the validation loss rose while the training loss fell.
  The larger text fixed that overfitting.
- **Longer contexts help the neural model less and less.** Going from
  k = 1 to 2 gains 0.25 in validation loss, but 3 to 4 gains only 0.03.
- **The n-gram model is better at k ≥ 2, in both loss and accuracy.** At
  k = 1 the neural model has a slightly lower loss. The one-layer model's score for each next character is a sum of
  one column per context position, so each position pushes the prediction
  on its own. It cannot represent "this pair of characters together", which
  is exactly what an n-gram table stores. The neural model gives every
  character a positive probability without needing interpolation, and it
  stores `V*k*V + V` numbers however long the text is. A hidden layer would let it combine
  positions (see "Limitations").

Example output (`-k 3 -epochs 5 -lr 0.05 -prompt "Alice"`, seed 3110):
losses `2.206 → 2.163 → 2.145 → 2.135 → 2.128`, and text such as
`seabefarsaid Alice sar, whing`: real words and punctuation in roughly
English rhythm, but few correct words in a row.

## Validation

### Automated tests (all pass: `dune test`)

`test/test_neural.ml` has 94 tests (52 at MS2). Expected values were worked
out by hand and are written as comments next to each test.

| Area | What is checked | How the expected answers were found |
|------|-----------------|-------------------------------------|
| Matrix (22 tests + 1 property) | `dot`, `mat_vec`, `mat_mul` against hand results; size mismatches and negative sizes raise; `softmax [0; ln 3] = [1/4; 3/4]`; `softmax [1000; 1000]` does not overflow; property: softmax is positive and sums to 1 on 300 random vectors | Worked by hand |
| Shape and input (10) | Sizes from `create`, seeding, copies not shared, one-hot layout, bad context or id raises, context 0 | Worked by hand |
| Exact predictions (8) | Hand-set weights give `p = [1/4; 3/4]` and loss `ln(4/3)`; a new model's loss is about `ln V` | Worked by hand |
| Gradient check (1) | For every weight and bias, the change made by `train_step` matches a central finite difference of the loss within 1e-6 | Numerical derivative, independent of the hand-derived gradient |
| Sparse = dense (2 + 2 properties) | On 300 random models (V 1–5, k 0–3, weights in [-2, 2]), `predict` and `train_step` agree within 1e-12 with the dense formula computed in the test with `Matrix.mat_vec`; hand cases for a repeated id and for which columns change | The dense formula is the model's definition. Breaking the column index on purpose made 3 of these tests fail, so they catch that mistake |
| Learning (4) | On `abcabcabd` with context 2, p(c\|ab) ≈ 2/3, p(d\|ab) ≈ 1/3, p(a\|bc) > 0.9; loss decreases; 0 epochs changes nothing | Counted from the text by hand |
| `fit` (6) | Sizes and one loss per epoch; `on_epoch` is called with each loss; identical to `create` then `train`; negative context and too-short text give the right `Corpus.error`; negative epochs raise | From the spec |
| Save/load (11) | Round trip keeps weights, bias, and vocabulary exactly (including newline and space characters, and k = 0); a hand-written file loads with the values in it; missing, cut-short, extra-number, non-number, no-header, and repeated-character files are `Error`; a wrong vocabulary raises; an unwritable path is `Error` | Hand-written file contents |
| Generation (5) | Output length, ids in range, same seed same output, short prompt raises, a certain prediction is always sampled | From the spec |
| Error cases found with Bisect (21) | See below | From the spec |
| Integration (1) | `Corpus.load` → `Corpus.examples` → `Neural.train` → `Neural.generate` → `Vocab.decode` gives text using only corpus characters | Property of the output |

`test/test_cli.ml` runs the real program. 17 of its 40 tests are for the
neural model, and 6 are for interactive mode. The neural tests check that it
learns `abcabcabc`, the header and one loss line per epoch, loss falling every
epoch on `sample.txt`, first loss below `ln 29`, output length and
characters, same seed same text, **a `-save` run and a `-load` run with the
same seed print the same text**, and exact error messages and exit codes
for a short prompt, negative epochs, learning rate 0 or infinity, `-load` without a
prompt, a file that is not a model, `-save` without `-model neural`, and a
training file together with `-load`.

### Coverage (Bisect)

```bash
dune test --force --instrument-with bisect_ppx
bisect-ppx-report summary --coverage-path _build/default/test --per-file
```

| File | Before | After |
|------|-------:|------:|
| `lib/matrix.ml` | 89.9% | 93.3% |
| `lib/neural.ml` | 84.1% | 92.2% |

The first run showed error branches that no test reached. Some were
untested conditions next to a tested one: `one_hot` was tested with an
index that was too large but never a negative one, and `of_params` with a
wrong column count but never a wrong row count. Others were the new
`predict` length check and most of `load`'s format checks (for example, a
context length larger than the file, which must be rejected before
allocating). Each now has a test in the "coverage" group. Every point Bisect
still reports as unvisited in these two files is the instant just after an
`invalid_arg` or a `raise`, which can never run.

### Manual checks

- `-model neural` on `sample.txt` and `alice.txt`: the loss falls every
  epoch, and the text uses only training characters.
- Errors, each printing one `Error:` line: a missing model file
  (`nope.model: No such file or directory`), `-k 9999`, an unknown
  character in the prompt, an unwritable `-save` path, and `-model bogus`
  (exit 2, from `Arg`).
- `bench/neural_bench.exe -- nope.txt` prints
  `Error: File not found: nope.txt` and exits 1.

## Limitations and known issues

- **No hidden layer.** As the results show, the one-layer model cannot
  combine context positions, so it loses to the n-gram model at k ≥ 2. The planned next step is
  `x -> tanh (W1 x + b1) -> softmax (W2 h + b2)`, with the same finite
  difference gradient check. It was not built because the time went into
  CLI integration, save/load, and validation.
- **The learning rate needs tuning per text.** The default 0.1 works for
  both included texts, but 0.5 stalls on `alice.txt`. There is no
  automatic schedule or early stopping.
- **Padding is only used in interactive mode.** Without `-interactive`, a
  prompt needs at least `k` characters.
- **Saved models are large.** `V*k*V` weights as text: about 330 KB for
  `alice.txt` with k = 3.
