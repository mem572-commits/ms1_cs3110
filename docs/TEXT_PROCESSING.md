# Text processing and dataset handling

Owner: Matt Zhu (hz754). Backup: Nicholas Arana (nea43).

This layer turns a text file into numbers that models can use, and turns
model output back into text. The full specs are in `lib/vocab.mli` and
`lib/corpus.mli`; this page is the short version.

## The two modules

| Module   | What it is | Main functions |
|----------|------------|----------------|
| `Vocab`  | A mapping between characters and ids `0 .. size - 1` | `of_string`, `size`, `encode`, `decode`, `try_encode`, `char_of_id`, `id_of_char`, `serialize` |
| `Corpus` | A training text plus its `Vocab` and its ids | Loading: `load`, `read_file`, `normalize`, `to_ascii`, `of_string`. Data: `vocab`, `ids`, `examples`, `examples_seq`, `split`, `encode_prompt`. Statistics: `stats`, `stats_to_string`, `char_counts`, `summary`. Padding: `pad_start`, `pad_prompt`. Errors: `error_to_string` |

Everything is immutable. Anything that can fail because of user input returns
`(_, Corpus.error) result`. Turn the error into a message with
`Corpus.error_to_string`.

## Rules every part can rely on

- **Ids are stable.** Ids follow character-code order (`'\n'` < `' '` < `'.'` <
  `'a'` …), so the same characters always get the same ids.
- **Loaded text is plain ASCII with `\n` line endings.** `Corpus.load`:
  - turns `\r\n` and `\r` into `\n` and removes a UTF-8 byte-order mark;
  - converts curly quotes, dashes, ellipses, no-break spaces and accented
    Latin letters to ASCII (`“café—”` becomes `"cafe--"`);
  - rejects any other character with `Non_ascii {line; column; found}`.

  So a file gives the same result on Windows, macOS and Linux, and generated
  text is never broken UTF-8. `Corpus.of_string` uses its text exactly as given.
- **A corpus is never empty.** `Corpus.length c >= 1` always holds.
- **Splits share one vocabulary.** Both halves of `Corpus.split` use the full
  corpus's vocabulary, so their ids agree.

## How each part uses it

### N-gram model

```ocaml
open Ocamlgpt

let count_ngrams corpus ~n =
  (* n = context length: number of characters before the predicted one *)
  match Corpus.examples_seq corpus ~context:n with
  | Error e -> Error e
  | Ok examples ->
      let table = Hashtbl.create 1024 in
      Seq.iter
        (fun { Corpus.context; target } ->
          (* context : int array of length n, target : int *)
          ...)
        examples;
      Ok table
```

- `Vocab.size (Corpus.vocab corpus)` is the number of possible next characters.
  Use it to size probability arrays.
- `int array` works as a `Hashtbl` key.
- `~context:0` gives a unigram model (an empty context for every character).
- After sampling an id, turn it into text with `Vocab.decode_id vocab id`, or a
  whole array with `Vocab.decode vocab ids`.

### Neural model

- The same `Corpus.examples` gives `(context, target)` pairs for a fixed-length
  context. One-hot vectors have length `Vocab.size`.
- `Corpus.split corpus ~train_ratio:0.9` gives training and validation corpora
  for reporting loss.
- To save a model, store `Vocab.serialize vocab` with the parameters. Restore it
  with `Vocab.of_string`.

### Comparing models: loss baselines

`Corpus.stats` gives two baselines in the same unit (nats per character) as a
model's average loss:

- `uniform_loss = ln V`: the loss of a model that guesses every character
  equally.
- `entropy`: the loss of a model that only knows how common each character is.

A model that uses context should beat both on validation text. For example,
`data/alice.txt` has `uniform_loss` 4.263 and `entropy` 3.155.

### Generating from the start of a text (padding)

A model with context `k` normally needs a prompt of at least `k` characters.
Padding removes that limit:

```ocaml
match Corpus.pad_start corpus ~context:k with
| Error e -> ...
| Ok padded -> (
    (* train on [padded], not [corpus]: ids may differ *)
    match (Ngram.fit padded ~context:k, Corpus.pad_prompt padded ~context:k prompt) with
    | Ok model, Ok prompt_ids -> Ngram.generate model rng ~prompt:prompt_ids ~length
    | Error e, _ | _, Error e -> ...)
```

`pad_start` puts `k` newlines before the text, so the model learns what
follows "start of text". `pad_prompt` adds newlines in front of a short (even
empty) prompt. A newline is used rather than a new special id, so models need
no changes.

### Command-line interface

```ocaml
match Corpus.load path with
| Error e -> prerr_endline ("Error: " ^ Corpus.error_to_string e); exit 1
| Ok corpus ->
    print_endline (Corpus.stats_to_string (Corpus.stats corpus));
    (match Corpus.encode_prompt corpus prompt with
     | Error e -> prerr_endline ("Error: " ^ Corpus.error_to_string e)
     | Ok prompt_ids -> (* pass prompt_ids to the model *) ...)
```

`stats_to_string` prints a report like this one for `data/alice.txt`:

```
Characters: 144867
Lines: 3384
Words: 26525
Vocabulary size: 71
Unigram entropy: 3.155 nats per character (uniform guess: 4.263)
Most common: ' ' 17.0%, e 9.4%, t 7.1%, a 5.7%, o 5.6%, h 5.0%, n 4.8%, i 4.7%, s 4.4%, r 3.7%
```

Errors the CLI should expect:

| Error | Cause |
|-------|-------|
| `File_not_found p` | No file at `p` |
| `Not_a_file p` | `p` is a directory |
| `Read_error (p, msg)` | File exists but cannot be read |
| `Empty_text` | File is empty |
| `Non_ascii {line; column; found}` | File has a character that cannot be converted to ASCII, or is not UTF-8 |
| `Too_short {length; required}` | Text shorter than context length + 1, or too short to split |
| `Invalid_context_length n` | Negative context length |
| `Invalid_ratio r` | Train ratio not strictly between 0 and 1 |
| `Unknown_chars cs` | Prompt (or held-out text) uses characters the training text never has |

## Data

| File | Contents |
|------|----------|
| `data/sample.txt` | Four short lines (195 characters) for quick demos and tests |
| `data/alice.txt` | *Alice's Adventures in Wonderland* by Lewis Carroll (public domain, from Project Gutenberg eBook #11, with Gutenberg's header and license removed). 144,867 characters after loading, enough for models to produce English-like text. It keeps the original curly quotes and dashes, so it also exercises `to_ascii`. |

## Test fixtures

`test/fixtures/` holds small files for tests. Each part can use them in its own
tests. The test `dune` file already copies them next to the test executable, so
open them as `"fixtures/<name>"`. The data files are opened as
`"../data/<name>"`.

| File | Contents |
|------|----------|
| `hello.txt` | `hello\n` |
| `abc.txt` | `abcabcabd` (no trailing newline; good for checking n-gram counts by hand) |
| `empty.txt` | empty |
| `forced.txt` | `abcabcabc` (no trailing newline; with context 2, every next character is forced) |
| `prompts.txt` | Five prompts, one per line, for testing interactive mode |
| `crlf.txt` | Windows and old-Mac line endings |
| `bom.txt` | `hi` with a UTF-8 byte-order mark |
| `smart.txt` | Byte-order mark, curly quotes, an em dash, `é` and a Windows line ending; loads as `"Hi"--it's cafe\n` |
| `cjk.txt` | `ok\n中\n`: a character with no ASCII replacement on line 2, column 1 |
| `latin1.txt` | `caf\xE9\n`: a Latin-1 file, which is not valid UTF-8 |

`.gitattributes` stops Git from changing the bytes of the fixtures.

## Checking coverage

```bash
dune test --force --instrument-with bisect_ppx
bisect-ppx-report summary --per-file --coverage-path _build/default/test
```

`lib/vocab.ml` is at 100%. `lib/corpus.ml` is at 98.8%, and the three points
not covered are known:

- **The `Sys_error` branch of `read_file`.** It needs a file that exists but
  cannot be read, which cannot be set up portably in a test. Its message is
  tested directly.
- **`n_train >= n` in `split`.** It can never be true for a ratio below 1, and
  is kept only as a guard.
- **The point after `invalid_arg`.** That function never returns.
