(** Training text and datasets.

    A corpus is a piece of training text together with its {!Vocab.t} and the
    text already encoded as ids. This is the starting point for every model:

    {[
      match Corpus.load "data/sample.txt" with
      | Error e -> prerr_endline (Corpus.error_to_string e)
      | Ok corpus ->
          let vocab = Corpus.vocab corpus in
          (* n-gram model: count (context, next character) pairs *)
          Corpus.examples_seq corpus ~context:3
          |> Seq.iter (fun { Corpus.context; target } -> ...)
    ]}

    Functions that can fail because of user input return a [result] with an
    {!error}, so the command-line interface can print a clear message with
    {!error_to_string} instead of crashing. *)

(** {1 Errors} *)

type error =
  | File_not_found of string  (** No file exists at this path. *)
  | Not_a_file of string  (** The path names a directory, not a file. *)
  | Read_error of string * string
      (** [Read_error (path, msg)]: the file exists but could not be read. *)
  | Empty_text  (** The text has no characters. *)
  | Too_short of {
      length : int;
      required : int;
    }
      (** The text has [length] characters but at least [required] are needed.
      *)
  | Invalid_context_length of int  (** A context length was negative. *)
  | Invalid_ratio of float
      (** A train/validation ratio was not strictly between 0 and 1. *)
  | Unknown_chars of char list
      (** The text uses these characters, which are not in the vocabulary. *)
  | Non_ascii of {
      line : int;
      column : int;
      found : string;
    }
      (** The text has a character at [line] and [column] (both counted from 1,
          with columns counted in characters) that {!to_ascii} cannot convert.
          [found] describes it, for example ["\"中\" (U+4E2D)"]. *)

val error_to_string : error -> string
(** [error_to_string e] is a one-line message describing [e], suitable for
    showing to the user. *)

(** {1 Reading text} *)

val normalize : string -> string
(** [normalize s] is [s] with a leading UTF-8 byte-order mark removed and every
    Windows ["\r\n"] or old-Mac ["\r"] line ending replaced by ["\n"]. This
    makes a file give the same characters on every operating system. *)

val to_ascii : string -> (string, error) result
(** [to_ascii s] is [Ok a], where [a] is the UTF-8 text [s] with every non-ASCII
    character replaced by an ASCII equivalent:
    - curly single quotes and primes become ['\''], and curly double quotes,
      guillemets and double primes become ['"'];
    - hyphens and en dashes become ["-"], em dashes become ["--"], and an
      ellipsis becomes ["..."];
    - a no-break space becomes [" "], and zero-width characters are removed;
    - accented Latin letters lose their accents (["é"] becomes ["e"], ["Æ"]
      becomes ["AE"], ["ß"] becomes ["ss"]), and ["×"] and ["÷"] become ["x"]
      and ["/"].

    ASCII characters are kept unchanged, so [to_ascii s = Ok s] if [s] is
    already ASCII. Returns [Error (Non_ascii _)] for the first character that
    has no replacement, or for bytes that are not valid UTF-8. *)

val read_file : string -> (string, error) result
(** [read_file path] is [Ok text], where [text] is the contents of the file at
    [path], normalized (see {!normalize}) and then converted to ASCII (see
    {!to_ascii}). It is [Error] if the file is missing, is a directory, cannot
    be read, or has a character {!to_ascii} cannot convert. An empty file gives
    [Ok ""]. *)

(** {1 Corpora} *)

type t
(** A non-empty text, its vocabulary, and its encoding. Immutable. *)

val of_string : string -> (t, error) result
(** [of_string text] is a corpus of [text] whose vocabulary is the characters of
    [text]. [text] is used exactly as given (it is not normalized). Returns
    [Error Empty_text] if [text = ""]. *)

val of_string_with_vocab : Vocab.t -> string -> (t, error) result
(** [of_string_with_vocab v text] is a corpus of [text] that uses the existing
    vocabulary [v]. Use this for held-out or evaluation text so that its ids
    match the model's ids. Returns [Error Empty_text] if [text = ""], or
    [Error (Unknown_chars cs)] if [text] uses characters not in [v]. *)

val load : string -> (t, error) result
(** [load path] reads, normalizes and converts the file at [path] to ASCII (see
    {!read_file}) and builds a corpus from it (see {!of_string}). The text of
    the result is always ASCII. *)

val text : t -> string
(** [text c] is the text of [c]. *)

val vocab : t -> Vocab.t
(** [vocab c] is the vocabulary of [c]. *)

val length : t -> int
(** [length c] is the number of characters in [c]. Always at least 1. *)

val ids : t -> int array
(** [ids c] is the encoding of [text c]: [Vocab.encode (vocab c) (text c)]. The
    result is a fresh copy, so changing it does not change [c]. *)

val id_at : t -> int -> int
(** [id_at c i] is the id of the [i]-th character of [c] (counting from 0).
    Raises [Invalid_argument] if [i] is not in [0 .. length c - 1]. *)

val encode_prompt : t -> string -> (int array, error) result
(** [encode_prompt c prompt] is the encoding of [prompt] using [vocab c]. The
    empty prompt gives [Ok [||]]. Returns [Error (Unknown_chars cs)] if [prompt]
    uses characters that never appear in the training text. *)

val split : t -> train_ratio:float -> (t * t, error) result
(** [split c ~train_ratio] is [Ok (train, valid)], where [train] holds the first
    [floor (train_ratio *. float (length c))] characters of [c] and [valid]
    holds the rest. Both parts keep the vocabulary of [c], even if some
    characters appear in only one part, so ids agree across them. Returns
    [Error (Invalid_ratio r)] if the ratio is not strictly between 0 and 1, or
    [Error (Too_short _)] if either part would be empty. *)

val summary : t -> string
(** [summary c] is a short multi-line report of the number of characters, the
    vocabulary size, and the vocabulary itself. *)

(** {1 Statistics} *)

val char_counts : t -> int array
(** [char_counts c] is an array of length [Vocab.size (vocab c)] whose element
    [i] is the number of times id [i] occurs in [c]. The counts add up to
    [length c]. A count can be 0 in a part made by {!split}, because the part
    keeps the full vocabulary. *)

type stats = {
  characters : int;  (** Number of characters: [length c]. *)
  lines : int;
      (** Number of lines. Each ['\n'] ends a line, and text after the last
          ['\n'] counts as one more line. *)
  words : int;
      (** Number of words: maximal runs of characters that are not spaces, tabs,
          or line breaks. *)
  vocab_size : int;  (** [Vocab.size (vocab c)]. *)
  frequencies : (char * int) list;
      (** Every vocabulary character with its count, most frequent first. Ties
          are in id order. *)
  entropy : float;
      (** The unigram entropy of the text in nats per character:
          [-. sum p_i *. log p_i] over the characters, where [p_i] is the share
          of the text that is character [i]. It is the average loss of a model
          that always predicts the character frequencies, so a context-based
          model should do better than it. *)
  uniform_loss : float;
      (** [log (float vocab_size)]: the average loss of a model that gives every
          character the same probability. [entropy <= uniform_loss]. *)
}
(** Statistics about a corpus. *)

val stats : t -> stats
(** [stats c] is the statistics of [c]. *)

val stats_to_string : ?top:int -> stats -> string
(** [stats_to_string ~top s] is a multi-line report of [s] that lists the [top]
    most frequent characters with their percentage of the text. [top] defaults
    to 10. Raises [Invalid_argument] if [top < 0]. *)

(** {1 Training examples}

    A training example pairs a fixed-length window of ids with the id that comes
    right after it. For the text ["abcd"] and [~context:2], the examples are
    [ab -> c] and [bc -> d] (shown as characters; the actual values are ids).
    [~context:0] gives one example per character with an empty context, which is
    what a unigram model needs.

    There is no padding: the first example starts at the start of the text, so a
    text of length [n] gives [n - context] examples. *)

type example = {
  context : int array;  (** The [context] ids before the target, in order. *)
  target : int;  (** The id that follows the context. *)
}

val num_examples : t -> context:int -> (int, error) result
(** [num_examples c ~context] is the number of examples that {!examples} gives,
    or the same error {!examples} would give. *)

val examples_seq : t -> context:int -> (example Seq.t, error) result
(** [examples_seq c ~context] is all the training examples of [c] with windows
    of length [context], in text order. The sequence is built lazily, which
    saves memory on large files, and can be traversed more than once. Returns
    [Error (Invalid_context_length context)] if [context < 0], or
    [Error (Too_short _)] if [length c <= context]. *)

val examples : t -> context:int -> (example list, error) result
(** [examples c ~context] is the same as {!examples_seq} but as a list. *)

(** {1 Start-of-text padding}

    Without padding, a model with context [k] never sees how a text begins, and
    it cannot generate from a prompt shorter than [k] characters. Padding fixes
    both by putting [k] copies of {!pad_char} (a newline) in front of the text.
    The first examples then have contexts made only of newlines, which the model
    learns to treat as "start of text". A newline is used, not a new special id,
    so models work with padded corpora without any changes. It also matches what
    a newline already means in text: whatever comes next starts a new line or
    paragraph.

    {[
      let* padded = Corpus.pad_start corpus ~context:3 in
      let* model = Ngram.fit padded ~context:3 in
      let* prompt = Corpus.pad_prompt padded ~context:3 "" in
      (* prompt is three newline ids: generate from the start of a text *)
    ]} *)

val pad_char : char
(** [pad_char] is ['\n'], the character used for padding. *)

val pad_start : t -> context:int -> (t, error) result
(** [pad_start c ~context] is the corpus of [context] copies of {!pad_char}
    followed by [text c]. Its vocabulary is the characters of that text, so it
    includes {!pad_char}. If {!pad_char} is not in [vocab c], the ids of the
    padded corpus differ from those of [c]: use the padded corpus for both
    training and prompts. [pad_start c ~context:0] has the same text as [c].
    Returns [Error (Invalid_context_length context)] if [context < 0]. *)

val pad_prompt : t -> context:int -> string -> (int array, error) result
(** [pad_prompt c ~context prompt] is the encoding of [prompt] using [vocab c],
    with copies of the id of {!pad_char} added in front so that the result has
    at least [context] ids. A prompt of [context] or more characters gets no
    padding. Use it with a corpus from {!pad_start}. Returns
    [Error (Invalid_context_length context)] if [context < 0], or
    [Error (Unknown_chars cs)] if [prompt] uses characters not in [vocab c], or
    if padding is needed and {!pad_char} is not in [vocab c]. *)
