(** A character-level n-gram language model

    The model predicts the next id from the [context] ids before it, using how
    offer each id followed that context in the training text. Ids come from the
    corpus's {!Vocab.t}, so they match {!Neural}'s ids. *)

type t
(** A fitted model with a fixed vocabulary size and context length. Immutable
    once built. *)

(** {1 Construction} *)

val fit : Corpus.t -> context:int -> (t, Corpus.error) result
(** [fit c ~context] counts every (context, next id) pair in [c], using windows
    of [context] ids. Returns [Error (Invalid_context_length context)] if
    [context < 0], or [Error (Too_short _)] if [Corpus.length c <= context]. *)

(** {1 Queries} *)

val vocab_size : t -> int
(** [vocab_size m] is the number of possible ids. *)

val context_length : t -> int
(** [context_length m] is the number of ids the model looks at. *)

val count : t -> int array -> int -> int
(** [count m ctx id] is the number of times [id] followed [ctx] in the training
    text. Zero if [ctx] never appeared. Raises [Invalid_argument] if
    [Array.length ctx <> context_length m] or [id] is not in
    [0 .. vocab_size m - 1]. *)

(** {1 Prediction} *)

val predict : t -> int array -> Matrix.vec
(** [predict m ctx] is the probability of each possible next id after [ctx]: an
    array of length [vocab_size m] whose entries are in [0, 1] and sum to 1. If
    [ctx] never appeared in training, it is
    [predict_interpolated m ~lambdas:(default_lambdas m) ctx]. Raises
    [Invalid_argument] if [Array.length ctx <> context_length m]. *)

val default_lambdas : t -> float array
(** [default_lambdas m] is weights for {!predict_interpolated} where each
    context length counts twice as much as the one before it. *)

val predict_interpolated : t -> lambdas:float array -> int array -> Matrix.vec
(** [predict_interpolated m ~lambdas ctx] blends the predictions from the last
    [0], [1], ..., [context_length m] ids of [ctx], where [lambdas.(j)] is the
    weight of context length [j]. Lengths whose context never appeared in
    training are skipped. The weights do not need to sum to 1, since only their
    ratios matter. Length 0 uses add-one smoothing, so every id has a positive
    probability. Raises [Invalid_argument] if
    [Array.length ctx <> context_length m], or if [lambdas] does not have length
    [context_length m + 1], has a negative weight, or has [lambdas.(0) <= 0.].
*)

val average_loss : t -> lambdas:float array -> Corpus.example list -> float
(** [average_loss m ~lambdas exs] is the mean of [-. log p.(target)] over [exs],
    where [p] is the {!predict_interpolated} result for the example's context.
    It can be compared with {!Neural.average_loss}. Raises [Invalid_argument] if
    [exs] is empty, or as {!predict_interpolated} does. *)

(** {1 Generation} *)

val sample_next : t -> Random.State.t -> int array -> int
(** [sample_next m st ctx] picks a next id at random using [st], with each id
    chosen with its probability in [predict m ctx]. *)

val generate :
  t -> Random.State.t -> prompt:int array -> length:int -> int array
(** [generate m st ~prompt ~length] is [length] new ids that follow [prompt],
    each sampled from the last [context_length m] ids so far. The result does
    not include [prompt]. The same seed always gives the same result. Raises
    [Invalid_argument] if [Array.length prompt < context_length m] or
    [length < 0]. *)

(** {1 MS3 (not yet implemented)}

    - A temperature setting for sampling. *)
