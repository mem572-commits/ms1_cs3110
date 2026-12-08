(* AF: [{ context; vocab_size; weights; bias }] is the model that predicts
   [softmax (weights * x + bias)], where [x] is the one-hot encoding of the last
   [context] ids, joined end to end.

   RI: [vocab_size >= 1] and [context >= 0]. [weights] has [vocab_size] rows,
   each of length [context * vocab_size]. [bias] has length [vocab_size].
   [weights] and [bias] are never shared outside this module. *)
type t = {
  context : int;
  vocab_size : int;
  weights : Matrix.mat;
  bias : Matrix.vec;
}

(* ---------- Construction ---------- *)

let create ~vocab_size ~context ~seed =
  if vocab_size < 1 then
    invalid_arg "Neural.create: vocab_size must be at least 1";
  if context < 0 then invalid_arg "Neural.create: context must be 0 or more";
  let st = Random.State.make [| seed |] in
  {
    context;
    vocab_size;
    weights = Matrix.random st vocab_size (context * vocab_size) ~scale:0.01;
    bias = Array.make vocab_size 0.;
  }

let of_params ~context ~weights ~bias =
  let v = Array.length bias in
  if v = 0 then invalid_arg "Neural.of_params: bias is empty";
  if context < 0 then invalid_arg "Neural.of_params: context must be 0 or more";
  if
    Matrix.rows weights <> v
    || Array.exists (fun row -> Array.length row <> context * v) weights
  then
    invalid_arg
      (Printf.sprintf "Neural.of_params: weights must be %d x %d" v (context * v));
  {
    context;
    vocab_size = v;
    weights = Matrix.copy weights;
    bias = Array.copy bias;
  }

(* ---------- Queries ---------- *)

let vocab_size m = m.vocab_size
let context_length m = m.context
let weights m = Matrix.copy m.weights
let bias m = Array.copy m.bias

(* ---------- Prediction ---------- *)

let check_id name m id =
  if id < 0 || id >= m.vocab_size then
    invalid_arg
      (Printf.sprintf "Neural.%s: id %d is not in 0..%d" name id
         (m.vocab_size - 1))

let input_of_context m ctx =
  if Array.length ctx <> m.context then
    invalid_arg
      (Printf.sprintf
         "Neural.input_of_context: context has length %d, expected %d"
         (Array.length ctx) m.context);
  let x = Array.make (m.context * m.vocab_size) 0. in
  Array.iteri
    (fun i id ->
      check_id "input_of_context" m id;
      x.((i * m.vocab_size) + id) <- 1.)
    ctx;
  x

(* [scores m ctx] is [W x + b] for [x = input_of_context m ctx]. Since [x] is
   one-hot, it selects exactly one column of [W] for each context position:
   column [i * vocab_size + ctx.(i)] for position [i]. Adding those columns to
   [b] gives the same scores as [Matrix.mat_vec] without multiplying by the
   [(context - 1) * vocab_size] zeros in [x], so each score takes [context]
   additions instead of [context * vocab_size] multiplications. *)
let scores m ctx =
  if Array.length ctx <> m.context then
    invalid_arg
      (Printf.sprintf "Neural.predict: context has length %d, expected %d"
         (Array.length ctx) m.context);
  Array.iter (check_id "predict" m) ctx;
  Array.mapi
    (fun j b ->
      let row = m.weights.(j) in
      let total = ref b in
      Array.iteri
        (fun i id -> total := !total +. row.((i * m.vocab_size) + id))
        ctx;
      !total)
    m.bias

let predict m ctx = Matrix.softmax (scores m ctx)

let example_loss m { Corpus.context; target } =
  let p = predict m context in
  check_id "example_loss" m target;
  -.log p.(target)

let average_loss m exs =
  match exs with
  | [] -> invalid_arg "Neural.average_loss: no examples"
  | _ ->
      let total =
        List.fold_left (fun acc ex -> acc +. example_loss m ex) 0. exs
      in
      total /. Float.of_int (List.length exs)

(* ---------- Training ---------- *)

(* For the loss [-. log p.(target)] with [p = softmax (W x + b)], the gradient
   of the score for id [j] is [p.(j) - 1] if [j = target] and [p.(j)] otherwise.
   The gradient of [W.(j).(k)] is that times [x.(k)], and the gradient of
   [b.(j)] is that alone. Since [x.(k)] is 1 for the [context] columns that the
   context selects (see [scores]) and 0 elsewhere, only those columns of [W]
   change. *)
let train_step m ~learning_rate { Corpus.context; target } =
  let p = predict m context in
  check_id "train_step" m target;
  for j = 0 to m.vocab_size - 1 do
    let grad = if j = target then p.(j) -. 1. else p.(j) in
    let step = learning_rate *. grad in
    let row = m.weights.(j) in
    Array.iteri
      (fun i id ->
        let k = (i * m.vocab_size) + id in
        row.(k) <- row.(k) -. step)
      context;
    m.bias.(j) <- m.bias.(j) -. step
  done

let train ?(on_epoch = fun _ _ -> ()) m ~learning_rate ~epochs exs =
  if epochs < 0 then invalid_arg "Neural.train: epochs must be 0 or more";
  if exs = [] then invalid_arg "Neural.train: no examples";
  List.init epochs (fun i ->
      List.iter (train_step m ~learning_rate) exs;
      let loss = average_loss m exs in
      on_epoch (i + 1) loss;
      loss)

let fit ?on_epoch corpus ~context ~learning_rate ~epochs ~seed =
  match Corpus.examples corpus ~context with
  | Error e -> Error e
  | Ok exs ->
      let m =
        create ~vocab_size:(Vocab.size (Corpus.vocab corpus)) ~context ~seed
      in
      let losses = train ?on_epoch m ~learning_rate ~epochs exs in
      Ok (m, losses)

(* ---------- Generation ---------- *)

(* Walk through the probabilities until their running total passes a random
   number in [0, 1). If rounding leaves the total just below the number, the
   last id is chosen. *)
let sample_next m st ctx =
  let p = predict m ctx in
  let r = Random.State.float st 1. in
  let rec pick i total =
    if i = Array.length p - 1 then i
    else
      let total = total +. p.(i) in
      if r < total then i else pick (i + 1) total
  in
  pick 0 0.

let generate m st ~prompt ~length =
  if length < 0 then invalid_arg "Neural.generate: length must be 0 or more";
  let n = Array.length prompt in
  if n < m.context then
    invalid_arg
      (Printf.sprintf
         "Neural.generate: prompt has %d ids but the context needs %d" n
         m.context);
  Array.iter (check_id "generate" m) prompt;
  let ids = Array.append prompt (Array.make length 0) in
  for i = n to n + length - 1 do
    ids.(i) <- sample_next m st (Array.sub ids (i - m.context) m.context)
  done;
  Array.sub ids n length

(* ---------- Saving and loading ---------- *)

(** The first line of every saved model. A saved model is a text file of numbers
    separated by spaces and newlines, laid out like this:

    {v
    ocamlgpt-neural-1
    context <k>
    vocab <v> <code of char 0> ... <code of char v-1>
    <row 0 of W: k * v floats>
    ...
    <row v-1 of W>
    <b: v floats>
    v}

    Characters are stored as their codes, so a newline or a space in the
    vocabulary does not break the format. Floats are written with "%h"
    (hexadecimal), which float_of_string reads back to exactly the same value.
*)
let format_tag = "ocamlgpt-neural-1"

let save m vocab path =
  if Vocab.size vocab <> m.vocab_size then
    invalid_arg
      (Printf.sprintf "Neural.save: vocabulary has %d characters, model has %d"
         (Vocab.size vocab) m.vocab_size);
  let buf = Buffer.create 4096 in
  let line strings =
    Buffer.add_string buf (String.concat " " strings);
    Buffer.add_char buf '\n'
  in
  let floats a = Array.to_list (Array.map (Printf.sprintf "%h") a) in
  line [ format_tag ];
  line [ "context"; string_of_int m.context ];
  line
    ("vocab" :: string_of_int m.vocab_size
    :: List.map (fun c -> string_of_int (Char.code c)) (Vocab.chars vocab));
  Array.iter (fun row -> line (floats row)) m.weights;
  line (floats m.bias);
  try
    Out_channel.with_open_text path (fun oc ->
        Out_channel.output_string oc (Buffer.contents buf));
    Ok ()
  with Sys_error msg -> Error msg

exception Bad_format of string

(* [parse text] is the model and vocabulary in [text]. Raises [Bad_format] if
   [text] does not follow the format above. *)
let parse text =
  let fail msg = raise (Bad_format msg) in
  let tokens =
    String.split_on_char '\n' text
    |> List.concat_map (String.split_on_char ' ')
    |> List.filter (fun t -> t <> "")
    |> Array.of_list
  in
  let pos = ref 0 in
  let next what =
    if !pos >= Array.length tokens then fail ("the file ends before the " ^ what);
    let t = tokens.(!pos) in
    incr pos;
    t
  in
  let expect word =
    if next word <> word then fail (Printf.sprintf "expected %S" word)
  in
  let int what =
    match int_of_string_opt (next what) with
    | Some n -> n
    | None -> fail ("the " ^ what ^ " is not a whole number")
  in
  let float what =
    match float_of_string_opt (next what) with
    | Some x -> x
    | None -> fail ("a " ^ what ^ " is not a number")
  in
  expect format_tag;
  expect "context";
  let context = int "context length" in
  if context < 0 || context > Array.length tokens then
    fail "the context length is out of range";
  expect "vocab";
  let v = int "vocabulary size" in
  if v < 1 || v > Array.length tokens then
    fail "the vocabulary size is out of range";
  let chars =
    List.init v (fun _ ->
        let code = int "character code" in
        if code < 0 || code > 255 then fail "a character code is not in 0..255";
        Char.chr code)
  in
  let vocab = Vocab.of_chars chars in
  if Vocab.chars vocab <> chars then
    fail "the vocabulary characters are repeated or out of order";
  let expected = (v * context * v) + v in
  let found = Array.length tokens - !pos in
  if found <> expected then
    fail
      (Printf.sprintf "expected %d weights and biases, found %d" expected found);
  let weights =
    Array.init v (fun _ -> Array.init (context * v) (fun _ -> float "weight"))
  in
  let bias = Array.init v (fun _ -> float "bias") in
  ({ context; vocab_size = v; weights; bias }, vocab)

let load path =
  match In_channel.with_open_text path In_channel.input_all with
  | exception Sys_error msg -> Error msg
  | text -> (
      try Ok (parse text)
      with Bad_format msg ->
        Error (Printf.sprintf "%s is not a saved neural model: %s" path msg))
