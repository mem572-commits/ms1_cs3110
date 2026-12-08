(* AF: [{ context; vocab_size; tables }] is the n-gram model that looks at the
   last [context] ids. For a context [ctx] of length [j], [tables.(j)] maps
   [ctx] to an array [a] where [a.(i)] is the number of times id [i] followed
   [ctx] in the training examples. Contexts that never appeared are not in the
   table.

   RI: [context >= 0] and [vocab_size >= 1]. [tables] has length [context + 1].
   Every key in [tables.(j)] has length [j], and its ids are in
   [0 .. vocab_size - 1]. Every value has length [vocab_size], all its entries
   are [>= 0], and at least one entry is [> 0]. *)

type t = {
  context : int;
  vocab_size : int;
  tables : (int array, int array) Hashtbl.t array;
}

(* [add_count table vocab_size ctx target] adds 1 to the count of [target] after
   [ctx]. *)
let add_count table vocab_size ctx target =
  let row =
    match Hashtbl.find_opt table ctx with
    | Some row -> row
    | None ->
        let row = Array.make vocab_size 0 in
        Hashtbl.add table ctx row;
        row
  in
  row.(target) <- row.(target) + 1

(* [suffix ctx j] is the last [j] ids of [ctx]. *)
let suffix ctx j = Array.sub ctx (Array.length ctx - j) j

let fit corpus ~context =
  match Corpus.examples_seq corpus ~context with
  | Error e -> Error e
  | Ok examples ->
      let vocab_size = Vocab.size (Corpus.vocab corpus) in
      let tables = Array.init (context + 1) (fun _ -> Hashtbl.create 1024) in
      Seq.iter
        (fun { Corpus.context = ctx; target } ->
          Array.iteri
            (fun j table -> add_count table vocab_size (suffix ctx j) target)
            tables)
        examples;
      Ok { context; vocab_size; tables }

let vocab_size m = m.vocab_size
let context_length m = m.context

let count m ctx id =
  if Array.length ctx <> m.context then
    invalid_arg
      (Printf.sprintf "Ngram.count: context has length %d but the model uses %d"
         (Array.length ctx) m.context)
  else if id < 0 || id >= m.vocab_size then
    invalid_arg
      (Printf.sprintf "Ngram.count: id %d is not in 0..%d" id (m.vocab_size - 1))
  else
    match Hashtbl.find_opt m.tables.(m.context) ctx with
    | None -> 0
    | Some row -> row.(id)

let check_context name m ctx =
  if Array.length ctx <> m.context then
    invalid_arg
      (Printf.sprintf "Ngram.%s: context has length %d but the model uses %d"
         name (Array.length ctx) m.context)

(* [frequencies row] is each count in [row] divided by their total. *)
let frequencies row =
  let total = Array.fold_left ( + ) 0 row in
  Array.map (fun c -> float c /. float total) row

let default_lambdas m =
  Array.init (m.context + 1) (fun j -> 2. ** float (j - m.context))

(* Context length 0 uses add-one smoothing, so every id gets some probability.
   Longer contexts that were never seen are skipped, and dividing by the total
   weight used makes the result sum to 1. *)
let predict_interpolated m ~lambdas ctx =
  check_context "predict_interpolated" m ctx;
  if
    Array.length lambdas <> m.context + 1
    || lambdas.(0) <= 0.
    || Array.exists (fun l -> l < 0.) lambdas
  then
    invalid_arg
      (Printf.sprintf
         "Ngram.predict_interpolated: needs %d weights, the first positive and \
          the rest 0 or more"
         (m.context + 1));
  let p = Array.make m.vocab_size 0. in
  let used = ref 0. in
  Array.iteri
    (fun j lambda ->
      match Hashtbl.find_opt m.tables.(j) (suffix ctx j) with
      | None -> ()
      | Some row ->
          let row = if j = 0 then Array.map (fun c -> c + 1) row else row in
          Array.iteri
            (fun i f -> p.(i) <- p.(i) +. (lambda *. f))
            (frequencies row);
          used := !used +. lambda)
    lambdas;
  Array.map (fun x -> x /. !used) p

let predict m ctx =
  check_context "predict" m ctx;
  match Hashtbl.find_opt m.tables.(m.context) ctx with
  | None -> predict_interpolated m ~lambdas:(default_lambdas m) ctx
  | Some row -> frequencies row

let average_loss m ~lambdas exs =
  match exs with
  | [] -> invalid_arg "Ngram.average_loss: no examples"
  | _ ->
      let loss { Corpus.context; target } =
        -.log (predict_interpolated m ~lambdas context).(target)
      in
      let total = List.fold_left (fun acc ex -> acc +. loss ex) 0. exs in
      total /. Float.of_int (List.length exs)

let sample_next m st ctx =
  let p = predict m ctx in
  let u = Random.State.float st 1.0 in
  let rec go i acc =
    if i = Array.length p - 1 then i
    else
      let acc' = acc +. p.(i) in
      if u < acc' then i else go (i + 1) acc'
  in
  go 0 0.

let generate m st ~prompt ~length =
  if Array.length prompt < m.context then
    invalid_arg
      (Printf.sprintf
         "Ngram.generate: prompt length must be at least the context length %d."
         m.context)
  else if length < 0 then
    invalid_arg
      (Printf.sprintf
         "Ngram.generate: length must be greater than or equal to 0 but is %d."
         length)
  else
    let out = Array.make length 0 in
    let ctx =
      ref (Array.sub prompt (Array.length prompt - m.context) m.context)
    in
    for i = 0 to length - 1 do
      let next = sample_next m st !ctx in
      out.(i) <- next;
      if m.context > 0 then
        ctx := Array.append (Array.sub !ctx 1 (m.context - 1)) [| next |]
    done;
    out
