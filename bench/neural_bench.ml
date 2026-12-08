(* Experiments for the neural model.

   Part 1 times Matrix.mat_mul on square matrices of a few sizes. This was the
   MS2 question of whether plain OCaml arrays are fast enough for training.

   Part 2 splits a text file (data/alice.txt by default) into 90% training and
   10% validation text. For context lengths 1 to 4 it trains the neural model on
   the training part and reports: - the average loss on both parts, to compare
   with two baselines: a uniform guess (ln V) and always predicting the
   character frequencies (the unigram entropy of the training part); -
   the validation loss of the n-gram model fitted on the same text, with the
   default interpolation weights; - validation accuracy (how often the most
   likely next character is the right one) for both models; - the time per
   epoch. Finally it generates text from the context-3 model.

   Run from the repository root: {v dune exec bench/neural_bench.exe dune exec
   bench/neural_bench.exe -- path/to/file.txt v} *)

open Ocamlgpt

let contexts = [ 1; 2; 3; 4 ]
let epochs = 5
let learning_rate = 0.05
let seed = 3110

(* ---------- Part 1: matrix multiplication ---------- *)

let time f =
  let start = Sys.time () in
  let result = f () in
  (result, Sys.time () -. start)

let bench_mat_mul () =
  print_endline "== Matrix.mat_mul (n x n times n x n) ==";
  let st = Random.State.make [| seed |] in
  List.iter
    (fun n ->
      let a = Matrix.random st n n ~scale:1. in
      let b = Matrix.random st n n ~scale:1. in
      let _, secs = time (fun () -> Matrix.mat_mul a b) in
      Printf.printf "n = %4d: %.4f s\n" n secs)
    [ 50; 100; 200; 400 ];
  print_newline ()

(* ---------- Part 2: training on a text file ---------- *)

let fail e =
  prerr_endline ("Error: " ^ Corpus.error_to_string e);
  exit 1

let get = function
  | Ok x -> x
  | Error e -> fail e

(* [accuracy predict exs] is the fraction of [exs] whose target is the most
   likely id under [predict]. *)
let accuracy predict exs =
  let right =
    List.length
      (List.filter
         (fun { Corpus.context; target } ->
           Matrix.argmax (predict context) = target)
         exs)
  in
  Float.of_int right /. Float.of_int (List.length exs)

(* [run_context train_part valid_part k] trains a context-[k] model, prints one
   row of the results table, and returns the model. *)
let run_context train_part valid_part k =
  let valid_exs = get (Corpus.examples valid_part ~context:k) in
  let (model, losses), secs =
    time (fun () ->
        get (Neural.fit train_part ~context:k ~learning_rate ~epochs ~seed))
  in
  let ngram = get (Ngram.fit train_part ~context:k) in
  Printf.printf
    "%3d | %10.3f | %10.3f | %11.3f | %9.1f%% | %9.1f%% | %8.2f s\n" k
    (List.nth losses (epochs - 1))
    (Neural.average_loss model valid_exs)
    (Ngram.average_loss ngram ~lambdas:(Ngram.default_lambdas ngram) valid_exs)
    (100. *. accuracy (Neural.predict model) valid_exs)
    (100. *. accuracy (Ngram.predict ngram) valid_exs)
    (secs /. Float.of_int epochs);
  model

let train_on path corpus =
  Printf.printf "== Training on %s ==\n" path;
  print_endline (Corpus.summary corpus);
  let train_part, valid_part = get (Corpus.split corpus ~train_ratio:0.9) in
  let stats = Corpus.stats train_part in
  Printf.printf
    "%d training and %d validation characters; %d epochs, learning rate %g\n"
    (Corpus.length train_part) (Corpus.length valid_part) epochs learning_rate;
  Printf.printf
    "Baselines: uniform guess ln %d = %.3f, unigram entropy %.3f\n\n"
    stats.vocab_size stats.uniform_loss stats.entropy;
  print_endline
    "  k | train loss | valid loss | n-gram loss | neural acc | n-gram acc | \
     time/epoch";
  let models = List.map (run_context train_part valid_part) contexts in
  let model = List.nth models 2 in
  let vocab = Corpus.vocab corpus in
  let prompt = Array.sub (Corpus.ids corpus) 0 (Neural.context_length model) in
  let generated =
    Neural.generate model (Random.State.make [| seed |]) ~prompt ~length:200
  in
  Printf.printf
    "\n== 200 characters from the context-3 model after %S ==\n%s%s\n"
    (Vocab.decode vocab prompt)
    (Vocab.decode vocab prompt)
    (Vocab.decode vocab generated)

let () =
  let path =
    match Sys.argv with
    | [| _ |] -> "data/alice.txt"
    | [| _; p |] -> p
    | _ ->
        prerr_endline "usage: neural_bench [training-file]";
        exit 2
  in
  (* Load first, so a bad file is reported before any benchmarking. *)
  let corpus = get (Corpus.load path) in
  bench_mat_mul ();
  train_on path corpus
