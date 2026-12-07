(* MS3 evaluation for the n-gram model.

   Fits Ngram on the first 90% of a text file (data/alice.txt by default) and
   prints the validation loss on the rest for each context length and a few
   choices of interpolation weights.

   Run from the repository root: dune exec bench/ngram_eval.exe *)

open Ocamlgpt

let max_context = 6

(* With growth [g], each context length weighs [g] times the one before it. *)
let growths = [ 1.; 2.; 4.; 8. ]

let get = function
  | Ok x -> x
  | Error e ->
      prerr_endline ("Error: " ^ Corpus.error_to_string e);
      exit 1

let () =
  let path =
    match Sys.argv with
    | [| _ |] -> "data/alice.txt"
    | [| _; p |] -> p
    | _ ->
        prerr_endline "usage: ngram_eval [training-file]";
        exit 2
  in
  let corpus = get (Corpus.load path) in
  let train_part, valid_part = get (Corpus.split corpus ~train_ratio:0.9) in
  Printf.printf "== Validation loss on %s ==\n" path;
  print_string "context";
  List.iter (Printf.printf "  growth %g") growths;
  print_newline ();
  for context = 0 to max_context do
    let model = get (Ngram.fit train_part ~context) in
    let valid_exs = get (Corpus.examples valid_part ~context) in
    Printf.printf "%7d" context;
    List.iter
      (fun growth ->
        let lambdas = Array.init (context + 1) (fun j -> growth ** float j) in
        Printf.printf "  %8.3f" (Ngram.average_loss model ~lambdas valid_exs))
      growths;
    print_newline ()
  done
