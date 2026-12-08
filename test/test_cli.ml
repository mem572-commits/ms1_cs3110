open OUnit2

(* End-to-end tests for the ocamlgpt command. Each test runs the real program,
   so file loading, the vocabulary, Ngram.fit, Ngram.generate, and decoding are
   all checked together. *)

(* ---------- Helpers ---------- *)

(* [run args] runs ocamlgpt with [args] and is its exit code, standard output,
   and standard error. The output goes through files since Sys.command only
   gives back the exit code. Each run gets new files because OUnit can run tests
   at the same time. *)
let run args =
  let out_file = Filename.temp_file "cli" ".out" in
  let err_file = Filename.temp_file "cli" ".err" in
  let code =
    Sys.command
      ("../bin/main.exe " ^ args ^ " > " ^ out_file ^ " 2> " ^ err_file)
  in
  let read file = In_channel.with_open_text file In_channel.input_all in
  let out = read out_file in
  let err = read err_file in
  Sys.remove out_file;
  Sys.remove err_file;
  (code, out, err)

(* [text_of out] is the generated text in [out], without the header line, the
   blank line after it, and the final newline. *)
let text_of out =
  let i = String.index out '\n' in
  String.sub out (i + 2) (String.length out - i - 3)

(* [generated args] is the text printed by a run that should succeed. *)
let generated args =
  let code, out, err = run args in
  assert_equal ~printer:string_of_int ~msg:err 0 code;
  text_of out

(* [assert_fails args code msg] checks that a run exits with [code] and prints
   [msg] as its first line of standard error. *)
let assert_fails args code msg =
  let c, out, err = run args in
  assert_equal ~printer:string_of_int code c;
  assert_equal ~printer:Fun.id "" out;
  assert_equal ~printer:Fun.id msg (List.hd (String.split_on_char '\n' err))

let forced = "fixtures/forced.txt"
let sample = "../data/sample.txt"

(* ---------- Forced output ---------- *)

(* "abcabcabc" with context 2: ab is only ever followed by c, bc by a, and ca by
   b. Every step is forced, so the output is the same for any seed and can be
   worked out by hand. *)
let forced_tests =
  [
    ( "header shows the settings" >:: fun _ ->
      let _, out, _ = run (forced ^ " -k 2 -n 7 -prompt ab -seed 0") in
      assert_equal ~printer:Fun.id
        "n-gram model: context 2, vocabulary 3, seed 0\n\nabcabcabc\n" out );
    ( "same output for seed 0 and seed 3110" >:: fun _ ->
      assert_equal ~printer:Fun.id "abcabcabc"
        (generated (forced ^ " -k 2 -n 7 -prompt ab -seed 0"));
      assert_equal ~printer:Fun.id "abcabcabc"
        (generated (forced ^ " -k 2 -n 7 -prompt ab -seed 3110")) );
    ( "no prompt uses the start of the file" >:: fun _ ->
      assert_equal ~printer:Fun.id "abcabc" (generated (forced ^ " -k 2 -n 4"))
    );
    ( "a long prompt only uses its last 2 characters" >:: fun _ ->
      (* ...ca is followed by b, then bc by a, then ab by c *)
      assert_equal ~printer:Fun.id "abcabca"
        (generated (forced ^ " -k 2 -n 3 -prompt abca")) );
  ]

(* ---------- Seeded runs on data/sample.txt ---------- *)

(* This output was recorded from the program, not worked out by hand. It checks
   that the same seed always gives the same text. It depends on OCaml 5's
   Random, so it would change on OCaml 4. *)
let seed_3110_output =
  "the lazy dog from the dog fox runs the quick brown fox and the quick fox \
   runs to the fox runs the dog fox and the fox jumps in the dog.\n\
   the fox jumps in the fox and the old stone wall cat wall.\n\
   a small.\n"

let sample_tests =
  [
    ( "seed 3110 gives the recorded output" >:: fun _ ->
      assert_equal ~printer:Fun.id seed_3110_output
        (generated (sample ^ " -k 3 -n 200 -seed 3110 -prompt the")) );
    ( "output is the prompt plus the requested length" >:: fun _ ->
      assert_equal ~printer:string_of_int 203
        (String.length (generated (sample ^ " -k 3 -n 200 -prompt the"))) );
    ( "running twice with the same seed gives the same text" >:: fun _ ->
      let args = sample ^ " -k 3 -n 150 -seed 42 -prompt the" in
      assert_equal ~printer:Fun.id (generated args) (generated args) );
    ( "a different seed gives different text" >:: fun _ ->
      assert_bool "same text"
        (generated (sample ^ " -n 100 -seed 7 -prompt the")
        <> generated (sample ^ " -n 100 -seed 3110 -prompt the")) );
    ( "context 0 works without a prompt" >:: fun _ ->
      assert_equal ~printer:string_of_int 40
        (String.length (generated (sample ^ " -k 0 -n 40"))) );
    ( "length 0 prints only the prompt" >:: fun _ ->
      assert_equal ~printer:Fun.id "the"
        (generated (sample ^ " -n 0 -prompt the")) );
  ]

(* ---------- Errors ---------- *)

let error_tests =
  [
    ( "prompt shorter than the context" >:: fun _ ->
      assert_fails (sample ^ " -prompt th") 1
        "Error: the prompt has 2 characters but needs at least 3" );
    ( "prompt with a character not in the training text" >:: fun _ ->
      assert_fails (sample ^ " -prompt theZ") 1
        "Error: These characters never appear in the training text: Z" );
    ( "negative length" >:: fun _ ->
      assert_fails (sample ^ " -n -1") 1
        "Error: the length must be 0 or more, but got -1" );
    ( "negative context" >:: fun _ ->
      assert_fails (sample ^ " -k -1") 1
        "Error: Context length must be 0 or more, but got -1." );
    ( "context as long as the file" >:: fun _ ->
      assert_fails (forced ^ " -k 9") 1
        "Error: The text is too short: it has 9 character(s) but at least 10 \
         are needed." );
    ( "missing file" >:: fun _ ->
      assert_fails "missing.txt" 1 "Error: File not found: missing.txt" );
    ( "no training file" >:: fun _ ->
      assert_fails "" 2 "Error: no training file given" );
  ]

(* ---------- Neural model ---------- *)

(* [lines out] is the lines of [out], without the final newline. *)
let lines out =
  String.split_on_char '\n' (String.sub out 0 (String.length out - 1))

(* [neural_text out] is the generated text in the output of a neural run: the
   part after the first blank line. *)
let neural_text out =
  let rec after_blank = function
    | [] -> assert_failure "no blank line in the output"
    | "" :: rest -> String.concat "\n" rest
    | _ :: rest -> after_blank rest
  in
  after_blank (lines out)

(* [losses out] is the average losses printed on the "epoch" lines. *)
let losses out =
  List.filter_map
    (fun line ->
      Scanf.sscanf_opt line "epoch %d: average loss %f" (fun _ l -> l))
    (lines out)

(* [neural_run args] is the output of a neural run that should succeed. *)
let neural_run args =
  let code, out, err = run ("-model neural " ^ args) in
  assert_equal ~printer:string_of_int ~msg:err 0 code;
  out

let neural_tests =
  [
    ( "header, one loss line per epoch, then the text" >:: fun _ ->
      let out =
        neural_run (forced ^ " -k 2 -n 7 -prompt ab -seed 0 -epochs 4")
      in
      let ls = lines out in
      assert_equal ~printer:Fun.id
        "neural model: context 2, vocabulary 3, seed 0" (List.hd ls);
      assert_equal ~printer:string_of_int 4 (List.length (losses out));
      assert_equal ~printer:Fun.id "" (List.nth ls 5);
      assert_equal ~printer:string_of_int 9 (String.length (neural_text out)) );
    ( "learns the forced text" >:: fun _ ->
      assert_equal ~printer:Fun.id "abcabcabc"
        (neural_text
           (neural_run (forced ^ " -k 2 -n 7 -prompt ab -epochs 300 -lr 0.5")))
    );
    ( "the loss falls during training" >:: fun _ ->
      let l = losses (neural_run (sample ^ " -epochs 5 -n 0 -prompt the")) in
      assert_equal ~printer:string_of_int 5 (List.length l);
      assert_bool "each epoch lower"
        (List.for_all2 ( > ) (List.filteri (fun i _ -> i < 4) l) (List.tl l)) );
    ( "the first loss is below a uniform guess" >:: fun _ ->
      (* sample.txt has 29 characters, so guessing uniformly costs ln 29 *)
      let l = losses (neural_run (sample ^ " -epochs 1 -n 0 -prompt the")) in
      assert_bool "below ln 29" (List.hd l < log 29.) );
    ( "generated text uses only training characters" >:: fun _ ->
      let text = neural_text (neural_run (sample ^ " -n 150 -prompt the")) in
      assert_equal ~printer:string_of_int 153 (String.length text);
      let training = In_channel.with_open_text sample In_channel.input_all in
      assert_bool "only training characters"
        (String.for_all (fun c -> String.contains training c) text) );
    ( "the same seed gives the same text" >:: fun _ ->
      let args = sample ^ " -n 100 -seed 42 -prompt the" in
      assert_equal ~printer:Fun.id (neural_run args) (neural_run args) );
    ( "loading a saved model gives the same text as training it" >:: fun _ ->
      let file = Filename.temp_file "cli" ".model" in
      let trained =
        neural_run (sample ^ " -n 100 -seed 5 -prompt the -save " ^ file)
      in
      let loaded =
        neural_run ("-load " ^ file ^ " -n 100 -seed 5 -prompt the")
      in
      Sys.remove file;
      assert_equal ~printer:Fun.id (neural_text trained) (neural_text loaded);
      assert_equal ~printer:Fun.id
        ("loaded model from " ^ file)
        (List.nth (lines loaded) 1) );
    ( "zero epochs prints no loss lines" >:: fun _ ->
      assert_equal []
        (losses (neural_run (sample ^ " -epochs 0 -n 10 -prompt the"))) );
  ]

let neural_error_tests =
  [
    (* assert_fails checks that nothing was printed, so no epoch ran first *)
    ( "a short prompt is reported before training" >:: fun _ ->
      assert_fails
        (sample ^ " -model neural -prompt th")
        1 "Error: the prompt has 2 characters but needs at least 3" );
    ( "negative epochs" >:: fun _ ->
      assert_fails
        (sample ^ " -model neural -epochs -1")
        1 "Error: the number of epochs must be 0 or more, but got -1" );
    ( "learning rate 0" >:: fun _ ->
      assert_fails
        (sample ^ " -model neural -lr 0")
        1 "Error: the learning rate must be more than 0 and finite, but got 0"
    );
    ( "infinite learning rate" >:: fun _ ->
      assert_fails
        (sample ^ " -model neural -lr inf")
        1 "Error: the learning rate must be more than 0 and finite, but got inf"
    );
    ( "unknown model" >:: fun _ ->
      let code, _, _ = run (sample ^ " -model gpt") in
      assert_equal ~printer:string_of_int 2 code );
    ( "load without a prompt" >:: fun _ ->
      let file = Filename.temp_file "cli" ".model" in
      ignore (neural_run (forced ^ " -k 2 -n 0 -epochs 1 -save " ^ file));
      assert_fails
        ("-model neural -load " ^ file)
        1 "Error: a prompt is needed with -load (use -prompt TEXT)";
      Sys.remove file );
    ( "load a file that is not a model" >:: fun _ ->
      assert_fails
        ("-model neural -load " ^ sample ^ " -prompt the")
        1
        ("Error: " ^ sample
       ^ " is not a saved neural model: expected \"ocamlgpt-neural-1\"") );
    ( "save without -model neural" >:: fun _ ->
      assert_fails (sample ^ " -save m.txt") 2
        "Error: -save and -load only work with -model neural" );
    ( "a training file and -load together" >:: fun _ ->
      assert_fails
        (sample ^ " -model neural -load m.txt")
        2 "Error: give a training file or -load, not both" );
  ]

(* ---------- Interactive mode ---------- *)

(* fixtures/prompts.txt has the prompts ab, a, an empty line, abZ, and ca. With
   padding, the text is "\n\nabcabcabc", so the start of the text and every step
   after it are forced, even for the prompts shorter than the context. *)
let interactive_tests =
  let prompts = " -n 4 -interactive < fixtures/prompts.txt" in
  let answers = "> abcabc\n\n> abcab\n\n> abca\n\n> > cabcab\n\n> " in
  let trained = forced ^ " -k 2 -epochs 300 -lr 0.5" in
  [
    ( "answers every prompt and goes on after a bad one" >:: fun _ ->
      let code, out, err = run (forced ^ " -k 2" ^ prompts) in
      assert_equal ~printer:string_of_int 0 code;
      assert_equal ~printer:Fun.id
        ("n-gram model: context 2, vocabulary 4, seed 3110\n\n" ^ answers ^ "\n")
        out;
      assert_equal ~printer:Fun.id
        "Error: These characters never appear in the training text: Z\n" err );
    ( "works with the neural model" >:: fun _ ->
      assert_equal ~printer:Fun.id answers
        (neural_text (neural_run (trained ^ prompts))) );
    ( "works with a loaded model" >:: fun _ ->
      let file = Filename.temp_file "cli" ".model" in
      ignore
        (neural_run
           (trained ^ " -save " ^ file ^ " -interactive < fixtures/empty.txt"));
      let loaded = neural_run ("-load " ^ file ^ prompts) in
      Sys.remove file;
      assert_equal ~printer:Fun.id answers (neural_text loaded) );
    ( "no input quits right away" >:: fun _ ->
      let code, out, _ = run (forced ^ " -interactive < fixtures/empty.txt") in
      assert_equal ~printer:string_of_int 0 code;
      assert_equal ~printer:Fun.id
        "n-gram model: context 3, vocabulary 4, seed 3110\n\n> \n" out );
    ( "negative context" >:: fun _ ->
      assert_fails (sample ^ " -interactive -k -1") 1
        "Error: Context length must be 0 or more, but got -1." );
    ( "-prompt with -interactive" >:: fun _ ->
      assert_fails
        (sample ^ " -interactive -prompt the")
        2 "Error: -prompt cannot be used with -interactive" );
  ]

let () =
  run_test_tt_main
    ("cli"
    >::: [
           "forced" >::: forced_tests;
           "sample" >::: sample_tests;
           "errors" >::: error_tests;
           "neural" >::: neural_tests;
           "neural errors" >::: neural_error_tests;
           "interactive" >::: interactive_tests;
         ])
