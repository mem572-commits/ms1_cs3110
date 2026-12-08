(* Command-line interface for OcamlGPT. Loads a training file, fits an n-gram or
   neural model on it, and prints generated text for one prompt or for each
   prompt typed. A neural model can also be saved after training and loaded
   later instead of training again. *)

open Ocamlgpt

(* ---------- Settings ---------- *)

type model_kind =
  | Ngram_model
  | Neural_model

(* Where the model comes from: fitted on a training file, or loaded from a file
   written by [-save]. *)
type source =
  | Train of string
  | Load of string

type config = {
  source : source;
  model : model_kind;
  context : int;
  length : int;
  seed : int;
  prompt : string option;
  epochs : int;
  learning_rate : float;
  save : string option;
  interactive : bool;
}

let usage =
  "usage: ocamlgpt <training-file> [-model ngram|neural] [-k CONTEXT] [-n \
   LENGTH] [-seed SEED] [-prompt TEXT | -interactive] [-epochs N] [-lr RATE] \
   [-save FILE]\n\
  \       ocamlgpt -model neural -load FILE (-prompt TEXT | -interactive) [-n \
   LENGTH] [-seed SEED]"

(* [bad_usage msg] prints [msg] and the usage line, then exits with code 2. *)
let bad_usage msg =
  prerr_endline ("Error: " ^ msg);
  prerr_endline usage;
  exit 2

(* [parse_args ()] is the config given on the command line. Exits with code 2 if
   there is not exactly one of a training file and [-load], if [-save] or
   [-load] is used without [-model neural], or if [-prompt] is used with
   [-interactive]. *)
let parse_args () =
  let path = ref "" in
  let load = ref None in
  let model = ref Ngram_model in
  let context = ref 3 in
  let length = ref 200 in
  let seed = ref 3110 in
  let prompt = ref None in
  let epochs = ref 10 in
  let learning_rate = ref 0.1 in
  let save = ref None in
  let interactive = ref false in
  let specs =
    [
      ( "-model",
        Arg.Symbol
          ( [ "ngram"; "neural" ],
            fun s -> model := if s = "neural" then Neural_model else Ngram_model
          ),
        "  model to use (default ngram)" );
      ("-k", Arg.Set_int context, "CONTEXT  context length (default 3)");
      ("-n", Arg.Set_int length, "LENGTH  characters to generate (default 200)");
      ("-seed", Arg.Set_int seed, "SEED  random seed (default 3110)");
      ( "-prompt",
        Arg.String (fun s -> prompt := Some s),
        "TEXT  starting text (default: start of the training file)" );
      ( "-epochs",
        Arg.Set_int epochs,
        "N  neural only: passes over the training text (default 10)" );
      ( "-lr",
        Arg.Set_float learning_rate,
        "RATE  neural only: learning rate (default 0.1)" );
      ( "-save",
        Arg.String (fun s -> save := Some s),
        "FILE  neural only: save the trained model to FILE" );
      ( "-load",
        Arg.String (fun s -> load := Some s),
        "FILE  neural only: load a saved model instead of training" );
      ( "-interactive",
        Arg.Set interactive,
        " type prompts one per line, Ctrl-D to quit" );
    ]
  in
  let set_path s =
    if !path = "" then path := s
    else raise (Arg.Bad "only one training file can be given")
  in
  Arg.parse specs set_path usage;
  let source =
    match (!path, !load) with
    | "", None -> bad_usage "no training file given"
    | "", Some file -> Load file
    | p, None -> Train p
    | _, Some _ -> bad_usage "give a training file or -load, not both"
  in
  if !model = Ngram_model && (!save <> None || !load <> None) then
    bad_usage "-save and -load only work with -model neural";
  if !interactive && !prompt <> None then
    bad_usage "-prompt cannot be used with -interactive";
  {
    source;
    model = !model;
    context = !context;
    length = !length;
    seed = !seed;
    prompt = !prompt;
    epochs = !epochs;
    learning_rate = !learning_rate;
    save = !save;
    interactive = !interactive;
  }

(* ---------- Checking input ---------- *)

(* [check_config config] is an error message if a number in [config] is out of
   range. The context length is checked by Corpus. *)
let check_config config =
  if config.length < 0 then
    Error
      (Printf.sprintf "the length must be 0 or more, but got %d" config.length)
  else if config.epochs < 0 then
    Error
      (Printf.sprintf "the number of epochs must be 0 or more, but got %d"
         config.epochs)
  else if not (config.learning_rate > 0. && config.learning_rate < infinity)
  then
    Error
      (Printf.sprintf
         "the learning rate must be more than 0 and finite, but got %g"
         config.learning_rate)
  else Ok ()

(* [check_prompt corpus config prompt] is the ids of [prompt], or an error
   message if it has an unknown character or is shorter than the context. *)
let check_prompt corpus config prompt =
  match Corpus.encode_prompt corpus prompt with
  | Error e -> Error (Corpus.error_to_string e)
  | Ok ids ->
      if Array.length ids < config.context then
        Error
          (Printf.sprintf "the prompt has %d characters but needs at least %d"
             (Array.length ids) config.context)
      else Ok ids

(* ---------- Models ---------- *)

(* Both models' generate functions have this type once they are given a
   model. *)
type generate = Random.State.t -> prompt:int array -> length:int -> int array

let print_header name config vocab =
  Printf.printf "%s model: context %d, vocabulary %d, seed %d\n%!" name
    config.context (Vocab.size vocab) config.seed

(* [fit_ngram corpus config] prints the header and is the generate function of
   an n-gram model fitted on [corpus]. *)
let fit_ngram corpus config : (generate, string) result =
  match Ngram.fit corpus ~context:config.context with
  | Error e -> Error (Corpus.error_to_string e)
  | Ok model ->
      print_header "n-gram" config (Corpus.vocab corpus);
      Ok (Ngram.generate model)

(* [train_neural corpus config] trains a neural model on [corpus], saves it if
   [-save] was given, and is its generate function. Prints the header, then the
   loss as each epoch ends, since training can take a while. *)
let train_neural corpus config : (generate, string) result =
  match Corpus.num_examples corpus ~context:config.context with
  | Error e -> Error (Corpus.error_to_string e)
  | Ok _ -> (
      let vocab = Corpus.vocab corpus in
      print_header "neural" config vocab;
      let on_epoch = Printf.printf "epoch %d: average loss %.4f\n%!" in
      match
        Neural.fit corpus ~on_epoch ~context:config.context
          ~learning_rate:config.learning_rate ~epochs:config.epochs
          ~seed:config.seed
      with
      | Error e -> Error (Corpus.error_to_string e)
      | Ok (model, _) -> (
          match config.save with
          | None -> Ok (Neural.generate model)
          | Some file -> (
              match Neural.save model vocab file with
              | Error msg -> Error ("could not save the model: " ^ msg)
              | Ok () ->
                  print_endline ("saved model to " ^ file);
                  Ok (Neural.generate model))))

let train corpus config =
  match config.model with
  | Ngram_model -> fit_ngram corpus config
  | Neural_model -> train_neural corpus config

(* ---------- Running ---------- *)

(* [generate_text corpus generate config rng prompt ids] is [prompt], whose ids
   are [ids], followed by [config.length] generated characters. *)
let generate_text corpus (generate : generate) config rng prompt ids =
  let out = generate rng ~prompt:ids ~length:config.length in
  prompt ^ Vocab.decode (Corpus.vocab corpus) out

(* [print_text corpus generate config prompt ids] prints a blank line and the
   text generated from one prompt. *)
let print_text corpus generate config prompt ids =
  let rng = Random.State.make [| config.seed |] in
  print_endline ("\n" ^ generate_text corpus generate config rng prompt ids)

(* [prompt_loop corpus generate config rng] reads prompts until the end of the
   input. A bad prompt prints an error and the loop goes on. *)
let rec prompt_loop corpus generate config rng =
  print_string "> ";
  match read_line () with
  | exception End_of_file -> print_newline ()
  | prompt ->
      (match Corpus.pad_prompt corpus ~context:config.context prompt with
      | Error e -> prerr_endline ("Error: " ^ Corpus.error_to_string e)
      | Ok ids ->
          let text = generate_text corpus generate config rng prompt ids in
          print_endline (text ^ "\n"));
      prompt_loop corpus generate config rng

let start_prompts corpus generate config =
  print_newline ();
  prompt_loop corpus generate config (Random.State.make [| config.seed |])

(* [run_once corpus config] trains a model and prints the text generated from
   one prompt. With no prompt, the first [config.context] characters of the
   training text are used. The context and prompt are checked before training,
   so a mistake is reported right away. *)
let run_once corpus config =
  match Corpus.num_examples corpus ~context:config.context with
  | Error e -> Error (Corpus.error_to_string e)
  | Ok _ -> (
      let prompt =
        match config.prompt with
        | Some p -> p
        | None -> String.sub (Corpus.text corpus) 0 config.context
      in
      match check_prompt corpus config prompt with
      | Error msg -> Error msg
      | Ok ids -> (
          match train corpus config with
          | Error msg -> Error msg
          | Ok generate ->
              print_text corpus generate config prompt ids;
              Ok ()))

(* [run_interactive corpus config] trains a model once, then generates text for
   each prompt typed. The text is padded so that prompts shorter than the
   context work. *)
let run_interactive corpus config =
  match Corpus.pad_start corpus ~context:config.context with
  | Error e -> Error (Corpus.error_to_string e)
  | Ok padded -> (
      match train padded config with
      | Error msg -> Error msg
      | Ok generate ->
          start_prompts padded generate config;
          Ok ())

(* [run_loaded model corpus file config] generates text with a loaded model.
   There is no training text to take a prompt from, so one must be given.
   [corpus] is only used for its vocabulary. *)
let run_loaded model corpus file config =
  let config = { config with context = Neural.context_length model } in
  let print_loaded () =
    print_header "neural" config (Corpus.vocab corpus);
    print_endline ("loaded model from " ^ file)
  in
  if config.interactive then begin
    print_loaded ();
    start_prompts corpus (Neural.generate model) config;
    Ok ()
  end
  else
    match config.prompt with
    | None -> Error "a prompt is needed with -load (use -prompt TEXT)"
    | Some prompt -> (
        match check_prompt corpus config prompt with
        | Error msg -> Error msg
        | Ok ids ->
            print_loaded ();
            print_text corpus (Neural.generate model) config prompt ids;
            Ok ())

(* [run config] runs the program, or is an error message. *)
let run config =
  match check_config config with
  | Error msg -> Error msg
  | Ok () -> (
      match config.source with
      | Train path -> (
          match Corpus.load path with
          | Error e -> Error (Corpus.error_to_string e)
          | Ok corpus ->
              if config.interactive then run_interactive corpus config
              else run_once corpus config)
      | Load file -> (
          match Neural.load file with
          | Error msg -> Error msg
          | Ok (model, vocab) -> (
              (* Any text with the model's vocabulary works here. *)
              match
                Corpus.of_string_with_vocab vocab (Vocab.serialize vocab)
              with
              | Error e -> Error (Corpus.error_to_string e)
              | Ok corpus -> run_loaded model corpus file config)))

let () =
  let config = parse_args () in
  match run config with
  | Error msg ->
      prerr_endline ("Error: " ^ msg);
      exit 1
  | Ok () -> ()
