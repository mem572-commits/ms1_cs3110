(* Command-line interface for OcamlGPT. Loads a training file, fits an n-gram or
   neural model on it, and prints generated text. A neural model can also be
   saved after training and loaded later instead of training again. *)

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
}

let usage =
  "usage: ocamlgpt <training-file> [-model ngram|neural] [-k CONTEXT] [-n \
   LENGTH] [-seed SEED] [-prompt TEXT] [-epochs N] [-lr RATE] [-save FILE]\n\
  \       ocamlgpt -model neural -load FILE -prompt TEXT [-n LENGTH] [-seed \
   SEED]"

(* [bad_usage msg] prints [msg] and the usage line, then exits with code 2. *)
let bad_usage msg =
  prerr_endline ("Error: " ^ msg);
  prerr_endline usage;
  exit 2

(* [parse_args ()] is the config given on the command line. Exits with code 2 if
   there is not exactly one of a training file and [-load], or if [-save] or
   [-load] is used without [-model neural]. *)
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
  }

(* ---------- Running ---------- *)

(* [generate_text vocab ~context ~generate config prompt] is [prompt] followed
   by [config.length] characters from [generate rng ids length], where [ids] is
   the encoding of [prompt]. The prompt and length are checked here since both
   models' generate functions raise Invalid_argument on them. *)
let generate_text vocab ~context ~generate config prompt =
  match Vocab.try_encode vocab prompt with
  | Error cs -> Error (Corpus.error_to_string (Corpus.Unknown_chars cs))
  | Ok ids ->
      if Array.length ids < context then
        Error
          (Printf.sprintf "the prompt has %d characters but needs at least %d"
             (Array.length ids) context)
      else if config.length < 0 then
        Error
          (Printf.sprintf "the length must be 0 or more, but got %d"
             config.length)
      else
        let rng = Random.State.make [| config.seed |] in
        Ok (prompt ^ Vocab.decode vocab (generate rng ids config.length))

(* [default_prompt corpus config] is [config.prompt], or the first
   [config.context] characters of the training text if there is none. *)
let default_prompt corpus config =
  match config.prompt with
  | Some p -> p
  | None -> String.sub (Corpus.text corpus) 0 config.context

let run_ngram corpus config =
  match Ngram.fit corpus ~context:config.context with
  | Error e -> Error (Corpus.error_to_string e)
  | Ok model -> (
      let generate rng prompt length =
        Ngram.generate model rng ~prompt ~length
      in
      match
        generate_text (Corpus.vocab corpus) ~context:config.context ~generate
          config
          (default_prompt corpus config)
      with
      | Error msg -> Error msg
      | Ok text ->
          let header =
            Printf.sprintf "n-gram model: context %d, vocabulary %d, seed %d"
              (Ngram.context_length model)
              (Ngram.vocab_size model) config.seed
          in
          Ok (header ^ "\n\n" ^ text))

(* [neural_output model vocab ~report config prompt] is the header, the lines in
   [report], and the generated text for a trained or loaded neural model. *)
let neural_output model vocab ~report config prompt =
  let generate rng prompt length = Neural.generate model rng ~prompt ~length in
  match
    generate_text vocab
      ~context:(Neural.context_length model)
      ~generate config prompt
  with
  | Error msg -> Error msg
  | Ok text ->
      let header =
        Printf.sprintf "neural model: context %d, vocabulary %d, seed %d"
          (Neural.context_length model)
          (Neural.vocab_size model) config.seed
      in
      Ok (String.concat "\n" (header :: report) ^ "\n\n" ^ text)

(* [train_neural corpus config] trains a neural model on [corpus], saves it if
   [-save] was given, and is the output to print. *)
let train_neural corpus config =
  if config.epochs < 0 then
    Error
      (Printf.sprintf "the number of epochs must be 0 or more, but got %d"
         config.epochs)
  else if not (config.learning_rate > 0.) then
    Error
      (Printf.sprintf "the learning rate must be more than 0, but got %g"
         config.learning_rate)
  else
    match
      Neural.fit corpus ~context:config.context
        ~learning_rate:config.learning_rate ~epochs:config.epochs
        ~seed:config.seed
    with
    | Error e -> Error (Corpus.error_to_string e)
    | Ok (model, losses) -> (
        let vocab = Corpus.vocab corpus in
        let loss_lines =
          List.mapi
            (fun i loss ->
              Printf.sprintf "epoch %d: average loss %.4f" (i + 1) loss)
            losses
        in
        let saved =
          match config.save with
          | None -> Ok []
          | Some file -> (
              match Neural.save model vocab file with
              | Ok () -> Ok [ "saved model to " ^ file ]
              | Error msg -> Error ("could not save the model: " ^ msg))
        in
        match saved with
        | Error msg -> Error msg
        | Ok save_lines ->
            neural_output model vocab ~report:(loss_lines @ save_lines) config
              (default_prompt corpus config))

(* [load_neural file config] loads a saved neural model and is the output to
   print. A loaded model has no training text, so a prompt must be given. *)
let load_neural file config =
  match Neural.load file with
  | Error msg -> Error msg
  | Ok (model, vocab) -> (
      match config.prompt with
      | None -> Error "a prompt is needed with -load (use -prompt TEXT)"
      | Some prompt ->
          neural_output model vocab
            ~report:[ "loaded model from " ^ file ]
            config prompt)

(* [run config] is the text to print, or an error message. Nothing is printed
   here, so all output happens in one place below. *)
let run config =
  match config.source with
  | Load file -> load_neural file config
  | Train path -> (
      match Corpus.load path with
      | Error e -> Error (Corpus.error_to_string e)
      | Ok corpus -> (
          match config.model with
          | Ngram_model -> run_ngram corpus config
          | Neural_model -> train_neural corpus config))

let () =
  let config = parse_args () in
  match run config with
  | Error msg ->
      prerr_endline ("Error: " ^ msg);
      exit 1
  | Ok output -> print_endline output
