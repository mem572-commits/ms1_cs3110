(* Command-line interface for OcamlGPT. Loads a training file, fits an n-gram
   or neural model on it, and prints generated text. *)

open Ocamlgpt

(* ---------- Settings ---------- *)

type model_kind =
  | Ngram_model
  | Neural_model

type config = {
  path : string;
  kind : model_kind;
  context : int;
  length : int;
  seed : int;
  prompt : string option;
  epochs : int;
  learning_rate : float;
  interactive : bool;
}

let usage =
  "usage: ocamlgpt <training-file> [-model ngram|neural] [-k CONTEXT] [-n \
   LENGTH] [-seed SEED] [-prompt TEXT] [-epochs EPOCHS] [-lr RATE] \
   [-interactive]"

(* [parse_args ()] is the config given on the command line. Exits with code 2
   if there is not exactly one training file. *)
let parse_args () =
  let path = ref "" in
  let kind = ref Ngram_model in
  let context = ref 3 in
  let length = ref 200 in
  let seed = ref 3110 in
  let prompt = ref None in
  let epochs = ref 5 in
  let learning_rate = ref 0.05 in
  let interactive = ref false in
  let set_kind s = kind := if s = "neural" then Neural_model else Ngram_model in
  let specs =
    [
      ( "-model",
        Arg.Symbol ([ "ngram"; "neural" ], set_kind),
        "  model to use (default ngram)" );
      ("-k", Arg.Set_int context, "CONTEXT  context length (default 3)");
      ("-n", Arg.Set_int length, "LENGTH  characters to generate (default 200)");
      ("-seed", Arg.Set_int seed, "SEED  random seed (default 3110)");
      ( "-prompt",
        Arg.String (fun s -> prompt := Some s),
        "TEXT  starting text (default: start of the training file)" );
      ( "-epochs",
        Arg.Set_int epochs,
        "EPOCHS  neural model: passes over the text (default 5)" );
      ( "-lr",
        Arg.Set_float learning_rate,
        "RATE  neural model: learning rate (default 0.05)" );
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
  if !path = "" then begin
    prerr_endline "Error: no training file given";
    prerr_endline usage;
    exit 2
  end;
  {
    path = !path;
    kind = !kind;
    context = !context;
    length = !length;
    seed = !seed;
    prompt = !prompt;
    epochs = !epochs;
    learning_rate = !learning_rate;
    interactive = !interactive;
  }

(* ---------- Checking input ---------- *)

(* [check_config config] is an error message if a setting in [config] is not
   allowed. The context length is checked by Corpus. *)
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
      (Printf.sprintf "the learning rate must be more than 0, but got %g"
         config.learning_rate)
  else if config.interactive && config.prompt <> None then
    Error "-prompt cannot be used with -interactive"
  else Ok ()

(* [check_prompt corpus config] is the prompt and its ids. With no prompt, the
   first [config.context] characters of the training text are used. The context
   length is checked first since String.sub raises Invalid_argument on a bad
   one. *)
let check_prompt corpus config =
  match Corpus.num_examples corpus ~context:config.context with
  | Error e -> Error (Corpus.error_to_string e)
  | Ok _ -> (
      let prompt =
        match config.prompt with
        | Some p -> p
        | None -> String.sub (Corpus.text corpus) 0 config.context
      in
      match Corpus.encode_prompt corpus prompt with
      | Error e -> Error (Corpus.error_to_string e)
      | Ok ids ->
          if Array.length ids < config.context then
            Error
              (Printf.sprintf
                 "the prompt has %d characters but needs at least %d"
                 (Array.length ids) config.context)
          else Ok (prompt, ids))

(* ---------- Models ---------- *)

(* A trained model of either kind: the line describing it and its generate
   function. *)
type model = {
  header : string;
  generate : Random.State.t -> prompt:int array -> length:int -> int array;
}

(* [fit_ngram corpus config] is an n-gram model fitted on [corpus]. *)
let fit_ngram corpus config =
  match Ngram.fit corpus ~context:config.context with
  | Error e -> Error (Corpus.error_to_string e)
  | Ok model ->
      let header =
        Printf.sprintf "n-gram model: context %d, vocabulary %d, seed %d"
          (Ngram.context_length model)
          (Ngram.vocab_size model) config.seed
      in
      Ok { header; generate = Ngram.generate model }

(* [train_neural corpus config] is a neural model trained on [corpus]. Prints
   the loss after each epoch to standard error, since training can take a
   while. *)
let train_neural corpus config =
  match Corpus.examples corpus ~context:config.context with
  | Error e -> Error (Corpus.error_to_string e)
  | Ok exs ->
      let vocab_size = Vocab.size (Corpus.vocab corpus) in
      let model =
        Neural.create ~vocab_size ~context:config.context ~seed:config.seed
      in
      for epoch = 1 to config.epochs do
        let losses =
          Neural.train model ~learning_rate:config.learning_rate ~epochs:1 exs
        in
        prerr_endline
          (Printf.sprintf "epoch %d of %d: training loss %.3f" epoch
             config.epochs (List.hd losses))
      done;
      let header =
        Printf.sprintf
          "neural model: context %d, vocabulary %d, seed %d, epochs %d, \
           learning rate %g"
          config.context vocab_size config.seed config.epochs
          config.learning_rate
      in
      Ok { header; generate = Neural.generate model }

(* [train corpus config] is the model chosen by [config.kind]. *)
let train corpus config =
  match config.kind with
  | Ngram_model -> fit_ngram corpus config
  | Neural_model -> train_neural corpus config

(* ---------- Running ---------- *)

(* [generate_text corpus model config rng prompt ids] is [prompt], whose ids are
   [ids], followed by [config.length] generated characters. *)
let generate_text corpus model config rng prompt ids =
  let out = model.generate rng ~prompt:ids ~length:config.length in
  prompt ^ Vocab.decode (Corpus.vocab corpus) out

(* [run_once corpus config] prints the text generated from one prompt. The
   prompt is checked before training, so a mistake is reported right away. *)
let run_once corpus config =
  match check_prompt corpus config with
  | Error msg -> Error msg
  | Ok (prompt, ids) -> (
      match train corpus config with
      | Error msg -> Error msg
      | Ok model ->
          let rng = Random.State.make [| config.seed |] in
          let text = generate_text corpus model config rng prompt ids in
          print_endline (model.header ^ "\n\n" ^ text);
          Ok ())

(* [prompt_loop corpus model config rng] reads prompts until the end of the
   input. A bad prompt prints an error and the loop goes on. *)
let rec prompt_loop corpus model config rng =
  print_string "> ";
  match read_line () with
  | exception End_of_file -> print_newline ()
  | prompt ->
      (match Corpus.pad_prompt corpus ~context:config.context prompt with
      | Error e -> prerr_endline ("Error: " ^ Corpus.error_to_string e)
      | Ok ids ->
          let text = generate_text corpus model config rng prompt ids in
          print_endline (text ^ "\n"));
      prompt_loop corpus model config rng

(* [run_interactive corpus config] trains once, then generates text for each
   prompt typed. The text is padded so that prompts shorter than the context
   work. *)
let run_interactive corpus config =
  match Corpus.pad_start corpus ~context:config.context with
  | Error e -> Error (Corpus.error_to_string e)
  | Ok padded -> (
      match train padded config with
      | Error msg -> Error msg
      | Ok model ->
          print_endline (model.header ^ "\n");
          prompt_loop padded model config (Random.State.make [| config.seed |]);
          Ok ())

(* [run config] checks the settings, loads the training file, and runs the
   program on it. *)
let run config =
  match check_config config with
  | Error msg -> Error msg
  | Ok () -> (
      match Corpus.load config.path with
      | Error e -> Error (Corpus.error_to_string e)
      | Ok corpus ->
          if config.interactive then run_interactive corpus config
          else run_once corpus config)

let () =
  let config = parse_args () in
  match run config with
  | Error msg ->
      prerr_endline ("Error: " ^ msg);
      exit 1
  | Ok () -> ()
