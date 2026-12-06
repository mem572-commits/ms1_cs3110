type error =
  | File_not_found of string
  | Not_a_file of string
  | Read_error of string * string
  | Empty_text
  | Too_short of {
      length : int;
      required : int;
    }
  | Invalid_context_length of int
  | Invalid_ratio of float
  | Unknown_chars of char list
  | Non_ascii of {
      line : int;
      column : int;
      found : string;
    }

let error_to_string = function
  | File_not_found path -> Printf.sprintf "File not found: %s" path
  | Not_a_file path -> Printf.sprintf "Not a file (it is a directory): %s" path
  | Read_error (path, msg) -> Printf.sprintf "Could not read %s: %s" path msg
  | Empty_text -> "The training text is empty."
  | Too_short { length; required } ->
      Printf.sprintf
        "The text is too short: it has %d character(s) but at least %d are \
         needed."
        length required
  | Invalid_context_length n ->
      Printf.sprintf "Context length must be 0 or more, but got %d." n
  | Invalid_ratio r ->
      Printf.sprintf
        "Train ratio must be between 0 and 1 (exclusive), but got %g." r
  | Unknown_chars cs ->
      Printf.sprintf "These characters never appear in the training text: %s"
        (String.concat " " (List.map Vocab.display_char cs))
  | Non_ascii { line; column; found } ->
      Printf.sprintf
        "Line %d, column %d has a character that cannot be used: %s. Only \
         English text is supported. Curly quotes, dashes and accented letters \
         are converted to plain ASCII, but other characters must be removed."
        line column found

(* ---------- Reading text ---------- *)

let bom = "\xEF\xBB\xBF"

let strip_bom s =
  let n = String.length bom in
  if String.length s >= n && String.sub s 0 n = bom then
    String.sub s n (String.length s - n)
  else s

let normalize s =
  let s = strip_bom s in
  let n = String.length s in
  let buf = Buffer.create n in
  let rec go i =
    if i < n then
      match s.[i] with
      | '\r' ->
          Buffer.add_char buf '\n';
          if i + 1 < n && s.[i + 1] = '\n' then go (i + 2) else go (i + 1)
      | c ->
          Buffer.add_char buf c;
          go (i + 1)
  in
  go 0;
  Buffer.contents buf

(* [latin1_letters.(code - 0xC0)] is the ASCII replacement for the character
   with Unicode code point [code], for [code] in [0xC0 .. 0xFF]. This range
   holds the accented Latin letters, plus [×] (0xD7) and [÷] (0xF7). *)
let latin1_letters =
  [|
    (* 0xC0 - 0xCF *)
    "A";
    "A";
    "A";
    "A";
    "A";
    "A";
    "AE";
    "C";
    "E";
    "E";
    "E";
    "E";
    "I";
    "I";
    "I";
    "I";
    (* 0xD0 - 0xDF *)
    "D";
    "N";
    "O";
    "O";
    "O";
    "O";
    "O";
    "x";
    "O";
    "U";
    "U";
    "U";
    "U";
    "Y";
    "Th";
    "ss";
    (* 0xE0 - 0xEF *)
    "a";
    "a";
    "a";
    "a";
    "a";
    "a";
    "ae";
    "c";
    "e";
    "e";
    "e";
    "e";
    "i";
    "i";
    "i";
    "i";
    (* 0xF0 - 0xFF *)
    "d";
    "n";
    "o";
    "o";
    "o";
    "o";
    "o";
    "/";
    "o";
    "u";
    "u";
    "u";
    "u";
    "y";
    "th";
    "y";
  |]

(* [ascii_replacement code] is [Some r] if the character with Unicode code point
   [code] (which is not ASCII) should be replaced by the ASCII text [r], or
   [None] if it has no replacement. *)
let ascii_replacement code =
  match code with
  | 0x00A0 -> Some " "
  | 0x200B | 0x200C | 0x200D | 0x2060 | 0xFEFF -> Some ""
  | 0x2018 | 0x2019 | 0x201A | 0x201B | 0x2032 -> Some "'"
  | 0x00AB | 0x00BB | 0x201C | 0x201D | 0x201E | 0x201F | 0x2033 -> Some "\""
  | 0x2010 | 0x2011 | 0x2012 | 0x2013 | 0x2212 -> Some "-"
  | 0x2014 | 0x2015 -> Some "--"
  | 0x2026 -> Some "..."
  | c when c >= 0xC0 && c <= 0xFF -> Some latin1_letters.(c - 0xC0)
  | _ -> None

let to_ascii s =
  let n = String.length s in
  let buf = Buffer.create n in
  (* [go i line column] converts [s] from byte [i] on, where the character at
     byte [i] is at [line] and [column]. *)
  let rec go i line column =
    if i >= n then Ok (Buffer.contents buf)
    else
      let c = s.[i] in
      if Char.code c < 128 then begin
        Buffer.add_char buf c;
        if c = '\n' then go (i + 1) (line + 1) 1
        else go (i + 1) line (column + 1)
      end
      else
        let d = String.get_utf_8_uchar s i in
        if not (Uchar.utf_decode_is_valid d) then
          Error
            (Non_ascii
               {
                 line;
                 column;
                 found =
                   Printf.sprintf
                     "the byte 0x%02X, which is not valid UTF-8 (save the file \
                      as UTF-8)"
                     (Char.code c);
               })
        else
          let len = Uchar.utf_decode_length d in
          let code = Uchar.to_int (Uchar.utf_decode_uchar d) in
          match ascii_replacement code with
          | Some r ->
              Buffer.add_string buf r;
              go (i + len) line (column + 1)
          | None ->
              Error
                (Non_ascii
                   {
                     line;
                     column;
                     found =
                       Printf.sprintf "\"%s\" (U+%04X)" (String.sub s i len)
                         code;
                   })
  in
  go 0 1 1

let read_file path =
  if not (Sys.file_exists path) then Error (File_not_found path)
  else if Sys.is_directory path then Error (Not_a_file path)
  else
    match In_channel.with_open_bin path In_channel.input_all with
    | contents -> to_ascii (normalize contents)
    | exception Sys_error msg -> Error (Read_error (path, msg))

(* ---------- Corpora ---------- *)

(* AF: [{ text; vocab; ids }] is the training text [text], encoded with [vocab].

   RI: [text <> ""]. Every character of [text] is in [vocab]. [ids =
   Vocab.encode vocab text]. [ids] is never shared outside this module, so it
   cannot be mutated. *)
type t = {
  text : string;
  vocab : Vocab.t;
  ids : int array;
}

let of_string_with_vocab vocab text =
  if text = "" then Error Empty_text
  else
    match Vocab.try_encode vocab text with
    | Ok ids -> Ok { text; vocab; ids }
    | Error cs -> Error (Unknown_chars cs)

let of_string text = of_string_with_vocab (Vocab.of_string text) text
let load path = Result.bind (read_file path) of_string
let text c = c.text
let vocab c = c.vocab
let length c = String.length c.text
let ids c = Array.copy c.ids

let id_at c i =
  if i < 0 || i >= length c then
    invalid_arg
      (Printf.sprintf "Corpus.id_at: index %d is not in 0..%d" i (length c - 1))
  else c.ids.(i)

let encode_prompt c prompt =
  match Vocab.try_encode c.vocab prompt with
  | Ok ids -> Ok ids
  | Error cs -> Error (Unknown_chars cs)

let sub c start len =
  {
    text = String.sub c.text start len;
    vocab = c.vocab;
    ids = Array.sub c.ids start len;
  }

let split c ~train_ratio =
  if not (train_ratio > 0. && train_ratio < 1.) then
    Error (Invalid_ratio train_ratio)
  else
    let n = length c in
    let n_train = int_of_float (Float.of_int n *. train_ratio) in
    (* Since [train_ratio < 1], [n_train < n] always holds. The second check
       only guards the [valid] part against ever being empty. *)
    if n_train < 1 || n_train >= n then
      Error (Too_short { length = n; required = 2 })
    else Ok (sub c 0 n_train, sub c n_train (n - n_train))

let summary c =
  Printf.sprintf "Characters: %d\nVocabulary size: %d\nVocabulary: %s"
    (length c) (Vocab.size c.vocab) (Vocab.to_string c.vocab)

(* ---------- Statistics ---------- *)

let char_counts c =
  let counts = Array.make (Vocab.size c.vocab) 0 in
  Array.iter (fun i -> counts.(i) <- counts.(i) + 1) c.ids;
  counts

type stats = {
  characters : int;
  lines : int;
  words : int;
  vocab_size : int;
  frequencies : (char * int) list;
  entropy : float;
  uniform_loss : float;
}

let is_space = function
  | ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c' -> true
  | _ -> false

(* [count_words s] is the number of maximal runs of non-space characters in
   [s]. *)
let count_words s =
  let words, _ =
    String.fold_left
      (fun (words, in_word) ch ->
        if is_space ch then (words, false)
        else if in_word then (words, true)
        else (words + 1, true))
      (0, false) s
  in
  words

(* [count_lines s] is the number of ['\n'] in non-empty [s], plus one if [s]
   does not end with ['\n']. *)
let count_lines s =
  let newlines =
    String.fold_left (fun k ch -> if ch = '\n' then k + 1 else k) 0 s
  in
  if s.[String.length s - 1] = '\n' then newlines else newlines + 1

let stats c =
  let counts = char_counts c in
  let total = Float.of_int (length c) in
  let entropy =
    Array.fold_left
      (fun acc k ->
        if k = 0 then acc
        else
          let p = Float.of_int k /. total in
          acc -. (p *. log p))
      0. counts
  in
  let frequencies =
    List.init (Array.length counts) (fun i ->
        (Vocab.decode_id c.vocab i, counts.(i)))
    |> List.stable_sort (fun (_, a) (_, b) -> compare b a)
  in
  let vocab_size = Vocab.size c.vocab in
  {
    characters = length c;
    lines = count_lines c.text;
    words = count_words c.text;
    vocab_size;
    frequencies;
    entropy;
    uniform_loss = log (Float.of_int vocab_size);
  }

let stats_to_string ?(top = 10) s =
  if top < 0 then invalid_arg "Corpus.stats_to_string: top must be 0 or more";
  let shown = List.filteri (fun i _ -> i < top) s.frequencies in
  let percent k = 100. *. Float.of_int k /. Float.of_int s.characters in
  let common =
    String.concat ", "
      (List.map
         (fun (ch, k) ->
           Printf.sprintf "%s %.1f%%" (Vocab.display_char ch) (percent k))
         shown)
  in
  Printf.sprintf
    "Characters: %d\n\
     Lines: %d\n\
     Words: %d\n\
     Vocabulary size: %d\n\
     Unigram entropy: %.3f nats per character (uniform guess: %.3f)\n\
     Most common: %s"
    s.characters s.lines s.words s.vocab_size s.entropy s.uniform_loss common

(* ---------- Training examples ---------- *)

type example = {
  context : int array;
  target : int;
}

let check_context c ~context =
  if context < 0 then Error (Invalid_context_length context)
  else if length c <= context then
    Error (Too_short { length = length c; required = context + 1 })
  else Ok (length c - context)

let num_examples c ~context = check_context c ~context

let examples_seq c ~context =
  Result.map
    (fun count ->
      Seq.init count (fun i ->
          { context = Array.sub c.ids i context; target = c.ids.(i + context) }))
    (check_context c ~context)

let examples c ~context = Result.map List.of_seq (examples_seq c ~context)

(* ---------- Start-of-text padding ---------- *)

let pad_char = '\n'

let pad_start c ~context =
  if context < 0 then Error (Invalid_context_length context)
  else of_string (String.make context pad_char ^ c.text)

let pad_prompt c ~context prompt =
  if context < 0 then Error (Invalid_context_length context)
  else
    match encode_prompt c prompt with
    | Error e -> Error e
    | Ok ids -> (
        let missing = context - Array.length ids in
        if missing <= 0 then Ok ids
        else
          match Vocab.id_of_char c.vocab pad_char with
          | None -> Error (Unknown_chars [ pad_char ])
          | Some pad -> Ok (Array.append (Array.make missing pad) ids))
