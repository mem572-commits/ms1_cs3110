open OUnit2
open Ocamlgpt

(* ---------- Helpers ---------- *)

let get_ok = function
  | Ok x -> x
  | Error e -> assert_failure ("unexpected error: " ^ Corpus.error_to_string e)

let assert_error expected = function
  | Ok _ -> assert_failure "expected an error, got Ok"
  | Error e -> assert_equal ~printer:Corpus.error_to_string expected e

let print_ints a =
  "[|" ^ String.concat "; " (Array.to_list (Array.map string_of_int a)) ^ "|]"

let print_chars cs = String.concat " " (List.map Vocab.display_char cs)
let fixture name = Filename.concat "fixtures" name
let corpus s = get_ok (Corpus.of_string s)

(* ---------- Vocab ---------- *)

let vocab_tests =
  let v = Vocab.of_string "hello" in
  [
    ( "size counts distinct chars" >:: fun _ ->
      assert_equal ~printer:string_of_int 4 (Vocab.size v) );
    ( "ids follow character order" >:: fun _ ->
      assert_equal ~printer:print_chars [ 'e'; 'h'; 'l'; 'o' ] (Vocab.chars v)
    );
    ( "empty vocabulary" >:: fun _ ->
      assert_equal 0 (Vocab.size (Vocab.of_string "")) );
    ( "order of input does not matter" >:: fun _ ->
      assert_bool "equal" (Vocab.equal v (Vocab.of_string "olleh")) );
    ( "of_chars ignores duplicates" >:: fun _ ->
      assert_bool "equal"
        (Vocab.equal v (Vocab.of_chars [ 'o'; 'h'; 'e'; 'l'; 'l' ])) );
    ( "id_of_char known" >:: fun _ ->
      assert_equal (Some 2) (Vocab.id_of_char v 'l') );
    ( "id_of_char unknown" >:: fun _ ->
      assert_equal None (Vocab.id_of_char v 'z') );
    ( "char_of_id in range" >:: fun _ ->
      assert_equal (Some 'o') (Vocab.char_of_id v 3) );
    ( "char_of_id out of range" >:: fun _ ->
      assert_equal None (Vocab.char_of_id v 4);
      assert_equal None (Vocab.char_of_id v (-1)) );
    ( "mem" >:: fun _ ->
      assert_bool "h in" (Vocab.mem v 'h');
      assert_bool "z out" (not (Vocab.mem v 'z')) );
    ( "encode" >:: fun _ ->
      assert_equal ~printer:print_ints [| 1; 0; 2; 2; 3 |]
        (Vocab.encode v "hello") );
    ("encode empty" >:: fun _ -> assert_equal [||] (Vocab.encode v ""));
    ( "encode unknown raises" >:: fun _ ->
      assert_raises (Vocab.Unknown_char 'z') (fun () -> Vocab.encode v "hez") );
    ( "decode" >:: fun _ ->
      assert_equal ~printer:Fun.id "hole" (Vocab.decode v [| 1; 3; 2; 0 |]) );
    ( "decode out of range raises" >:: fun _ ->
      assert_raises (Invalid_argument "Vocab.decode_id: id 9 is not in 0..3")
        (fun () -> Vocab.decode v [| 0; 9 |]) );
    ( "try_encode ok" >:: fun _ ->
      assert_equal (Ok [| 3; 1 |]) (Vocab.try_encode v "oh") );
    ( "try_encode lists unknown chars once, in order" >:: fun _ ->
      assert_equal (Error [ 'z'; '!' ]) (Vocab.try_encode v "hz!zz") );
    ( "unknown_chars none" >:: fun _ ->
      assert_equal [] (Vocab.unknown_chars v "hello") );
    ( "serialize round trip" >:: fun _ ->
      assert_equal ~printer:Fun.id "ehlo" (Vocab.serialize v);
      assert_bool "equal" (Vocab.equal v (Vocab.of_string (Vocab.serialize v)))
    );
    ( "display_char special chars" >:: fun _ ->
      assert_equal "\\n" (Vocab.display_char '\n');
      assert_equal "' '" (Vocab.display_char ' ');
      assert_equal "\\x00" (Vocab.display_char '\000');
      assert_equal "\\t" (Vocab.display_char '\t');
      assert_equal "\\r" (Vocab.display_char '\r');
      assert_equal "a" (Vocab.display_char 'a') );
    ( "to_string" >:: fun _ ->
      assert_equal ~printer:Fun.id "{\\n ' ' a}"
        (Vocab.to_string (Vocab.of_string "a a\n")) );
  ]

(* ---------- Reading files ---------- *)

let file_tests =
  [
    ( "normalize CRLF and CR" >:: fun _ ->
      assert_equal ~printer:String.escaped "a\nb\nc\n\n"
        (Corpus.normalize "a\r\nb\rc\n\r\n") );
    ( "normalize strips BOM" >:: fun _ ->
      assert_equal ~printer:String.escaped "hi"
        (Corpus.normalize "\xEF\xBB\xBFhi") );
    ( "normalize leaves plain text alone" >:: fun _ ->
      assert_equal "plain\ntext" (Corpus.normalize "plain\ntext") );
    ( "read_file" >:: fun _ ->
      assert_equal (Ok "hello\n") (Corpus.read_file (fixture "hello.txt")) );
    ( "read_file normalizes line endings" >:: fun _ ->
      assert_equal (Ok "one\ntwo\nthree\n")
        (Corpus.read_file (fixture "crlf.txt")) );
    ( "read_file strips BOM" >:: fun _ ->
      assert_equal (Ok "hi") (Corpus.read_file (fixture "bom.txt")) );
    ( "read_file empty file" >:: fun _ ->
      assert_equal (Ok "") (Corpus.read_file (fixture "empty.txt")) );
    ( "read_file missing" >:: fun _ ->
      assert_error (Corpus.File_not_found "fixtures/nope.txt")
        (Corpus.read_file "fixtures/nope.txt") );
    ( "read_file directory" >:: fun _ ->
      assert_error (Corpus.Not_a_file "fixtures") (Corpus.read_file "fixtures")
    );
    ( "load empty file" >:: fun _ ->
      assert_error Corpus.Empty_text (Corpus.load (fixture "empty.txt")) );
    ( "load builds vocabulary" >:: fun _ ->
      let c = get_ok (Corpus.load (fixture "hello.txt")) in
      assert_equal ~printer:print_chars
        [ '\n'; 'e'; 'h'; 'l'; 'o' ]
        (Vocab.chars (Corpus.vocab c)) );
  ]

(* ---------- Corpus ---------- *)

let abc = corpus "abcabcabd"

let corpus_tests =
  [
    ( "of_string empty" >:: fun _ ->
      assert_error Corpus.Empty_text (Corpus.of_string "") );
    ( "text and length" >:: fun _ ->
      assert_equal "abcabcabd" (Corpus.text abc);
      assert_equal 9 (Corpus.length abc) );
    ( "ids" >:: fun _ ->
      assert_equal ~printer:print_ints
        [| 0; 1; 2; 0; 1; 2; 0; 1; 3 |]
        (Corpus.ids abc) );
    ( "ids returns a copy" >:: fun _ ->
      let a = Corpus.ids abc in
      a.(0) <- 99;
      assert_equal 0 (Corpus.id_at abc 0) );
    ("id_at" >:: fun _ -> assert_equal 3 (Corpus.id_at abc 8));
    ( "id_at negative index" >:: fun _ ->
      assert_raises (Invalid_argument "Corpus.id_at: index -1 is not in 0..8")
        (fun () -> Corpus.id_at abc (-1)) );
    ( "id_at out of range" >:: fun _ ->
      assert_raises (Invalid_argument "Corpus.id_at: index 9 is not in 0..8")
        (fun () -> Corpus.id_at abc 9) );
    ( "of_string_with_vocab ok" >:: fun _ ->
      let c = get_ok (Corpus.of_string_with_vocab (Corpus.vocab abc) "dab") in
      assert_equal [| 3; 0; 1 |] (Corpus.ids c) );
    ( "of_string_with_vocab unknown" >:: fun _ ->
      assert_error (Corpus.Unknown_chars [ 'x' ])
        (Corpus.of_string_with_vocab (Corpus.vocab abc) "axa") );
    ( "encode_prompt" >:: fun _ ->
      assert_equal (Ok [| 2; 0 |]) (Corpus.encode_prompt abc "ca") );
    ( "encode_prompt empty" >:: fun _ ->
      assert_equal (Ok [||]) (Corpus.encode_prompt abc "") );
    ( "encode_prompt unknown" >:: fun _ ->
      assert_error (Corpus.Unknown_chars [ 'Q' ])
        (Corpus.encode_prompt abc "aQ") );
    ( "split" >:: fun _ ->
      let train, valid = get_ok (Corpus.split abc ~train_ratio:0.7) in
      assert_equal ~printer:Fun.id "abcabc" (Corpus.text train);
      assert_equal ~printer:Fun.id "abd" (Corpus.text valid) );
    ( "split keeps full vocabulary" >:: fun _ ->
      let train, valid = get_ok (Corpus.split abc ~train_ratio:0.5) in
      assert_bool "train" (Vocab.equal (Corpus.vocab abc) (Corpus.vocab train));
      assert_bool "valid" (Vocab.equal (Corpus.vocab abc) (Corpus.vocab valid));
      assert_equal [| 0; 1; 2; 0 |] (Corpus.ids train) );
    ( "split bad ratio" >:: fun _ ->
      assert_error (Corpus.Invalid_ratio 1.) (Corpus.split abc ~train_ratio:1.);
      assert_error (Corpus.Invalid_ratio 0.) (Corpus.split abc ~train_ratio:0.)
    );
    ( "split too short" >:: fun _ ->
      assert_error
        (Corpus.Too_short { length = 1; required = 2 })
        (Corpus.split (corpus "a") ~train_ratio:0.5);
      assert_error
        (Corpus.Too_short { length = 9; required = 2 })
        (Corpus.split abc ~train_ratio:0.05) );
    ( "summary" >:: fun _ ->
      assert_equal ~printer:Fun.id
        "Characters: 9\nVocabulary size: 4\nVocabulary: {a b c d}"
        (Corpus.summary abc) );
  ]

(* ---------- Examples ---------- *)

let ex context target = { Corpus.context; target }

let print_examples es =
  String.concat ", "
    (List.map
       (fun { Corpus.context; target } ->
         print_ints context ^ "->" ^ string_of_int target)
       es)

let example_tests =
  let abcd = corpus "abcd" in
  [
    ( "context 2" >:: fun _ ->
      assert_equal ~printer:print_examples
        [ ex [| 0; 1 |] 2; ex [| 1; 2 |] 3 ]
        (get_ok (Corpus.examples abcd ~context:2)) );
    ( "context 0 is one example per char" >:: fun _ ->
      assert_equal ~printer:print_examples
        [ ex [||] 0; ex [||] 1; ex [||] 2; ex [||] 3 ]
        (get_ok (Corpus.examples abcd ~context:0)) );
    ( "largest context" >:: fun _ ->
      assert_equal
        [ ex [| 0; 1; 2 |] 3 ]
        (get_ok (Corpus.examples abcd ~context:3)) );
    ( "context too long" >:: fun _ ->
      assert_error
        (Corpus.Too_short { length = 4; required = 5 })
        (Corpus.examples abcd ~context:4) );
    ( "negative context" >:: fun _ ->
      assert_error (Corpus.Invalid_context_length (-1))
        (Corpus.examples abcd ~context:(-1)) );
    ( "num_examples" >:: fun _ ->
      assert_equal (Ok 6) (Corpus.num_examples abc ~context:3) );
    ( "examples_seq can be traversed twice" >:: fun _ ->
      let s = get_ok (Corpus.examples_seq abc ~context:2) in
      assert_equal (List.of_seq s) (List.of_seq s) );
  ]

(* ---------- Converting to ASCII ---------- *)

let non_ascii line column found = Corpus.Non_ascii { line; column; found }

let invalid_byte b =
  Printf.sprintf
    "the byte 0x%02X, which is not valid UTF-8 (save the file as UTF-8)" b

let ascii_tests =
  let ok expected input =
    assert_equal
      ~printer:(fun r ->
        match r with
        | Ok s -> String.escaped s
        | Error e -> Corpus.error_to_string e)
      (Ok expected) (Corpus.to_ascii input)
  in
  [
    ("ASCII is unchanged" >:: fun _ -> ok "plain\ttext\n!~" "plain\ttext\n!~");
    ("empty" >:: fun _ -> ok "" "");
    ( "curly quotes, dashes, ellipsis" >:: fun _ ->
      ok "\"Hi,\" she said--\"it's...\" - 'ok'"
        "\u{201C}Hi,\u{201D} she \
         said\u{2014}\u{201C}it\u{2019}s\u{2026}\u{201D} \u{2013} \
         \u{2018}ok\u{2019}" );
    ( "guillemets and primes" >:: fun _ ->
      ok "\"x\" 5' 6\"" "\u{00AB}x\u{00BB} 5\u{2032} 6\u{2033}" );
    ( "no-break space and zero-width characters" >:: fun _ ->
      ok "a b" "a\u{00A0}b\u{200B}\u{FEFF}" );
    ( "accented letters" >:: fun _ ->
      ok "naive AEsir strasse cafe"
        "na\u{00EF}ve \u{00C6}sir stra\u{00DF}e caf\u{00E9}" );
    ( "every letter in the accented range" >:: fun _ ->
      ok "AAECDNOThssaaecdnothy"
        "\u{00C0}\u{00C6}\u{00C7}\u{00D0}\u{00D1}\u{00D8}\u{00DE}\u{00DF}\u{00E0}\u{00E6}\u{00E7}\u{00F0}\u{00F1}\u{00F8}\u{00FE}\u{00FF}"
    );
    ("times and divide" >:: fun _ -> ok "3x4/2" "3\u{00D7}4\u{00F7}2");
    (* One case per replacement in the spec, so each mapping is checked on its
       own (Bisect showed most of them were never exercised). *)
    ( "every punctuation replacement" >:: fun _ ->
      List.iter
        (fun (code, expected) ->
          let b = Buffer.create 4 in
          Buffer.add_utf_8_uchar b (Uchar.of_int code);
          assert_equal
            ~msg:(Printf.sprintf "U+%04X" code)
            ~printer:(function
              | Ok s -> String.escaped s
              | Error e -> Corpus.error_to_string e)
            (Ok expected)
            (Corpus.to_ascii (Buffer.contents b)))
        [
          (0x00A0, " ");
          (0x200B, "");
          (0x200C, "");
          (0x200D, "");
          (0x2060, "");
          (0xFEFF, "");
          (0x2018, "'");
          (0x2019, "'");
          (0x201A, "'");
          (0x201B, "'");
          (0x2032, "'");
          (0x00AB, "\"");
          (0x00BB, "\"");
          (0x201C, "\"");
          (0x201D, "\"");
          (0x201E, "\"");
          (0x201F, "\"");
          (0x2033, "\"");
          (0x2010, "-");
          (0x2011, "-");
          (0x2012, "-");
          (0x2013, "-");
          (0x2212, "-");
          (0x2014, "--");
          (0x2015, "--");
          (0x2026, "...");
        ] );
    ( "unsupported character, with its position" >:: fun _ ->
      assert_error
        (non_ascii 1 2 "\"\u{4E2D}\" (U+4E2D)")
        (Corpus.to_ascii "\u{00E9}\u{4E2D}") );
    ( "position counts lines and resets the column" >:: fun _ ->
      assert_error
        (non_ascii 2 1 "\"\u{4E2D}\" (U+4E2D)")
        (Corpus.to_ascii "ok\n\u{4E2D}") );
    ( "characters outside the basic plane" >:: fun _ ->
      assert_error
        (non_ascii 1 3 "\"\u{1F600}\" (U+1F600)")
        (Corpus.to_ascii "hi\u{1F600}") );
    ( "invalid UTF-8 byte" >:: fun _ ->
      assert_error
        (non_ascii 1 4 (invalid_byte 0xE9))
        (Corpus.to_ascii "caf\xE9") );
    ( "truncated UTF-8 sequence" >:: fun _ ->
      assert_error
        (non_ascii 1 2 (invalid_byte 0xE2))
        (Corpus.to_ascii "a\xE2\x80") );
    ( "read_file converts a UTF-8 file" >:: fun _ ->
      assert_equal
        ~printer:(function
          | Ok s -> String.escaped s
          | Error e -> Corpus.error_to_string e)
        (Ok "\"Hi\"--it's cafe\n")
        (Corpus.read_file (fixture "smart.txt")) );
    ( "load rejects an unsupported character" >:: fun _ ->
      assert_error
        (non_ascii 2 1 "\"\u{4E2D}\" (U+4E2D)")
        (Corpus.load (fixture "cjk.txt")) );
    ( "load rejects a non-UTF-8 file" >:: fun _ ->
      assert_error
        (non_ascii 1 4 (invalid_byte 0xE9))
        (Corpus.load (fixture "latin1.txt")) );
    ( "read error message" >:: fun _ ->
      assert_equal ~printer:Fun.id "Could not read f.txt: Permission denied"
        (Corpus.error_to_string
           (Corpus.Read_error ("f.txt", "Permission denied"))) );
    ( "error message names the position" >:: fun _ ->
      assert_equal ~printer:Fun.id
        "Line 2, column 1 has a character that cannot be used: \"\u{4E2D}\" \
         (U+4E2D). Only English text is supported. Curly quotes, dashes and \
         accented letters are converted to plain ASCII, but other characters \
         must be removed."
        (Corpus.error_to_string (non_ascii 2 1 "\"\u{4E2D}\" (U+4E2D)")) );
  ]

(* ---------- Bundled data ---------- *)

let data_tests =
  [
    ( "alice.txt loads as ASCII" >:: fun _ ->
      let c = get_ok (Corpus.load "../data/alice.txt") in
      assert_bool "ASCII"
        (String.for_all (fun ch -> Char.code ch < 128) (Corpus.text c));
      assert_bool "no carriage returns"
        (not (String.contains (Corpus.text c) '\r')) );
    ( "alice.txt has the expected size" >:: fun _ ->
      let s = Corpus.stats (get_ok (Corpus.load "../data/alice.txt")) in
      assert_equal ~printer:string_of_int 3384 s.lines;
      assert_equal ~printer:string_of_int 71 s.vocab_size );
  ]

(* ---------- Statistics ---------- *)

let print_freqs fs =
  String.concat ", "
    (List.map (fun (ch, k) -> Vocab.display_char ch ^ ":" ^ string_of_int k) fs)

let close_to ?(eps = 1e-9) expected actual =
  assert_equal ~printer:string_of_float
    ~cmp:(fun a b -> Float.abs (a -. b) <= eps)
    expected actual

let stats_tests =
  let s = Corpus.stats (corpus "ab ab\ncc") in
  [
    ( "char_counts" >:: fun _ ->
      assert_equal ~printer:print_ints [| 3; 3; 2; 1 |] (Corpus.char_counts abc)
    );
    ( "char_counts can be zero in a split part" >:: fun _ ->
      let _, valid = get_ok (Corpus.split abc ~train_ratio:0.7) in
      assert_equal ~printer:print_ints [| 1; 1; 0; 1 |]
        (Corpus.char_counts valid) );
    ("characters" >:: fun _ -> assert_equal 8 s.characters);
    ("lines without a final newline" >:: fun _ -> assert_equal 2 s.lines);
    ( "lines with a final newline" >:: fun _ ->
      assert_equal 1 (Corpus.stats (corpus "a b\n")).lines );
    ( "blank lines count" >:: fun _ ->
      let t = Corpus.stats (corpus "\n\n") in
      assert_equal 2 t.lines;
      assert_equal 0 t.words );
    ("words" >:: fun _ -> assert_equal 3 s.words);
    ( "words split on tabs and repeated spaces" >:: fun _ ->
      assert_equal 3 (Corpus.stats (corpus "  one\t\ttwo   three ")).words );
    ( "words split on every kind of whitespace" >:: fun _ ->
      assert_equal 4 (Corpus.stats (corpus "a\rb\x0bc\x0cd")).words );
    ("vocab_size" >:: fun _ -> assert_equal 5 s.vocab_size);
    ( "frequencies, most common first, ties in id order" >:: fun _ ->
      assert_equal ~printer:print_freqs
        [ ('a', 2); ('b', 2); ('c', 2); ('\n', 1); (' ', 1) ]
        s.frequencies );
    (* p = 1/4 for a, b, c and 1/8 for newline and space: 3/4 ln 4 + 1/4 ln 8 =
       2.25 ln 2. *)
    ("entropy" >:: fun _ -> close_to (2.25 *. log 2.) s.entropy);
    ("uniform loss" >:: fun _ -> close_to (log 5.) s.uniform_loss);
    ( "one repeated character has zero entropy" >:: fun _ ->
      let t = Corpus.stats (corpus "aaaa") in
      close_to 0. t.entropy;
      close_to 0. t.uniform_loss );
    ( "a split part ignores zero counts" >:: fun _ ->
      let _, valid = get_ok (Corpus.split abc ~train_ratio:0.7) in
      close_to (log 3.) (Corpus.stats valid).entropy );
    ( "stats_to_string" >:: fun _ ->
      assert_equal ~printer:Fun.id
        "Characters: 8\n\
         Lines: 2\n\
         Words: 3\n\
         Vocabulary size: 5\n\
         Unigram entropy: 1.560 nats per character (uniform guess: 1.609)\n\
         Most common: a 25.0%, b 25.0%"
        (Corpus.stats_to_string ~top:2 s) );
    ( "stats_to_string shows 10 by default" >:: fun _ ->
      let text =
        Corpus.stats_to_string (Corpus.stats (corpus "abcdefghijkl"))
      in
      assert_bool "j shown" (String.ends_with ~suffix:"j 8.3%" text) );
    ( "stats_to_string negative top" >:: fun _ ->
      assert_raises
        (Invalid_argument "Corpus.stats_to_string: top must be 0 or more")
        (fun () -> Corpus.stats_to_string ~top:(-1) s) );
  ]

(* ---------- Padding ---------- *)

let padding_tests =
  let padded = get_ok (Corpus.pad_start abc ~context:2) in
  [
    ( "pad_start adds newlines" >:: fun _ ->
      assert_equal ~printer:String.escaped "\n\nabcabcabd" (Corpus.text padded)
    );
    ( "pad_start adds the newline to the vocabulary" >:: fun _ ->
      assert_equal ~printer:print_chars
        [ '\n'; 'a'; 'b'; 'c'; 'd' ]
        (Vocab.chars (Corpus.vocab padded)) );
    ( "first padded examples start from newlines" >:: fun _ ->
      match get_ok (Corpus.examples padded ~context:2) with
      | e1 :: e2 :: _ ->
          assert_equal ~printer:print_examples
            [ ex [| 0; 0 |] 1; ex [| 0; 1 |] 2 ]
            [ e1; e2 ]
      | _ -> assert_failure "expected at least two examples" );
    ( "padding gives one example per original character" >:: fun _ ->
      assert_equal
        (Ok (Corpus.length abc))
        (Corpus.num_examples padded ~context:2) );
    ( "pad_start with context 0" >:: fun _ ->
      assert_equal "abcabcabd"
        (Corpus.text (get_ok (Corpus.pad_start abc ~context:0))) );
    ( "pad_start negative context" >:: fun _ ->
      assert_error (Corpus.Invalid_context_length (-1))
        (Corpus.pad_start abc ~context:(-1)) );
    ( "pad_prompt empty prompt" >:: fun _ ->
      assert_equal ~printer:print_ints [| 0; 0; 0 |]
        (get_ok (Corpus.pad_prompt padded ~context:3 "")) );
    ( "pad_prompt short prompt" >:: fun _ ->
      assert_equal ~printer:print_ints [| 0; 1; 2 |]
        (get_ok (Corpus.pad_prompt padded ~context:3 "ab")) );
    ( "pad_prompt long prompt is not padded" >:: fun _ ->
      assert_equal ~printer:print_ints [| 1; 2; 3; 4 |]
        (get_ok (Corpus.pad_prompt padded ~context:3 "abcd")) );
    ( "pad_prompt needs the newline only when padding" >:: fun _ ->
      assert_error (Corpus.Unknown_chars [ '\n' ])
        (Corpus.pad_prompt abc ~context:3 "ab");
      assert_equal ~printer:print_ints [| 0; 1; 2 |]
        (get_ok (Corpus.pad_prompt abc ~context:3 "abc")) );
    ( "pad_prompt unknown character" >:: fun _ ->
      assert_error (Corpus.Unknown_chars [ 'z' ])
        (Corpus.pad_prompt padded ~context:2 "z") );
    ( "pad_prompt negative context" >:: fun _ ->
      assert_error (Corpus.Invalid_context_length (-2))
        (Corpus.pad_prompt padded ~context:(-2) "a") );
    ( "an n-gram model generates from an empty prompt" >:: fun _ ->
      let k = 3 in
      let c =
        get_ok
          (Corpus.pad_start
             (get_ok (Corpus.load "../data/sample.txt"))
             ~context:k)
      in
      let model = get_ok (Ngram.fit c ~context:k) in
      let prompt = get_ok (Corpus.pad_prompt c ~context:k "") in
      let out =
        Ngram.generate model (Random.State.make [| 1 |]) ~prompt ~length:50
      in
      assert_equal 50 (Array.length out);
      (* The sample text starts with "the", so after three newlines a model
         trained on the padded text can only produce 't'. *)
      assert_equal ~printer:(String.make 1) 't'
        (Vocab.decode_id (Corpus.vocab c) out.(0)) );
  ]

(* ---------- Properties ---------- *)

let nonempty_text = QCheck.(string_size_of Gen.(1 -- 60) Gen.printable)

let property_tests =
  List.map
    (QCheck_ounit.to_ounit2_test ~rand:(Random.State.make [| 3110 |]))
    [
      QCheck.Test.make ~name:"decode (encode s) = s" ~count:300 QCheck.string
        (fun s ->
          let v = Vocab.of_string s in
          Vocab.decode v (Vocab.encode v s) = s);
      QCheck.Test.make ~name:"every id is in range" ~count:300 QCheck.string
        (fun s ->
          let v = Vocab.of_string s in
          Array.for_all (fun i -> i >= 0 && i < Vocab.size v) (Vocab.encode v s));
      QCheck.Test.make ~name:"split parts join to the original" ~count:300
        QCheck.(pair nonempty_text (float_range 0.01 0.99))
        (fun (s, r) ->
          match Corpus.split (corpus s) ~train_ratio:r with
          | Ok (a, b) -> Corpus.text a ^ Corpus.text b = s
          | Error (Corpus.Too_short _) -> true
          | Error _ -> false);
      QCheck.Test.make ~name:"examples rebuild the text" ~count:300
        QCheck.(pair nonempty_text (int_bound 5))
        (fun (s, k) ->
          let c = corpus s in
          match Corpus.examples c ~context:k with
          | Error (Corpus.Too_short _) -> String.length s <= k
          | Error _ -> false
          | Ok es ->
              let ids = Corpus.ids c in
              List.length es = String.length s - k
              && List.for_all
                   (fun (i, { Corpus.context; target }) ->
                     context = Array.sub ids i k && target = ids.(i + k))
                   (List.mapi (fun i e -> (i, e)) es));
      QCheck.Test.make ~name:"to_ascii keeps ASCII text unchanged" ~count:300
        QCheck.string_printable (fun s -> Corpus.to_ascii s = Ok s);
      QCheck.Test.make ~name:"every accented letter becomes ASCII" ~count:1
        QCheck.unit (fun () ->
          List.for_all
            (fun code ->
              let b = Buffer.create 4 in
              Buffer.add_utf_8_uchar b (Uchar.of_int code);
              match Corpus.to_ascii (Buffer.contents b) with
              | Ok a ->
                  a <> "" && String.for_all (fun ch -> Char.code ch < 128) a
              | Error _ -> false)
            (List.init 64 (fun i -> 0xC0 + i)));
      QCheck.Test.make ~name:"counts add up and entropy is in range" ~count:300
        nonempty_text (fun s ->
          let c = corpus s in
          let st = Corpus.stats c in
          Array.fold_left ( + ) 0 (Corpus.char_counts c) = String.length s
          && st.entropy >= 0.
          && st.entropy <= st.uniform_loss +. 1e-9);
      QCheck.Test.make ~name:"padded examples start with k newlines" ~count:300
        QCheck.(pair nonempty_text (int_bound 5))
        (fun (s, k) ->
          let p = get_ok (Corpus.pad_start (corpus s) ~context:k) in
          match Corpus.examples p ~context:k with
          | Error _ -> false
          | Ok [] -> false
          | Ok (first :: _ as es) ->
              let v = Corpus.vocab p in
              List.length es = String.length s
              && Array.length first.context = k
              && Array.for_all
                   (fun i -> Vocab.decode_id v i = '\n')
                   first.context
              && Vocab.decode_id v first.target = s.[0]);
    ]

let () =
  run_test_tt_main
    ("ocamlgpt text processing"
    >::: [
           "vocab" >::: vocab_tests;
           "files" >::: file_tests;
           "corpus" >::: corpus_tests;
           "examples" >::: example_tests;
           "ascii" >::: ascii_tests;
           "data" >::: data_tests;
           "stats" >::: stats_tests;
           "padding" >::: padding_tests;
           "properties" >::: property_tests;
         ])
