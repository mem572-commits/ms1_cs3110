open OUnit2
open Ocamlgpt

(* Expected values in these tests were worked out by hand, not copied from the
   implementation. *)

(* ---------- Helpers ---------- *)

let print_vec v =
  "[|" ^ String.concat "; " (Array.to_list (Array.map string_of_float v)) ^ "|]"

let print_mat m = String.concat "\n" (Array.to_list (Array.map print_vec m))
let close ?(eps = 1e-9) a b = Float.abs (a -. b) <= eps

let vec_close ?eps a b =
  Array.length a = Array.length b
  && Array.for_all2 (fun x y -> close ?eps x y) a b

let assert_vec ?eps expected actual =
  assert_equal ~printer:print_vec ~cmp:(vec_close ?eps) expected actual

let raises_invalid f =
  match f () with
  | _ -> assert_failure "expected Invalid_argument"
  | exception Invalid_argument _ -> ()

(* ---------- Matrix ---------- *)

let m23 = [| [| 1.; 2.; 3. |]; [| 4.; 5.; 6. |] |]

let matrix_tests =
  [
    ( "zeros has the right shape" >:: fun _ ->
      let z = Matrix.zeros 2 3 in
      assert_equal 2 (Matrix.rows z);
      assert_equal 3 (Matrix.cols z);
      assert_bool "all zero" (Array.for_all (Array.for_all (fun x -> x = 0.)) z)
    );
    ( "zeros negative size raises" >:: fun _ ->
      raises_invalid (fun () -> Matrix.zeros (-1) 2) );
    ("cols of empty matrix" >:: fun _ -> assert_equal 0 (Matrix.cols [||]));
    ( "random stays in range and is reproducible" >:: fun _ ->
      let a = Matrix.random (Random.State.make [| 7 |]) 4 5 ~scale:0.5 in
      let b = Matrix.random (Random.State.make [| 7 |]) 4 5 ~scale:0.5 in
      assert_equal ~printer:print_mat a b;
      assert_bool "in range"
        (Array.for_all (Array.for_all (fun x -> x >= -0.5 && x <= 0.5)) a) );
    ( "copy does not share rows" >:: fun _ ->
      let c = Matrix.copy m23 in
      c.(0).(0) <- 99.;
      assert_equal 1. m23.(0).(0) );
    ("one_hot" >:: fun _ -> assert_vec [| 0.; 0.; 1.; 0. |] (Matrix.one_hot 4 2));
    ( "one_hot out of range raises" >:: fun _ ->
      raises_invalid (fun () -> Matrix.one_hot 3 3) );
    (* 1*4 + 2*5 + 3*6 = 32 *)
    ( "dot" >:: fun _ ->
      assert_equal ~printer:string_of_float 32.
        (Matrix.dot [| 1.; 2.; 3. |] [| 4.; 5.; 6. |]) );
    ( "dot length mismatch raises" >:: fun _ ->
      raises_invalid (fun () -> Matrix.dot [| 1. |] [| 1.; 2. |]) );
    ( "add_vec" >:: fun _ ->
      assert_vec [| 5.; 7. |] (Matrix.add_vec [| 1.; 2. |] [| 4.; 5. |]) );
    (* [1 2 3; 4 5 6] * [1; 0; -1] = [1 - 3; 4 - 6] = [-2; -2] *)
    ( "mat_vec 2x3" >:: fun _ ->
      assert_vec [| -2.; -2. |] (Matrix.mat_vec m23 [| 1.; 0.; -1. |]) );
    ( "mat_vec size mismatch raises" >:: fun _ ->
      raises_invalid (fun () -> Matrix.mat_vec m23 [| 1.; 2. |]) );
    (* [1 2; 3 4] * [5 6; 7 8] = [19 22; 43 50] *)
    ( "mat_mul 2x2" >:: fun _ ->
      assert_equal ~printer:print_mat
        [| [| 19.; 22. |]; [| 43.; 50. |] |]
        (Matrix.mat_mul
           [| [| 1.; 2. |]; [| 3.; 4. |] |]
           [| [| 5.; 6. |]; [| 7.; 8. |] |]) );
    (* (2x3) * (3x1) gives 2x1, the same numbers as mat_vec above *)
    ( "mat_mul agrees with mat_vec" >:: fun _ ->
      assert_equal ~printer:print_mat [| [| -2. |]; [| -2. |] |]
        (Matrix.mat_mul m23 [| [| 1. |]; [| 0. |]; [| -1. |] |]) );
    ( "mat_mul size mismatch raises" >:: fun _ ->
      raises_invalid (fun () -> Matrix.mat_mul m23 m23) );
    ( "softmax of equal values is uniform" >:: fun _ ->
      assert_vec [| 0.5; 0.5 |] (Matrix.softmax [| 0.; 0. |]) );
    (* exp 0 = 1 and exp (ln 3) = 3, so the result is [1/4; 3/4] *)
    ( "softmax [0; ln 3]" >:: fun _ ->
      assert_vec [| 0.25; 0.75 |] (Matrix.softmax [| 0.; log 3. |]) );
    ( "softmax of huge values does not overflow" >:: fun _ ->
      assert_vec [| 0.5; 0.5 |] (Matrix.softmax [| 1000.; 1000. |]) );
    ( "softmax empty raises" >:: fun _ ->
      raises_invalid (fun () -> Matrix.softmax [||]) );
    ("argmax" >:: fun _ -> assert_equal 2 (Matrix.argmax [| 1.; 3.; 5.; 2. |]));
    ( "argmax tie picks first" >:: fun _ ->
      assert_equal 1 (Matrix.argmax [| 0.; 4.; 4. |]) );
    ( "argmax empty raises" >:: fun _ ->
      raises_invalid (fun () -> Matrix.argmax [||]) );
  ]

let matrix_properties =
  List.map
    (QCheck_ounit.to_ounit2_test ~rand:(Random.State.make [| 3110 |]))
    [
      QCheck.Test.make ~name:"softmax is positive and sums to 1" ~count:300
        QCheck.(array_size Gen.(int_range 1 20) (float_range (-50.) 50.))
        (fun v ->
          let p = Matrix.softmax v in
          Array.for_all (fun x -> x > 0.) p
          && close ~eps:1e-9 1. (Array.fold_left ( +. ) 0. p));
    ]

(* ---------- Neural: shape and input ---------- *)

let ex context target = { Corpus.context; target }

let get_ok = function
  | Ok x -> x
  | Error e -> assert_failure ("unexpected error: " ^ Corpus.error_to_string e)

let shape_tests =
  [
    ( "create has the requested sizes" >:: fun _ ->
      let m = Neural.create ~vocab_size:4 ~context:3 ~seed:1 in
      assert_equal 4 (Neural.vocab_size m);
      assert_equal 3 (Neural.context_length m);
      assert_equal 4 (Matrix.rows (Neural.weights m));
      assert_equal 12 (Matrix.cols (Neural.weights m));
      assert_vec [| 0.; 0.; 0.; 0. |] (Neural.bias m) );
    ( "create with a bad size raises" >:: fun _ ->
      raises_invalid (fun () -> Neural.create ~vocab_size:0 ~context:1 ~seed:1);
      raises_invalid (fun () ->
          Neural.create ~vocab_size:3 ~context:(-1) ~seed:1) );
    ( "same seed gives the same model" >:: fun _ ->
      let a = Neural.create ~vocab_size:3 ~context:2 ~seed:5 in
      let b = Neural.create ~vocab_size:3 ~context:2 ~seed:5 in
      assert_equal ~printer:print_mat (Neural.weights a) (Neural.weights b) );
    ( "of_params with wrong weight shape raises" >:: fun _ ->
      raises_invalid (fun () ->
          Neural.of_params ~context:1 ~weights:(Matrix.zeros 2 3)
            ~bias:[| 0.; 0. |]) );
    ( "of_params copies its arrays" >:: fun _ ->
      let w = Matrix.zeros 2 2 in
      let m = Neural.of_params ~context:1 ~weights:w ~bias:[| 0.; 0. |] in
      w.(0).(0) <- 5.;
      assert_equal 0. (Neural.weights m).(0).(0) );
    ( "weights returns a copy" >:: fun _ ->
      let m = Neural.create ~vocab_size:2 ~context:1 ~seed:1 in
      let w = Neural.weights m in
      w.(0).(0) <- 5.;
      assert_bool "unchanged" ((Neural.weights m).(0).(0) <> 5.) );
    (* vocab 3: id 2 -> [0 0 1], id 0 -> [1 0 0] *)
    ( "input_of_context joins one-hot vectors" >:: fun _ ->
      let m = Neural.create ~vocab_size:3 ~context:2 ~seed:1 in
      assert_vec
        [| 0.; 0.; 1.; 1.; 0.; 0. |]
        (Neural.input_of_context m [| 2; 0 |]) );
    ( "input_of_context wrong length raises" >:: fun _ ->
      let m = Neural.create ~vocab_size:3 ~context:2 ~seed:1 in
      raises_invalid (fun () -> Neural.input_of_context m [| 1 |]) );
    ( "input_of_context bad id raises" >:: fun _ ->
      let m = Neural.create ~vocab_size:3 ~context:2 ~seed:1 in
      raises_invalid (fun () -> Neural.input_of_context m [| 1; 3 |]) );
    ( "context 0 predicts from the bias alone" >:: fun _ ->
      let m =
        Neural.of_params ~context:0 ~weights:[| [||]; [||] |]
          ~bias:[| 0.; log 3. |]
      in
      assert_vec [| 0.25; 0.75 |] (Neural.predict m [||]) );
  ]

(* ---------- Neural: exact predictions and loss ---------- *)

(* Vocab 2, context 1. Column 0 of W is used for context [|0|] and column 1 for
   context [|1|]. - After [|0|]: scores = [0; ln 3], so p = [1/4; 3/4]. - After
   [|1|]: scores = [0; 0], so p = [1/2; 1/2]. *)
let hand_model () =
  Neural.of_params ~context:1
    ~weights:[| [| 0.; 0. |]; [| log 3.; 0. |] |]
    ~bias:[| 0.; 0. |]

let exact_tests =
  [
    ( "predict after id 0" >:: fun _ ->
      assert_vec [| 0.25; 0.75 |] (Neural.predict (hand_model ()) [| 0 |]) );
    ( "predict after id 1" >:: fun _ ->
      assert_vec [| 0.5; 0.5 |] (Neural.predict (hand_model ()) [| 1 |]) );
    (* bias [ln 3; 0] adds to scores [0; 0], so p = [3/4; 1/4] *)
    ( "bias shifts the prediction" >:: fun _ ->
      let m =
        Neural.of_params ~context:1 ~weights:(Matrix.zeros 2 2)
          ~bias:[| log 3.; 0. |]
      in
      assert_vec [| 0.75; 0.25 |] (Neural.predict m [| 1 |]) );
    (* -ln (3/4) = ln (4/3) *)
    ( "example_loss" >:: fun _ ->
      assert_equal ~printer:string_of_float ~cmp:(close ~eps:1e-9)
        (log (4. /. 3.))
        (Neural.example_loss (hand_model ()) (ex [| 0 |] 1)) );
    (* (ln (4/3) + ln 2) / 2 *)
    ( "average_loss" >:: fun _ ->
      assert_equal ~printer:string_of_float ~cmp:(close ~eps:1e-9)
        ((log (4. /. 3.) +. log 2.) /. 2.)
        (Neural.average_loss (hand_model ()) [ ex [| 0 |] 1; ex [| 1 |] 0 ]) );
    ( "example_loss bad target raises" >:: fun _ ->
      raises_invalid (fun () ->
          Neural.example_loss (hand_model ()) (ex [| 0 |] 2)) );
    ( "average_loss of no examples raises" >:: fun _ ->
      raises_invalid (fun () -> Neural.average_loss (hand_model ()) []) );
    (* every prediction starts near 1/V, so the loss starts near ln V *)
    ( "a new model's loss is about ln V" >:: fun _ ->
      let m = Neural.create ~vocab_size:5 ~context:2 ~seed:3 in
      let exs = [ ex [| 0; 1 |] 2; ex [| 3; 4 |] 0; ex [| 2; 2 |] 4 ] in
      assert_equal ~printer:string_of_float ~cmp:(close ~eps:0.05) (log 5.)
        (Neural.average_loss m exs) );
  ]

(* ---------- Neural: gradient check ---------- *)

(* Compare the change [train_step] makes with a numerical estimate of the
   gradient. With learning rate 1, the step changes each weight by minus its
   gradient. The estimate nudges one weight up and down by [h] and measures how
   the loss changes: (loss(w + h) - loss(w - h)) / 2h. *)
let gradient_check_test =
  "train_step follows the numerical gradient" >:: fun _ ->
  let m = Neural.create ~vocab_size:3 ~context:1 ~seed:11 in
  let example = ex [| 1 |] 2 in
  let w0 = Neural.weights m and b0 = Neural.bias m in
  let stepped = Neural.of_params ~context:1 ~weights:w0 ~bias:b0 in
  Neural.train_step stepped ~learning_rate:1. example;
  let w1 = Neural.weights stepped and b1 = Neural.bias stepped in
  let h = 1e-5 in
  let loss_with w b =
    Neural.example_loss (Neural.of_params ~context:1 ~weights:w ~bias:b) example
  in
  for j = 0 to 2 do
    for k = 0 to 2 do
      let up = Matrix.copy w0 and down = Matrix.copy w0 in
      up.(j).(k) <- up.(j).(k) +. h;
      down.(j).(k) <- down.(j).(k) -. h;
      let numeric = (loss_with up b0 -. loss_with down b0) /. (2. *. h) in
      let analytic = w0.(j).(k) -. w1.(j).(k) in
      assert_equal
        ~msg:(Printf.sprintf "weight %d %d" j k)
        ~printer:string_of_float ~cmp:(close ~eps:1e-6) numeric analytic
    done;
    let up = Array.copy b0 and down = Array.copy b0 in
    up.(j) <- up.(j) +. h;
    down.(j) <- down.(j) -. h;
    let numeric = (loss_with w0 up -. loss_with w0 down) /. (2. *. h) in
    assert_equal
      ~msg:(Printf.sprintf "bias %d" j)
      ~printer:string_of_float ~cmp:(close ~eps:1e-6) numeric
      (b0.(j) -. b1.(j))
  done

(* ---------- Neural: learning ---------- *)

(* fixtures/abc.txt is "abcabcabd", so the vocabulary is a b c d (ids 0..3).
   With context 2 the examples are: ab->c bc->a ca->b ab->c bc->a ca->b ab->d so
   the best possible model has p(c | ab) = 2/3, p(d | ab) = 1/3, p(a | bc) = 1
   and p(b | ca) = 1. *)
let abc_examples () =
  let corpus = get_ok (Corpus.load "fixtures/abc.txt") in
  get_ok (Corpus.examples corpus ~context:2)

let learning_tests =
  [
    ( "training lowers the loss" >:: fun _ ->
      let m = Neural.create ~vocab_size:4 ~context:2 ~seed:1 in
      let losses =
        Neural.train m ~learning_rate:0.5 ~epochs:50 (abc_examples ())
      in
      assert_equal 50 (List.length losses);
      assert_bool "last < first" (List.nth losses 49 < List.hd losses) );
    ( "learns the counts in abc.txt" >:: fun _ ->
      let m = Neural.create ~vocab_size:4 ~context:2 ~seed:1 in
      ignore (Neural.train m ~learning_rate:0.1 ~epochs:1000 (abc_examples ()));
      let after_ab = Neural.predict m [| 0; 1 |] in
      assert_equal ~msg:"p(c | ab)" ~printer:string_of_float
        ~cmp:(close ~eps:0.1) (2. /. 3.) after_ab.(2);
      assert_equal ~msg:"p(d | ab)" ~printer:string_of_float
        ~cmp:(close ~eps:0.1) (1. /. 3.) after_ab.(3);
      assert_bool "p(a | bc) > 0.9" ((Neural.predict m [| 1; 2 |]).(0) > 0.9) );
    ( "zero epochs leaves the model alone" >:: fun _ ->
      let m = Neural.create ~vocab_size:4 ~context:2 ~seed:1 in
      let before = Neural.weights m in
      assert_equal []
        (Neural.train m ~learning_rate:0.5 ~epochs:0 (abc_examples ()));
      assert_equal ~printer:print_mat before (Neural.weights m) );
    ( "train with no examples raises" >:: fun _ ->
      let m = Neural.create ~vocab_size:4 ~context:2 ~seed:1 in
      raises_invalid (fun () -> Neural.train m ~learning_rate:0.5 ~epochs:1 [])
    );
  ]

(* ---------- Neural: generation ---------- *)

let all_in_range v ids = Array.for_all (fun id -> id >= 0 && id < v) ids

let generation_tests =
  [
    ( "generate gives the requested number of ids in range" >:: fun _ ->
      let m = Neural.create ~vocab_size:4 ~context:2 ~seed:1 in
      let ids =
        Neural.generate m
          (Random.State.make [| 1 |])
          ~prompt:[| 0; 1 |] ~length:30
      in
      assert_equal 30 (Array.length ids);
      assert_bool "in range" (all_in_range 4 ids) );
    ( "generate is reproducible" >:: fun _ ->
      let m = Neural.create ~vocab_size:4 ~context:2 ~seed:1 in
      let run () =
        Neural.generate m
          (Random.State.make [| 9 |])
          ~prompt:[| 0; 1 |] ~length:20
      in
      assert_equal (run ()) (run ()) );
    ( "generate length 0" >:: fun _ ->
      let m = Neural.create ~vocab_size:4 ~context:2 ~seed:1 in
      assert_equal [||]
        (Neural.generate m
           (Random.State.make [| 1 |])
           ~prompt:[| 0; 1 |] ~length:0) );
    ( "generate with a short prompt raises" >:: fun _ ->
      let m = Neural.create ~vocab_size:4 ~context:2 ~seed:1 in
      raises_invalid (fun () ->
          Neural.generate m
            (Random.State.make [| 1 |])
            ~prompt:[| 0 |] ~length:5) );
    (* a model that is sure the next id is 1 must always sample 1 *)
    ( "sample_next follows a certain prediction" >:: fun _ ->
      let m =
        Neural.of_params ~context:0 ~weights:[| [||]; [||]; [||] |]
          ~bias:[| -100.; 100.; -100. |]
      in
      let st = Random.State.make [| 4 |] in
      for _ = 1 to 50 do
        assert_equal 1 (Neural.sample_next m st [||])
      done );
  ]

(* ---------- Neural: sparse computation matches the dense formula ---------- *)

(* [predict] and [train_step] skip the zeros in the one-hot input. These tests
   compare them with the dense formulas from the model's definition, computed
   here with Matrix: p = softmax (W x + b), and W.(j).(k) -= lr * g_j * x.(k),
   b.(j) -= lr * g_j, where g_j = p.(j) - (1 if j = target else 0). *)
let dense_predict m ctx =
  Matrix.softmax
    (Matrix.add_vec
       (Matrix.mat_vec (Neural.weights m) (Neural.input_of_context m ctx))
       (Neural.bias m))

let dense_step m ~learning_rate ctx target =
  let p = dense_predict m ctx in
  let x = Neural.input_of_context m ctx in
  let w = Neural.weights m and b = Neural.bias m in
  for j = 0 to Array.length b - 1 do
    let g = if j = target then p.(j) -. 1. else p.(j) in
    for k = 0 to Array.length x - 1 do
      w.(j).(k) <- w.(j).(k) -. (learning_rate *. g *. x.(k))
    done;
    b.(j) <- b.(j) -. (learning_rate *. g)
  done;
  (w, b)

(* A random model with vocab size 1..5 and context 0..3, a random context for
   it, and a random target. *)
let model_and_example =
  QCheck.make
    ~print:(fun (v, k, seed, ctx, target) ->
      Printf.sprintf "vocab %d, context %d, seed %d, ctx [|%s|], target %d" v k
        seed
        (String.concat "; " (Array.to_list (Array.map string_of_int ctx)))
        target)
    QCheck.Gen.(
      int_range 1 5 >>= fun v ->
      int_range 0 3 >>= fun k ->
      int_range 0 1000 >>= fun seed ->
      array_size (return k) (int_range 0 (v - 1)) >>= fun ctx ->
      int_range 0 (v - 1) >>= fun target -> return (v, k, seed, ctx, target))

(* A trained-looking model: random weights in [-2, 2], not the tiny ones
   [create] uses, so that wrong columns would change the answer clearly. *)
let random_model v k seed =
  let st = Random.State.make [| seed |] in
  Neural.of_params ~context:k
    ~weights:(Matrix.random st v (k * v) ~scale:2.)
    ~bias:(Matrix.random st 1 v ~scale:2.).(0)

let sparse_properties =
  List.map
    (QCheck_ounit.to_ounit2_test ~rand:(Random.State.make [| 3110 |]))
    [
      QCheck.Test.make ~name:"predict equals the dense formula" ~count:300
        model_and_example (fun (v, k, seed, ctx, _) ->
          let m = random_model v k seed in
          vec_close ~eps:1e-12 (dense_predict m ctx) (Neural.predict m ctx));
      QCheck.Test.make ~name:"train_step equals the dense update" ~count:300
        model_and_example (fun (v, k, seed, ctx, target) ->
          let m = random_model v k seed in
          let w, b = dense_step m ~learning_rate:0.3 ctx target in
          Neural.train_step m ~learning_rate:0.3 (ex ctx target);
          vec_close ~eps:1e-12 b (Neural.bias m)
          && Array.for_all2 (vec_close ~eps:1e-12) w (Neural.weights m));
    ]

let sparse_tests =
  [
    ( "a repeated id uses a different column per position" >:: fun _ ->
      (* Vocab 2, context 2. Columns: 0 = (pos 0, id 0), 1 = (pos 0, id 1), 2 =
         (pos 1, id 0), 3 = (pos 1, id 1). Context [|1; 1|] selects columns 1
         and 3, so the scores are [1 + 3; 0 + 0] = [4; 0] for row 0 = [0; 1; 0;
         3] and row 1 = [5; 0; 7; 0]. *)
      let m =
        Neural.of_params ~context:2
          ~weights:[| [| 0.; 1.; 0.; 3. |]; [| 5.; 0.; 7.; 0. |] |]
          ~bias:[| 0.; 0. |]
      in
      let e4 = exp 4. in
      assert_vec
        [| e4 /. (e4 +. 1.); 1. /. (e4 +. 1.) |]
        (Neural.predict m [| 1; 1 |]) );
    ( "train_step changes only the selected columns" >:: fun _ ->
      (* Zero weights, vocab 2, context 2: p = [1/2; 1/2]. Target 0 gives
         gradients [-1/2; 1/2]; with learning rate 1, row 0 gains 1/2 and row 1
         loses 1/2 in columns 1 and 2 (pos 0 id 1, pos 1 id 0). *)
      let m =
        Neural.of_params ~context:2 ~weights:(Matrix.zeros 2 4)
          ~bias:[| 0.; 0. |]
      in
      Neural.train_step m ~learning_rate:1. (ex [| 1; 0 |] 0);
      assert_equal ~printer:print_mat
        [| [| 0.; 0.5; 0.5; 0. |]; [| 0.; -0.5; -0.5; 0. |] |]
        (Neural.weights m);
      assert_vec [| 0.5; -0.5 |] (Neural.bias m) );
  ]

(* ---------- Neural.fit ---------- *)

let corpus_of s = get_ok (Corpus.of_string s)

let fit_tests =
  [
    ( "fit gives the sizes and one loss per epoch" >:: fun _ ->
      let m, losses =
        get_ok
          (Neural.fit (corpus_of "abcabcabd") ~context:2 ~learning_rate:0.5
             ~epochs:30 ~seed:1)
      in
      assert_equal ~printer:string_of_int 4 (Neural.vocab_size m);
      assert_equal ~printer:string_of_int 2 (Neural.context_length m);
      assert_equal ~printer:string_of_int 30 (List.length losses);
      assert_bool "loss falls" (List.nth losses 29 < List.hd losses) );
    ( "fit is the same as create then train" >:: fun _ ->
      let c = corpus_of "abcabcabd" in
      let m, losses =
        get_ok (Neural.fit c ~context:2 ~learning_rate:0.5 ~epochs:5 ~seed:7)
      in
      let m' = Neural.create ~vocab_size:4 ~context:2 ~seed:7 in
      let losses' =
        Neural.train m' ~learning_rate:0.5 ~epochs:5
          (get_ok (Corpus.examples c ~context:2))
      in
      assert_equal losses' losses;
      assert_equal ~printer:print_mat (Neural.weights m') (Neural.weights m) );
    ( "fit calls on_epoch after each epoch with its loss" >:: fun _ ->
      let seen = ref [] in
      let _, losses =
        get_ok
          (Neural.fit (corpus_of "abcabcabd")
             ~on_epoch:(fun i loss -> seen := (i, loss) :: !seen)
             ~context:2 ~learning_rate:0.5 ~epochs:3 ~seed:7)
      in
      assert_equal (List.mapi (fun i l -> (i + 1, l)) losses) (List.rev !seen)
    );
    ( "fit with a negative context is an error" >:: fun _ ->
      assert_equal (Error (Corpus.Invalid_context_length (-1)))
        (Result.map ignore
           (Neural.fit (corpus_of "abc") ~context:(-1) ~learning_rate:0.5
              ~epochs:1 ~seed:1)) );
    ( "fit with context as long as the text is an error" >:: fun _ ->
      match
        Neural.fit (corpus_of "abc") ~context:3 ~learning_rate:0.5 ~epochs:1
          ~seed:1
      with
      | Error (Corpus.Too_short _) -> ()
      | _ -> assert_failure "expected Too_short" );
    ( "fit with negative epochs raises" >:: fun _ ->
      raises_invalid (fun () ->
          Neural.fit (corpus_of "abc") ~context:1 ~learning_rate:0.5
            ~epochs:(-1) ~seed:1) );
  ]

(* ---------- Neural.save and Neural.load ---------- *)

let temp_file () = Filename.temp_file "neural" ".model"

let write_file path s =
  Out_channel.with_open_text path (fun oc -> Out_channel.output_string oc s)

let read_file path = In_channel.with_open_text path In_channel.input_all

(* The vocabulary includes a newline and a space, which the format must not
   confuse with separators. *)
let trained_model () =
  let c = corpus_of "the cat\nthe hat\n" in
  let m, _ =
    get_ok (Neural.fit c ~context:2 ~learning_rate:0.5 ~epochs:3 ~seed:5)
  in
  (m, Corpus.vocab c)

let saved () =
  let m, vocab = trained_model () in
  let path = temp_file () in
  (match Neural.save m vocab path with
  | Ok () -> ()
  | Error msg -> assert_failure msg);
  (m, vocab, path)

let load_error path =
  match Neural.load path with
  | Ok _ -> assert_failure "expected an error"
  | Error _ -> ()

let save_load_tests =
  [
    ( "round trip keeps weights, bias, and vocabulary exactly" >:: fun _ ->
      let m, vocab, path = saved () in
      match Neural.load path with
      | Error msg -> assert_failure msg
      | Ok (m', vocab') ->
          Sys.remove path;
          assert_bool "same vocabulary" (Vocab.equal vocab vocab');
          assert_equal ~printer:string_of_int 2 (Neural.context_length m');
          assert_equal ~printer:print_mat (Neural.weights m) (Neural.weights m');
          assert_equal ~printer:print_vec (Neural.bias m) (Neural.bias m');
          assert_equal ~printer:print_vec
            (Neural.predict m [| 0; 1 |])
            (Neural.predict m' [| 0; 1 |]) );
    ( "round trip with context 0" >:: fun _ ->
      let m =
        Neural.of_params ~context:0 ~weights:[| [||]; [||] |]
          ~bias:[| 0.25; -1. |]
      in
      let path = temp_file () in
      ignore (Neural.save m (Vocab.of_string "ab") path);
      match Neural.load path with
      | Error msg -> assert_failure msg
      | Ok (m', _) ->
          Sys.remove path;
          assert_equal ~printer:print_vec [| 0.25; -1. |] (Neural.bias m') );
    ( "save with the wrong vocabulary raises" >:: fun _ ->
      let m, _ = trained_model () in
      raises_invalid (fun () -> Neural.save m (Vocab.of_string "ab") "unused")
    );
    ( "save to a missing directory is an error" >:: fun _ ->
      let m, vocab = trained_model () in
      match Neural.save m vocab "no/such/dir/model.txt" with
      | Ok () -> assert_failure "expected an error"
      | Error _ -> () );
    ("load a missing file" >:: fun _ -> load_error "no_such_model.txt");
    ( "load a cut-short file" >:: fun _ ->
      let _, _, path = saved () in
      let s = read_file path in
      write_file path (String.sub s 0 (String.length s / 2));
      load_error path;
      Sys.remove path );
    ( "load a file with an extra number" >:: fun _ ->
      let _, _, path = saved () in
      write_file path (read_file path ^ "1.0\n");
      load_error path;
      Sys.remove path );
    ( "load a file with a word in place of a weight" >:: fun _ ->
      let path = temp_file () in
      write_file path "ocamlgpt-neural-1\ncontext 0\nvocab 1 97\nhello\n";
      load_error path;
      Sys.remove path );
    ( "load a file without the header" >:: fun _ ->
      let path = temp_file () in
      write_file path "context 0\nvocab 1 97\n0.5\n";
      load_error path;
      Sys.remove path );
    ( "load a file with repeated vocabulary characters" >:: fun _ ->
      let path = temp_file () in
      write_file path "ocamlgpt-neural-1\ncontext 0\nvocab 2 97 97\n0 0\n";
      load_error path;
      Sys.remove path );
    ( "a hand-written file loads with the expected values" >:: fun _ ->
      (* vocab "ab", context 1: W = [[1; 2]; [3; 4]], b = [5; 6] *)
      let path = temp_file () in
      write_file path
        "ocamlgpt-neural-1\ncontext 1\nvocab 2 97 98\n1 2\n3 4\n5 6\n";
      match Neural.load path with
      | Error msg -> assert_failure msg
      | Ok (m, vocab) ->
          Sys.remove path;
          assert_equal ~printer:Fun.id "ab" (Vocab.serialize vocab);
          assert_equal ~printer:print_mat
            [| [| 1.; 2. |]; [| 3.; 4. |] |]
            (Neural.weights m);
          assert_equal ~printer:print_vec [| 5.; 6. |] (Neural.bias m) );
  ]

(* ---------- Error cases found with Bisect ---------- *)

(* A Bisect run over the tests above showed that these error branches were never
   taken. Each one checks a different condition from the test that was already
   there: for example, the old one_hot test used an index that was too large,
   never a negative one. *)
let load_text text =
  let path = temp_file () in
  write_file path text;
  let result = Neural.load path in
  Sys.remove path;
  result

let load_fails text =
  match load_text text with
  | Ok _ -> assert_failure ("loaded: " ^ String.escaped text)
  | Error _ -> ()

let coverage_tests =
  [
    ( "zeros with negative columns raises" >:: fun _ ->
      raises_invalid (fun () -> Matrix.zeros 2 (-1)) );
    ( "random with a negative scale raises" >:: fun _ ->
      raises_invalid (fun () ->
          Matrix.random (Random.State.make [| 1 |]) 2 2 ~scale:(-1.)) );
    ( "one_hot with a negative index raises" >:: fun _ ->
      raises_invalid (fun () -> Matrix.one_hot 3 (-1)) );
    ( "of_params with an empty bias raises" >:: fun _ ->
      raises_invalid (fun () ->
          Neural.of_params ~context:0 ~weights:[||] ~bias:[||]) );
    ( "of_params with a negative context raises" >:: fun _ ->
      raises_invalid (fun () ->
          Neural.of_params ~context:(-1) ~weights:[| [||] |] ~bias:[| 0. |]) );
    ( "of_params with one short row raises" >:: fun _ ->
      raises_invalid (fun () ->
          Neural.of_params ~context:1
            ~weights:[| [| 0.; 0. |]; [| 0. |] |]
            ~bias:[| 0.; 0. |]) );
    ( "of_params with too few rows raises" >:: fun _ ->
      raises_invalid (fun () ->
          Neural.of_params ~context:1
            ~weights:[| [| 0.; 0. |] |]
            ~bias:[| 0.; 0. |]) );
    ( "predict with the wrong context length raises" >:: fun _ ->
      raises_invalid (fun () -> Neural.predict (hand_model ()) [| 0; 1 |]) );
    ( "predict with a negative id raises" >:: fun _ ->
      raises_invalid (fun () -> Neural.predict (hand_model ()) [| -1 |]) );
    ( "train_step with a bad context changes nothing" >:: fun _ ->
      let m = hand_model () in
      raises_invalid (fun () ->
          Neural.train_step m ~learning_rate:1. (ex [| 5 |] 0));
      assert_vec [| 0.; 0. |] (Neural.bias m);
      assert_equal ~printer:print_mat
        (Neural.weights (hand_model ()))
        (Neural.weights m) );
    ( "train_step with a bad target changes nothing" >:: fun _ ->
      let m = hand_model () in
      raises_invalid (fun () ->
          Neural.train_step m ~learning_rate:1. (ex [| 0 |] 2));
      assert_vec [| 0.; 0. |] (Neural.bias m);
      assert_equal ~printer:print_mat
        (Neural.weights (hand_model ()))
        (Neural.weights m) );
    ( "generate with a negative length raises" >:: fun _ ->
      raises_invalid (fun () ->
          Neural.generate (hand_model ())
            (Random.State.make [| 1 |])
            ~prompt:[| 0 |] ~length:(-1)) );
    ( "load a file that ends after the header" >:: fun _ ->
      load_fails "ocamlgpt-neural-1\ncontext" );
    ( "load a context that is not a number" >:: fun _ ->
      load_fails "ocamlgpt-neural-1\ncontext x\nvocab 1 97\n0\n" );
    ( "load a negative context" >:: fun _ ->
      load_fails "ocamlgpt-neural-1\ncontext -1\nvocab 1 97\n0\n" );
    ( "load a huge context without running out of memory" >:: fun _ ->
      load_fails "ocamlgpt-neural-1\ncontext 1000000000\nvocab 1 97\n0\n" );
    ( "load a huge vocabulary size" >:: fun _ ->
      load_fails "ocamlgpt-neural-1\ncontext 0\nvocab 1000000000 97\n0\n" );
    ( "load an empty vocabulary" >:: fun _ ->
      load_fails "ocamlgpt-neural-1\ncontext 0\nvocab 0\n" );
    ( "load a character code above 255" >:: fun _ ->
      load_fails "ocamlgpt-neural-1\ncontext 0\nvocab 1 300\n0\n" );
    ( "load a negative character code" >:: fun _ ->
      load_fails "ocamlgpt-neural-1\ncontext 0\nvocab 1 -1\n0\n" );
    ( "load characters out of order" >:: fun _ ->
      load_fails "ocamlgpt-neural-1\ncontext 0\nvocab 2 98 97\n0 0\n" );
  ]

(* ---------- Integration with Corpus and Vocab ---------- *)

let integration_tests =
  [
    ( "load, train, generate, decode" >:: fun _ ->
      let corpus = get_ok (Corpus.load "fixtures/abc.txt") in
      let vocab = Corpus.vocab corpus in
      let exs = get_ok (Corpus.examples corpus ~context:2) in
      let m = Neural.create ~vocab_size:(Vocab.size vocab) ~context:2 ~seed:1 in
      ignore (Neural.train m ~learning_rate:0.5 ~epochs:200 exs);
      let prompt = Array.sub (Corpus.ids corpus) 0 2 in
      let text =
        Vocab.decode vocab
          (Neural.generate m (Random.State.make [| 1 |]) ~prompt ~length:20)
      in
      assert_equal 20 (String.length text);
      assert_bool "only corpus characters"
        (String.for_all (Vocab.mem vocab) text) );
  ]

let () =
  run_test_tt_main
    ("ocamlgpt neural"
    >::: [
           "matrix" >::: matrix_tests;
           "matrix properties" >::: matrix_properties;
           "neural shape" >::: shape_tests;
           "neural exact" >::: exact_tests;
           "neural gradient" >::: [ gradient_check_test ];
           "neural learning" >::: learning_tests;
           "neural generation" >::: generation_tests;
           "neural sparse" >::: sparse_tests;
           "neural sparse properties" >::: sparse_properties;
           "neural fit" >::: fit_tests;
           "neural save and load" >::: save_load_tests;
           "coverage" >::: coverage_tests;
           "integration" >::: integration_tests;
         ])
