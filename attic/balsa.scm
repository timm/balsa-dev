;; balsa.scm: the learner, an s7 Scheme port of balsa.lua. Data, bins,
;; trees, forest, auc. Same Park-Miller rand, so same shuffles.
;; The library: no printing, no files beyond csv, no experiments.
;; Names say shape: tb col row; v = one cell value, b = a bin #,
;; n = a count; mk = a function making y summaries; plurals are lists.
;; Records are lets: (col 'n) reads, (set! (col 'n) 1) writes.
;; A row is (cells . labels), two vectors with one slot per column.
;; Everything counted is a small int LABEL, assigned at load, ONE
;; convention: known values get 0..n-1 (x cells bin #s, class cells
;; class #s; each col's legend in its 'labels); unknown ? is -1.
;; Differs from the Lua: indexes start at 0; tb is flat (no tb.cols).
;; (c) 2026 Tim Menzies <timm@ieee.org>, MIT license
(define the (inlet 'seed 1234567891 'prudence 0.01 'bins 16 'trees 30
                   'cap 200 'leaf 2 'maxd 30 'rf #t))

(define-macro (inc! place . by)
  `(set! ,place (+ ,place ,(if (pair? by) (car by) 1))))

(define-macro (push! x place) `(set! ,place (cons ,x ,place)))

(define (range n)
  (do ((i (- n 1) (- i 1)) (out () (cons i out))) ((< i 0) out)))

(define (sum f xs)                      ; xs: any sequence
  (let ((s 0.0)) (for-each (lambda (x) (inc! s (f x))) xs) s))

(define (end s) (string-ref s (- (length s) 1)))

(define (take xs n)
  (if (or (<= n 0) (null? xs)) () (cons (car xs) (take (cdr xs) (- n 1)))))

(define (keep ok? xs)
  (cond ((null? xs) ())
        ((ok? (car xs)) (cons (car xs) (keep ok? (cdr xs))))
        (else (keep ok? (cdr xs)))))

;; ------------------------------------------------------------ random
(define seed (the 'seed))

(define (srand n) (set! seed n))

(define* (rand (n 1))
  (set! seed (modulo (* 16807 seed) 2147483647))
  (/ (* n seed) 2147483647.0))

(define (shuffle rows)
  (let ((u (list->vector rows)))
    (do ((i (- (length u) 1) (- i 1))) ((< i 1) (vector->list u))
      (let* ((j (floor (rand (+ i 1)))) (tmp (u i)))
        (set! (u i) (u j))
        (set! (u j) tmp)))))

(define (pick n m)                      ; m of 0..n-1, sorted; no m = all
  (if (not (and m (< m n)))
      (range n)
      (let ((got (make-vector n #f)))
        (do ((k 0)) ((= k m))
          (let ((i (floor (rand n))))
            (unless (got i) (set! (got i) #t) (set! k (+ k 1)))))
        (keep (lambda (i) (got i)) (range n)))))

;; --------------------------------------------------------------- csv
(define (trim s)
  (let loop ((i 0) (j (length s)))
    (cond ((and (< i j) (char-whitespace? (string-ref s i)))
           (loop (+ i 1) j))
          ((and (< i j) (char-whitespace? (string-ref s (- j 1))))
           (loop i (- j 1)))
          (else (substring s i j)))))

(define (thing s) (let ((s (trim s))) (or (string->number s) s)))

(define (split s)                       ; "a,1" -> ("a" 1)
  (let loop ((i 0) (out ()))
    (let ((j (and (< i (length s)) (char-position #\, s i))))
      (if j
          (loop (+ j 1) (cons (thing (substring s i j)) out))
          (reverse (cons (thing (substring s i)) out))))))

(define (csv file)                      ; -> list of vectors of cells
  (call-with-input-file
      (if (char=? #\~ (string-ref file 0))
          (string-append (getenv "HOME") (substring file 1))
          file)
    (lambda (port)
      (let loop ((line (read-line port)) (out ()))
        (if (eof-object? line)
            (reverse out)
            (let ((s (trim line)))
              (loop (read-line port)
                    (if (string=? s "")
                        out
                        (cons (list->vector (split s)) out)))))))))

;; -------------------------------------------------------------- data
;; Header: Uppercase = Num, else Sym. Last char: ! class, X skip,
;; + - goals to maximize, minimize. "?" cells unknown.
(define (unk? v) (equal? v "?"))

(define (cell  row col) ((car row) (col 'at)))

(define (label row col) ((cdr row) (col 'at)))

(define* (Col (txt "N") (at 0))
  (if (char-upper-case? (string-ref txt 0))
      (inlet 'at at 'txt txt 'isnum #t 'nk #f 'labels #f
             'n 0 'mu 0.0 'm2 0.0 'goal (if (char=? #\- (end txt)) 0 1))
      (inlet 'at at 'txt txt 'isnum #f 'nk #f 'labels #f
             'n 0 'has (make-hash-table))))

(define* (add col v (inc 1))
  (unless (unk? v)
    (inc! (col 'n) inc)
    (if (col 'isnum)
        (let ((d (- v (col 'mu))))
          (inc! (col 'mu) (/ (* inc d) (col 'n)))
          (set! (col 'm2)
                (max 0.0 (+ (col 'm2) (* inc d (- v (col 'mu)))))))
        (let ((h (col 'has)))
          (set! (h v) (+ (or (h v) 0) inc))))))

(define* (adds vs (col (Col)))
  (for-each (lambda (v) (add col v)) vs)
  col)

(define (plogp p) (if (> p 0) (* p (log p)) 0))

(define (div col)                       ; nums: sd. syms: entropy
  (if (col 'isnum)
      (if (< (col 'n) 2) 0.0 (sqrt (/ (col 'm2) (- (col 'n) 1))))
      (let ((n (* 1.0 (col 'n))))
        (/ (sum (lambda (kv) (plogp (/ (cdr kv) n))) (col 'has))
           (- (log 2))))))

;; class counts: a vector indexed by label 0..nk-1
(define (Ys nk) (inlet 'nk nk 'n 0 'has (make-vector nk 0)))

(define (yadd ys v)
  (if (ys 'nk)
      (when (>= v 0)
        (let ((h (ys 'has))) (set! (h v) (+ (h v) 1)))
        (inc! (ys 'n)))
      (add ys v)))

(define (yadds vs ys)
  (for-each (lambda (v) (yadd ys v)) vs)
  ys)

(define (yclear ys)
  (set! (ys 'n) 0)
  (if (ys 'nk)
      (fill! (ys 'has) 0)
      (begin (set! (ys 'mu) 0.0) (set! (ys 'm2) 0.0)))
  ys)

(define (nfold a b inc out)             ; nums: out = a + inc*b
  (let* ((m (b 'n)) (n1 (a 'n)) (n (+ n1 (* inc m))))
    (if (<= n 0)
        (yclear out)
        (let* ((mu (+ (a 'mu) (/ (* inc m (- (b 'mu) (a 'mu))) n)))
               (d  (- (b 'mu) (if (< n n1) mu (a 'mu)))))
          (set! (out 'm2)
                (max 0.0 (+ (a 'm2)
                            (* inc (+ (b 'm2) (/ (* (min n n1) m d d)
                                                 (max n n1)))))))
          (set! (out 'mu) mu)
          (set! (out 'n) n)))))

(define* (yfold a b (inc 1) out)        ; out = a + inc*b; no out: a
  (let ((out (or out a)))
    (if (not (a 'nk))
        (nfold a b inc out)
        (let ((h (out 'has)) (ha (a 'has)) (hb (b 'has)))
          (do ((i 0 (+ i 1))) ((= i (a 'nk)))
            (set! (h i) (+ (ha i) (* inc (hb i)))))
          (set! (out 'n) (+ (a 'n) (* inc (b 'n))))))
    out))

(define (ydiv ys)                       ; entropy of class counts
  (let ((n (ys 'n)))
    (if (< n 2)
        0.0
        (/ (- (log n) (/ (sum plogp (ys 'has)) n)) (log 2)))))

(define (norm num v)                    ; logistic of z ~ gaussian cdf
  (let ((z (/ (- v (num 'mu)) (+ (div num) 1e-32))))
    (/ 1 (+ 1 (exp (* -1.7 (max -3 (min 3 z))))))))

(define (disty tb row)                  ; distance to heaven: 0 = best
  (let ((cols (keep (lambda (col) (number? (cell row col))) (tb 'y))))
    (sqrt (/ (sum (lambda (col)
                    (let ((d (- (norm col (cell row col)) (col 'goal))))
                      (* d d)))
                  cols)
             (max 1 (length cols))))))

(define (mid ys)                        ; nums: mean. classes: mode
  (if (not (ys 'nk))
      (ys 'mu)
      (let ((best #f) (most -1) (h (ys 'has)))
        (do ((i 0 (+ i 1))) ((= i (ys 'nk)) best)
          (when (> (h i) most) (set! best i) (set! most (h i)))))))

(define (spread ys) (if (ys 'nk) (ydiv ys) (div ys)))

;; ------------ labels: made once at load; trees cut on label #s
(define* (bisect vs v le)               ; how many of sorted vs are < v
  (let loop ((lo 0) (hi (length vs)))   ; (le: are <= v)
    (if (>= lo hi)
        lo
        (let ((mp (quotient (+ lo hi) 2)))
          (if (if le (<= (vs mp) v) (< (vs mp) v))
              (loop (+ mp 1) hi)
              (loop lo mp))))))

(define (str x) (if (string? x) x (object->string x)))

(define (num-labels col rows n)         ; n percentiles, less repeats
  (let* ((vs  (sort! (list->vector
                      (keep number? (map (lambda (row) (cell row col))
                                         rows)))
                     <))
         (len (length vs)))
    (let loop ((j (if (> len 0) (- n 1) -1)) (out ()))
      (if (< j 0)
          (list->vector out)
          (let ((v (vs (quotient (* j len) n))))
            (loop (- j 1) (if (and (pair? out) (= v (car out)))
                              out
                              (cons v out))))))))

(define (sym-labels col n)              ; commonest first; n-1 at most
  (let ((vs (map car
                 (sort! (map (lambda (kv) kv) (col 'has))
                        (lambda (a b)
                          (or (> (cdr a) (cdr b))
                              (and (= (cdr a) (cdr b))
                                   (string<? (str (car a))
                                             (str (car b))))))))))
    (list->vector (if n (take vs (- n 1)) vs))))

(define (tolabel col v)
  (let* ((labels (col 'labels)) (n (length labels)))
    (cond ((unk? v) -1)
          ((col 'isnum) (max 0 (- (bisect labels v #t) 1)))
          (else (let loop ((i 0))       ; unseen syms share label n
                  (if (or (= i n) (equal? v (labels i)))
                      i
                      (loop (+ i 1))))))))

(define (labels! col rows n)            ; n = #f: no limit (classes)
  (set! (col 'labels)
        (if (col 'isnum) (num-labels col rows n) (sym-labels col n))))

(define (labelall tb)
  (let* ((kl   (tb 'klass))
         (kl   (and kl (not (kl 'isnum)) kl))
         (cols (if kl (cons kl (tb 'x)) (tb 'x))))
    (for-each (lambda (col)
                (labels! col (tb 'rows) (if (eq? col kl) #f (the 'bins))))
              cols)
    (for-each (lambda (row)
                (let ((labels (cdr row)))
                  (for-each (lambda (col)
                              (set! (labels (col 'at))
                                    (tolabel col (cell row col))))
                            cols)))
              (tb 'rows))
    (set! (tb 'nk) (if kl (length (kl 'labels)) 0))))

(define (role! tb col)                  ; file col under x, y, klass
  (case (end (col 'txt))
    ((#\X) #f)
    ((#\+ #\-) (push! col (tb 'y)))
    ((#\!) (push! col (tb 'y))
           (unless (tb 'klass) (set! (tb 'klass) col)))
    (else (push! col (tb 'x)))))

(define (Tbl rows)                      ; rows = (csv file); 1st = names
  (let* ((names (car rows)) (n (length names))
         (all   (map Col names (range n)))
         (tb    (inlet 'names names 'all all 'x () 'y () 'klass #f 'nk 0
                       'rows (reverse
                              (map (lambda (cells)
                                     (cons cells (make-vector n -1)))
                                   (cdr rows))))))
    (for-each (lambda (col) (role! tb col)) all)
    (for-each (lambda (row)
                (for-each (lambda (col) (add col (cell row col))) all))
              (tb 'rows))
    (labelall tb)
    tb))

;; -------------------------------------------------------------- tree
(define (argmost better)                ; (f x n) offers; (f) = the best
  (let ((out #f) (b4 #f))
    (lambda* (x n)
      (when (and x (or (not b4) (better n b4)))
        (set! out x)
        (set! b4 n))
      out)))

(define (xpect a b)
  (/ (+ (* (a 'n) (spread a)) (* (b 'n) (spread b)))
     (+ (a 'n) (b 'n) 1e-32)))

;; pool: bins+4 reusable y summaries. Slots 0..nb = one per label
;; (nb = the syms' "other" label), then yes, no, rest.
(define (cuts col rows ys leaf best pool)
  (let ((nb (length (col 'labels))))
    (do ((b 0 (+ b 1))) ((> b (+ nb 3))) (yclear (pool b)))
    (for-each (lambda (row v)
                (let ((b (label row col)))
                  (if (>= b 0) (yadd (pool b) v))))
              rows ys)
    (let ((yes  (pool (+ nb 1)))
          (no   (pool (+ nb 2)))
          (rest (pool (+ nb 3))))
      (do ((b 0 (+ b 1))) ((> b nb)) (yfold no (pool b)))
      (do ((b 0 (+ b 1))) ((= b nb))
        (let* ((bin (pool b))
               (lhs (if (col 'isnum) (yfold yes bin) bin))
               (rhs (if (col 'isnum)
                        (yfold no bin -1)
                        (yfold no bin -1 rest))))
          (if (<= leaf (min (lhs 'n) (rhs 'n)))
              (best (cons col b) (xpect lhs rhs))))))))

(define (best-cut xcols rows ys m leaf pool) ; xcols: a vector
  (let ((best (argmost <)))
    (for-each (lambda (i) (cuts (xcols i) rows ys leaf best pool))
              (pick (length xcols) m))
    (best)))

(define (yes? col b row)                ; nums: label <= b; syms: = b
  (let ((w (label row col)))
    (or (< w 0) (if (col 'isnum) (<= w b) (= w b)))))

(define* (tree rows y xcols mk m leaf maxd (lvl 0) pool)
  (let* ((pool (or pool (list->vector
                         (map (lambda (_) (mk))
                              (range (+ (the 'bins) 4))))))
         (ys   (map y rows))
         (cut  (and (< lvl maxd) (best-cut xcols rows ys m leaf pool)))
         (node (inlet 'ys (yadds ys (mk)) 'n (length rows)
                      'col #f 'v #f 'yes #f 'no #f)))
    (when cut
      (let* ((col (car cut)) (b (cdr cut))
             (ok? (lambda (row) (yes? col b row)))
             (kid (lambda (rows)
                    (tree rows y xcols mk m leaf maxd (+ lvl 1) pool))))
        (set! (node 'col) col)
        (set! (node 'v) b)
        (set! (node 'yes) (kid (keep ok? rows)))
        (set! (node 'no)
              (kid (keep (lambda (row) (not (ok? row))) rows)))))
    node))

(define (leaf-of node row)
  (if (node 'col)
      (leaf-of (node (if (yes? (node 'col) (node 'v) row) 'yes 'no)) row)
      node))

;; ------------------------------------------------------------ forest
(define (capped rows y n nk)            ; classes: at most n of each
  (if (not nk)
      (take (shuffle rows) n)
      (let ((h (make-hash-table)))
        (keep (lambda (row)
                (let ((v (y row)))
                  (set! (h v) (+ (or (h v) 0) 1))
                  (<= (h v) n)))
              (shuffle rows)))))

(define* (forest tb rows y mk)          ; regression: pass mk = Col
  (let* ((xcols (list->vector (tb 'x)))
         (nx    (length xcols))
         (mk    (or mk (lambda () (Ys (tb 'nk)))))
         (nk    ((mk) 'nk))
         (m     (and (the 'rf)          ; sqrt(p) cols per cut,
                     (if nk             ; but p/3 for regression
                         (ceiling (sqrt nx))
                         (ceiling (/ nx 3)))))
         (rows  (if (the 'cap) (capped rows y (the 'cap) nk) rows))
         (half  (lambda ()
                  (take (shuffle rows) (quotient (length rows) 2)))))
    (map (lambda (_)
           (tree (if (= 1 (the 'trees)) rows (half))
                 y xcols mk m (the 'leaf) (the 'maxd)))
         (range (the 'trees)))))

(define (vote trees row)                ; -> vector: p(each class)
  (let* ((nk (((car trees) 'ys) 'nk))
         (h  (make-vector nk 0.0))
         (w  (length trees)))
    (for-each
     (lambda (node)
       (let* ((ys  ((leaf-of node row) 'ys))
              (has (ys 'has)) (n (* 1.0 (ys 'n))))
         (do ((i 0 (+ i 1))) ((= i nk))
           (set! (h i) (+ (h i) (/ (/ (has i) n) w))))))
     trees)
    h))

(define (votes trees rows y)            ; -> list of (actual . vote)
  (map (lambda (row) (cons (y row) (vote trees row))) rows))

(define (predict trees row)
  (/ (sum (lambda (node) (mid ((leaf-of node row) 'ys))) trees)
     (length trees)))

;; --------------------------------------------------------------- auc
(define (auc pos neg)                   ; lists of numbers; #f if empty
  (and (pair? pos) (pair? neg)
       (let ((neg (sort! (list->vector neg) <)))
         (/ (sum (lambda (p)
                   (/ (+ (bisect neg p) (bisect neg p #t)) 2.0))
                 pos)
            (* (length pos) (length neg))))))

(define (aucs wps)                      ; wps = (votes ...); -> 0..100
  (let ((n 0) (sum 0.0))
    (do ((c 0 (+ c 1))) ((= c (length (cdar wps))))
      (let* ((score (lambda (wp) ((cdr wp) c)))
             (pos (map score (keep (lambda (wp) (= c (car wp))) wps)))
             (neg (map score
                       (keep (lambda (wp) (not (= c (car wp)))) wps)))
             (a   (auc pos neg)))
        (when a
          (inc! n (length pos))
          (inc! sum (* (length pos) a)))))
    (/ (* 100 sum) (max n 1))))
