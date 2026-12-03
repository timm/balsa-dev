;; vim: set ts=2 sw=2 sts=2 et lisp cc=75 :
;;; balsa.ss: the balsa learner in Chez Scheme, with the paper's
;;; fold replays. A transcription of balsa.lisp (the no-CLOS one):
;;; one record serves Num and Sym (nump says which); rows carry
;;; their cells and their bins; trees cut on bins.
;;; Usage: chez --script balsa.ss --replay    runs/F.dat
;;;        chez --script balsa.ss --regreplay runs/F.dat
;;; (c) 2026 Tim Menzies <timm@ieee.org>, MIT license
(import (chezscheme))

(define the-seed 1234567891)
(define the-nbins 16)
(define the-trees 30)
(define the-cap 200)
(define the-rcap 1000)
(define the-leaf 2)
(define the-maxd 30)
(define the-rf #t)
(define tiny 1e-32)
(define log2 (log 2.0))

;;;; random (Park-Miller: one seed, one answer) --------------------
(define *seed* the-seed)

(define (srand n) (set! *seed* n))

(define (rand n)
  (set! *seed* (mod (* 16807 *seed*) 2147483647))
  (* n (/ *seed* 2147483647.0)))

(define (shuffle lst n0)
  ;; n0 (or #f: all) of lst, shuffled; stops once it has enough
  (let* ((v (list->vector lst))
         (len (vector-length v))
         (n (min (or n0 len) len)))
    (do ((j 0 (fx+ j 1))) ((fx= j n))
      (let* ((k (fx+ j (exact (floor (rand (fx- len j))))))
             (tmp (vector-ref v j)))
        (vector-set! v j (vector-ref v k))
        (vector-set! v k tmp)))
    (do ((j (fx- n 1) (fx- j 1))
         (out '() (cons (vector-ref v j) out)))
        ((fx< j 0) out))))

;;;; csv ------------------------------------------------------------
(define (trim s)
  (let loop ((a 0) (z (string-length s)))
    (cond ((and (fx< a z) (memv (string-ref s a) '(#\space #\tab)))
           (loop (fx+ a 1) z))
          ((and (fx< a z) (memv (string-ref s (fx- z 1))
                                '(#\space #\tab #\return)))
           (loop a (fx- z 1)))
          (else (substring s a z)))))

(define (thing s)
  (let ((s (trim s)))
    (or (string->number s) (if (string=? s "?") '? s))))

(define (cells s)
  (let loop ((lo 0) (j 0) (out '()))
    (cond ((fx= j (string-length s))
           (reverse (cons (thing (substring s lo j)) out)))
          ((char=? (string-ref s j) #\,)
           (loop (fx+ j 1) (fx+ j 1)
                 (cons (thing (substring s lo j)) out)))
          (else (loop lo (fx+ j 1) out)))))

(define (expand-home f)
  (if (char=? (string-ref f 0) #\~)
    (string-append (getenv "HOME") (substring f 1 (string-length f)))
    f))

(define (csv file)
  (with-input-from-file (expand-home file)
    (lambda ()
      (let loop ((out '()))
        (let ((line (get-line (current-input-port))))
          (if (eof-object? line) (reverse out)
            (let ((txt (trim line)))
              (loop (if (string=? txt "") out
                      (cons (list->vector (cells txt)) out))))))))))

;;;; data -----------------------------------------------------------
;;; Header: Uppercase = Num, else Sym. Last char: + - a goal,
;;; ! the class, X skip. "?" cells unknown. One record per row:
;;; cells, and each x cell's bin (-1 = unknown).
(define-record-type (%row make-row row?)
  (fields (immutable cells row-cells)
          (mutable bins row-bins row-bins!)))

(define-record-type (%col make-col col?)
  (fields (mutable n col-n col-n!)
          (immutable at col-at)
          (immutable txt col-txt)
          (mutable labels col-labels col-labels!)
          (immutable nump col-nump)       ; #t = Num, #f = Sym
          (mutable total col-total col-total!)
          (mutable squares col-squares col-squares!)
          (immutable goal col-goal)
          (mutable has col-has col-has!)))  ; Sym: value -> count

(define-record-type (%ys make-ys ys?)     ; a classifier's target:
  (fields (mutable n ys-n ys-n!)          ; counts of the class bins
          (immutable nk ys-nk)
          (immutable has ys-has)))

(define-record-type (%cols make-colset colset?)
  (fields (immutable names colset-names)
          (immutable all colset-all)
          (immutable x colset-x)
          (immutable y colset-y)
          (immutable klass colset-klass)))

(define-record-type (%tbl make-tbl tbl?)
  (fields (immutable cols tbl-cols)
          (mutable rows tbl-rows tbl-rows!)
          (mutable nk tbl-nk tbl-nk!)))

(define (cell r c) (vector-ref (row-cells r) (col-at c)))
(define (bin  r c) (vector-ref (row-bins  r) (col-at c)))

(define (charn s) (string-ref s (fx- (string-length s) 1)))

(define (num txt at)
  (make-col 0 at txt #f #t 0.0 0.0
            (if (char=? (charn txt) #\-) 0 1) #f))

(define (sym txt at)
  (make-col 0 at txt #f #f 0.0 0.0 1
            (make-hashtable equal-hash equal?)))

(define (col at txt)
  (if (char-upper-case? (string-ref txt 0)) (num txt at) (sym txt at)))

(define (ys nk) (make-ys 0 nk (make-vector nk 0)))

(define (n-of x) (if (ys? x) (ys-n x) (col-n x)))

(define (add x v inc)
  ;; Grow (inc=-1: shrink) a num, sym or ys summary by v
  (cond ((eq? v '?))
        ((ys? x)                        ; v is a class bin; -1 unknown
         (unless (fxnegative? v)
           (ys-n! x (fx+ (ys-n x) inc))
           (vector-set! (ys-has x) v
                        (fx+ (vector-ref (ys-has x) v) inc))))
        ((col-nump x)
         (col-n! x (fx+ (col-n x) inc))
         (if (fx<= (col-n x) 0) (wipe x)
           (let ((fv (inexact v)))
             (col-total! x (fl+ (col-total x) (fl* (inexact inc) fv)))
             (col-squares! x (fl+ (col-squares x)
                                  (fl* (inexact inc) (fl* fv fv)))))))
        (else
         (col-n! x (fx+ (col-n x) inc))
         (hashtable-update! (col-has x) v
                            (lambda (c) (+ c inc)) 0)))
  v)

(define (adds vs x) (for-each (lambda (v) (add x v 1)) vs) x)

(define (addrow tb r inc)
  ;; Add (inc=-1: remove) one row, to the table and its columns
  (if (fx> inc 0)
    (tbl-rows! tb (cons r (tbl-rows tb)))
    (tbl-rows! tb (remq r (tbl-rows tb))))
  (for-each (lambda (c) (add c (cell r c) inc))
            (colset-all (tbl-cols tb)))
  r)

(define (fold a b inc)
  ;; Summary b into a (inc=-1 takes it back out); returns a
  (cond ((ys? a)
         (let ((u (ys-has a)) (v (ys-has b)))
           (do ((j 0 (fx+ j 1))) ((fx= j (ys-nk a)))
             (vector-set! u j (fx+ (vector-ref u j)
                                   (fx* inc (vector-ref v j))))))
         (ys-n! a (fx+ (ys-n a) (fx* inc (ys-n b)))))
        ((col-nump a)
         (col-n! a (fx+ (col-n a) (fx* inc (col-n b))))
         (col-total! a (fl+ (col-total a)
                            (fl* (inexact inc) (col-total b))))
         (col-squares! a (fl+ (col-squares a)
                              (fl* (inexact inc) (col-squares b))))
         (if (fx<= (col-n a) 0) (wipe a)))
        (else
         (let-values (((ks vs) (hashtable-entries (col-has b))))
           (vector-for-each
             (lambda (k v)
               (hashtable-update! (col-has a) k
                                  (lambda (c) (+ c (* inc v))) 0))
             ks vs))
         (col-n! a (fx+ (col-n a) (fx* inc (col-n b))))))
  a)

(define (wipe x)
  (cond ((ys? x) (vector-fill! (ys-has x) 0) (ys-n! x 0))
        ((col-nump x) (col-n! x 0) (col-total! x 0.0)
                      (col-squares! x 0.0))
        (else (col-n! x 0)
              (col-has! x (make-hashtable equal-hash equal?))))
  x)

(define (mid x)
  ;; Center: mean, mode, or commonest class
  (cond ((ys? x)
         (let loop ((j 0) (best 0) (most -1))
           (if (fx= j (ys-nk x)) best
             (let ((c (vector-ref (ys-has x) j)))
               (if (fx> c most) (loop (fx+ j 1) j c)
                 (loop (fx+ j 1) best most))))))
        ((col-nump x)
         (if (fx> (col-n x) 0) (/ (col-total x) (col-n x)) 0))
        (else
         (let-values (((ks vs) (hashtable-entries (col-has x))))
           (let loop ((j 0) (best #f) (most -1))
             (if (fx= j (vector-length ks)) best
               (if (> (vector-ref vs j) most)
                 (loop (fx+ j 1) (vector-ref ks j) (vector-ref vs j))
                 (loop (fx+ j 1) best most))))))))

(define (bit1 c m) (let ((p (/ c m))) (- (* p (/ (log p) log2)))))

(define (div x)
  ;; Spread: sd for nums, else entropy in bits
  (cond ((ys? x)
         (if (fx< (ys-n x) 2) 0.0
           (let ((m (inexact (ys-n x))))
             (let loop ((j 0) (e 0.0))
               (if (fx= j (ys-nk x)) e
                 (let ((c (vector-ref (ys-has x) j)))
                   (loop (fx+ j 1)
                         (if (fx> c 0) (fl+ e (bit1 c m)) e))))))))
        ((col-nump x)
         (if (fx< (col-n x) 2) 0.0
           (sqrt (/ (max 0.0 (fl- (col-squares x)
                                  (fl/ (fl* (col-total x)
                                            (col-total x))
                                       (inexact (col-n x)))))
                    (fx- (col-n x) 1)))))
        (else
         (let ((m (inexact (col-n x))))
           (let-values (((ks vs) (hashtable-entries (col-has x))))
             (let loop ((j 0) (e 0.0))
               (if (fx= j (vector-length vs)) e
                 (let ((c (vector-ref vs j)))
                   (loop (fx+ j 1)
                         (if (> c 0) (+ e (bit1 c m)) e))))))))))

(define (norm c v)
  ;; v to 0..1, a logistic z-score; ? stays ?
  (if (eq? v '?) v
    (let ((z (/ (- v (mid c)) (+ (div c) tiny))))
      (/ 1 (+ 1 (exp (* -1.7 (max -3 (min 3 z)))))))))

(define (cols names)
  (let* ((all (let loop ((at 0) (out '()))
                (if (fx= at (vector-length names)) (reverse out)
                  (loop (fx+ at 1)
                        (cons (col at (vector-ref names at)) out)))))
         (x '()) (y '()) (klass #f))
    (for-each
      (lambda (c)
        (let ((e (charn (col-txt c))))
          (cond ((char=? e #\X))
                ((memv e '(#\+ #\- #\!))
                 (set! y (cons c y))
                 (if (char=? e #\!) (set! klass c)))
                (else (set! x (cons c x))))))
      all)
    (make-colset names all x y klass)))

(define (tbl rows)
  ;; First row names the cols; then discretize
  (let ((tb (make-tbl (cols (car rows)) '() 0)))
    (for-each (lambda (v) (addrow tb (make-row v #f) 1)) (cdr rows))
    (discretize tb)))

;;;; bins: made once at load; trees then cut on bin #s --------------
(define (labels-for c rows q)
  ;; Num: q bins, an equal share of the known values in each;
  ;; labels = each bin's lowest value. Sym: the q-1 commonest values
  (if (col-nump c)
    (let* ((xs (list->vector
                 (sort < (filter (lambda (v) (not (eq? v '?)))
                                 (map (lambda (r) (cell r c)) rows)))))
           (n (vector-length xs)))
      (let loop ((j 0) (b4 'none) (out '()))
        (if (or (fx= n 0) (fx= j q)) (list->vector (reverse out))
          (let ((v (vector-ref xs (div0 (* j n) q))))
            (if (equal? v b4) (loop (fx+ j 1) b4 out)
              (loop (fx+ j 1) v (cons v out)))))))
    (let-values (((ks vs) (hashtable-entries (col-has c))))
      (let* ((pairs (sort (lambda (a b) (> (cdr a) (cdr b)))
                          (map cons (vector->list ks)
                                    (vector->list vs))))
             (take (min (fx- q 1) (length pairs))))
        (list->vector (map car (list-head pairs take)))))))

(define (div0 a b) (exact (floor (/ a b))))

(define (bisect v x lt)
  ;; #items in sorted vector v that are (lt item x)
  (let loop ((lo 0) (hi (vector-length v)))
    (if (fx>= lo hi) lo
      (let ((mid (fxdiv (fx+ lo hi) 2)))
        (if (lt (vector-ref v mid) x)
          (loop (fx+ mid 1) hi)
          (loop lo mid))))))

(define (tolabel c x)
  ;; Num: the last bin whose low <= x. Sym: its place in the labels,
  ;; else their length (rare values pool there). ? = -1
  (cond ((eq? x '?) -1)
        ((col-nump c) (max 0 (fx- (bisect (col-labels c) x <=) 1)))
        (else
         (let ((v (col-labels c)))
           (let loop ((j 0))
             (cond ((fx= j (vector-length v)) j)
                   ((equal? (vector-ref v j) x) j)
                   (else (loop (fx+ j 1)))))))))

(define (discretize tb)
  ;; Once per tbl: a label per x col (and per class, if it is a Sym,
  ;; which keeps every value), then each row's bin per labelled col
  (let* ((kl (colset-klass (tbl-cols tb)))
         (cs (colset-x (tbl-cols tb))))
    (for-each (lambda (c)
                (col-labels! c (labels-for c (tbl-rows tb) the-nbins)))
              cs)
    (when (and kl (not (col-nump kl)))
      (col-labels! kl (labels-for kl (tbl-rows tb) (greatest-fixnum)))
      (tbl-nk! tb (vector-length (col-labels kl)))
      (set! cs (cons kl cs)))
    (for-each
      (lambda (r)
        (row-bins! r (make-vector (vector-length (row-cells r)) -1))
        (for-each (lambda (c)
                    (vector-set! (row-bins r) (col-at c)
                                 (tolabel c (cell r c))))
                  cs))
      (tbl-rows tb))
    tb))

;;;; tree ------------------------------------------------------------
(define-record-type (%node make-node node?)
  (fields (immutable col node-col) (immutable v node-v)
          (immutable ys node-ys) (immutable n node-n)
          (immutable yes node-yes) (immutable no node-no)))

(define (xpect a b)
  ;; Size-weighted spread of two summaries; lower is better
  (let ((n (n-of a)) (m (n-of b)))
    (/ (+ (* n (div a)) (* m (div b))) (+ n m tiny))))

(define (pool mk)
  ;; One summary per bin a column may have, plus three spares. These
  ;; are wipe and reused, never rebuilt: millions are needed
  (let ((v (make-vector (fx+ the-nbins 4))))
    (do ((j 0 (fx+ j 1))) ((fx= j (vector-length v)) v)
      (vector-set! v j (mk)))))

(define (summaries c rows ys bins)
  ;; Fill the pool from rows; return its three empty spares
  (let ((nb (fx+ 1 (vector-length (col-labels c)))))
    (do ((b 0 (fx+ b 1))) ((fx= b (fx+ nb 3)))
      (wipe (vector-ref bins b)))
    (for-each (lambda (r y)
                (let ((b (bin r c)))
                  (unless (fxnegative? b)
                    (add (vector-ref bins b) y 1))))
              rows ys)
    (values (vector-ref bins nb)
            (vector-ref bins (fx+ nb 1))
            (vector-ref bins (fx+ nb 2)))))

(define (sides c binned yes no tmp)
  ;; The cut at bin splits the summaries two ways: nums slide the
  ;; bin left (yes grows, no shrinks); syms: it against the rest
  (if (col-nump c)
    (values (fold yes binned 1) (fold no binned -1))
    (values binned (fold (fold (wipe tmp) no 1) binned -1))))

(define (cuts c rows ys bins)
  ;; Col c's best legal cut: (values bin score), else #fs
  (let-values (((yes no tmp) (summaries c rows ys bins)))
    (do ((b 0 (fx+ b 1)))
        ((fx= b (fx+ 1 (vector-length (col-labels c)))))
      (fold no (vector-ref bins b) 1))
    (let loop ((b 0) (best #f) (score #f))
      (if (fx= b (vector-length (col-labels c))) (values best score)
        (let-values (((lhs rhs) (sides c (vector-ref bins b)
                                       yes no tmp)))
          (let ((s (and (fx<= the-leaf (fxmin (n-of lhs) (n-of rhs)))
                        (xpect lhs rhs))))
            (if (and s (or (not score) (< s score)))
              (loop (fx+ b 1) b s)
              (loop (fx+ b 1) best score))))))))

(define (best-cut xs rows ys bins m)
  ;; Lowest-xpect cut over m (default: all) random cols of xs
  (let loop ((cs (shuffle xs m)) (col #f) (bin #f) (score #f))
    (if (null? cs) (values col bin)
      (let-values (((b s) (cuts (car cs) rows ys bins)))
        (if (and b (or (not score) (< s score)))
          (loop (cdr cs) (car cs) b s)
          (loop (cdr cs) col bin score))))))

(define (yes? c b r)
  ;; Is row r on the yes side of col c's cut at bin b? (? = yes)
  (let ((w (bin r c)))
    (or (fxnegative? w) (if (col-nump c) (fx<= w b) (fx= w b)))))

(define (tree rows y xs mk m bins lvl)
  ;; Cut on the best (col bin) of xs; send rows yes or no; recurse
  (let ((ys (map y rows)))
    (let-values (((c b) (if (fx< lvl the-maxd)
                          (best-cut xs rows ys bins m)
                          (values #f #f))))
      (let ((yes '()) (no '()))
        (when c
          (for-each (lambda (r)
                      (if (yes? c b r)
                        (set! yes (cons r yes))
                        (set! no (cons r no))))
                    rows))
        (make-node c b (adds ys (mk)) (length rows)
                   (and c (tree yes y xs mk m bins (fx+ lvl 1)))
                   (and c (tree no  y xs mk m bins (fx+ lvl 1))))))))

(define (leaf tr r)
  ;; Walk row r down to its leaf
  (if (node-col tr)
    (leaf (if (yes? (node-col tr) (node-v tr) r)
            (node-yes tr) (node-no tr))
          r)
    tr))

;;;; forest -----------------------------------------------------------
(define (capped rows y n nk)
  ;; nk classes: <= n random rows per class; else n random rows
  (if nk
    (let ((h (make-eqv-hashtable)))
      (filter (lambda (r)
                (let ((c (hashtable-update! h (y r)
                           (lambda (c) (+ c 1)) 0))
                      (seen (hashtable-ref h (y r) 0)))
                  (<= seen n)))
              (shuffle rows #f)))
    (shuffle rows n)))

(define (forest tb rows y mk0)
  ;; the-trees trees, each on a random half of (capped) rows.
  ;; mk0: the y summary; #f = class counts, else e.g. a num maker
  (let* ((xs (colset-x (tbl-cols tb)))
         (nk (not mk0))
         (mk (or mk0 (let ((k (tbl-nk tb))) (lambda () (ys k)))))
         (m (and the-rf nk (exact (ceiling (sqrt (length xs))))))
         (cap (if nk the-cap the-rcap))
         (rows (if (fx= cap 0) rows (capped rows y cap nk)))
         (bins (pool mk)))
    (let loop ((j 0) (out '()))
      (if (fx= j the-trees) (reverse out)
        (loop (fx+ j 1)
              (cons (tree (if (fx= the-trees 1) rows
                            (shuffle rows (fxdiv (length rows) 2)))
                          y xs mk m bins 0)
                    out))))))

(define (vote trees r)
  ;; A share per class: the mean, over trees, of r's leaf's shares
  (let* ((nk (ys-nk (node-ys (car trees))))
         (w (inexact (length trees)))
         (h (make-vector nk 0.0)))
    (for-each
      (lambda (tr)
        (let* ((s (node-ys (leaf tr r)))
               (n (fl* w (inexact (ys-n s)))))
          (do ((j 0 (fx+ j 1))) ((fx= j nk))
            (vector-set! h j (fl+ (vector-ref h j)
                                  (fl/ (inexact
                                         (vector-ref (ys-has s) j))
                                       n))))))
      trees)
    h))

(define (votes trees rows y)
  (map (lambda (r) (cons (y r) (vote trees r))) rows))

(define (predict trees r)
  ;; Regression: mean leaf mid
  (/ (fold-left (lambda (s tr) (+ s (mid (node-ys (leaf tr r)))))
                0 trees)
     (length trees)))

;;;; the paper's replays ----------------------------------------------
;;; A dat line is data|scores|secs|test row ids (0-based csv rows),
;;; so every learner meets the same split. One tree, then thirty.
(define (root s)
  (or (getenv (string-append "MOOT" (string-upcase s)))
      (string-append "~/gits/moot/" s)))

(define (split-char s ch)
  (let loop ((lo 0) (j 0) (out '()))
    (cond ((fx= j (string-length s))
           (reverse (cons (substring s lo j) out)))
          ((char=? (string-ref s j) ch)
           (loop (fx+ j 1) (fx+ j 1) (cons (substring s lo j) out)))
          (else (loop lo (fx+ j 1) out)))))

(define (ints s)
  (filter values
          (map string->number
               (filter (lambda (w) (not (string=? w "")))
                       (split-char s #\space)))))

(define (folds dat dir fn)
  ;; fn(set, tb, train, test, ids) for each recorded fold
  (let ((name #f) (tb #f))
    (with-input-from-file dat
      (lambda ()
        (let loop ()
          (let ((line (get-line (current-input-port))))
            (unless (eof-object? line)
              (unless (char=? (string-ref line 0) #\#)
                (let* ((parts (split-char line #\|))
                       (set (car parts))
                       (ids (trim (cadddr parts))))
                  (unless (equal? set name)
                    (set! name set)
                    (set! tb (tbl (csv (string-append dir "/" set
                                                      ".csv")))))
                  (let* ((rows (list->vector (tbl-rows tb)))
                         (n (vector-length rows))
                         (held (make-vector n #f)))
                    (for-each (lambda (x)
                                (vector-set! held (fx- (fx- n 1) x)
                                             #t))
                              (ints ids))
                    (let loop2 ((j (fx- n 1)) (train '()) (test '()))
                      (if (fx< j 0)
                        (fn set tb train test ids)
                        (if (vector-ref held j)
                          (loop2 (fx- j 1) train
                                 (cons (vector-ref rows j) test))
                          (loop2 (fx- j 1)
                                 (cons (vector-ref rows j) train)
                                 test)))))))
              (loop))))))))

(define arms '((1 #f) (30 #t)))

(define (timed fn)
  ;; Run fn once per arm; collect its answers and its cpu seconds
  (let loop ((as arms) (out '()) (secs '()))
    (if (null? as) (values (reverse out) (reverse secs))
      (begin
        (set! the-trees (caar as))
        (set! the-rf (cadar as))
        (let* ((t0 (cpu-time))
               (v (fn))
               (dt (/ (- (cpu-time) t0) 1000.0)))
          (loop (cdr as) (cons v out) (cons dt secs)))))))

;;;; scoring ------------------------------------------------------------
(define (auc pos neg)
  ;; How often a positive outscores a negative; ties count half
  (and (pair? pos) (pair? neg)
       (let ((v (list->vector (sort < neg))))
         (/ (fold-left (lambda (s p)
                         (+ s (/ (+ (bisect v p <) (bisect v p <=))
                                 2)))
                       0 pos)
            (* (length pos) (length neg))))))

(define (aucs wps)
  ;; wps: (want . a share per class) per row. One auc per class,
  ;; that class against the rest, weighted by its rows; 0..100
  (let ((nk (vector-length (cdr (car wps)))))
    (let loop ((c 0) (n 0) (sum 0))
      (if (fx= c nk) (* 100 (/ sum (max n 1)))
        (let ((pos '()) (neg '()))
          (for-each (lambda (wp)
                      (let ((s (vector-ref (cdr wp) c)))
                        (if (eqv? c (car wp))
                          (set! pos (cons s pos))
                          (set! neg (cons s neg)))))
                    wps)
          (let ((a (auc pos neg)))
            (if a
              (loop (fx+ c 1) (+ n (length pos))
                    (+ sum (* (length pos) a)))
              (loop (fx+ c 1) n sum))))))))

(define (mae want got)
  (/ (fold-left (lambda (s w g) (+ s (abs (- w g)))) 0 want got)
     (max 1 (length want))))

(define (regscore tb train test y)
  ;; Forest MAE on test, and the MAE of guessing the train mean
  (let* ((trees (forest tb train y (lambda () (num "N" 0))))
         (known (filter (lambda (r) (not (eq? (y r) '?))) test))
         (want (map y known))
         (mu (mid (adds (filter (lambda (v) (not (eq? v '?)))
                                (map y train))
                        (num "N" 0)))))
    (list (mae want (map (lambda (r) (predict trees r)) known))
          (mae want (map (lambda (r) mu) known)))))

;;;; actions ------------------------------------------------------------
(define (say . xs) (for-each display xs) (newline) (flush-output-port
                                                     (current-output-port)))

(define (f3 x) (format "~,3f" (inexact x)))
(define (f4 x) (format "~,4g" (inexact x)))

(define (replay dat)
  (say "#1:q16 n30 ")
  (folds dat (expand-home (root "classify"))
    (lambda (set tb train test ids)
      (let ((kl (colset-klass (tbl-cols tb))))
        (let-values (((out secs)
                      (timed (lambda ()
                               (aucs (votes (forest tb train
                                              (lambda (r) (bin r kl))
                                              #f)
                                            test
                                            (lambda (r)
                                              (bin r kl))))))))
          (say set "|" (f3 (car out)) " " (f3 (cadr out))
               " |" (f3 (car secs)) " " (f3 (cadr secs))
               " |" ids " "))))))

(define (regreplay dat)
  (say "#1:reg n30:reg mean ")
  (folds dat (expand-home (root "regression"))
    (lambda (set tb train test ids)
      (let ((g (car (colset-y (tbl-cols tb)))))
        (let-values (((out secs)
                      (timed (lambda ()
                               (regscore tb train test
                                         (lambda (r) (cell r g)))))))
          (say set "|" (f4 (car (car out))) " "
               (f4 (car (cadr out))) " " (f4 (cadr (car out)))
               " |" (f3 (car secs)) " " (f3 (cadr secs))
               " |" ids " "))))))

(let ((args (cdr (command-line))))
  (let loop ((as args))
    (cond ((null? as))
          ((equal? (car as) "--replay") (replay (cadr as)))
          ((equal? (car as) "--regreplay") (regreplay (cadr as)))
          (else (loop (cdr as))))))
