; vim: set ts=2 sw=2 sts=2 et lisp cc=75 lispwords+=loop,mvb,aif :
;;; balsa.lisp: csv data, bins, trees, forests, active learning.
;;; A row is one struct: its cells, and their bins (small ints,
;;; made once at load; -1 = unknown). Trees cut on bins; a col's
;;; `label` maps a bin back to its value. No printing, no stats:
;;; rigs live elsewhere.
;;; No CLOS: one struct serves Num and Sym (nump says which), and
;;; add/fold/mid/div branch on a flag, not a generic function --
;;; method dispatch was a third of this file's runtime.
;;; (c) 2026 Tim Menzies <timm@ieee.org>, MIT license
(defpackage :balsa (:use :cl))
(in-package :balsa)

(defstruct about
  (seed 1234567891) (nbins 16) (trees 30) (cap 200) (rcap 1000)
  (leaf 2) (maxd 30) (rf t)
  (warm 4) (budget 50) (pool 256) (bexp .5) (p 2))

(defvar *k* (make-about))
(defparameter +tiny+ 1d-32)
(defparameter +log2+ (log 2d0))

;;;; macros -------------------------------------------------------
(defmacro my (x) "Setting x: (my nbins)" `(slot-value *k* ',x))

(defmacro ? (x k &rest ks) "Nested slots: (? x a b) = x.a.b"
  (if ks `(? (slot-value ,x ',k) ,@ks) `(slot-value ,x ',k)))

(defmacro mvb (vars form &body body) "Short multiple-value-bind"
  `(multiple-value-bind ,vars ,form ,@body))

(defmacro has (x lst)
  "Place for x's count in alist lst (missing: add x with 0)"
  `(cdr (or (assoc ,x ,lst :test #'equal)
            (car (setf ,lst (cons (cons ,x 0) ,lst))))))

;;;; random (Park-Miller: one seed, one answer, any lisp) ---------
(defvar *seed* (my seed))

(defun srand (n) (setf *seed* n))

(defun rand (&optional (n 1)) "0 <= x < n"
  (setf *seed* (mod (* 16807 *seed*) 2147483647))
  (* n (/ *seed* 2147483647.0d0)))

(defun shuffle (lst &optional n &aux (v (coerce lst 'vector)))
  "n (default: all) of lst, shuffled; stops once it has enough"
  (let* ((len (length v)) (n (min (or n len) len)))
    (loop :for j :below n
      :do (rotatef (aref v j)
                   (aref v (+ j (floor (rand (- len j)))))))
    (coerce (subseq v 0 n) 'list)))

;;;; csv ----------------------------------------------------------
(defun charn (s &optional (j -1) &aux (s (string s)))
  (char s (mod j (length s))))

(defun thing (s &aux (*read-eval* nil)
                     (*package* (find-package :balsa)))
  (let ((v (ignore-errors (read-from-string s nil nil))))
    (if (or (numberp v) (eql v '?)) v (string-trim " " s))))

(defun cells (s &optional (lo 0))
  (let ((hi (position #\, s :start lo)))
    (cons (thing (subseq s lo hi)) (if hi (cells s (1+ hi))))))

(defun csv (file)
  (with-open-file (s (if (eql #\~ (charn file 0))
                       (merge-pathnames (subseq file 2)
                                        (user-homedir-pathname))
                       file))
    (loop :for line := (read-line s nil) :while line
      :for txt := (string-trim '(#\Return #\Space #\Tab) line)
      :unless (equal txt "") :collect (coerce (cells txt) 'vector))))

;;;; data ---------------------------------------------------------
;;; Header: Uppercase = Num, else Sym. Last char: + - a goal,
;;; ! the class, X skip. "?" cells unknown. One struct per row:
;;; cells, and each x cell's bin (-1 = unknown). Slots are typed so
;;; sbcl can open-code the arithmetic.
(defstruct row cells bins)

(defstruct counted (n 0 :type fixnum))

(defstruct (col (:include counted))     ; one struct, two kinds:
  (at 0 :type fixnum) (txt "" :type string) labels
  nump                                  ; t = Num, nil = Sym
  (total 0d0 :type double-float)        ; Num: sum, sum of squares
  (squares 0d0 :type double-float) (goal 1 :type fixnum)
  has)                                  ; Sym: alist value . count

(defstruct (ys (:include counted))      ; a classifier's target:
  (nk 0 :type fixnum)                   ; counts of the class bins
  (has #() :type simple-vector))

(defstruct cols names all x y klass)
(defstruct (tbl (:include counted)) cols rows (nk 0 :type fixnum))

(defun cell (r c) (aref (row-cells r) (col-at c)))
(defun bin  (r c) (aref (row-bins  r) (col-at c)))

(defun num (&optional (txt "N") (at 0))
  (make-col :at at :txt txt :nump t
            :goal (if (eql #\- (charn txt)) 0 1)))

(defun sym (&optional (txt "") (at 0)) (make-col :at at :txt txt))

(defun col (at txt)
  (if (upper-case-p (charn txt 0)) (num txt at) (sym txt at)))

(defun ys (nk)
  (make-ys :nk nk :has (make-array nk :initial-element 0)))

(defun label (c b) "A bin back to its value" (svref (col-labels c) b))

(defun add (x v &optional (inc 1))
  "Grow (inc=-1: shrink) a num, sym or ys summary by v"
  (cond ((eql v '?))
        ((ys-p x)                       ; v is a class bin; -1 unknown
         (unless (minusp v)
           (incf (ys-n x) inc)
           (incf (svref (ys-has x) v) inc)))
        ((col-nump x)
         (incf (col-n x) inc)
         (if (<= (col-n x) 0) (reset x)
           (let ((v (float v 1d0)))
             (incf (col-total x) (* inc v))
             (incf (col-squares x) (* inc v v)))))
        (t (incf (col-n x) inc)
           (incf (has v (col-has x)) inc)))
  v)

(defun adds (vs &optional (x (num)))
  (dolist (v vs x) (add x v)))

(defun addrow (tb r &optional (inc 1))
  "Add (inc=-1: remove) one row, to the table and its columns"
  (if (plusp inc) (push r (tbl-rows tb))
    (setf (tbl-rows tb) (remove r (tbl-rows tb))))
  (incf (tbl-n tb) inc)
  (dolist (c (? (tbl-cols tb) all) r)
    (add c (cell r c) inc)))

(defun fold (a b &optional (inc 1))
  "Summary b into a (inc=-1 takes it back out); returns a"
  (cond ((ys-p a)
         (let ((u (ys-has a)) (v (ys-has b)))
           (dotimes (j (ys-nk a)) (incf (svref u j) (* inc (svref v j)))))
         (incf (ys-n a) (* inc (ys-n b))))
        ((col-nump a)
         (incf (col-n a) (* inc (col-n b)))
         (incf (col-total a) (* inc (col-total b)))
         (incf (col-squares a) (* inc (col-squares b)))
         (if (<= (col-n a) 0) (reset a)))
        (t (loop :for (k . v) :in (col-has b)
             :do (incf (has k (col-has a)) (* inc v)))
           (incf (col-n a) (* inc (col-n b)))))
  a)

(defun reset (x) "Empty a summary, for reuse"
  (cond ((ys-p x) (fill (ys-has x) 0) (setf (ys-n x) 0))
        ((col-nump x)
         (setf (col-n x) 0 (col-total x) 0d0 (col-squares x) 0d0))
        (t (setf (col-n x) 0 (col-has x) nil)))
  x)

(defun mid (x) "Center: mean, mode, or commonest class"
  (cond ((ys-p x)
         (let ((best 0) (most -1))
           (dotimes (j (ys-nk x) best)
             (when (> (svref (ys-has x) j) most)
               (setf best j most (svref (ys-has x) j))))))
        ((col-nump x)
         (if (plusp (col-n x)) (/ (col-total x) (col-n x)) 0))
        (t (car (first (stable-sort (copy-list (col-has x))
                                    #'> :key #'cdr))))))

;;; Entropy, in bits. One-arg log on a double is open-coded; the
;;; two-arg (log p 2) is a foreign call, and showed up in profiles.
(defun bit1 (c m) (let ((p (/ c m))) (- (* p (/ (log p) +log2+)))))

(defun div (x) "Spread: sd for nums, else entropy in bits"
  (cond ((ys-p x)
         (if (< (ys-n x) 2) 0d0
           (let ((m (float (ys-n x) 1d0)) (e 0d0))
             (dotimes (j (ys-nk x) e)
               (let ((c (svref (ys-has x) j)))
                 (if (plusp c) (incf e (bit1 c m))))))))
        ((col-nump x)
         (if (< (col-n x) 2) 0d0
           (sqrt (/ (max 0d0 (- (col-squares x)
                                (/ (* (col-total x) (col-total x))
                                   (col-n x))))
                    (1- (col-n x))))))
        (t (loop :with m := (float (col-n x) 1d0)
             :for (nil . c) :in (col-has x)
             :when (plusp c) :sum (bit1 c m)))))

(defun norm (c v) "v to 0..1, a logistic z-score; ? stays ?"
  (if (eql v '?) v
    (let ((z (/ (- v (mid c)) (+ (div c) +tiny+))))
      (/ 1 (+ 1 (exp (* -1.7 (max -3 (min 3 z)))))))))

(defun cols (names &aux (self (make-cols :names names)))
  (with-slots (all klass x y) self
    (setf all (loop :for txt :across names :for at :from 0
                :collect (col at txt)))
    (dolist (c all self)
      (let ((e (charn (col-txt c))))
        (cond ((eql e #\X))
              ((find e "+-!") (push c y)
                              (if (eql e #\!) (setf klass c)))
              (t (push c x)))))))

(defun tbl (rows &aux (tb (make-tbl :cols (cols (car rows)))))
  "First row names the cols; then discretize"
  (dolist (v (cdr rows)) (addrow tb (make-row :cells v)))
  (discretize tb))

;;;; bins: made once at load; trees then cut on bin #s -------------
(defun labels-for (c rows q)
  "Num: q bins, an equal share of the known values in each; labels =
   each bin's lowest value. Sym: the q-1 commonest values"
  (if (col-nump c)
    (let* ((xs (sort (loop :for r :in rows
                       :unless (eql (cell r c) '?)
                       :collect (cell r c)) #'<))
           (n (length xs)))
      (coerce (remove-duplicates
                (loop :for j :below (if (plusp n) q 0)
                  :collect (nth (floor (* j n) q) xs)))
              'vector))
    (let ((vs (sort (copy-list (col-has c)) #'> :key #'cdr)))
      (map 'vector #'car (subseq vs 0 (min (1- q) (length vs)))))))

(defun bisect (v x &optional (lt #'<) (lo 0) (hi (length v)))
  "#items in sorted vector v that are (lt item x)"
  (if (>= lo hi) lo
    (let ((mid (floor (+ lo hi) 2)))
      (if (funcall lt (aref v mid) x)
        (bisect v x lt (1+ mid) hi)
        (bisect v x lt lo mid)))))

(defun tolabel (c x)
  "Num: the last bin whose low <= x. Sym: its place in the labels,
   else their length (rare values pool there). ? = -1"
  (cond ((eql x '?) -1)
        ((col-nump c) (max 0 (1- (bisect (col-labels c) x #'<=))))
        (t (or (position x (col-labels c) :test #'equal)
               (length (col-labels c))))))

(defun discretize (tb &aux (kl (? tb cols klass)) (cs (? tb cols x)))
  "Once per tbl: a label per x col (and per class, if it is a Sym,
   which keeps every value), then each row's bin per labelled col"
  (dolist (c cs) (setf (col-labels c) (labels-for c (? tb rows)
                                                 (my nbins))))
  (when (and kl (not (col-nump kl)))
    (setf (col-labels kl) (labels-for kl (? tb rows)
                                      most-positive-fixnum)
          (tbl-nk tb) (length (col-labels kl))
          cs (cons kl cs)))
  (dolist (r (? tb rows) tb)
    (setf (row-bins r) (make-array (length (row-cells r))
                                   :initial-element -1))
    (dolist (c cs)
      (setf (aref (row-bins r) (col-at c)) (tolabel c (cell r c))))))

;;;; tree -----------------------------------------------------------
(defstruct node col v ys n yes no)

(defun xpect (a b &aux (n (counted-n a)) (m (counted-n b)))
  "Size-weighted spread of two summaries; lower is better"
  (/ (+ (* n (div a)) (* m (div b))) (+ n m +tiny+)))

(defun pool (mk)
  "One summary per bin a column may have, plus three spares. These
   are reset and reused, never rebuilt: millions are needed"
  (let ((v (make-array (+ (my nbins) 4))))
    (dotimes (j (length v) v) (setf (svref v j) (funcall mk)))))

(defun summaries (c rows ys bins &aux (nb (1+ (length (col-labels c)))))
  "Fill the pool from rows; return its three empty spares"
  (dotimes (b (+ nb 3)) (reset (svref bins b)))
  (loop :for r :in rows :for y :in ys :for b := (bin r c)
    :unless (minusp b) :do (add (svref bins b) y))
  (values (svref bins nb) (svref bins (+ nb 1)) (svref bins (+ nb 2))))

(defun sides (c bin yes no tmp)
  "The cut at bin splits the summaries two ways: nums slide the bin
   left (yes grows, no shrinks); syms weigh it against all the rest"
  (if (col-nump c)
    (values (fold yes bin) (fold no bin -1))
    (values bin (fold (fold (reset tmp) no) bin -1))))

(defun cuts (c rows ys bins &aux best score)
  "Col c's best legal cut: (values bin score), else nils"
  (mvb (yes no tmp) (summaries c rows ys bins)
    (dotimes (b (1+ (length (col-labels c)))) (fold no (svref bins b)))
    (dotimes (b (length (col-labels c)) (values best score))
      (mvb (lhs rhs) (sides c (svref bins b) yes no tmp)
        (let ((s (and (<= (my leaf) (min (counted-n lhs)
                                         (counted-n rhs)))
                      (xpect lhs rhs))))
          (when (and s (or (null score) (< s score)))
            (setf best b score s)))))))

(defun best-cut (xs rows ys bins m &aux col bin score)
  "Lowest-xpect cut over m (default: all) random cols of xs"
  (dolist (c (shuffle xs m) (values col bin))
    (mvb (b s) (cuts c rows ys bins)
      (when (and b (or (null score) (< s score)))
        (setf col c bin b score s)))))

(defun yes? (c b r &aux (w (bin r c)))
  "Is row r on the yes side of col c's cut at bin b? (? = yes)"
  (or (minusp w) (if (col-nump c) (<= w b) (= w b))))

(defun tree (rows y xs mk &optional m (bins (pool mk)) (lvl 0)
             &aux (ys (mapcar y rows)) c b yes no)
  "Cut on the best (col bin) of xs; send rows yes or no; recurse"
  (if (< lvl (my maxd))
    (multiple-value-setq (c b) (best-cut xs rows ys bins m)))
  (when c
    (dolist (r rows)
      (if (yes? c b r) (push r yes) (push r no))))
  (make-node :ys (adds ys (funcall mk)) :n (length rows)
             :col c :v b
             :yes (and c (tree yes y xs mk m bins (1+ lvl)))
             :no  (and c (tree no  y xs mk m bins (1+ lvl)))))

(defun leaf (tr r) "Walk row r down to its leaf"
  (loop :while (node-col tr)
    :do (setf tr (if (yes? (node-col tr) (node-v tr) r)
                   (node-yes tr) (node-no tr))))
  tr)

;;;; forest ---------------------------------------------------------
(defun capped (rows y n nk &aux h)
  "nk classes: <= n random rows per class; else n random rows"
  (if nk
    (loop :for r :in (shuffle rows)
      :when (<= (incf (has (funcall y r) h)) n) :collect r)
    (shuffle rows n)))

(defun forest (tb rows y &key mk &aux (xs (? tb cols x)))
  "the.trees trees, each on a random half of (capped) rows.
   mk: the y summary; default class counts, #'num = regression"
  (let* ((nk (null mk)) (mk (or mk (let ((k (tbl-nk tb)))
                                     (lambda () (ys k)))))
         (m (and (my rf) nk (ceiling (sqrt (length xs)))))
         (cap (if nk (my cap) (my rcap)))
         (rows (if (zerop cap) rows (capped rows y cap nk)))
         (bins (pool mk)))               ; summaries, shared by all
    (loop :repeat (my trees)
      :collect (tree (if (= 1 (my trees)) rows
                       (shuffle rows (floor (length rows) 2)))
                     y xs mk m bins))))

(defun vote (trees r &aux (nk (ys-nk (node-ys (first trees))))
                          (w (float (length trees) 1d0)))
  "A share per class: the mean, over trees, of r's leaf's shares"
  (let ((h (make-array nk :initial-element 0d0)))
    (dolist (tr trees h)
      (let* ((s (node-ys (leaf tr r))) (n (* w (ys-n s))))
        (dotimes (j nk)
          (incf (aref h j) (/ (svref (ys-has s) j) n)))))))

(defun votes (trees rows y)
  (mapcar (lambda (r) (cons (funcall y r) (vote trees r))) rows))

(defun predict (trees r) "Regression: mean leaf mid"
  (/ (loop :for tr :in trees :sum (mid (node-ys (leaf tr r))))
     (length trees)))

;;;; acquire ---------------------------------------------------------
;;; Spend a label budget to find a good row: label (my warm) random
;;; rows then, till (my budget), the unlabelled row nearest best and
;;; furthest from rest. Best keeps the top (labelled)^(my bexp).
(defun gap (c u v) "0..1 distance between two values of one col"
  (cond ((and (eql u '?) (eql v '?)) 1)
        ((not (col-nump c)) (if (equal u v) 0 1))
        (t (let ((u (norm c u)) (v (norm c v)))
             (if (eql u '?) (setf u (if (< v .5) 1 0)))
             (if (eql v '?) (setf v (if (< u .5) 1 0)))
             (abs (- u v))))))

(defun minkowski (vs &aux (n 0) (d 0))
  (dolist (v vs (expt (/ d (max n 1)) (/ 1 (my p))))
    (incf n) (incf d (expt v (my p)))))

(defun distx (tb r q) "r to q over the x cols"
  (minkowski (loop :for c :in (? tb cols x)
               :collect (gap c (cell r c) (cell q c)))))

(defun disty (tb r) "Distance to heaven; 0 is best"
  (minkowski (loop :for c :in (? tb cols y)
               :for v := (cell r c) :unless (eql v '?)
               :collect (abs (- (norm c v) (col-goal c))))))

(defun mids (tb) "Centroid, as a fake row"
  (make-row :cells (map 'vector #'mid (? tb cols all))))

(defun ask (both best rest row y)
  "Label row; best keeps the top rows, the others go to rest"
  (addrow both (addrow best row))
  (loop :while (> (length (? best rows))
                  (floor (expt (length (? both rows)) (my bexp))))
    :do (let ((worst (reduce (lambda (a b)
                               (if (> (funcall y a) (funcall y b))
                                 a b))
                             (? best rows))))
          (addrow best (addrow rest worst) -1))))

(defun acquire (tb y &key smart)
  "Returns (values both best rest), all tbls"
  (let* ((pool (shuffle (? tb rows) (my pool)))
         (head (list (? tb cols names)))
         (both (tbl head)) (best (tbl head)) (rest (tbl head)))
    (dotimes (_ (my warm)) (ask both best rest (pop pool) y))
    (loop :while (and pool (< (length (? both rows)) (my budget)))
      :do (when smart
            (let ((bm (mids best)) (rm (mids rest)))
              (setf pool (sort pool #'<
                           :key (lambda (r)
                                  (- (distx both r bm)
                                     (distx both r rm)))))))
          (ask both best rest (pop pool) y))
    (values both best rest)))
