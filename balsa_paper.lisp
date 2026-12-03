; vim: set ts=2 sw=2 sts=2 et lisp cc=75 lispwords+=loop,defm,aif :
;;; balsa_paper.lisp: the paper's replays, in lisp. A port of
;;; balsa_paper.lua's --replay and --regreplay, so the lisp learner
;;; meets exactly the recorded folds of every other runtime.
;;; Usage: sbcl --script balsa_paper.lisp --replay    runs/F.dat
;;;        sbcl --script balsa_paper.lisp --regreplay runs/F.dat
;;; (c) 2026 Tim Menzies <timm@ieee.org>, MIT license
(load (merge-pathnames "balsa.lisp" *load-truename*))
(in-package :balsa)

;; So doubles print as 3.2e-2, not 3.2d-2: every other runtime's
;; replay files say "e", and the plotters parse them all the same.
(setf *read-default-float-format* 'double-float)

(defun root (s)
  (or (sb-ext:posix-getenv (format nil "MOOT~:@(~a~)" s))
      (format nil "~~/gits/moot/~a" s)))

;;;; scoring --------------------------------------------------------
(defun auc (pos neg &aux (v (coerce (sort (copy-list neg) #'<) 'vector)))
  "How often a positive outscores a negative; ties count half"
  (unless (or (null pos) (null neg))
    (/ (loop :for p :in pos
         :sum (/ (+ (bisect v p) (bisect v p #'<=)) 2))
       (* (length pos) (length neg)))))

(defun aucs (wps &aux (nk (length (cdr (first wps)))) (n 0) (sum 0))
  "wps: (want . a share per class) per row. One auc per class, that
   class against the rest, weighted by its rows; 0..100"
  (dotimes (c nk (* 100 (/ sum (max n 1))))
    (let (pos neg)
      (dolist (wp wps)
        (let ((s (aref (cdr wp) c)))
          (if (eql c (car wp)) (push s pos) (push s neg))))
      (let ((a (auc pos neg)))
        (when a (incf n (length pos))
                (incf sum (* (length pos) a)))))))

(defun mae (want got)
  (/ (loop :for w :in want :for g :in got :sum (abs (- w g)))
     (max 1 (length want))))

(defun regscore (tb train test y)
  "Forest MAE on test, and the MAE of guessing the train mean"
  (let* ((trees (forest tb train y :mk #'num))
         (want (loop :for r :in test :unless (eql (funcall y r) '?)
                 :collect (funcall y r)))
         (rows (loop :for r :in test :unless (eql (funcall y r) '?)
                 :collect r))
         (mu (mid (adds (loop :for r :in train
                          :unless (eql (funcall y r) '?)
                          :collect (funcall y r))))))
    (list (mae want (mapcar (lambda (r) (predict trees r)) rows))
          (mae want (mapcar (constantly mu) rows)))))

;;;; folds ----------------------------------------------------------
;;; A dat line is data|scores|secs|test row ids (0-based csv rows), so
;;; every learner meets the same split. One tree, then thirty (arms).
;;; Tbl keeps rows last-first, so csv row x is the (n-1-x)th of them.
(defun ints (s)
  (loop :with j := 0 :while j
    :for k := (position #\Space s :start j)
    :for w := (string-trim " " (subseq s j k))
    :unless (equal w "") :collect (parse-integer w)
    :do (setf j (and k (1+ k)))))

(defun fields (line &aux (bars (loop :for c :across line :for j :from 0
                                 :when (eql c #\|) :collect j)))
  "A dat line's set name, and its test row ids as text"
  (values (subseq line 0 (first bars))
          (string-trim " " (subseq line (1+ (third bars))))))

(defun folds (dat dir fn &aux name tb)
  "fn(set, tb, train, test, ids) for each recorded fold"
  (with-open-file (s dat)
    (loop :for line := (read-line s nil) :while line
      :unless (eql #\# (char line 0))
      :do (mvb (set ids) (fields line)
            (unless (equal set name)
              (setf name set
                    tb (tbl (csv (format nil "~a/~a.csv" dir set)))))
            (let* ((rows (coerce (? tb rows) 'vector))
                   (n (length rows))
                   (held (make-array n :initial-element nil))
                   test train)
              (dolist (x (ints ids)) (setf (aref held (- n 1 x)) t))
              (dotimes (j n)
                (if (aref held j)
                  (push (aref rows j) test)
                  (push (aref rows j) train)))
              (funcall fn set tb (nreverse train) (nreverse test)
                       ids))))))

(defparameter +arms+ '((1 nil) (30 t)))

(defun timed (fn &aux out secs)
  "Run fn once per arm; collect its answers and its cpu seconds"
  (dolist (arm +arms+ (values (nreverse out) (nreverse secs)))
    (setf (my trees) (first arm) (my rf) (second arm))
    (let ((t0 (get-internal-run-time)))
      (push (funcall fn) out)
      (push (/ (- (get-internal-run-time) t0)
               (float internal-time-units-per-second))
            secs))))

;;;; actions --------------------------------------------------------
(defun replay (dat)
  (format t "#1:q16 n30 ~%")
  (folds dat (root "classify")
    (lambda (set tb train test ids)
      (let ((kl (? tb cols klass)))
        (mvb (out secs)
            (timed (lambda ()
                     (aucs (votes (forest tb train
                                          (lambda (r) (bin r kl)))
                                  test (lambda (r) (bin r kl))))))
          (format t "~a|~,3f ~,3f |~,3f ~,3f |~a ~%" set
                  (float (first out)) (float (second out))
                  (first secs) (second secs) ids)
          (force-output))))))

(defun regreplay (dat)
  (format t "#1:reg n30:reg mean ~%")
  (folds dat (root "regression")
    (lambda (set tb train test ids)
      (let ((g (first (? tb cols y))))
        (mvb (out secs)
            (timed (lambda () (regscore tb train test
                                        (lambda (r) (cell r g)))))
          (format t "~a|~,4g ~,4g ~,4g |~,3f ~,3f |~a ~%" set
                  (float (first (first out))) (float (first (second out)))
                  (float (second (first out)))
                  (first secs) (second secs) ids)
          (force-output))))))

(let ((args (cdr sb-ext:*posix-argv*)))
  (loop :for (flag val) :on args
    :do (cond ((equal flag "--replay")    (replay val))
              ((equal flag "--regreplay") (regreplay val)))))
