/-
  PrsSoundness.lean — Pure Lean 4.36.0 formalization of Perturbation Response
  Scanning (PRS / Linear Response Theory) and Rigid-Residue All-Atom Mode
  Lifting invariants (zero Mathlib, zero sorry, zero custom axioms).

  Proved properties (over Int, hence exact over any ordered commutative ring):
  1. Low-rank LRT covariance matrix `C = sum_m w_m (u_m ⊗ u_m)` (with `w_m >= 0`,
     modeling `1 / lambda_m > 0`) is symmetric and positive semidefinite
     (`f^T C g = g^T C f` and `0 <= f^T C f`).
  2. 3x3 cross-covariance blocks satisfy `C_ji = C_ij^T`, diagonal blocks are
     symmetric, and `tr(C_ii) = MSF_i >= 0` (mechanical compliance = local MSF).
  3. Isotropic unit-force squared response `tr(C_ij^T C_ij) = ||C_ij||_F^2`
     (hence `R_ij = sqrt(tr(C_ij^T C_ij) / 3)`) is symmetric (`R_ij = R_ji`)
     and non-negative (`R_ij >= 0`).
  4. Site-pair allosteric coupling (`coupleSum(A, B)` and `coupleMax(A, B)`)
     is symmetric (`couple(A, B) = couple(B, A)`) and non-negative (`>= 0`);
     raw effectiveness equals raw sensitivity for symmetric kernels.
  5. Rigid-residue all-atom mode lifting preserves every intra-residue pairwise
     squared distance identically (`||x'_i - x'_j||^2 = ||x_i - x_j||^2`) under
     both pure rigid translation and rigid translation + proper orthogonal
     rotation (`Q^T Q = I`), while mapping the C-alpha anchor identically to
     `ca + du_ca`.
-/

namespace PrsSoundness

/-- 3D vector over integers (algebraic identities hold in any commutative ring). -/
structure Vec3 where
  x : Int
  y : Int
  z : Int
  deriving Repr, DecidableEq

namespace Vec3

def zero : Vec3 := ⟨0, 0, 0⟩

def add (a b : Vec3) : Vec3 :=
  ⟨a.x + b.x, a.y + b.y, a.z + b.z⟩

def sub (a b : Vec3) : Vec3 :=
  ⟨a.x - b.x, a.y - b.y, a.z - b.z⟩

def dot (a b : Vec3) : Int :=
  a.x * b.x + a.y * b.y + a.z * b.z

def normSq (a : Vec3) : Int :=
  dot a a

def distSq (a b : Vec3) : Int :=
  normSq (sub a b)

theorem sq_nonneg (a : Int) : 0 ≤ a * a := by
  rcases Int.le_total 0 a with h | h
  · exact Int.mul_nonneg h h
  · exact Int.mul_nonneg_of_nonpos_of_nonpos h h

theorem normSq_nonneg (a : Vec3) : 0 ≤ normSq a := by
  cases a with
  | mk x y z =>
    simp only [normSq, dot]
    have hx := sq_nonneg x
    have hy := sq_nonneg y
    have hz := sq_nonneg z
    omega

theorem distSq_nonneg (a b : Vec3) : 0 ≤ distSq a b :=
  normSq_nonneg (sub a b)

theorem sub_self (a : Vec3) : sub a a = zero := by
  cases a
  simp [sub, zero]

theorem add_zero (a : Vec3) : add a zero = a := by
  cases a
  simp [add, zero]

end Vec3

-- ============================================================================
-- 3x3 Matrices over Int (Exact Ring Arithmetic)
-- ============================================================================

structure Mat3 where
  m00 : Int
  m01 : Int
  m02 : Int
  m10 : Int
  m11 : Int
  m12 : Int
  m20 : Int
  m21 : Int
  m22 : Int
  deriving Repr, DecidableEq

namespace Mat3

def zero : Mat3 := ⟨0, 0, 0, 0, 0, 0, 0, 0, 0⟩

def id : Mat3 := ⟨1, 0, 0, 0, 1, 0, 0, 0, 1⟩

def add (A B : Mat3) : Mat3 :=
  ⟨A.m00 + B.m00, A.m01 + B.m01, A.m02 + B.m02,
   A.m10 + B.m10, A.m11 + B.m11, A.m12 + B.m12,
   A.m20 + B.m20, A.m21 + B.m21, A.m22 + B.m22⟩

def transpose (A : Mat3) : Mat3 :=
  ⟨A.m00, A.m10, A.m20,
   A.m01, A.m11, A.m21,
   A.m02, A.m12, A.m22⟩

def mul (A B : Mat3) : Mat3 :=
  ⟨A.m00 * B.m00 + A.m01 * B.m10 + A.m02 * B.m20,
   A.m00 * B.m01 + A.m01 * B.m11 + A.m02 * B.m21,
   A.m00 * B.m02 + A.m01 * B.m12 + A.m02 * B.m22,
   A.m10 * B.m00 + A.m11 * B.m10 + A.m12 * B.m20,
   A.m10 * B.m01 + A.m11 * B.m11 + A.m12 * B.m21,
   A.m10 * B.m02 + A.m11 * B.m12 + A.m12 * B.m22,
   A.m20 * B.m00 + A.m21 * B.m10 + A.m22 * B.m20,
   A.m20 * B.m01 + A.m21 * B.m11 + A.m22 * B.m21,
   A.m20 * B.m02 + A.m21 * B.m12 + A.m22 * B.m22⟩

def mulVec (A : Mat3) (v : Vec3) : Vec3 :=
  ⟨A.m00 * v.x + A.m01 * v.y + A.m02 * v.z,
   A.m10 * v.x + A.m11 * v.y + A.m12 * v.z,
   A.m20 * v.x + A.m21 * v.y + A.m22 * v.z⟩

def outer (w : Int) (u v : Vec3) : Mat3 :=
  ⟨w * (u.x * v.x), w * (u.x * v.y), w * (u.x * v.z),
   w * (u.y * v.x), w * (u.y * v.y), w * (u.y * v.z),
   w * (u.z * v.x), w * (u.z * v.y), w * (u.z * v.z)⟩

def trace (A : Mat3) : Int :=
  A.m00 + A.m11 + A.m22

def frobSq (A : Mat3) : Int :=
  A.m00 * A.m00 + A.m01 * A.m01 + A.m02 * A.m02 +
  A.m10 * A.m10 + A.m11 * A.m11 + A.m12 * A.m12 +
  A.m20 * A.m20 + A.m21 * A.m21 + A.m22 * A.m22

theorem transpose_zero : transpose zero = zero := rfl

theorem transpose_add (A B : Mat3) :
    transpose (add A B) = add (transpose A) (transpose B) := by
  cases A; cases B
  simp [transpose, add]

theorem outer_transpose (w : Int) (u v : Vec3) :
    transpose (outer w u v) = outer w v u := by
  cases u; cases v
  simp only [transpose, outer]
  congr 1 <;> grind

theorem trace_zero : trace zero = 0 := rfl

theorem trace_add (A B : Mat3) : trace (add A B) = trace A + trace B := by
  cases A; cases B
  simp only [trace, add]
  omega

theorem trace_outer_self (w : Int) (u : Vec3) :
    trace (outer w u u) = w * Vec3.normSq u := by
  cases u
  simp only [trace, outer, Vec3.normSq, Vec3.dot]
  grind

theorem frobSq_eq_trace_transpose_mul (A : Mat3) :
    frobSq A = trace (mul (transpose A) A) := by
  cases A
  simp only [frobSq, trace, mul, transpose]
  grind

theorem frobSq_transpose (A : Mat3) : frobSq (transpose A) = frobSq A := by
  cases A
  simp only [frobSq, transpose]
  grind

theorem frobSq_nonneg (A : Mat3) : 0 ≤ frobSq A := by
  cases A with
  | mk m00 m01 m02 m10 m11 m12 m20 m21 m22 =>
    simp only [frobSq]
    have h00 := Vec3.sq_nonneg m00
    have h01 := Vec3.sq_nonneg m01
    have h02 := Vec3.sq_nonneg m02
    have h10 := Vec3.sq_nonneg m10
    have h11 := Vec3.sq_nonneg m11
    have h12 := Vec3.sq_nonneg m12
    have h20 := Vec3.sq_nonneg m20
    have h21 := Vec3.sq_nonneg m21
    have h22 := Vec3.sq_nonneg m22
    omega

theorem mulVec_zero (A : Mat3) : mulVec A Vec3.zero = Vec3.zero := by
  cases A
  simp [mulVec, Vec3.zero]

theorem mulVec_sub (A : Mat3) (u v : Vec3) :
    Vec3.sub (mulVec A u) (mulVec A v) = mulVec A (Vec3.sub u v) := by
  cases A; cases u; cases v
  simp only [mulVec, Vec3.sub]
  congr 1 <;> grind

/-- Orthogonality predicate `Q^T Q = I` in matrix form. -/
def IsOrthogonalMatrix (Q : Mat3) : Prop :=
  mul (transpose Q) Q = id

/-- Any orthogonal matrix (`Q^T Q = I`) preserves Euclidean inner products identically. -/
theorem orthogonal_preserves_dot {Q : Mat3} (hQ : IsOrthogonalMatrix Q) (u v : Vec3) :
    Vec3.dot (mulVec Q u) (mulVec Q v) = Vec3.dot u v := by
  cases Q with
  | mk q00 q01 q02 q10 q11 q12 q20 q21 q22 =>
    cases u with
    | mk ux uy uz =>
      cases v with
      | mk vx vy vz =>
        unfold IsOrthogonalMatrix mul transpose id at hQ
        injection hQ with h00 h01 h02 h10 h11 h12 h20 h21 h22
        simp only [Vec3.dot, mulVec]
        have lhs_expand :
            (q00 * ux + q01 * uy + q02 * uz) * (q00 * vx + q01 * vy + q02 * vz) +
            (q10 * ux + q11 * uy + q12 * uz) * (q10 * vx + q11 * vy + q12 * vz) +
            (q20 * ux + q21 * uy + q22 * uz) * (q20 * vx + q21 * vy + q22 * vz) =
            (q00 * q00 + q10 * q10 + q20 * q20) * (ux * vx) +
            (q00 * q01 + q10 * q11 + q20 * q21) * (ux * vy) +
            (q00 * q02 + q10 * q12 + q20 * q22) * (ux * vz) +
            (q01 * q00 + q11 * q10 + q21 * q20) * (uy * vx) +
            (q01 * q01 + q11 * q11 + q21 * q21) * (uy * vy) +
            (q01 * q02 + q11 * q12 + q21 * q22) * (uy * vz) +
            (q02 * q00 + q12 * q10 + q22 * q20) * (uz * vx) +
            (q02 * q01 + q12 * q11 + q22 * q21) * (uz * vy) +
            (q02 * q02 + q12 * q12 + q22 * q22) * (uz * vz) := by
          grind
        rw [lhs_expand, h00, h01, h02, h10, h11, h12, h20, h21, h22]
        grind

theorem orthogonal_preserves_normSq {Q : Mat3} (hQ : IsOrthogonalMatrix Q) (u : Vec3) :
    Vec3.normSq (mulVec Q u) = Vec3.normSq u :=
  orthogonal_preserves_dot hQ u u

end Mat3

-- ============================================================================
-- 1. Low-Rank LRT Covariance `C = sum_m w_m (u_m ⊗ u_m)`: Symmetry & PSD
-- ============================================================================

/-- A single normal mode with non-negative inverse-eigenvalue weight `w_m`
    (representing `1 / lambda_m > 0`) and 3D displacement field `u_m`. -/
structure Mode where
  weight : Int
  vec : Nat → Vec3

/-- Non-negativity of all inverse-eigenvalue weights (`1 / lambda_m >= 0`). -/
def AllNonnegWeights : List Mode → Prop
  | [] => True
  | m :: rest => 0 ≤ m.weight ∧ AllNonnegWeights rest

/-- Euclidean inner product `<u, f> = sum_{i in nodes} u_i · f_i`. -/
def fieldDot : List Nat → (Nat → Vec3) → (Nat → Vec3) → Int
  | [], _, _ => 0
  | i :: rest, u, f => Vec3.dot (u i) (f i) + fieldDot rest u f

/-- Full low-rank LRT covariance bilinear form
    `f^T C g = sum_m w_m * <u_m, f> * <u_m, g>`. -/
def covBilinear (nodes : List Nat) : List Mode → (Nat → Vec3) → (Nat → Vec3) → Int
  | [], _, _ => 0
  | m :: rest, f, g =>
      m.weight * fieldDot nodes m.vec f * fieldDot nodes m.vec g +
      covBilinear nodes rest f g

/-- Symmetry of the LRT covariance matrix `C`: `f^T C g = g^T C f`. -/
theorem covBilinear_symm (nodes : List Nat) (modes : List Mode) (f g : Nat → Vec3) :
    covBilinear nodes modes f g = covBilinear nodes modes g f := by
  induction modes with
  | nil => rfl
  | cons m rest ih =>
    simp only [covBilinear]
    rw [ih]
    grind

/-- Positive semidefiniteness of the LRT covariance matrix `C`: `0 <= f^T C f`. -/
theorem covBilinear_psd (nodes : List Nat) (modes : List Mode)
    (hpos : AllNonnegWeights modes) (f : Nat → Vec3) :
    0 ≤ covBilinear nodes modes f f := by
  induction modes with
  | nil => simp [covBilinear]
  | cons m rest ih =>
    simp only [covBilinear]
    have hterm : 0 ≤ m.weight * fieldDot nodes m.vec f * fieldDot nodes m.vec f := by
      have heq : m.weight * fieldDot nodes m.vec f * fieldDot nodes m.vec f =
          m.weight * (fieldDot nodes m.vec f * fieldDot nodes m.vec f) := by grind
      rw [heq]
      exact Int.mul_nonneg hpos.1 (Vec3.sq_nonneg _)
    have hrest := ih hpos.2
    omega

-- ============================================================================
-- 2. 3x3 Cross-Covariance Blocks, Mechanical Compliance = MSF, and Response R_ij
-- ============================================================================

/-- Exact `3x3` cross-covariance block `C_ij = sum_m w_m * (u_{m,i} ⊗ u_{m,j})`. -/
def covBlock : List Mode → Nat → Nat → Mat3
  | [], _, _ => Mat3.zero
  | m :: rest, i, j => Mat3.add (Mat3.outer m.weight (m.vec i) (m.vec j)) (covBlock rest i j)

/-- Mean-square fluctuation (local MSF) of residue `i`: `sum_m w_m * ||u_{m,i}||^2`. -/
def msf : List Mode → Nat → Int
  | [], _ => 0
  | m :: rest, i => m.weight * Vec3.normSq (m.vec i) + msf rest i

/-- Cross-covariance transpose symmetry: `C_ji = C_ij^T`. -/
theorem covBlock_transpose (modes : List Mode) (i j : Nat) :
    covBlock modes j i = Mat3.transpose (covBlock modes i j) := by
  induction modes with
  | nil => rfl
  | cons m rest ih =>
    simp only [covBlock, Mat3.transpose_add, Mat3.outer_transpose, ih]

/-- Diagonal covariance block `C_ii` is symmetric (`C_ii = C_ii^T`). -/
theorem covBlock_diag_symm (modes : List Mode) (i : Nat) :
    covBlock modes i i = Mat3.transpose (covBlock modes i i) :=
  covBlock_transpose modes i i

/-- Mechanical compliance `tr(C_ii)` equals local MSF `sum_m w_m ||u_{m,i}||^2` identically. -/
theorem compliance_eq_msf (modes : List Mode) (i : Nat) :
    Mat3.trace (covBlock modes i i) = msf modes i := by
  induction modes with
  | nil => rfl
  | cons m rest ih =>
    simp only [covBlock, msf, Mat3.trace_add, Mat3.trace_outer_self, ih]

/-- Mechanical compliance / local MSF is non-negative (`tr(C_ii) >= 0`). -/
theorem compliance_nonneg (modes : List Mode) (hpos : AllNonnegWeights modes) (i : Nat) :
    0 ≤ Mat3.trace (covBlock modes i i) := by
  rw [compliance_eq_msf]
  induction modes with
  | nil => simp [msf]
  | cons m rest ih =>
    simp only [msf]
    have hterm : 0 ≤ m.weight * Vec3.normSq (m.vec i) :=
      Int.mul_nonneg hpos.1 (Vec3.normSq_nonneg _)
    have hrest := ih hpos.2
    omega

/-- Unnormalized isotropic unit-force squared response `3 * R_ij^2 = tr(C_ij^T C_ij)`.
    Because `sqrt(x / 3)` is strictly monotone and maps `x >= 0` to `>= 0`,
    symmetry and non-negativity of `respSq` imply `R_ij = R_ji >= 0`. -/
def respSq (modes : List Mode) (i j : Nat) : Int :=
  Mat3.trace (Mat3.mul (Mat3.transpose (covBlock modes i j)) (covBlock modes i j))

theorem respSq_eq_frobSq (modes : List Mode) (i j : Nat) :
    respSq modes i j = Mat3.frobSq (covBlock modes i j) :=
  (Mat3.frobSq_eq_trace_transpose_mul (covBlock modes i j)).symm

/-- Exact symmetry of isotropic unit-force PRS response (`R_ij = R_ji`). -/
theorem respSq_symm (modes : List Mode) (i j : Nat) :
    respSq modes i j = respSq modes j i := by
  rw [respSq_eq_frobSq, respSq_eq_frobSq, covBlock_transpose, Mat3.frobSq_transpose]

/-- Exact non-negativity of isotropic unit-force PRS response (`R_ij >= 0`). -/
theorem respSq_nonneg (modes : List Mode) (i j : Nat) :
    0 ≤ respSq modes i j := by
  rw [respSq_eq_frobSq]
  exact Mat3.frobSq_nonneg _

-- ============================================================================
-- 3. Site-Pair Allosteric Coupling Symmetry & Non-Negativity
-- ============================================================================

/-- Sum of pair responses `sum_{j in B} R(i, j)` for a fixed residue `i`. -/
def rowSum (R : Nat → Nat → Int) (i : Nat) : List Nat → Int
  | [] => 0
  | j :: rest => R i j + rowSum R i rest

/-- Sum of pair responses `sum_{i in A} R(i, j)` for a fixed residue `j`. -/
def colSum (R : Nat → Nat → Int) (j : Nat) : List Nat → Int
  | [] => 0
  | i :: rest => R i j + colSum R j rest

/-- Double sum `sum_{i in A} sum_{j in B} R(i, j)` (numerator of mean site-pair coupling). -/
def sitePairSum (R : Nat → Nat → Int) : List Nat → List Nat → Int
  | [], _ => 0
  | i :: rest, siteB => rowSum R i siteB + sitePairSum R rest siteB

/-- For any symmetric response matrix `R(i, j) = R(j, i)`, raw effectiveness
    sum (`rowSum`) equals raw sensitivity sum (`colSum`). -/
theorem rowSum_eq_colSum_of_symm (R : Nat → Nat → Int)
    (hsymm : ∀ i j, R i j = R j i) (i : Nat) (nodes : List Nat) :
    rowSum R i nodes = colSum R i nodes := by
  induction nodes with
  | nil => rfl
  | cons j rest ih =>
    simp only [rowSum, colSum, hsymm i j, ih]

private theorem sitePairSum_nil_right (R : Nat → Nat → Int) (siteA : List Nat) :
    sitePairSum R siteA [] = 0 := by
  induction siteA with
  | nil => rfl
  | cons _ rest ih => simp [sitePairSum, rowSum, ih]

private theorem sitePairSum_cons_right (R : Nat → Nat → Int)
    (siteA : List Nat) (b : Nat) (siteB : List Nat) :
    sitePairSum R siteA (b :: siteB) = colSum R b siteA + sitePairSum R siteA siteB := by
  induction siteA with
  | nil => simp [sitePairSum, colSum]
  | cons a rest ih =>
    simp only [sitePairSum, rowSum, colSum, ih]
    omega

/-- Exact symmetry of site-pair allosteric coupling sum: `coupleSum(A, B) = coupleSum(B, A)`
    (and since `|A| * |B| = |B| * |A|`, mean coupling `couple(A, B) = couple(B, A)`). -/
theorem sitePairSum_symm (R : Nat → Nat → Int)
    (hsymm : ∀ i j, R i j = R j i) (siteA siteB : List Nat) :
    sitePairSum R siteA siteB = sitePairSum R siteB siteA := by
  induction siteA with
  | nil =>
    simp [sitePairSum, sitePairSum_nil_right]
  | cons a rest ih =>
    rw [sitePairSum, sitePairSum_cons_right, rowSum_eq_colSum_of_symm R hsymm a siteB, ih]

private theorem rowSum_nonneg (R : Nat → Nat → Int)
    (hnonneg : ∀ i j, 0 ≤ R i j) (i : Nat) (siteB : List Nat) :
    0 ≤ rowSum R i siteB := by
  induction siteB with
  | nil => simp [rowSum]
  | cons j rest ih =>
    simp only [rowSum]
    have h := hnonneg i j
    omega

/-- Non-negativity of site-pair allosteric coupling: `0 <= coupleSum(A, B)`. -/
theorem sitePairSum_nonneg (R : Nat → Nat → Int)
    (hnonneg : ∀ i j, 0 ≤ R i j) (siteA siteB : List Nat) :
    0 ≤ sitePairSum R siteA siteB := by
  induction siteA with
  | nil => simp [sitePairSum]
  | cons a rest ih =>
    simp only [sitePairSum]
    have hr := rowSum_nonneg R hnonneg a siteB
    omega

/-- Specialized to exact LRT squared response `respSq`: symmetric and non-negative. -/
theorem sitePairCoupling_prs_symm_and_nonneg (modes : List Mode) (siteA siteB : List Nat) :
    sitePairSum (respSq modes) siteA siteB = sitePairSum (respSq modes) siteB siteA ∧
    0 ≤ sitePairSum (respSq modes) siteA siteB :=
  ⟨sitePairSum_symm _ (respSq_symm modes) siteA siteB,
   sitePairSum_nonneg _ (respSq_nonneg modes) siteA siteB⟩

/-- Maximum pair response over a row (`max_{j in B} R(i, j)` with non-negative floor `0`). -/
def rowMax (R : Nat → Nat → Int) (i : Nat) : List Nat → Int
  | [] => 0
  | j :: rest => max (R i j) (rowMax R i rest)

def colMax (R : Nat → Nat → Int) (j : Nat) : List Nat → Int
  | [] => 0
  | i :: rest => max (R i j) (colMax R j rest)

/-- Maximum allosteric coupling `max_{i in A, j in B} R(i, j)` (floor `0`). -/
def sitePairMax (R : Nat → Nat → Int) : List Nat → List Nat → Int
  | [], _ => 0
  | i :: rest, siteB => max (rowMax R i siteB) (sitePairMax R rest siteB)

private theorem rowMax_eq_colMax_of_symm (R : Nat → Nat → Int)
    (hsymm : ∀ i j, R i j = R j i) (i : Nat) (nodes : List Nat) :
    rowMax R i nodes = colMax R i nodes := by
  induction nodes with
  | nil => rfl
  | cons j rest ih => simp [rowMax, colMax, hsymm i j, ih]

private theorem sitePairMax_nil_right (R : Nat → Nat → Int) (siteA : List Nat) :
    sitePairMax R siteA [] = 0 := by
  induction siteA with
  | nil => rfl
  | cons _ rest ih => simp [sitePairMax, rowMax, ih]

private theorem int_max_comm (a b : Int) : max a b = max b a := by omega
private theorem int_max_assoc (a b c : Int) : max (max a b) c = max a (max b c) := by omega
private theorem int_max_left_comm (a b c : Int) : max a (max b c) = max b (max a c) := by omega

private theorem sitePairMax_cons_right (R : Nat → Nat → Int)
    (siteA : List Nat) (b : Nat) (siteB : List Nat) :
    sitePairMax R siteA (b :: siteB) = max (colMax R b siteA) (sitePairMax R siteA siteB) := by
  induction siteA with
  | nil => simp [sitePairMax, colMax]
  | cons a rest ih =>
    simp only [sitePairMax, rowMax, colMax, ih]
    omega

/-- Symmetry of max site-pair allosteric coupling: `coupleMax(A, B) = coupleMax(B, A)`. -/
theorem sitePairMax_symm (R : Nat → Nat → Int)
    (hsymm : ∀ i j, R i j = R j i) (siteA siteB : List Nat) :
    sitePairMax R siteA siteB = sitePairMax R siteB siteA := by
  induction siteA with
  | nil => simp [sitePairMax, sitePairMax_nil_right]
  | cons a rest ih =>
    rw [sitePairMax, sitePairMax_cons_right, rowMax_eq_colMax_of_symm R hsymm a siteB, ih]

-- ============================================================================
-- 4. Rigid-Residue All-Atom Mode Lifting: Exact Distance Preservation
-- ============================================================================

/-- Pure rigid-residue translation lifting: `x' = x + du_ca`. -/
def liftTranslate (du : Vec3) (x : Vec3) : Vec3 :=
  Vec3.add x du

/-- Rigid-residue translation preserves every intra-residue squared distance identically. -/
theorem liftTranslate_preserves_distSq (du x_i x_j : Vec3) :
    Vec3.distSq (liftTranslate du x_i) (liftTranslate du x_j) = Vec3.distSq x_i x_j := by
  cases du; cases x_i; cases x_j
  simp only [liftTranslate, Vec3.distSq, Vec3.normSq, Vec3.dot, Vec3.add, Vec3.sub]
  grind

/-- Rigid-residue translation + proper rotation around C-alpha anchor `ca`:
    `x' = ca_new + Q * (x - ca)`. -/
def liftRigid (ca ca_new : Vec3) (Q : Mat3) (x : Vec3) : Vec3 :=
  Vec3.add ca_new (Mat3.mulVec Q (Vec3.sub x ca))

/-- The C-alpha anchor atom maps identically to `ca_new = ca + du_ca`. -/
theorem liftRigid_anchor_exact (ca ca_new : Vec3) (Q : Mat3) :
    liftRigid ca ca_new Q ca = ca_new := by
  simp [liftRigid, Vec3.sub_self, Mat3.mulVec_zero, Vec3.add_zero]

private theorem sub_add_cancel_left (c a b : Vec3) :
    Vec3.sub (Vec3.add c a) (Vec3.add c b) = Vec3.sub a b := by
  cases c; cases a; cases b
  simp only [Vec3.add, Vec3.sub]
  congr 1 <;> grind

private theorem sub_sub_cancel_right (a b c : Vec3) :
    Vec3.sub (Vec3.sub a c) (Vec3.sub b c) = Vec3.sub a b := by
  cases a; cases b; cases c
  simp only [Vec3.sub]
  congr 1 <;> grind

/-- Exact intra-residue distance preservation under rigid-residue translation +
    orthogonal rotation lifting: for any orthogonal matrix `Q` (`Q^T Q = I`)
    and any two heavy atoms `x_i, x_j` in the same residue,
    `||x'_i - x'_j||^2 = ||x_i - x_j||^2` identically! -/
theorem liftRigid_preserves_distSq (ca ca_new : Vec3) {Q : Mat3}
    (hQ : Mat3.IsOrthogonalMatrix Q) (x_i x_j : Vec3) :
    Vec3.distSq (liftRigid ca ca_new Q x_i) (liftRigid ca ca_new Q x_j) =
    Vec3.distSq x_i x_j := by
  unfold Vec3.distSq liftRigid
  rw [sub_add_cancel_left, Mat3.mulVec_sub, sub_sub_cancel_right]
  exact Mat3.orthogonal_preserves_normSq hQ (Vec3.sub x_i x_j)

end PrsSoundness
