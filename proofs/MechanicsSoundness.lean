/-
  MechanicsSoundness.lean — Pure Lean 4.36.0 formalization of analytical
  elastic-network mechanics primitives in `znma` (`src/mechanics.zig`):
  zero Mathlib, zero sorry, zero custom axioms.

  Proved properties (exact ordered rational field `Frac`, hence valid in `ℝ`):
  1. Directed LRT Cavity Inflation (`directedLrtInflation`):
     - Elastic opening compliance `chi_open = sum_m (u_m · a)^2 / lambda_m >= 0`.
     - Exact weighted Cauchy-Schwarz inequality `(a · dx)^2 <= (dx^T H dx) * chi_open`.
     - Variational minimum-energy bound:
       `0.5 * (dx^T H dx) >= (a · dx)^2 / (2 * chi_open)` for all displacements `dx`
       whenever `chi_open > 0`.
     - Exact attainment of the lower bound at the LRT optimal displacement
       `dx*_m = (target_dr / chi_open) * (a_m / lambda_m)`:
       `a · dx* = target_dr` and `0.5 * ((dx*)^T H dx*) = target_dr^2 / (2 * chi_open)`.
     - Shell localization ratio bound: `0 <= ||dx*_shell||^2 <= ||dx*||^2`.
  2. Binding Leverage & Leverage Coupling (`bindingLeverage`, `leverageCoupling`):
     - Non-negativity of per-mode and total binding leverage for both unit
       (`w_m = 1`) and thermal (`w_m = 1 / lambda_m`) mode weights.
     - Exact symmetry (`LC(a, b) = LC(b, a)`) and `[0, 1]` bound
       (`0 <= a · b` and `(a · b)^2 <= ||a||^2 * ||b||^2`) for non-negative
       mode leverage profiles `a, b`.
  3. Fast-DPA First-Order Perturbation Entropy (`fastDpaEntropy`):
     - Non-negativity of first-order eigenvalue shifts
       `dlam_m = sum_{(i,j)} delta_k * (r_hat_ij · (u_{m,i} - u_{m,j}))^2 >= 0`
       for `delta_k >= 0`, hence `dlam_m / lambda_m >= 0`.
     - Non-negativity of perturbation entropy `0.5 * sum_m log1p(dlam_m / lambda_m) >= 0`
       for any `log1p` satisfying `∀ x, 0 <= x -> 0 <= log1p x` (in particular
       `ln(1 + x)` on `[0, ∞)`).
  4. Analytical Sacquin-Mora Mechanical Force Constants (`residueForceConstants`):
     - Non-negativity of harmonic mean-distance variance
       `var_d(i) = sum_m (u_m · g^(i))^2 / lambda_m >= 0`.
     - Strict positivity `var_d(i) > 0` and `k_i = 1 / var_d(i) > 0` whenever at
       least one mode has non-zero projection `u_m · g^(i) != 0`.
-/

namespace MechanicsSoundness

-- ============================================================================
-- Exact Ordered Rational Arithmetic (`Frac`, zero Mathlib)
-- ============================================================================

/-- Exact rational fraction `num / den` with strictly positive denominator `0 < den`. -/
structure Frac where
  num : Int
  den : Int
  den_pos : 0 < den
  deriving Repr

namespace Frac

def zero : Frac := ⟨0, 1, by omega⟩
def one : Frac := ⟨1, 1, by omega⟩
def two : Frac := ⟨2, 1, by omega⟩
def half : Frac := ⟨1, 2, by omega⟩
def ofInt (n : Int) : Frac := ⟨n, 1, by omega⟩

def add (a b : Frac) : Frac :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

def sub (a b : Frac) : Frac :=
  ⟨a.num * b.den - b.num * a.den, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

def mul (a b : Frac) : Frac :=
  ⟨a.num * b.num, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

def sq (a : Frac) : Frac := mul a a

def invPos (a : Frac) (ha : 0 < a.num) : Frac :=
  ⟨a.den, a.num, ha⟩

def divPos (a b : Frac) (hb : 0 < b.num) : Frac :=
  ⟨a.num * b.den, a.den * b.num, Int.mul_pos a.den_pos hb⟩

/-- Rational equality `a == b` (`a.num * b.den = b.num * a.den`). -/
def Eqv (a b : Frac) : Prop := a.num * b.den = b.num * a.den

/-- Rational order `a <= b` (`a.num * b.den <= b.num * a.den`). -/
def Le (a b : Frac) : Prop := a.num * b.den ≤ b.num * a.den

/-- Rational strict order `a < b` (`a.num * b.den < b.num * a.den`). -/
def Lt (a b : Frac) : Prop := a.num * b.den < b.num * a.den

/-- Non-negativity `0 <= a` (equivalently `0 <= a.num`). -/
def Nonneg (a : Frac) : Prop := 0 ≤ a.num

/-- Strict positivity `0 < a` (equivalently `0 < a.num`). -/
def Pos (a : Frac) : Prop := 0 < a.num

theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  rcases Int.le_total 0 x with h | h
  · exact Int.mul_nonneg h h
  · exact Int.mul_nonneg_of_nonpos_of_nonpos h h

theorem int_sq_pos_of_ne_zero {x : Int} (hx : x ≠ 0) : 0 < x * x := by
  rcases Int.lt_or_gt_of_ne hx with hneg | hpos
  · exact Int.mul_pos_of_neg_of_neg hneg hneg
  · exact Int.mul_pos hpos hpos

theorem eqv_refl (a : Frac) : Eqv a a := rfl

theorem eqv_symm {a b : Frac} (h : Eqv a b) : Eqv b a := h.symm

theorem nonneg_iff_le_zero (a : Frac) : Nonneg a ↔ Le zero a := by
  simp only [Nonneg, Le, zero]
  omega

theorem pos_iff_lt_zero (a : Frac) : Pos a ↔ Lt zero a := by
  simp only [Pos, Lt, zero]
  omega

theorem nonneg_of_pos {a : Frac} (h : Pos a) : Nonneg a := by
  unfold Pos at h
  unfold Nonneg
  omega

theorem zero_nonneg : Nonneg zero := by
  simp [Nonneg, zero]

theorem one_pos : Pos one := by
  simp [Pos, one]

theorem sq_nonneg (a : Frac) : Nonneg (sq a) := by
  simp only [Nonneg, sq, mul]
  exact int_sq_nonneg a.num

theorem sq_pos_of_ne_zero {a : Frac} (h : a.num ≠ 0) : Pos (sq a) := by
  simp only [Pos, sq, mul]
  exact int_sq_pos_of_ne_zero h

theorem add_nonneg {a b : Frac} (ha : Nonneg a) (hb : Nonneg b) : Nonneg (add a b) := by
  simp only [Nonneg, add] at *
  have h1 : 0 ≤ a.num * b.den := Int.mul_nonneg ha (by have := b.den_pos; omega)
  have h2 : 0 ≤ b.num * a.den := Int.mul_nonneg hb (by have := a.den_pos; omega)
  omega

theorem add_pos_left {a b : Frac} (ha : Pos a) (hb : Nonneg b) : Pos (add a b) := by
  simp only [Pos, Nonneg, add] at *
  have h1 : 0 < a.num * b.den := Int.mul_pos ha b.den_pos
  have h2 : 0 ≤ b.num * a.den := Int.mul_nonneg hb (by have := a.den_pos; omega)
  omega

theorem add_pos_right {a b : Frac} (ha : Nonneg a) (hb : Pos b) : Pos (add a b) := by
  simp only [Pos, Nonneg, add] at *
  have h1 : 0 ≤ a.num * b.den := Int.mul_nonneg ha (by have := b.den_pos; omega)
  have h2 : 0 < b.num * a.den := Int.mul_pos hb a.den_pos
  omega

theorem mul_nonneg {a b : Frac} (ha : Nonneg a) (hb : Nonneg b) : Nonneg (mul a b) := by
  simp only [Nonneg, mul] at *
  exact Int.mul_nonneg ha hb

theorem mul_pos {a b : Frac} (ha : Pos a) (hb : Pos b) : Pos (mul a b) := by
  simp only [Pos, mul] at *
  exact Int.mul_pos ha hb

theorem invPos_pos {a : Frac} (ha : Pos a) : Pos (invPos a ha) := by
  simp only [Pos, invPos]
  exact a.den_pos

theorem divPos_nonneg {a b : Frac} (ha : Nonneg a) (hb : Pos b) : Nonneg (divPos a b hb) := by
  simp only [Nonneg, divPos] at *
  exact Int.mul_nonneg ha (by have := b.den_pos; omega)

theorem divPos_pos {a b : Frac} (ha : Pos a) (hb : Pos b) : Pos (divPos a b hb) := by
  simp only [Pos, divPos] at *
  exact Int.mul_pos ha b.den_pos

theorem mul_comm_eqv (a b : Frac) : Eqv (mul a b) (mul b a) := by
  simp only [Eqv, mul]
  grind

theorem le_of_mul_pos_le {c x y : Int} (hc : 0 < c) (h : c * x ≤ c * y) : x ≤ y := by
  rcases Int.le_total x y with hxy | hyx
  · exact hxy
  · by_cases heq : x = y
    · omega
    · have hgt : y < x := by omega
      have hprod : c * y < c * x := Int.mul_lt_mul_of_pos_left hgt hc
      omega

theorem le_divPos_of_mul_le {a b c : Frac} (hb : Pos b) (h : Le a (mul c b)) :
    Le (divPos a b hb) c := by
  unfold Le divPos mul at *
  have hmul : b.den * (a.num * b.den * c.den) ≤ b.den * (c.num * (a.den * b.num)) := by
    have h1 : (a.num * (c.den * b.den)) * b.den ≤ (c.num * b.num * a.den) * b.den :=
      Int.mul_le_mul_of_nonneg_right h (by have := b.den_pos; omega)
    have lhs_eq : b.den * (a.num * b.den * c.den) = (a.num * (c.den * b.den)) * b.den := by grind
    have rhs_eq : b.den * (c.num * (a.den * b.num)) = (c.num * b.num * a.den) * b.den := by grind
    omega
  exact le_of_mul_pos_le b.den_pos hmul

end Frac

-- ============================================================================
-- 3D Vectors over `Frac`
-- ============================================================================

structure Vec3 where
  x : Frac
  y : Frac
  z : Frac
  deriving Repr

namespace Vec3

def sub (a b : Vec3) : Vec3 :=
  ⟨Frac.sub a.x b.x, Frac.sub a.y b.y, Frac.sub a.z b.z⟩

def dot (a b : Vec3) : Frac :=
  Frac.add (Frac.add (Frac.mul a.x b.x) (Frac.mul a.y b.y)) (Frac.mul a.z b.z)

def normSq (a : Vec3) : Frac := dot a a

theorem normSq_nonneg (a : Vec3) : Frac.Nonneg (normSq a) := by
  unfold normSq dot
  exact Frac.add_nonneg
    (Frac.add_nonneg (Frac.sq_nonneg a.x) (Frac.sq_nonneg a.y))
    (Frac.sq_nonneg a.z)

end Vec3

-- ============================================================================
-- 1. Directed LRT Cavity Inflation: chi_open >= 0 & Variational Lower Bound
-- ============================================================================

/-- Modal coordinates for a single non-trivial normal mode `m`:
    eigenvalue `lam > 0`, radial opening projection `a_proj = u_m · a`,
    and displacement coordinate `dx_proj = u_m · dx`. -/
structure ModeTerm where
  lam : Frac
  lam_pos : Frac.Pos lam
  a_proj : Frac
  dx_proj : Frac

/-- Elastic opening compliance `chi_open = sum_m (u_m · a)^2 / lambda_m`. -/
def chiOpen : List ModeTerm → Frac
  | [] => Frac.zero
  | m :: rest => Frac.add (Frac.divPos (Frac.sq m.a_proj) m.lam m.lam_pos) (chiOpen rest)

/-- Quadratic elastic form `dx^T H dx = sum_m lambda_m * (u_m · dx)^2`. -/
def elasticQuad : List ModeTerm → Frac
  | [] => Frac.zero
  | m :: rest => Frac.add (Frac.mul m.lam (Frac.sq m.dx_proj)) (elasticQuad rest)

/-- Harmonic elastic energy `0.5 * dx^T H dx`. -/
def elasticEnergy (modes : List ModeTerm) : Frac :=
  Frac.mul Frac.half (elasticQuad modes)

/-- Radial opening inner product `a · dx = sum_m (u_m · a) * (u_m · dx)`. -/
def openingDot : List ModeTerm → Frac
  | [] => Frac.zero
  | m :: rest => Frac.add (Frac.mul m.a_proj m.dx_proj) (openingDot rest)

/-- Theorem 1a: Elastic opening compliance is always non-negative (`chi_open >= 0`). -/
theorem chiOpen_nonneg (modes : List ModeTerm) : Frac.Nonneg (chiOpen modes) := by
  induction modes with
  | nil => exact Frac.zero_nonneg
  | cons m rest ih =>
    simp only [chiOpen]
    exact Frac.add_nonneg (Frac.divPos_nonneg (Frac.sq_nonneg m.a_proj) m.lam_pos) ih

/-- Harmonic elastic quadratic form is always non-negative (`dx^T H dx >= 0`). -/
theorem elasticQuad_nonneg (modes : List ModeTerm) : Frac.Nonneg (elasticQuad modes) := by
  induction modes with
  | nil => exact Frac.zero_nonneg
  | cons m rest ih =>
    simp only [elasticQuad]
    exact Frac.add_nonneg
      (Frac.mul_nonneg (Frac.nonneg_of_pos m.lam_pos) (Frac.sq_nonneg m.dx_proj))
      ih

/-- Algebraic helper for the inductive step of weighted Cauchy-Schwarz over `Int`:
    if `0 <= e`, `0 <= x`, `e * x = d^2`, `0 <= E`, `0 <= X`, and `D^2 <= E * X`,
    then `(d + D)^2 <= (e + E) * (x + X)`. -/
private theorem cauchy_step_int {e x d E X D : Int}
    (he : 0 ≤ e) (hx : 0 ≤ x) (hex : e * x = d * d)
    (hE : 0 ≤ E) (hX : 0 ≤ X) (hih : D * D ≤ E * X) :
    (d + D) * (d + D) ≤ (e + E) * (x + X) := by
  by_cases he0 : e = 0
  · subst he0
    have hd0 : d = 0 := by
      have hsq : d * d = 0 := by omega
      by_cases hne : d = 0
      · exact hne
      · have hpos := Frac.int_sq_pos_of_ne_zero hne
        omega
    subst hd0
    have hEx : 0 ≤ E * x := Int.mul_nonneg hE hx
    have hrew : (0 + E) * (x + X) = E * x + E * X := by grind
    have hrew2 : (0 + D) * (0 + D) = D * D := by grind
    omega
  · by_cases hX0 : X = 0
    · subst hX0
      have hD0 : D = 0 := by
        have hsq : D * D ≤ 0 := by omega
        by_cases hne : D = 0
        · exact hne
        · have hpos := Frac.int_sq_pos_of_ne_zero hne
          omega
      subst hD0
      have hEx : 0 ≤ E * x := Int.mul_nonneg hE hx
      have hrew : (e + E) * (x + 0) = e * x + E * x := by grind
      have hrew2 : (d + 0) * (d + 0) = d * d := by grind
      omega
    · have he_pos : 0 < e := by omega
      have hX_pos : 0 < X := by omega
      have heX_pos : 0 < e * X := Int.mul_pos he_pos hX_pos
      have hident :
          (e * X) * ((e + E) * (x + X) - (d + D) * (d + D)) =
          (e * X - d * D) * (e * X - d * D) + (e * X + d * d) * (E * X - D * D) := by
        have h1 : (e * X) * ((e + E) * (x + X) - (d + D) * (d + D)) =
            e * X * (e * x) + e * X * (e * X) + e * X * (E * x) + e * X * (E * X) -
            e * X * (d * d) - 2 * e * X * d * D - e * X * (D * D) := by grind
        rw [h1, hex]
        have h2 : e * X * (E * x) = X * E * (e * x) := by grind
        rw [h2, hex]
        grind
      have ht1 : 0 ≤ (e * X - d * D) * (e * X - d * D) := Frac.int_sq_nonneg _
      have ht2 : 0 ≤ (e * X + d * d) * (E * X - D * D) :=
        Int.mul_nonneg (by have := Frac.int_sq_nonneg d; omega) (by omega)
      have hprod_nonneg : 0 ≤ (e * X) * ((e + E) * (x + X) - (d + D) * (d + D)) := by
        rw [hident]
        omega
      have hdiff_nonneg : 0 ≤ (e + E) * (x + X) - (d + D) * (d + D) := by
        have hzero : (e * X) * 0 ≤ (e * X) * ((e + E) * (x + X) - (d + D) * (d + D)) := by
          simpa using hprod_nonneg
        exact Frac.le_of_mul_pos_le heX_pos hzero
      omega

/-- Exact Cauchy-Schwarz inductive step on `Frac` values. -/
private theorem cauchy_step_frac {e x d E X D : Frac}
    (he : Frac.Nonneg e) (hx : Frac.Nonneg x) (hex : Frac.Eqv (Frac.mul e x) (Frac.sq d))
    (hE : Frac.Nonneg E) (hX : Frac.Nonneg X) (hih : Frac.Le (Frac.sq D) (Frac.mul E X)) :
    Frac.Le (Frac.sq (Frac.add d D)) (Frac.mul (Frac.add e E) (Frac.add x X)) := by
  -- Clear denominators into a common positive scale `S = e.den * x.den * d.den * E.den * X.den * D.den`.
  unfold Frac.Nonneg Frac.Eqv Frac.Le Frac.sq Frac.mul Frac.add at *
  -- Define integer numerators scaled to common positive denominators:
  -- Let P = d.den * D.den > 0, Q1 = e.den * E.den > 0, Q2 = x.den * X.den > 0.
  -- Scale (e, E) by Q1, (x, X) by Q2, (d, D) by P, then normalize cross-terms by `e.den*x.den*E.den*X.den*d.den*D.den`.
  let se := e.num * E.den * d.den * D.den * x.den * X.den
  let sE := E.num * e.den * d.den * D.den * x.den * X.den
  let sx := x.num * X.den * d.den * D.den * e.den * E.den
  let sX := X.num * x.den * d.den * D.den * e.den * E.den
  let sd := d.num * D.den * e.den * E.den * x.den * X.den
  let sD := D.num * d.den * e.den * E.den * x.den * X.den
  have hde : 0 < e.den := e.den_pos
  have hdx : 0 < x.den := x.den_pos
  have hdd : 0 < d.den := d.den_pos
  have hdE : 0 < E.den := E.den_pos
  have hdX : 0 < X.den := X.den_pos
  have hdD : 0 < D.den := D.den_pos
  have hse : 0 ≤ se := by
    dsimp only [se]
    have h1 : 0 < E.den * d.den * D.den * x.den * X.den :=
      Int.mul_pos (Int.mul_pos (Int.mul_pos (Int.mul_pos hdE hdd) hdD) hdx) hdX
    have hmul : e.num * E.den * d.den * D.den * x.den * X.den =
        e.num * (E.den * d.den * D.den * x.den * X.den) := by grind
    rw [hmul]
    exact Int.mul_nonneg he (by omega)
  have hsx : 0 ≤ sx := by
    dsimp only [sx]
    have h1 : 0 < X.den * d.den * D.den * e.den * E.den :=
      Int.mul_pos (Int.mul_pos (Int.mul_pos (Int.mul_pos hdX hdd) hdD) hde) hdE
    have hmul : x.num * X.den * d.den * D.den * e.den * E.den =
        x.num * (X.den * d.den * D.den * e.den * E.den) := by grind
    rw [hmul]
    exact Int.mul_nonneg hx (by omega)
  have hsE : 0 ≤ sE := by
    dsimp only [sE]
    have h1 : 0 < e.den * d.den * D.den * x.den * X.den :=
      Int.mul_pos (Int.mul_pos (Int.mul_pos (Int.mul_pos hde hdd) hdD) hdx) hdX
    have hmul : E.num * e.den * d.den * D.den * x.den * X.den =
        E.num * (e.den * d.den * D.den * x.den * X.den) := by grind
    rw [hmul]
    exact Int.mul_nonneg hE (by omega)
  have hsX : 0 ≤ sX := by
    dsimp only [sX]
    have h1 : 0 < x.den * d.den * D.den * e.den * E.den :=
      Int.mul_pos (Int.mul_pos (Int.mul_pos (Int.mul_pos hdx hdd) hdD) hde) hdE
    have hmul : X.num * x.den * d.den * D.den * e.den * E.den =
        X.num * (x.den * d.den * D.den * e.den * E.den) := by grind
    rw [hmul]
    exact Int.mul_nonneg hX (by omega)
  have hsex : se * sx = sd * sd := by
    dsimp only [se, sx, sd]
    have hmul_eq :
        (e.num * x.num) * (d.den * d.den) * (E.den * E.den * X.den * X.den * D.den * D.den * e.den * x.den) =
        (d.num * d.num) * (e.den * x.den) * (E.den * E.den * X.den * X.den * D.den * D.den * e.den * x.den) := by
      rw [hex]
    grind
  have hsih : sD * sD ≤ sE * sX := by
    dsimp only [sD, sE, sX]
    have hpos_k : 0 < e.den * e.den * x.den * x.den * d.den * d.den * E.den * X.den :=
      Int.mul_pos (Int.mul_pos (Int.mul_pos (Int.mul_pos (Int.mul_pos (Int.mul_pos (Int.mul_pos hde hde) hdx) hdx) hdd) hdd) hdE) hdX
    have hscaled := Int.mul_le_mul_of_nonneg_right hih (by omega : 0 ≤ e.den * e.den * x.den * x.den * d.den * d.den * E.den * X.den)
    have hlhs :
        (D.num * d.den * e.den * E.den * x.den * X.den) * (D.num * d.den * e.den * E.den * x.den * X.den) =
        (D.num * D.num * (E.den * X.den)) * (e.den * e.den * x.den * x.den * d.den * d.den * E.den * X.den) := by grind
    have hrhs :
        (E.num * e.den * d.den * D.den * x.den * X.den) * (X.num * x.den * d.den * D.den * e.den * E.den) =
        (E.num * X.num * (D.den * D.den)) * (e.den * e.den * x.den * x.den * d.den * d.den * E.den * X.den) := by grind
    rw [hlhs, hrhs]
    exact hscaled
  have hmain := cauchy_step_int hse hsx hsex hsE hsX hsih
  have hpos_c : 0 < e.den * E.den * x.den * X.den * d.den * D.den :=
    Int.mul_pos (Int.mul_pos (Int.mul_pos (Int.mul_pos (Int.mul_pos hde hdE) hdx) hdX) hdd) hdD
  have hpos_c2 : 0 < (e.den * E.den * x.den * X.den) * (d.den * D.den) := by
    have heq : (e.den * E.den * x.den * X.den) * (d.den * D.den) =
        e.den * E.den * x.den * X.den * d.den * D.den := by grind
    omega
  have hlhs_main :
      (sd + sD) * (sd + sD) =
      (e.den * E.den * x.den * X.den) *
      (((d.num * D.den + D.num * d.den) * (d.num * D.den + D.num * d.den)) *
       (e.den * E.den * (x.den * X.den))) := by
    dsimp only [sd, sD]
    grind
  have hrhs_main :
      (se + sE) * (sx + sX) =
      (e.den * E.den * x.den * X.den) *
      (((e.num * E.den + E.num * e.den) * (x.num * X.den + X.num * x.den)) *
       (d.den * D.den * (d.den * D.den))) := by
    dsimp only [se, sE, sx, sX]
    grind
  rw [hlhs_main, hrhs_main] at hmain
  have hpos_k2 : 0 < e.den * E.den * x.den * X.den :=
    Int.mul_pos (Int.mul_pos (Int.mul_pos hde hdE) hdx) hdX
  exact Frac.le_of_mul_pos_le hpos_k2 hmain

/-- Theorem 1b: Exact weighted Cauchy-Schwarz inequality across any finite mode basis:
    `(a · dx)^2 <= (dx^T H dx) * chi_open`. -/
theorem cauchy_schwarz_lrt (modes : List ModeTerm) :
    Frac.Le (Frac.sq (openingDot modes)) (Frac.mul (elasticQuad modes) (chiOpen modes)) := by
  induction modes with
  | nil =>
    simp [openingDot, elasticQuad, chiOpen, Frac.Le, Frac.sq, Frac.mul, Frac.zero]
  | cons m rest ih =>
    simp only [openingDot, elasticQuad, chiOpen]
    have he : Frac.Nonneg (Frac.mul m.lam (Frac.sq m.dx_proj)) :=
      Frac.mul_nonneg (Frac.nonneg_of_pos m.lam_pos) (Frac.sq_nonneg m.dx_proj)
    have hx : Frac.Nonneg (Frac.divPos (Frac.sq m.a_proj) m.lam m.lam_pos) :=
      Frac.divPos_nonneg (Frac.sq_nonneg m.a_proj) m.lam_pos
    have hex : Frac.Eqv
        (Frac.mul (Frac.mul m.lam (Frac.sq m.dx_proj)) (Frac.divPos (Frac.sq m.a_proj) m.lam m.lam_pos))
        (Frac.sq (Frac.mul m.a_proj m.dx_proj)) := by
      simp only [Frac.Eqv, Frac.mul, Frac.sq, Frac.divPos]
      grind
    exact cauchy_step_frac he hx hex (elasticQuad_nonneg rest) (chiOpen_nonneg rest) ih

/-- Theorem 1c: Variational minimum-energy bound for Directed LRT Cavity Inflation.
    For any displacement `dx` and any mode set with `chi_open > 0`:
      `(a · dx)^2 / (2 * chi_open) <= 0.5 * (dx^T H dx)`. -/
theorem directed_lrt_min_energy_bound (modes : List ModeTerm)
    (hchi : Frac.Pos (chiOpen modes)) :
    Frac.Le
      (Frac.divPos (Frac.sq (openingDot modes)) (Frac.mul Frac.two (chiOpen modes))
        (Frac.mul_pos (by simp [Frac.Pos, Frac.two]) hchi))
      (elasticEnergy modes) := by
  have hcs := cauchy_schwarz_lrt modes
  apply Frac.le_divPos_of_mul_le
  -- Goal: `(a · dx)^2 <= (0.5 * dx^T H dx) * (2 * chi_open)`
  simp only [elasticEnergy, Frac.Le, Frac.mul, Frac.half, Frac.two] at hcs ⊢
  grind

/-- Construct the exact Directed LRT optimal displacement coordinates along a
    list of modes with radial opening projections `(lam_m, a_proj_m)`:
    `dx*_m = scale * (a_proj_m / lam_m)`. -/
def scaledLrtModes (scale : Frac) : List ModeTerm → List ModeTerm
  | [] => []
  | m :: rest =>
      { lam := m.lam
        lam_pos := m.lam_pos
        a_proj := m.a_proj
        dx_proj := Frac.mul scale (Frac.divPos m.a_proj m.lam m.lam_pos) } ::
      scaledLrtModes scale rest

/-- For `dx*_m = scale * (a_proj_m / lam_m)`, the opening dot product is identically
    `a · dx* == scale * chi_open`. -/
theorem scaledLrt_openingDot (scale : Frac) (modes : List ModeTerm) :
    Frac.Eqv (openingDot (scaledLrtModes scale modes)) (Frac.mul scale (chiOpen modes)) := by
  induction modes with
  | nil =>
    simp [scaledLrtModes, openingDot, chiOpen, Frac.Eqv, Frac.mul, Frac.zero]
  | cons m rest ih =>
    simp only [scaledLrtModes, openingDot, chiOpen, Frac.Eqv, Frac.add, Frac.mul, Frac.divPos, Frac.sq] at ih ⊢
    have h2 :
        (openingDot (scaledLrtModes scale rest)).num * (m.a_proj.den * (scale.den * (m.a_proj.den * m.lam.num))) *
        (scale.den * (m.a_proj.den * m.a_proj.den * m.lam.num * (chiOpen rest).den)) =
        ((openingDot (scaledLrtModes scale rest)).num * (scale.den * (chiOpen rest).den)) *
        (m.a_proj.den * m.a_proj.den * m.a_proj.den * m.a_proj.den * m.lam.num * m.lam.num * scale.den) := by
      grind
    rw [Int.add_mul, h2, ih]
    grind

/-- For `dx*_m = scale * (a_proj_m / lam_m)`, the elastic quadratic form is identically
    `(dx*)^T H (dx*) == scale^2 * chi_open`, so at `scale = target_dr / chi_open`,
    `0.5 * (dx*)^T H (dx*) = target_dr^2 / (2 * chi_open)` achieves the lower bound identically! -/
theorem scaledLrt_elasticQuad (scale : Frac) (modes : List ModeTerm) :
    Frac.Eqv (elasticQuad (scaledLrtModes scale modes)) (Frac.mul (Frac.sq scale) (chiOpen modes)) := by
  induction modes with
  | nil =>
    simp [scaledLrtModes, elasticQuad, chiOpen, Frac.Eqv, Frac.mul, Frac.sq, Frac.zero]
  | cons m rest ih =>
    simp only [scaledLrtModes, elasticQuad, chiOpen, Frac.Eqv, Frac.add, Frac.mul, Frac.divPos, Frac.sq] at ih ⊢
    have h2 :
        (elasticQuad (scaledLrtModes scale rest)).num *
        (m.lam.den * (scale.den * (m.a_proj.den * m.lam.num) * (scale.den * (m.a_proj.den * m.lam.num)))) *
        (scale.den * scale.den * (m.a_proj.den * m.a_proj.den * m.lam.num * (chiOpen rest).den)) =
        ((elasticQuad (scaledLrtModes scale rest)).num * (scale.den * scale.den * (chiOpen rest).den)) *
        (m.lam.den * (scale.den * (m.a_proj.den * m.lam.num) * (scale.den * (m.a_proj.den * m.lam.num))) *
         (m.a_proj.den * m.a_proj.den * m.lam.num)) := by
      grind
    rw [Int.add_mul, h2, ih]
    grind

/-- Shell localization ratio numerator & denominator: for any subset predicate `inShell`,
    `0 <= sum_{i in shell} ||dx_i||^2 <= sum_i ||dx_i||^2` (hence `local_strain_ratio in [0, 1]`). -/
def sumNormSq : List Vec3 → Frac
  | [] => Frac.zero
  | v :: rest => Frac.add (Vec3.normSq v) (sumNormSq rest)

def shellNormSq (inShell : Vec3 → Bool) : List Vec3 → Frac
  | [] => Frac.zero
  | v :: rest =>
      if inShell v then Frac.add (Vec3.normSq v) (shellNormSq inShell rest)
      else shellNormSq inShell rest

theorem shellNormSq_nonneg (inShell : Vec3 → Bool) (vs : List Vec3) :
    Frac.Nonneg (shellNormSq inShell vs) := by
  induction vs with
  | nil => exact Frac.zero_nonneg
  | cons v rest ih =>
    simp only [shellNormSq]
    cases inShell v
    · exact ih
    · exact Frac.add_nonneg (Vec3.normSq_nonneg v) ih

private theorem frac_le_add_nonneg_left {a b c : Frac} (ha : Frac.Nonneg a) (hbc : Frac.Le b c) :
    Frac.Le b (Frac.add a c) := by
  unfold Frac.Nonneg Frac.Le Frac.add at *
  have h1 : 0 ≤ a.num * c.den * b.den :=
    Int.mul_nonneg (Int.mul_nonneg ha (by have := c.den_pos; omega)) (by have := b.den_pos; omega)
  have h2 : b.num * (a.den * c.den) ≤ c.num * a.den * b.den := by
    have hmul := Int.mul_le_mul_of_nonneg_right hbc (by have := a.den_pos; omega : 0 ≤ a.den)
    grind
  grind

private theorem frac_add_le_add_left {a b c : Frac} (hbc : Frac.Le b c) :
    Frac.Le (Frac.add a b) (Frac.add a c) := by
  unfold Frac.Le Frac.add at *
  have hmul := Int.mul_le_mul_of_nonneg_right hbc
    (by have := Int.mul_pos a.den_pos a.den_pos; omega : 0 ≤ a.den * a.den)
  grind

theorem shellNormSq_le_total (inShell : Vec3 → Bool) (vs : List Vec3) :
    Frac.Le (shellNormSq inShell vs) (sumNormSq vs) := by
  induction vs with
  | nil =>
    simp [shellNormSq, sumNormSq, Frac.Le, Frac.zero]
  | cons v rest ih =>
    simp only [shellNormSq, sumNormSq]
    cases inShell v
    · exact frac_le_add_nonneg_left (Vec3.normSq_nonneg v) ih
    · exact frac_add_le_add_left ih

-- ============================================================================
-- 2. Binding Leverage Non-Negativity & Leverage Coupling Symmetry / [0, 1]
-- ============================================================================

/-- An occluded C-alpha pair `(i, j)` with unit direction `r_hat`. -/
structure OccludedPair where
  i : Nat
  j : Nat
  r_hat : Vec3

/-- Single-mode leverage contribution over occluded pairs with weight `w >= 0`:
    `w * sum_{(i,j) occluded} (r_hat_ij · (u_i - u_j))^2`. -/
def pairProjSqSum (u : Nat → Vec3) : List OccludedPair → Frac
  | [] => Frac.zero
  | p :: rest =>
      let proj := Vec3.dot p.r_hat (Vec3.sub (u p.i) (u p.j))
      Frac.add (Frac.sq proj) (pairProjSqSum u rest)

theorem pairProjSqSum_nonneg (u : Nat → Vec3) (pairs : List OccludedPair) :
    Frac.Nonneg (pairProjSqSum u pairs) := by
  induction pairs with
  | nil => exact Frac.zero_nonneg
  | cons p rest ih =>
    simp only [pairProjSqSum]
    exact Frac.add_nonneg (Frac.sq_nonneg _) ih

/-- Mode for Binding Leverage / Fast-DPA with positive eigenvalue `lam > 0`
    and 3D displacement field `vec`. -/
structure ModeField where
  lam : Frac
  lam_pos : Frac.Pos lam
  vec : Nat → Vec3

inductive LeverageWeighting where
  | unit
  | thermal

def modeLeverage (w : LeverageWeighting) (pairs : List OccludedPair) (m : ModeField) : Frac :=
  let raw := pairProjSqSum m.vec pairs
  match w with
  | .unit => raw
  | .thermal => Frac.divPos raw m.lam m.lam_pos

def bindingLeverage (w : LeverageWeighting) (pairs : List OccludedPair) : List ModeField → Frac
  | [] => Frac.zero
  | m :: rest => Frac.add (modeLeverage w pairs m) (bindingLeverage w pairs rest)

/-- Theorem 2a: Per-mode binding leverage is non-negative for both `.unit` and `.thermal`. -/
theorem modeLeverage_nonneg (w : LeverageWeighting) (pairs : List OccludedPair) (m : ModeField) :
    Frac.Nonneg (modeLeverage w pairs m) := by
  cases w with
  | unit => exact pairProjSqSum_nonneg m.vec pairs
  | thermal => exact Frac.divPos_nonneg (pairProjSqSum_nonneg m.vec pairs) m.lam_pos

/-- Theorem 2b: Total binding leverage is always non-negative (`bindingLeverage >= 0`). -/
theorem bindingLeverage_nonneg (w : LeverageWeighting) (pairs : List OccludedPair)
    (modes : List ModeField) :
    Frac.Nonneg (bindingLeverage w pairs modes) := by
  induction modes with
  | nil => exact Frac.zero_nonneg
  | cons m rest ih =>
    simp only [bindingLeverage]
    exact Frac.add_nonneg (modeLeverage_nonneg w pairs m) ih

/-- Paired entries of two equal-length per-mode leverage profiles `(a_m, b_m)`. -/
structure CouplingPair where
  a : Frac
  b : Frac

def AllNonnegPairs : List CouplingPair → Prop
  | [] => True
  | p :: rest => Frac.Nonneg p.a ∧ Frac.Nonneg p.b ∧ AllNonnegPairs rest

def profileDot : List CouplingPair → Frac
  | [] => Frac.zero
  | p :: rest => Frac.add (Frac.mul p.a p.b) (profileDot rest)

def profileNormSqA : List CouplingPair → Frac
  | [] => Frac.zero
  | p :: rest => Frac.add (Frac.sq p.a) (profileNormSqA rest)

def profileNormSqB : List CouplingPair → Frac
  | [] => Frac.zero
  | p :: rest => Frac.add (Frac.sq p.b) (profileNormSqB rest)

def swapPairs : List CouplingPair → List CouplingPair
  | [] => []
  | p :: rest => ⟨p.b, p.a⟩ :: swapPairs rest

/-- Theorem 2c: Symmetry of Leverage Coupling (`a · b == b · a` and
    `||a||^2 ||b||^2 == ||b||^2 ||a||^2`, hence `LC(a, b) = LC(b, a)`). -/
theorem leverageCoupling_dot_symm (ps : List CouplingPair) :
    Frac.Eqv (profileDot ps) (profileDot (swapPairs ps)) := by
  induction ps with
  | nil => rfl
  | cons p rest ih =>
    simp only [swapPairs, profileDot]
    unfold Frac.Eqv Frac.add Frac.mul at *
    have h1 : (profileDot rest).num * (profileDot (swapPairs rest)).den =
        (profileDot (swapPairs rest)).num * (profileDot rest).den := ih
    have h2 :
        (profileDot rest).num * (p.a.den * p.b.den) * (p.b.den * p.a.den * (profileDot (swapPairs rest)).den) =
        ((profileDot rest).num * (profileDot (swapPairs rest)).den) * (p.a.den * p.b.den * (p.b.den * p.a.den)) := by
      grind
    rw [Int.add_mul, h2, h1]
    grind

private theorem profileNormSqA_swap (ps : List CouplingPair) :
    profileNormSqA (swapPairs ps) = profileNormSqB ps := by
  induction ps with
  | nil => rfl
  | cons p rest ih => simp [swapPairs, profileNormSqA, profileNormSqB, ih]

private theorem profileNormSqB_swap (ps : List CouplingPair) :
    profileNormSqB (swapPairs ps) = profileNormSqA ps := by
  induction ps with
  | nil => rfl
  | cons p rest ih => simp [swapPairs, profileNormSqA, profileNormSqB, ih]

theorem leverageCoupling_denom_symm (ps : List CouplingPair) :
    Frac.Eqv
      (Frac.mul (profileNormSqA ps) (profileNormSqB ps))
      (Frac.mul (profileNormSqA (swapPairs ps)) (profileNormSqB (swapPairs ps))) := by
  rw [profileNormSqA_swap, profileNormSqB_swap]
  exact Frac.mul_comm_eqv _ _

/-- Theorem 2d: Lower bound `0 <= a · b` for non-negative leverage profiles (`LC >= 0`). -/
theorem leverageCoupling_dot_nonneg (ps : List CouplingPair) (hnn : AllNonnegPairs ps) :
    Frac.Nonneg (profileDot ps) := by
  induction ps with
  | nil => exact Frac.zero_nonneg
  | cons p rest ih =>
    simp only [profileDot]
    exact Frac.add_nonneg (Frac.mul_nonneg hnn.1 hnn.2.1) (ih hnn.2.2)

private theorem profileNormSqA_nonneg (ps : List CouplingPair) : Frac.Nonneg (profileNormSqA ps) := by
  induction ps with
  | nil => exact Frac.zero_nonneg
  | cons p rest ih => exact Frac.add_nonneg (Frac.sq_nonneg p.a) ih

private theorem profileNormSqB_nonneg (ps : List CouplingPair) : Frac.Nonneg (profileNormSqB ps) := by
  induction ps with
  | nil => exact Frac.zero_nonneg
  | cons p rest ih => exact Frac.add_nonneg (Frac.sq_nonneg p.b) ih

/-- Theorem 2e: Upper bound `(a · b)^2 <= ||a||^2 * ||b||^2` (Cauchy-Schwarz),
    guaranteeing `0 <= LC(a, b)^2 <= 1`, hence `LC(a, b) in [0, 1]`. -/
theorem leverageCoupling_upper_bound (ps : List CouplingPair) :
    Frac.Le (Frac.sq (profileDot ps)) (Frac.mul (profileNormSqA ps) (profileNormSqB ps)) := by
  induction ps with
  | nil =>
    simp [profileDot, profileNormSqA, profileNormSqB, Frac.Le, Frac.sq, Frac.mul, Frac.zero]
  | cons p rest ih =>
    simp only [profileDot, profileNormSqA, profileNormSqB]
    have hex : Frac.Eqv (Frac.mul (Frac.sq p.a) (Frac.sq p.b)) (Frac.sq (Frac.mul p.a p.b)) := by
      simp only [Frac.Eqv, Frac.mul, Frac.sq]
      grind
    exact cauchy_step_frac (Frac.sq_nonneg p.a) (Frac.sq_nonneg p.b) hex
      (profileNormSqA_nonneg rest) (profileNormSqB_nonneg rest) ih

-- ============================================================================
-- 3. Fast-DPA First-Order Perturbation Entropy: dlam_m >= 0 & entropy >= 0
-- ============================================================================

/-- First-order eigenvalue shift `dlam_m = delta_k * sum_{(i,j)} (r_hat_ij · (u_{m,i} - u_{m,j}))^2`. -/
def fastDpaShift (delta_k : Frac) (springs : List OccludedPair) (m : ModeField) : Frac :=
  Frac.mul delta_k (pairProjSqSum m.vec springs)

/-- Relative eigenvalue shift `dlam_m / lambda_m`. -/
def fastDpaRelShift (delta_k : Frac) (springs : List OccludedPair) (m : ModeField) : Frac :=
  Frac.divPos (fastDpaShift delta_k springs m) m.lam m.lam_pos

/-- Theorem 3a: First-order eigenvalue shift is non-negative (`dlam_m >= 0`) for `delta_k >= 0`. -/
theorem fastDpaShift_nonneg {delta_k : Frac} (hdk : Frac.Nonneg delta_k)
    (springs : List OccludedPair) (m : ModeField) :
    Frac.Nonneg (fastDpaShift delta_k springs m) :=
  Frac.mul_nonneg hdk (pairProjSqSum_nonneg m.vec springs)

/-- Theorem 3b: Relative eigenvalue shift `dlam_m / lambda_m >= 0` (so `1 + dlam_m / lambda_m >= 1`). -/
theorem fastDpaRelShift_nonneg {delta_k : Frac} (hdk : Frac.Nonneg delta_k)
    (springs : List OccludedPair) (m : ModeField) :
    Frac.Nonneg (fastDpaRelShift delta_k springs m) :=
  Frac.divPos_nonneg (fastDpaShift_nonneg hdk springs m) m.lam_pos

/-- Abstract first-order perturbation entropy `0.5 * sum_m log1p(dlam_m / lambda_m)`
    parameterized by any `log1p : Frac -> Frac` satisfying `0 <= x -> 0 <= log1p x`
    (which holds for real `ln(1 + x)` on `[0, ∞)` since `ln(1) = 0` and `ln` is increasing). -/
def fastDpaEntropySum (log1p : Frac → Frac) (delta_k : Frac) (springs : List OccludedPair) :
    List ModeField → Frac
  | [] => Frac.zero
  | m :: rest =>
      Frac.add (log1p (fastDpaRelShift delta_k springs m))
        (fastDpaEntropySum log1p delta_k springs rest)

def fastDpaEntropy (log1p : Frac → Frac) (delta_k : Frac) (springs : List OccludedPair)
    (modes : List ModeField) : Frac :=
  Frac.mul Frac.half (fastDpaEntropySum log1p delta_k springs modes)

/-- Theorem 3c: Fast-DPA perturbation entropy is always non-negative (`entropy >= 0`). -/
theorem fastDpaEntropy_nonneg (log1p : Frac → Frac)
    (hlog : ∀ x, Frac.Nonneg x → Frac.Nonneg (log1p x))
    {delta_k : Frac} (hdk : Frac.Nonneg delta_k)
    (springs : List OccludedPair) (modes : List ModeField) :
    Frac.Nonneg (fastDpaEntropy log1p delta_k springs modes) := by
  unfold fastDpaEntropy
  apply Frac.mul_nonneg
  · simp [Frac.Nonneg, Frac.half]
  · induction modes with
    | nil => exact Frac.zero_nonneg
    | cons m rest ih =>
      simp only [fastDpaEntropySum]
      exact Frac.add_nonneg (hlog _ (fastDpaRelShift_nonneg hdk springs m)) ih

-- ============================================================================
-- 4. Analytical Sacquin-Mora Force Constants: var_d >= 0 & k_i > 0
-- ============================================================================

/-- Mode projection `u_m · g^(i)` paired with positive eigenvalue `lambda_m > 0`. -/
structure GradModeProj where
  lam : Frac
  lam_pos : Frac.Pos lam
  proj : Frac

/-- Exact harmonic variance of mean residue distance `d_i`:
    `var_d(i) = sum_m (u_m · g^(i))^2 / lambda_m`. -/
def meanDistVariance : List GradModeProj → Frac
  | [] => Frac.zero
  | m :: rest => Frac.add (Frac.divPos (Frac.sq m.proj) m.lam m.lam_pos) (meanDistVariance rest)

/-- Theorem 4a: Harmonic distance variance is always non-negative (`var_d >= 0`). -/
theorem meanDistVariance_nonneg (ms : List GradModeProj) :
    Frac.Nonneg (meanDistVariance ms) := by
  induction ms with
  | nil => exact Frac.zero_nonneg
  | cons m rest ih =>
    simp only [meanDistVariance]
    exact Frac.add_nonneg (Frac.divPos_nonneg (Frac.sq_nonneg m.proj) m.lam_pos) ih

/-- Predicate: at least one normal mode has non-zero projection onto `g^(i)`. -/
def HasActiveMode : List GradModeProj → Prop
  | [] => False
  | m :: rest => m.proj.num ≠ 0 ∨ HasActiveMode rest

/-- Theorem 4b: Whenever at least one mode couples to `g^(i)`, `var_d(i) > 0` strictly. -/
theorem meanDistVariance_pos_of_active (ms : List GradModeProj) (hact : HasActiveMode ms) :
    Frac.Pos (meanDistVariance ms) := by
  induction ms with
  | nil => exact False.elim hact
  | cons m rest ih =>
    simp only [meanDistVariance]
    rcases hact with hhere | hrest
    · exact Frac.add_pos_left
        (Frac.divPos_pos (Frac.sq_pos_of_ne_zero hhere) m.lam_pos)
        (meanDistVariance_nonneg rest)
    · exact Frac.add_pos_right
        (Frac.divPos_nonneg (Frac.sq_nonneg m.proj) m.lam_pos)
        (ih hrest)

/-- Analytical Sacquin-Mora mechanical force constant `k_i = 1 / var_d(i)`. -/
def forceConstant (ms : List GradModeProj) (hact : HasActiveMode ms) : Frac :=
  Frac.invPos (meanDistVariance ms) (meanDistVariance_pos_of_active ms hact)

/-- Theorem 4c: Analytical Sacquin-Mora force constant is strictly positive (`k_i > 0`). -/
theorem forceConstant_pos (ms : List GradModeProj) (hact : HasActiveMode ms) :
    Frac.Pos (forceConstant ms hact) :=
  Frac.invPos_pos (meanDistVariance_pos_of_active ms hact)

end MechanicsSoundness
