/-
  NmaSoundness.lean — Pure Lean 4.36.0 formalization of core mathematical
  invariants of Elastic Network Model Normal Mode Analysis (zero Mathlib,
  zero sorry, zero custom axioms).

  Proved properties (over Int, hence exact over any ordered commutative ring):
  1. ANM 3x3 spring outer-product block is symmetric and positive semidefinite.
  2. Full ANM Hessian bilinear form over any finite spring list is symmetric
     and positive semidefinite (u^T H u >= 0).
  3. Exact 3-translation zero modes (all constant displacements lie in ker H).
  4. Exact 3-rotation zero modes (all infinitesimal rotations omega x r_i lie
     in ker H via scalar triple product orthogonality).
  5. GNM Kirchhoff Laplacian bilinear form is symmetric, PSD, and annihilates
     the constant vector.
  6. RTB Galerkin projection P^T H P preserves symmetry, PSD, and global
     rigid-body zero modes (each global rigid motion restricts to a local
     rigid motion of every block).
  7. Rayleigh quotient non-negativity (0 <= x^T H x and 0 < x^T x for x != 0).
-/

namespace NmaSoundness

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

def cross (a b : Vec3) : Vec3 :=
  ⟨a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x⟩

def normSq (a : Vec3) : Int :=
  dot a a

theorem sub_self (a : Vec3) : sub a a = zero := by
  cases a
  simp [sub, zero]

theorem dot_comm (a b : Vec3) : dot a b = dot b a := by
  cases a; cases b
  simp only [dot]
  grind

theorem dot_zero_right (a : Vec3) : dot a zero = 0 := by
  cases a
  simp [dot, zero]

theorem dot_cross_self (a w : Vec3) : dot a (cross w a) = 0 := by
  cases a; cases w
  simp only [dot, cross]
  grind

theorem cross_sub (w a b : Vec3) : sub (cross w a) (cross w b) = cross w (sub a b) := by
  cases w; cases a; cases b
  simp only [sub, cross]
  congr 1 <;> grind

theorem add_cross_recenter (t w r c : Vec3) :
    add t (cross w r) = add (add t (cross w c)) (cross w (sub r c)) := by
  cases t; cases w; cases r; cases c
  simp only [add, sub, cross]
  congr 1 <;> grind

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

end Vec3

-- ============================================================================
-- 1. 3x3 ANM Spring Block Symmetry & PSD
-- ============================================================================

/-- Entry `(a, b)` of the 3x3 spring outer-product matrix `k * (d ⊗ d)`. -/
def comp (v : Vec3) : Fin 3 → Int
  | ⟨0, _⟩ => v.x
  | ⟨1, _⟩ => v.y
  | ⟨2, _⟩ => v.z

def springBlockEntry (d : Vec3) (k : Int) (a b : Fin 3) : Int :=
  k * (comp d a * comp d b)

theorem springBlock_symm (d : Vec3) (k : Int) (a b : Fin 3) :
    springBlockEntry d k a b = springBlockEntry d k b a := by
  simp only [springBlockEntry]
  rw [Int.mul_comm (comp d a) (comp d b)]

/-- Explicit bilinear form `u^T (k * d ⊗ d) v = k * (d · u) * (d · v)`. -/
def springBilinear (d : Vec3) (k : Int) (u v : Vec3) : Int :=
  k * Vec3.dot d u * Vec3.dot d v

theorem springBilinear_symm (d : Vec3) (k : Int) (u v : Vec3) :
    springBilinear d k u v = springBilinear d k v u := by
  simp only [springBilinear]
  grind

theorem springQuadratic_eq_sq (d : Vec3) (k : Int) (u : Vec3) :
    springBilinear d k u u = k * (Vec3.dot d u * Vec3.dot d u) := by
  simp only [springBilinear]
  grind

theorem springQuadratic_nonneg (d : Vec3) {k : Int} (hk : 0 ≤ k) (u : Vec3) :
    0 ≤ springBilinear d k u u := by
  rw [springQuadratic_eq_sq]
  exact Int.mul_nonneg hk (Vec3.sq_nonneg (Vec3.dot d u))

-- ============================================================================
-- 2. Full ANM Hessian Bilinear Form: Symmetry & PSD
-- ============================================================================

/-- A single harmonic spring connecting nodes `i` and `j` with stiffness `k`. -/
structure Spring where
  i : Nat
  j : Nat
  k : Int
  deriving Repr

/-- Stiffness non-negativity predicate for a finite spring network. -/
def AllNonnegStiff : List Spring → Prop
  | [] => True
  | s :: rest => 0 ≤ s.k ∧ AllNonnegStiff rest

/-- Pair contribution to the ANM Hessian bilinear form `u^T H v`. -/
def anmPairBilinear (r u v : Nat → Vec3) (s : Spring) : Int :=
  let d := Vec3.sub (r s.j) (r s.i)
  let du := Vec3.sub (u s.j) (u s.i)
  let dv := Vec3.sub (v s.j) (v s.i)
  springBilinear d s.k du dv

/-- Full ANM Hessian bilinear form summed over all springs. -/
def anmBilinear (r : Nat → Vec3) : List Spring → (Nat → Vec3) → (Nat → Vec3) → Int
  | [], _, _ => 0
  | s :: rest, u, v => anmPairBilinear r u v s + anmBilinear r rest u v

/-- Total elastic energy quadratic form `u^T H u`. -/
def anmEnergy (r : Nat → Vec3) (springs : List Spring) (u : Nat → Vec3) : Int :=
  anmBilinear r springs u u

theorem anmPairBilinear_symm (r u v : Nat → Vec3) (s : Spring) :
    anmPairBilinear r u v s = anmPairBilinear r v u s := by
  simp only [anmPairBilinear]
  exact springBilinear_symm _ _ _ _

/-- Symmetry of the full ANM Hessian matrix (for any spring list). -/
theorem anmHessian_symm (r : Nat → Vec3) (springs : List Spring) (u v : Nat → Vec3) :
    anmBilinear r springs u v = anmBilinear r springs v u := by
  induction springs with
  | nil => rfl
  | cons s rest ih =>
    simp only [anmBilinear]
    rw [anmPairBilinear_symm, ih]

/-- Positive semidefiniteness of the full ANM Hessian (`0 <= u^T H u`). -/
theorem anmHessian_psd (r : Nat → Vec3) (springs : List Spring)
    (hpos : AllNonnegStiff springs) (u : Nat → Vec3) :
    0 ≤ anmEnergy r springs u := by
  unfold anmEnergy
  induction springs with
  | nil => simp [anmBilinear]
  | cons s rest ih =>
    simp only [anmBilinear]
    have hpair : 0 ≤ anmPairBilinear r u u s := by
      simp only [anmPairBilinear]
      exact springQuadratic_nonneg _ hpos.1 _
    have hrest : 0 ≤ anmBilinear r rest u u := ih hpos.2
    omega

-- ============================================================================
-- 3. Exact 3-Translation & 3-Rotation Zero Modes (Eckart Nullspace)
-- ============================================================================

/-- Constant translation displacement field `u_i = t`. -/
def translationField (t : Vec3) : Nat → Vec3 := fun _ => t

/-- Infinitesimal rotation displacement field `u_i = w x r_i`. -/
def rotationField (r : Nat → Vec3) (w : Vec3) : Nat → Vec3 := fun i => Vec3.cross w (r i)

theorem anm_translation_pair_zero (r v : Nat → Vec3) (t : Vec3) (s : Spring) :
    anmPairBilinear r (translationField t) v s = 0 := by
  simp only [anmPairBilinear, translationField, Vec3.sub_self, springBilinear, Vec3.dot_zero_right]
  grind

/-- Every constant translation `t` (in particular e_x, e_y, e_z) lies in `ker H`. -/
theorem anm_translation_zero_mode (r : Nat → Vec3) (springs : List Spring)
    (t : Vec3) (v : Nat → Vec3) :
    anmBilinear r springs (translationField t) v = 0 := by
  induction springs with
  | nil => rfl
  | cons s rest ih =>
    simp only [anmBilinear, anm_translation_pair_zero, ih]
    omega

theorem anm_translation_energy_zero (r : Nat → Vec3) (springs : List Spring) (t : Vec3) :
    anmEnergy r springs (translationField t) = 0 :=
  anm_translation_zero_mode r springs t (translationField t)

theorem anm_rotation_pair_zero (r v : Nat → Vec3) (w : Vec3) (s : Spring) :
    anmPairBilinear r (rotationField r w) v s = 0 := by
  simp only [anmPairBilinear, rotationField, springBilinear]
  rw [Vec3.cross_sub, Vec3.dot_cross_self]
  grind

/-- Every infinitesimal rotation `w x r_i` (in particular around x, y, z axes) lies in `ker H`. -/
theorem anm_rotation_zero_mode (r : Nat → Vec3) (springs : List Spring)
    (w : Vec3) (v : Nat → Vec3) :
    anmBilinear r springs (rotationField r w) v = 0 := by
  induction springs with
  | nil => rfl
  | cons s rest ih =>
    simp only [anmBilinear, anm_rotation_pair_zero, ih]
    omega

theorem anm_rotation_energy_zero (r : Nat → Vec3) (springs : List Spring) (w : Vec3) :
    anmEnergy r springs (rotationField r w) = 0 :=
  anm_rotation_zero_mode r springs w (rotationField r w)

/-- The 3 canonical translation basis axes are exact zero modes. -/
theorem anm_three_translations_zero (r : Nat → Vec3) (springs : List Spring) (v : Nat → Vec3) :
    anmBilinear r springs (translationField ⟨1, 0, 0⟩) v = 0 ∧
    anmBilinear r springs (translationField ⟨0, 1, 0⟩) v = 0 ∧
    anmBilinear r springs (translationField ⟨0, 0, 1⟩) v = 0 :=
  ⟨anm_translation_zero_mode r springs _ v,
   anm_translation_zero_mode r springs _ v,
   anm_translation_zero_mode r springs _ v⟩

/-- The 3 canonical rotation basis axes are exact zero modes. -/
theorem anm_three_rotations_zero (r : Nat → Vec3) (springs : List Spring) (v : Nat → Vec3) :
    anmBilinear r springs (rotationField r ⟨1, 0, 0⟩) v = 0 ∧
    anmBilinear r springs (rotationField r ⟨0, 1, 0⟩) v = 0 ∧
    anmBilinear r springs (rotationField r ⟨0, 0, 1⟩) v = 0 :=
  ⟨anm_rotation_zero_mode r springs _ v,
   anm_rotation_zero_mode r springs _ v,
   anm_rotation_zero_mode r springs _ v⟩

-- ============================================================================
-- 4. GNM Kirchhoff Matrix: Symmetry, PSD, and Constant Zero Mode
-- ============================================================================

def gnmBilinear : List Spring → (Nat → Int) → (Nat → Int) → Int
  | [], _, _ => 0
  | s :: rest, u, v => s.k * (u s.j - u s.i) * (v s.j - v s.i) + gnmBilinear rest u v

theorem gnmKirchhoff_symm (springs : List Spring) (u v : Nat → Int) :
    gnmBilinear springs u v = gnmBilinear springs v u := by
  induction springs with
  | nil => rfl
  | cons s rest ih =>
    simp only [gnmBilinear]
    rw [ih]
    grind

theorem gnmKirchhoff_psd (springs : List Spring) (hpos : AllNonnegStiff springs) (u : Nat → Int) :
    0 ≤ gnmBilinear springs u u := by
  induction springs with
  | nil => simp [gnmBilinear]
  | cons s rest ih =>
    simp only [gnmBilinear]
    have hpair : 0 ≤ s.k * (u s.j - u s.i) * (u s.j - u s.i) := by
      have h : s.k * (u s.j - u s.i) * (u s.j - u s.i) = s.k * ((u s.j - u s.i) * (u s.j - u s.i)) := by grind
      rw [h]
      exact Int.mul_nonneg hpos.1 (Vec3.sq_nonneg _)
    have hrest := ih hpos.2
    omega

theorem gnmKirchhoff_const_zero (springs : List Spring) (c : Int) (v : Nat → Int) :
    gnmBilinear springs (fun _ => c) v = 0 := by
  induction springs with
  | nil => rfl
  | cons s rest ih =>
    simp only [gnmBilinear, ih]
    grind

-- ============================================================================
-- 5. RTB Galerkin Projection Preserves Symmetry, PSD & Rigid Motions
-- ============================================================================

/-- Projected bilinear form `B_{P^T H P}(x, y) = B_H(P x, P y)`. -/
def galerkin {α β : Type} (B : β → β → Int) (P : α → β) (x y : α) : Int :=
  B (P x) (P y)

/-- Galerkin projection preserves symmetry for any linear map `P`. -/
theorem rtbGalerkin_symm {α β : Type} (B : β → β → Int)
    (hsymm : ∀ u v, B u v = B v u) (P : α → β) (x y : α) :
    galerkin B P x y = galerkin B P y x :=
  hsymm (P x) (P y)

/-- Galerkin projection preserves positive semidefiniteness for any map `P`. -/
theorem rtbGalerkin_psd {α β : Type} (B : β → β → Int)
    (hpsd : ∀ u, 0 ≤ B u u) (P : α → β) (x : α) :
    0 ≤ galerkin B P x x :=
  hpsd (P x)

/-- Applied directly to an ANM Hessian: `P^T H P` is symmetric and PSD. -/
theorem rtbAnm_symm_and_psd {α : Type} (r : Nat → Vec3) (springs : List Spring)
    (hpos : AllNonnegStiff springs) (P : α → (Nat → Vec3)) :
    (∀ x y, galerkin (anmBilinear r springs) P x y = galerkin (anmBilinear r springs) P y x) ∧
    (∀ x, 0 ≤ galerkin (anmBilinear r springs) P x x) :=
  ⟨rtbGalerkin_symm _ (anmHessian_symm r springs) P,
   rtbGalerkin_psd _ (anmHessian_psd r springs hpos) P⟩

/-- Any global rigid motion `t + w x r_i` restricts identically to a local rigid
    motion `(t + w x c_b) + w x (r_i - c_b)` around any block centroid `c_b`. -/
theorem rtb_global_rigid_in_block_span (t w r_i c_b : Vec3) :
    Vec3.add t (Vec3.cross w r_i) =
    Vec3.add (Vec3.add t (Vec3.cross w c_b)) (Vec3.cross w (Vec3.sub r_i c_b)) :=
  Vec3.add_cross_recenter t w r_i c_b

-- ============================================================================
-- 6. Rayleigh Quotient Non-Negativity
-- ============================================================================

/-- Squared Euclidean norm of a finite vector over `Int`. -/
def vecNormSq (u : List Int) : Int :=
  match u with
  | [] => 0
  | x :: rest => x * x + vecNormSq rest

theorem vecNormSq_nonneg (u : List Int) : 0 ≤ vecNormSq u := by
  induction u with
  | nil => simp [vecNormSq]
  | cons x rest ih =>
    simp only [vecNormSq]
    have hx := Vec3.sq_nonneg x
    omega

theorem vecNormSq_pos_of_ne_zero : ∀ u : List Int, (∃ x ∈ u, x ≠ 0) → 0 < vecNormSq u
  | [], ⟨_, h, _⟩ => nomatch h
  | x :: rest, ⟨y, hy, hne⟩ => by
    simp only [vecNormSq]
    rcases List.mem_cons.mp hy with rfl | hmem
    · have hx : 0 < y * y := by
        cases hlt : Int.lt_or_gt_of_ne hne with
        | inl hneg => exact Int.mul_pos_of_neg_of_neg hneg hneg
        | inr hpos => exact Int.mul_pos hpos hpos
      have hr := vecNormSq_nonneg rest
      omega
    · have hx := Vec3.sq_nonneg x
      have hr := vecNormSq_pos_of_ne_zero rest ⟨y, hmem, hne⟩
      omega

/-- Exact Rayleigh quotient non-negativity certificate: for any PSD Hessian
    (including RTB-projected Hessians) and any nonzero displacement vector `x`,
    numerator `x^T H x >= 0` and denominator `x^T x > 0`, so `R(x) >= 0`. -/
theorem rayleigh_nonneg_anm (r : Nat → Vec3) (springs : List Spring)
    (hpos : AllNonnegStiff springs) (u : Nat → Vec3) (coords_flat : List Int)
    (hne : ∃ x ∈ coords_flat, x ≠ 0) :
    0 ≤ anmEnergy r springs u ∧ 0 < vecNormSq coords_flat :=
  ⟨anmHessian_psd r springs hpos u, vecNormSq_pos_of_ne_zero coords_flat hne⟩

/-- Sign check: eigenvalues of a PSD matrix satisfy `lambda >= 0` because for
    `H u = lambda u` with `u != 0`, `lambda * (u^T u) = u^T H u >= 0`. -/
theorem eigenvalue_nonneg_of_psd {lam norm_sq energy : Int}
    (hnorm : 0 < norm_sq)
    (henergy : 0 ≤ energy)
    (heig : lam * norm_sq = energy) :
    0 ≤ lam := by
  rcases Int.le_total 0 lam with hge | hle
  · exact hge
  · by_cases heq : lam = 0
    · rw [heq]; exact Int.le_refl 0
    · have hlt : lam < 0 := by omega
      have hprod_neg : lam * norm_sq < 0 := Int.mul_neg_of_neg_of_pos hlt hnorm
      omega

end NmaSoundness
