/-! # Uncertain routing (VG360 merged pipeline)
A fact is `t`, `f` or `u` (uncertain: jitter below the certificate radius, an occluded or conflicting
PPE reading, or a tile between the uncertain and alarm thresholds). Rule antecedents are evaluated in
Kleene logic. A decision is CERTAIN iff its value is not `u`; this file proves that a certain value
equals the Boolean outcome for every completion of the uncertain facts, and that the two policies
behave as documented. Kernel only: `decide`, `rfl`, core `Nat` lemmas. -/
inductive Tri | t | f | u deriving DecidableEq, Repr
namespace Tri
def and : Tri → Tri → Tri
  | f, _ => f
  | _, f => f
  | t, t => t
  | _, _ => u
def not : Tri → Tri
  | t => f
  | f => t
  | u => u
def ofBool : Bool → Tri
  | true => t
  | false => f
/-- `refines b x` : the Boolean `b` is one completion of the three-valued `x`. -/
def refines : Bool → Tri → Bool
  | _, u => true
  | true, t => true
  | false, f => true
  | _, _ => false
def all : List Tri := [t, f, u]
end Tri
open Tri

/-- HELMET_RA / VEST_RA antecedent: in(W,Z) ∧ ¬wear(W,X). -/
def ppeRule (i w : Tri) : Tri := Tri.and i (Tri.not w)
/-- NEAR_FORKLIFT / FIRE_DECK antecedent: a single positive fact. -/
def hazardRule (n : Tri) : Tri := n

/-- Certain ⇒ every completion agrees (checked exhaustively over all 36 cases). -/
theorem ppe_certain_sound :
    (Tri.all.all fun i => Tri.all.all fun w => [true, false].all fun x => [true, false].all fun y =>
      !(refines x i && refines y w && (ppeRule i w != u)) || (ofBool (x && !y) == ppeRule i w)) = true := by
  decide

/-- Uncertain ⇒ both outcomes are reachable, so deferring is necessary (no sound certain answer exists). -/
theorem ppe_uncertain_ambiguous :
    (Tri.all.all fun i => Tri.all.all fun w =>
      !(ppeRule i w == u) ||
      (([true, false].any fun x => [true, false].any fun y => refines x i && refines y w && (x && !y))
       && ([true, false].any fun x => [true, false].any fun y => refines x i && refines y w && !(x && !y)))) = true := by
  decide

/-- hold policy: an uncertain `wear` fact is resolved to `true`, so a PPE alert never fires on it. -/
theorem hold_policy_silent (inZone : Bool) : (inZone && !true) = false := by
  cases inZone <;> rfl

/-- raise policy: an uncertain hazard fact is resolved to `true`, so the hazard alert fires (fail-safe). -/
theorem raise_policy_fires : hazardRule (ofBool true) = t := rfl

/-- Cascade recall (fixed point ×1000): an AND cascade never beats its weakest stage. -/
theorem cascade_recall (r1 r2 : Nat) (h1 : r1 ≤ 1000) (h2 : r2 ≤ 1000) :
    r1 * r2 ≤ r1 * 1000 ∧ r1 * r2 ≤ 1000 * r2 :=
  ⟨Nat.mul_le_mul (Nat.le_refl r1) h2, Nat.mul_le_mul h1 (Nat.le_refl r2)⟩
