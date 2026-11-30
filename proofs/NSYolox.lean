
-- VG360 neuro-symbolic YOLOX : formal guarantees (Lean 4, core only)
namespace NSYolox

/-! ## Lukasiewicz logic on the integer scale S = 1000 -/
def luk (a b : Nat) : Nat := a + b - 1000            -- t-norm  max(0, a+b-1)
def impLoss (a b : Nat) : Nat := a - b               -- 1 - I_L(a,b) = relu(a-b)

theorem luk_comm (a b : Nat) : luk a b = luk b a := by unfold luk; omega
theorem luk_le_left (a b : Nat) (hb : b ≤ 1000) : luk a b ≤ a := by unfold luk; omega
theorem luk_le_right (a b : Nat) (ha : a ≤ 1000) : luk a b ≤ b := by unfold luk; omega
theorem luk_mono (a a' b : Nat) (h : a ≤ a') : luk a b ≤ luk a' b := by unfold luk; omega
theorem luk_one (a : Nat) (ha : a ≤ 1000) : luk a 1000 = a := by unfold luk; omega
/-- Logic loss vanishes exactly when the implication Hardhat -> Support holds. -/
theorem impl_loss_zero_iff (a b : Nat) : impLoss a b = 0 ↔ a ≤ b := by unfold impLoss; omega
theorem impl_loss_bounded (a b : Nat) (ha : a ≤ 1000) : impLoss a b ≤ 1000 := by unfold impLoss; omega

/-! ## LTN stable product real logic, truth values a,b ∈ [0,1000] (scale S)
    Reichenbach implication a → b = 1 - a + ab is represented at scale S² = 10^6. -/
def reich (a b : Nat) : Nat := 1000000 - 1000 * a + a * b
def tprod (a b : Nat) : Nat := a * b                        -- product t-norm at scale S²
theorem tprod_comm (a b : Nat) : tprod a b = tprod b a := by unfold tprod; exact Nat.mul_comm a b
theorem tprod_le_left (a b : Nat) (hb : b ≤ 1000) : tprod a b ≤ a * 1000 := by
  unfold tprod; exact Nat.mul_le_mul (Nat.le_refl a) hb
/-- Implication truth never exceeds 1 (well-typed truth value). -/
theorem reich_le_top (a b : Nat) (ha : a ≤ 1000) (hb : b ≤ 1000) : reich a b ≤ 1000000 := by
  unfold reich
  have hm : a * b ≤ a * 1000 := Nat.mul_le_mul (Nat.le_refl a) hb
  exact Nat.le_trans (Nat.add_le_add_left hm _) (by omega)
/-- Monotone in the consequent: more support for a hardhat ⇒ axiom A1 no less satisfied. -/
theorem reich_mono_conseq (a b b' : Nat) (h : b ≤ b') : reich a b ≤ reich a b' := by
  unfold reich; exact Nat.add_le_add_left (Nat.mul_le_mul (Nat.le_refl a) h) _
/-- Vacuous truth: no hardhat detected ⇒ A1 fully satisfied for that candidate. -/
theorem reich_vacuous (b : Nat) : reich 0 b = 1000000 := by unfold reich; omega
/-- True consequent ⇒ implication fully satisfied. -/
theorem reich_true_conseq (a : Nat) (ha : a ≤ 1000) : reich a 1000 = 1000000 := by unfold reich; omega

/-! ## Spatial predicates on integer pixel geometry (2x centers) -/
def above (ca cb : Nat) : Prop := ca < cb
theorem above_irrefl (c : Nat) : ¬ above c c := by unfold above; omega
theorem above_trans (a b c : Nat) (h1 : above a b) (h2 : above b c) : above a c := by
  unfold above at *; omega
theorem above_asymm (a b : Nat) (h : above a b) : ¬ above b a := by unfold above at *; omega

def absdiff (a b : Nat) : Nat := if a ≤ b then b - a else a - b
theorem absdiff_comm (a b : Nat) : absdiff a b = absdiff b a := by
  unfold absdiff; split <;> split <;> omega

def near (x1 y1 x2 y2 d : Nat) : Prop :=
  absdiff x1 x2 * absdiff x1 x2 + absdiff y1 y2 * absdiff y1 y2 < d * d
theorem near_symm (x1 y1 x2 y2 d : Nat) (h : near x1 y1 x2 y2 d) : near x2 y2 x1 y1 d := by
  unfold near at *; rw [absdiff_comm x2 x1, absdiff_comm y2 y1]; exact h

/-- Overlaps(IoU > p/q) as  p*union < q*inter : disjoint boxes never overlap. -/
def overlaps (p q inter union : Nat) : Prop := p * union < q * inter
theorem disjoint_no_overlap (p q union : Nat) : ¬ overlaps p q 0 union := by
  unfold overlaps; rw [Nat.mul_zero]; exact Nat.not_lt_zero _

/-! ## Zones: foot-point containment is monotone in the zone -/
def inZone (zx1 zy1 zx2 zy2 x y : Nat) : Prop := zx1 ≤ x ∧ x ≤ zx2 ∧ zy1 ≤ y ∧ y ≤ zy2
theorem zone_mono (a1 b1 a2 b2 c1 d1 c2 d2 x y : Nat)
    (hsub : c1 ≤ a1 ∧ d1 ≤ b1 ∧ a2 ≤ c2 ∧ b2 ≤ d2) (h : inZone a1 b1 a2 b2 x y) :
    inZone c1 d1 c2 d2 x y := by
  unfold inZone at *; omega

/-! ## Rule soundness & completeness (IOGP-style alert) -/
def ppeViolation (person inZone' wearing : Bool) : Bool := person && inZone' && !wearing
theorem ppe_sound (p z w : Bool) (h : ppeViolation p z w = true) :
    p = true ∧ z = true ∧ w = false := by
  revert h; cases p <;> cases z <;> cases w <;> decide
theorem ppe_complete (p z w : Bool) (hp : p = true) (hz : z = true) (hw : w = false) :
    ppeViolation p z w = true := by subst hp; subst hz; subst hw; rfl
/-- Wearing PPE can never raise a PPE alert (no false alert from a compliant worker). -/
theorem ppe_no_alert_if_wearing (p z : Bool) : ppeViolation p z true = false := by
  cases p <;> cases z <;> rfl

def lineOfFire (person forklift isNear : Bool) : Bool := person && forklift && isNear
theorem lof_sound (p f n : Bool) (h : lineOfFire p f n = true) : p = true ∧ f = true ∧ n = true := by
  revert h; cases p <;> cases f <;> cases n <;> decide

/-! ## Mondrian split-conformal, alpha = 1/30 :  k = ceil((n+1)*29/30) = ((n+1)*29 + 29) / 30
    The (1-alpha) quantile index is a valid order statistic iff n ≥ 29 = N_CAL_FORMAL_BOUND. -/
def sccpIndex (n : Nat) : Nat := ((n + 1) * 29 + 29) / 30
theorem sccp_index_valid (n : Nat) (h : 29 ≤ n) : sccpIndex n ≤ n := by unfold sccpIndex; omega
theorem sccp_index_pos (n : Nat) : 1 ≤ sccpIndex n := by unfold sccpIndex; omega
/-- The bound is tight: with 28 calibration objects the quantile index overflows. -/
theorem sccp_bound_tight : ¬ (sccpIndex 28 ≤ 28) := by unfold sccpIndex; omega
theorem sccp_valid_iff (n : Nat) : sccpIndex n ≤ n ↔ 29 ≤ n := by unfold sccpIndex; omega

/-! ## MCC is well-defined when every confusion marginal is non-empty -/
theorem mcc_den_pos (a b c d : Nat) (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) (hd : 0 < d) :
    0 < a * b * c * d := Nat.mul_pos (Nat.mul_pos (Nat.mul_pos ha hb) hc) hd

/-! ## Single-source soundness: on crisp truth values (0 or S) the compiled LTN
    connectives coincide with the Boolean semantics used by Datalog. -/
def toS : Bool → Nat
  | true => 1000
  | false => 0
theorem not_crisp (a : Bool) : 1000 - toS a = toS (!a) := by cases a <;> decide
theorem and_crisp (a b : Bool) : tprod (toS a) (toS b) = 1000 * toS (a && b) := by
  cases a <;> cases b <;> decide
theorem implies_crisp (a b : Bool) : reich (toS a) (toS b) = 1000 * toS (!a || b) := by
  cases a <;> cases b <;> decide
/-- The compiled PPE alert body, evaluated by LTN at scale S³, equals the Datalog rule. -/
theorem ppe_ltn_eq_datalog (p z w : Bool) :
    tprod (tprod (toS p) (toS z)) (1000 - toS w) = 1000000 * toS (ppeViolation p z w) := by
  cases p <;> cases z <;> cases w <;> decide
theorem lof_ltn_eq_datalog (p f n : Bool) :
    tprod (tprod (toS p) (toS f)) (toS n) = 1000000 * toS (lineOfFire p f n) := by
  cases p <;> cases f <;> cases n <;> decide

end NSYolox
