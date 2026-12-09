/-! Calibration lifecycle, focal-length identity, coverage accounting and the tamper debounce counter:
    the formal statements behind notebooks/vg360_rig_calibration (its LEAN_SRC + the tamper notebook's
    LEAN), mirrored by crates/vg360-calib/src/guard.rs (checked exhaustively there in a unit test). -/
/-
  VG360 camera calibration — formal statements behind the notebook.
  Core Lean 4 only (no Mathlib), so it checks in seconds.

  What is proved here:
    1. focal_from_orthogonal_vps  — the focal-length identity used by the VP solver
    2. classify_monotone          — more drift never maps to a better guard state
    3. worse_ge_left / observe_never_improves — drift observations only degrade state
    4. only_confirm_clears_invalid — INVALID returns to OK only via PROPOSE then CONFIRM
       invalid_observation_voids_proposal — a proposal made before the camera moved is void
    5. no_zone_alert_when_invalid — zone alerts are suppressed while INVALID
    6. coverage_partition         — blind cells + covered cells = walkable cells
    7. (namespace VG360.Tamper, from the tamper-detector notebook) debounce counter: bursts shorter
       than k never alarm, k sustained tamper checks always alarm, a clean check resets; DLT rows
  What is NOT proved here (tested numerically in the notebook instead): the RANSAC / least-squares /
  bundle-adjustment estimators, AprilTag corner localisation and the plane sweep, which are
  statistical procedures without a closed-form guarantee.
-/

namespace VG360

/-! ## 1. Focal length from two orthogonal vanishing points

Let p be the principal point and v₁, v₂ the vanishing points of two orthogonal 3D directions.
In camera coordinates the directions are d₁ = (x₁, y₁, f), d₂ = (x₂, y₂, f) with
xᵢ = (vᵢ − p).x, yᵢ = (vᵢ − p).y. Orthogonality d₁·d₂ = 0 reads x₁x₂ + y₁y₂ + f·f = 0.
Coordinates are integers here (sub-pixel units after fixed-point scaling); the algebra is the
same over the reals. -/

theorem focal_sq_linear (a b f2 : Int) (h : a + b + f2 = 0) : f2 = -(a + b) := by
  omega

theorem focal_from_orthogonal_vps (x1 y1 x2 y2 f : Int)
    (h : x1 * x2 + y1 * y2 + f * f = 0) : f * f = -(x1 * x2 + y1 * y2) :=
  focal_sq_linear (x1 * x2) (y1 * y2) (f * f) h

/-! ## 2. Calibration Guard states -/

inductive CalState where
  | ok
  | degraded
  | invalid
  deriving DecidableEq, Repr

def CalState.rank : CalState → Nat
  | .ok => 0
  | .degraded => 1
  | .invalid => 2

/-- Drift score in thousandths (the classifier probability × 1000) to state. -/
def classify (degradedAt invalidAt d : Nat) : CalState :=
  if invalidAt ≤ d then .invalid else if degradedAt ≤ d then .degraded else .ok

theorem classify_monotone (dA iA a b : Nat) (hab : a ≤ b) :
    (classify dA iA a).rank ≤ (classify dA iA b).rank := by
  unfold classify
  by_cases h1 : iA ≤ a
  · have h3 : iA ≤ b := Nat.le_trans h1 hab
    simp [h1, h3]
  · by_cases h2 : dA ≤ a
    · have h4 : dA ≤ b := Nat.le_trans h2 hab
      by_cases h3 : iA ≤ b <;> simp [h1, h2, h3, h4, CalState.rank]
    · by_cases h3 : iA ≤ b <;> by_cases h4 : dA ≤ b <;> simp [h1, h2, h3, h4, CalState.rank]

/-- The thresholds the notebook uses. -/
example : classify 300 700 650 = .degraded := by decide
example : classify 300 700 700 = .invalid := by decide
example : classify 300 700 299 = .ok := by decide

def worse (a b : CalState) : CalState := if b.rank ≤ a.rank then a else b

theorem worse_ge_left (a b : CalState) : a.rank ≤ (worse a b).rank := by
  cases a <;> cases b <;> decide

/-! ## 3. Camera calibration lifecycle -/

structure Cam where
  state : CalState
  pending : Bool
  deriving DecidableEq, Repr

inductive Ev where
  | observe (s : CalState)
  | propose
  | confirm
  deriving DecidableEq, Repr

/-- An INVALID observation (camera moved) also voids any pending proposal: a calibration
    proposed before the camera moved must never be confirmed afterwards. -/
def step (c : Cam) : Ev → Cam
  | .observe s => { state := worse c.state s, pending := c.pending && !decide (s = .invalid) }
  | .propose => { c with pending := true }
  | .confirm => if c.pending then ⟨.ok, false⟩ else c

theorem observe_never_improves (s o : CalState) (p : Bool) :
    s.rank ≤ (step ⟨s, p⟩ (.observe o)).state.rank := by
  cases s <;> cases o <;> cases p <;> decide

theorem only_confirm_clears_invalid (p : Bool) (e : Ev)
    (h : (step ⟨.invalid, p⟩ e).state = .ok) : e = .confirm ∧ p = true := by
  revert h
  cases p
  all_goals
    cases e with
    | observe s => cases s <;> decide
    | propose => decide
    | confirm => decide

theorem invalid_observation_voids_proposal (c : Cam) :
    (step c (.observe .invalid)).pending = false := by
  cases c with
  | mk st p => cases st <;> cases p <;> decide

def mayEmitZoneAlert : CalState → Bool
  | .invalid => false
  | _ => true

theorem no_zone_alert_when_invalid (s : CalState) (h : mayEmitZoneAlert s = true) :
    s ≠ .invalid := by
  intro hs
  subst hs
  simp [mayEmitZoneAlert] at h

/-- Lens health (slow dirt / fog on the lens, `LensHealth` in guard.rs) reports DEGRADED as an
    observation. It can never make a valid calibration INVALID or mute its zone alerts ... -/
theorem lens_degraded_keeps_zone_alerts (c : Cam) :
    c.state ≠ .invalid → mayEmitZoneAlert (step c (.observe .degraded)).state = true := by
  cases c with
  | mk st p => cases st <;> cases p <;> decide

/-- ... never voids a pending proposal ... -/
theorem lens_degraded_keeps_pending (c : Cam) :
    (step c (.observe .degraded)).pending = c.pending := by
  cases c with
  | mk st p => cases st <;> cases p <;> decide

/-- ... and stays flagged until a confirmation (a later OK observation does not clear it). -/
theorem lens_degraded_is_sticky (p : Bool) :
    (step (step ⟨.ok, p⟩ (.observe .degraded)) (.observe .ok)).state = .degraded := by
  cases p <;> decide

/-! ## 4. Coverage accounting: every walkable cell is either blind (0 cameras) or covered. -/

/-- Number of walkable cells seen by no camera (count = 0) and by at least one (count > 0). -/
def countBlind : List Nat → Nat
  | [] => 0
  | c :: t => (if c = 0 then 1 else 0) + countBlind t

def countCovered : List Nat → Nat
  | [] => 0
  | c :: t => (if c = 0 then 0 else 1) + countCovered t

theorem coverage_partition (l : List Nat) : countBlind l + countCovered l = l.length := by
  induction l with
  | nil => rfl
  | cons c t ih =>
    simp only [countBlind, countCovered, List.length_cons]
    -- both `if`s test the same `c = 0`; rewrite each explicitly instead of relying on `split`,
    -- whose behaviour on shared conditions changed between Lean versions (v4.24 splits both at once)
    by_cases h : c = 0
    · rw [if_pos h, if_pos h]; omega
    · rw [if_neg h, if_neg h]; omega

end VG360

#print axioms VG360.focal_from_orthogonal_vps
#print axioms VG360.classify_monotone
#print axioms VG360.only_confirm_clears_invalid
#print axioms VG360.invalid_observation_voids_proposal
#print axioms VG360.no_zone_alert_when_invalid
#print axioms VG360.lens_degraded_keeps_zone_alerts
#print axioms VG360.lens_degraded_keeps_pending
#print axioms VG360.lens_degraded_is_sticky
#print axioms VG360.coverage_partition

namespace VG360.Tamper

/-- Debounce counter, identical to Python `debounce`: consecutive tamper checks; alarm iff count ≥ k. -/
def count : Nat → List Bool → Nat
  | c, [] => c
  | c, b :: bs => count (if b then c + 1 else 0) bs

theorem count_le : ∀ (c : Nat) (l : List Bool), count c l ≤ c + l.length
  | c, [] => by simp [count]
  | c, true :: bs => by
      have ih := count_le (c + 1) bs
      simp [count] <;> omega
  | c, false :: bs => by
      have ih := count_le 0 bs
      simp [count] <;> omega

/-- No false alarm: a burst shorter than k (vibration hit, floodlight switch) can never raise the alarm. -/
theorem no_alarm_short_burst (k : Nat) (l : List Bool) (h : l.length < k) : count 0 l < k := by
  have := count_le 0 l; omega

theorem count_append : ∀ (c : Nat) (l m : List Bool), count c (l ++ m) = count (count c l) m
  | c, [], m => by simp [count]
  | c, b :: bs, m => by
      simp only [List.cons_append, count]
      exact count_append _ bs m

/-- Any clean check resets the counter. -/
theorem reset_on_clean (c : Nat) (l : List Bool) : count c (l ++ [false]) = 0 := by
  rw [count_append]; simp [count]

/-- Bounded latency: k sustained tamper checks always raise the alarm, from any history. -/
theorem sustained_triggers : ∀ (k c : Nat), count c (List.replicate k true) = c + k
  | 0, c => by simp [count]
  | k + 1, c => by
      have ih := sustained_triggers k (c + 1)
      simp [List.replicate, count, ih] <;> omega

theorem alarm_within_k (k : Nat) (hist : List Bool) :
    k ≤ count 0 (hist ++ List.replicate k true) := by
  rw [count_append, sustained_triggers]; omega

theorem dlt_row1 (h1 h2 h3 h7 h8 h9 x y u : Int)
    (hu : u * (h7*x + h8*y + h9) = h1*x + h2*y + h3) :
    -x*h1 - y*h2 - h3 + x*u*h7 + y*u*h8 + u*h9 = 0 := by grind

theorem dlt_row2 (h4 h5 h6 h7 h8 h9 x y v : Int)
    (hv : v * (h7*x + h8*y + h9) = h4*x + h5*y + h6) :
    -x*h4 - y*h5 - h6 + x*v*h7 + y*v*h8 + v*h9 = 0 := by grind

end VG360.Tamper
#print axioms VG360.Tamper.count_le
#print axioms VG360.Tamper.no_alarm_short_burst
#print axioms VG360.Tamper.count_append
#print axioms VG360.Tamper.reset_on_clean
#print axioms VG360.Tamper.sustained_triggers
#print axioms VG360.Tamper.alarm_within_k
#print axioms VG360.Tamper.dlt_row1
#print axioms VG360.Tamper.dlt_row2
