/-!
# Deck certificates (vg360-core `deck.rs`)

The integer ground map sends a 2x-scale foot pixel `(u, v)` to the deck point
`X = (n0*u + n1*v + n2) / (w0*u + w1*v + w2)` (integer, floor division, positive denominator) and
likewise `Y`. `deck.rs` certifies a fact under box jitter by evaluating the map only at the four corners
of the jitter box. This file proves, with the Lean kernel and core tactics only (`omega`, `grind`; no
Mathlib), that this is sound:

* `lf_cross`, `lf_between`: a linear-fractional function with a positive denominator lies between its
  values at the ends of an interval (cross-multiplied, no division);
* `ediv_mono`: floor division respects that order;
* `lin_pos_between`: a linear denominator positive at the ends is positive in between;
* `corners_bound`: over a box, `X` lies between its smallest and largest corner value;
* `hp_box_in`, `hp_box_out`: a half-plane holds (fails) on an axis box iff it holds (fails) at all corners;
* `wide`, `narrow`, `near_sound`, `far_sound`: the distance bounds used for `near`;
* `cauchy_schwarz2`, `grown_contains`: a zone grown by `g = ceil(sqrt(a^2+b^2) * D)` on each edge
  (`Zone::grown`) contains every point within distance `D` of the zone, so "near a zone" is "in the grown
  zone" and keeps the exact certificates above.
-/

namespace DeckCerts

theorem lf_cross (a b g d u u0 : Int) :
    (a*u+b)*(g*u0+d) - (a*u0+b)*(g*u+d) = (a*d-b*g)*(u-u0) := by grind

/-- A linear-fractional function lies between its values at the ends (cross-multiplied form). -/
theorem lf_between (a b g d u0 u u1 : Int) (h0 : u0 ≤ u) (h1 : u ≤ u1) :
    ((a*u0+b)*(g*u+d) ≤ (a*u+b)*(g*u0+d) ∧ (a*u+b)*(g*u1+d) ≤ (a*u1+b)*(g*u+d)) ∨
    ((a*u+b)*(g*u0+d) ≤ (a*u0+b)*(g*u+d) ∧ (a*u1+b)*(g*u+d) ≤ (a*u+b)*(g*u1+d)) := by
  have c0 := lf_cross a b g d u u0
  have c1 := lf_cross a b g d u1 u
  rcases Int.le_total 0 (a*d-b*g) with hd | hd
  · left
    have p0 : 0 ≤ (a*d-b*g)*(u-u0) := Int.mul_nonneg hd (by omega)
    have p1 : 0 ≤ (a*d-b*g)*(u1-u) := Int.mul_nonneg hd (by omega)
    constructor <;> omega
  · right
    have p0 : (a*d-b*g)*(u-u0) ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg hd (by omega)
    have p1 : (a*d-b*g)*(u1-u) ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg hd (by omega)
    constructor <;> omega

/-- Floor division (positive divisors) respects the cross-multiplied order. -/
theorem ediv_mono (a b c d : Int) (hb : 0 < b) (hd : 0 < d) (h : a*d ≤ c*b) : a / b ≤ c / d := by
  apply Int.le_ediv_of_mul_le hd
  have q : a / b * b ≤ a := Int.ediv_mul_le a (by omega)
  have q2 : a / b * b * d ≤ a * d := Int.mul_le_mul_of_nonneg_right q (by omega)
  have q3 : (a / b * d) * b ≤ c * b := by
    have : a / b * d * b = a / b * b * d := by grind
    omega
  exact Int.le_of_mul_le_mul_right q3 hb

/-- A linear function positive at both ends of an interval is positive inside it. -/
theorem lin_pos_between (g d u0 u u1 : Int) (h0 : u0 ≤ u) (h1 : u ≤ u1)
    (p0 : 0 < g*u0+d) (p1 : 0 < g*u1+d) : 0 < g*u+d := by
  rcases Int.le_total 0 g with hg | hg
  · have : g*u0 ≤ g*u := Int.mul_le_mul_of_nonneg_left h0 hg
    omega
  · have : g*u1 ≤ g*u := Int.mul_le_mul_of_nonpos_left hg h1
    omega

/-- The 1-D step: floor(N/W) at `u` lies between its values at `u0` and `u1`. -/
theorem fl_between (a b g d u0 u u1 : Int) (h0 : u0 ≤ u) (h1 : u ≤ u1)
    (p0 : 0 < g*u0+d) (p1 : 0 < g*u1+d) :
    min ((a*u0+b)/(g*u0+d)) ((a*u1+b)/(g*u1+d)) ≤ (a*u+b)/(g*u+d) ∧
    (a*u+b)/(g*u+d) ≤ max ((a*u0+b)/(g*u0+d)) ((a*u1+b)/(g*u1+d)) := by
  have pu := lin_pos_between g d u0 u u1 h0 h1 p0 p1
  rcases lf_between a b g d u0 u u1 h0 h1 with ⟨l, r⟩ | ⟨l, r⟩
  · have e1 := ediv_mono _ _ _ _ p0 pu l
    have e2 := ediv_mono _ _ _ _ pu p1 r
    omega
  · have e1 := ediv_mono _ _ _ _ pu p0 l
    have e2 := ediv_mono _ _ _ _ p1 pu r
    omega

/-- The ground map's coordinate at a 2x-scale foot point. -/
def G (n0 n1 n2 w0 w1 w2 u v : Int) : Int := (n0*u + n1*v + n2) / (w0*u + w1*v + w2)
def W (w0 w1 w2 u v : Int) : Int := w0*u + w1*v + w2

/-- Over a box with a positive denominator at its corners, a coordinate of the ground map lies between
its smallest and largest corner value (what `DeckMap::range2` computes). -/
theorem corners_bound (n0 n1 n2 w0 w1 w2 u0 u u1 v0 v v1 : Int)
    (hu0 : u0 ≤ u) (hu1 : u ≤ u1) (hv0 : v0 ≤ v) (hv1 : v ≤ v1)
    (c00 : 0 < W w0 w1 w2 u0 v0) (c10 : 0 < W w0 w1 w2 u1 v0)
    (c01 : 0 < W w0 w1 w2 u0 v1) (c11 : 0 < W w0 w1 w2 u1 v1) :
    let g := G n0 n1 n2 w0 w1 w2
    min (min (g u0 v0) (g u1 v0)) (min (g u0 v1) (g u1 v1)) ≤ g u v ∧
    g u v ≤ max (max (g u0 v0) (g u1 v0)) (max (g u0 v1) (g u1 v1)) := by
  simp only [G, W] at *
  -- in v at u0 and at u1, then in u at v
  have a0 := fl_between n1 (n0*u0+n2) w1 (w0*u0+w2) v0 v v1 hv0 hv1 (by grind) (by grind)
  have a1 := fl_between n1 (n0*u1+n2) w1 (w0*u1+w2) v0 v v1 hv0 hv1 (by grind) (by grind)
  have pu0 : 0 < w1*v + (w0*u0+w2) := lin_pos_between w1 (w0*u0+w2) v0 v v1 hv0 hv1 (by grind) (by grind)
  have pu1 : 0 < w1*v + (w0*u1+w2) := lin_pos_between w1 (w0*u1+w2) v0 v v1 hv0 hv1 (by grind) (by grind)
  have b := fl_between n0 (n1*v+n2) w0 (w1*v+w2) u0 u u1 hu0 hu1 (by grind) (by grind)
  have e1 : ∀ x y : Int, n0*x + n1*y + n2 = n1*y + (n0*x+n2) := by intros; grind
  have e2 : ∀ x y : Int, w0*x + w1*y + w2 = w1*y + (w0*x+w2) := by intros; grind
  have e3 : ∀ x y : Int, n0*x + n1*y + n2 = n0*x + (n1*y+n2) := by intros; grind
  have e4 : ∀ x y : Int, w0*x + w1*y + w2 = w0*x + (w1*y+w2) := by intros; grind
  simp only [e1, e2] at a0 a1 ⊢
  simp only [← e1, ← e2, e3, e4] at a0 a1 b ⊢
  omega

/-- A linear function on an interval is at most its value at one of the ends. -/
theorem lin_le_end (a x0 x x1 : Int) (h0 : x0 ≤ x) (h1 : x ≤ x1) : a*x ≤ a*x0 ∨ a*x ≤ a*x1 := by
  rcases Int.le_total 0 a with ha | ha
  · exact Or.inr (Int.mul_le_mul_of_nonneg_left h1 ha)
  · exact Or.inl (Int.mul_le_mul_of_nonpos_left ha h0)

theorem lin_ge_end (a x0 x x1 : Int) (h0 : x0 ≤ x) (h1 : x ≤ x1) : a*x0 ≤ a*x ∨ a*x1 ≤ a*x := by
  rcases Int.le_total 0 a with ha | ha
  · exact Or.inl (Int.mul_le_mul_of_nonneg_left h0 ha)
  · exact Or.inr (Int.mul_le_mul_of_nonpos_left ha h1)

/-- A half-plane that holds at the four corners of an axis box holds on the whole box. -/
theorem hp_box_in (a b c x0 x x1 y0 y y1 : Int) (hx0 : x0 ≤ x) (hx1 : x ≤ x1) (hy0 : y0 ≤ y) (hy1 : y ≤ y1)
    (k00 : a*x0 + b*y0 ≤ c) (k10 : a*x1 + b*y0 ≤ c) (k01 : a*x0 + b*y1 ≤ c) (k11 : a*x1 + b*y1 ≤ c) :
    a*x + b*y ≤ c := by
  rcases lin_le_end a x0 x x1 hx0 hx1 with p | p <;> rcases lin_le_end b y0 y y1 hy0 hy1 with q | q <;> omega

/-- A half-plane that fails at the four corners of an axis box fails on the whole box. -/
theorem hp_box_out (a b c x0 x x1 y0 y y1 : Int) (hx0 : x0 ≤ x) (hx1 : x ≤ x1) (hy0 : y0 ≤ y) (hy1 : y ≤ y1)
    (k00 : c < a*x0 + b*y0) (k10 : c < a*x1 + b*y0) (k01 : c < a*x0 + b*y1) (k11 : c < a*x1 + b*y1) :
    c < a*x + b*y := by
  rcases lin_ge_end a x0 x x1 hx0 hx1 with p | p <;> rcases lin_ge_end b y0 y y1 hy0 hy1 with q | q <;> omega

/-- Interval difference bounds (`wide` / `narrow` in `cert_deck_near`). -/
theorem wide (p0 p p1 q0 q q1 : Int) (hp0 : p0 ≤ p) (hp1 : p ≤ p1) (hq0 : q0 ≤ q) (hq1 : q ≤ q1) :
    p - q ≤ max (p1 - q0) (q1 - p0) ∧ q - p ≤ max (p1 - q0) (q1 - p0) := by omega

theorem narrow (p0 p p1 q0 q q1 : Int) (hp0 : p0 ≤ p) (hp1 : p ≤ p1) (hq0 : q0 ≤ q) (hq1 : q ≤ q1) :
    max (max (p0 - q1) (q0 - p1)) 0 ≤ p - q ∨ max (max (p0 - q1) (q0 - p1)) 0 ≤ q - p := by omega

theorem sq_le_of_abs_le (x X : Int) (h1 : x ≤ X) (h2 : -x ≤ X) : x*x ≤ X*X := by
  rcases Int.le_total 0 x with hx | hx
  · exact Int.mul_le_mul h1 h1 hx (by omega)
  · have : (-x)*(-x) ≤ X*X := Int.mul_le_mul h2 h2 (by omega) (by omega)
    grind

theorem sq_le_of_le_abs (k x : Int) (hk : 0 ≤ k) (h : k ≤ x ∨ k ≤ -x) : k*k ≤ x*x := by
  rcases h with h | h
  · exact Int.mul_le_mul h h hk (by omega)
  · have : k*k ≤ (-x)*(-x) := Int.mul_le_mul h h hk (by omega)
    grind

/-- `near` certificate: the largest possible distance is within `D`, so every jittered pair is near. -/
theorem near_sound (dx dy X Y D : Int) (hx : dx ≤ X ∧ -dx ≤ X) (hy : dy ≤ Y ∧ -dy ≤ Y)
    (h : X*X + Y*Y ≤ D*D) : dx*dx + dy*dy ≤ D*D := by
  have := sq_le_of_abs_le dx X hx.1 hx.2
  have := sq_le_of_abs_le dy Y hy.1 hy.2
  omega

/-- not-`near` certificate: the smallest possible distance exceeds `D`, so no jittered pair is near. -/
theorem far_sound (dx dy kx ky D : Int) (hkx : 0 ≤ kx) (hky : 0 ≤ ky)
    (hx : kx ≤ dx ∨ kx ≤ -dx) (hy : ky ≤ dy ∨ ky ≤ -dy) (h : D*D < kx*kx + ky*ky) : D*D < dx*dx + dy*dy := by
  have := sq_le_of_le_abs kx dx hkx hx
  have := sq_le_of_le_abs ky dy hky hy
  omega

theorem sq_nonneg' (x : Int) : 0 ≤ x*x := by
  rcases Int.le_total 0 x with h | h
  · exact Int.mul_nonneg h h
  · have : 0 ≤ (-x)*(-x) := Int.mul_nonneg (by omega) (by omega)
    grind

/-- Cauchy–Schwarz in the plane, as an integer identity. -/
theorem cauchy_schwarz2 (a b x y : Int) : (a*x + b*y)*(a*x + b*y) ≤ (a*a + b*b)*(x*x + y*y) := by
  have h : (a*a + b*b)*(x*x + y*y) - (a*x + b*y)*(a*x + b*y) = (a*y - b*x)*(a*y - b*x) := by grind
  have : 0 ≤ (a*y - b*x)*(a*y - b*x) := sq_nonneg' _
  omega

/-- A point `p` within distance `D` of a point `q` that satisfies the half-plane `a*x + b*y ≤ c`
satisfies the grown half-plane `a*x + b*y ≤ c + g`, when `g ≥ 0` and `g*g ≥ (a^2 + b^2) * D^2`. -/
theorem grown_contains (a b c g D px py qx qy : Int) (hq : a*qx + b*qy ≤ c) (hg : 0 ≤ g)
    (hgD : (a*a + b*b)*(D*D) ≤ g*g) (hd : (px-qx)*(px-qx) + (py-qy)*(py-qy) ≤ D*D) :
    a*px + b*py ≤ c + g := by
  have cs := cauchy_schwarz2 a b (px-qx) (py-qy)
  have hab : 0 ≤ a*a + b*b := by have := sq_nonneg' a; have := sq_nonneg' b; omega
  have m : (a*a + b*b)*((px-qx)*(px-qx) + (py-qy)*(py-qy)) ≤ (a*a + b*b)*(D*D) := Int.mul_le_mul_of_nonneg_left hd hab
  -- s := a*(px-qx) + b*(py-qy) has s*s ≤ g*g, so s ≤ g
  have hs : (a*(px-qx) + b*(py-qy))*(a*(px-qx) + b*(py-qy)) ≤ g*g := by omega
  have hle : a*(px-qx) + b*(py-qy) ≤ g := by
    by_cases h : a*(px-qx) + b*(py-qy) ≤ g
    · exact h
    · exfalso
      have hlt : g < a*(px-qx) + b*(py-qy) := by omega
      have h1 : g*g ≤ g*(a*(px-qx) + b*(py-qy)) := Int.mul_le_mul_of_nonneg_left (by omega) hg
      have h2 : g*(a*(px-qx) + b*(py-qy)) < (a*(px-qx) + b*(py-qy))*(a*(px-qx) + b*(py-qy)) :=
        Int.mul_lt_mul_of_pos_right hlt (by omega)
      omega
  have e : a*px + b*py = (a*qx + b*qy) + (a*(px-qx) + b*(py-qy)) := by grind
  omega

end DeckCerts
