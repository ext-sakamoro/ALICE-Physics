//! Oracles for `split_block`: a ball between the two arms of a slit block. What is expected is
//! written here from the formula, in `f64`.
//!
//! | what | expected from |
//! |---|---|
//! | place of contact | a search down the block's own face for the place where ball and edge lean the same |
//! | push down without friction | the change of bending and splitting with the way, by differences |
//! | crack in balance | the energy set free for a length of crack, from the opening between the arms |
//! | friction | the forces on one contact, resolved by its angle |
//! | rubbing | the force on the face times the way along the face |
//! | jammed at the first touch | the friction cone against the corner, or against the notch's face |
//! | falling apart | the energy of two beams less the splitting of what is left |
//! | friction that closes later | the leans along the whole way, by the walk down the block's own face |
//! | limits | both sides of every one |
#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 closed forms of the arms and the place of contact"
)]

use alice_physics_core::math::Fix128;
use alice_physics_core::split_block::{
    SplitArms, SplitBlock, SplitBlockConfig, SplitBlockError, SplitTouch,
};

/// A 2⁻³⁰ part past a limit: far more than the rounding of a decimal number.
const BEYOND: f64 = 1.0 + 1.0 / 1_073_741_824.0;

fn fix(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

/// Writes one number into a plain set of values.
type Change = fn(&mut Plain, f64);

/// A block in plain numbers.
#[derive(Clone, Copy, Debug)]
struct Plain {
    arm: f64,
    width: f64,
    height: f64,
    notch: f64,
    notch_depth: f64,
    cut: f64,
    stiffness: f64,
    toughness: f64,
    density: f64,
    strength: f64,
    friction: f64,
    mass: f64,
    radius: f64,
}

/// Arms of 10 mm, a cut of 190 mm and a steel ball of 18.5 mm.
const USUAL: Plain = Plain {
    arm: 0.01,
    width: 0.005,
    height: 0.3,
    notch: 0.008_325,
    notch_depth: 0.015,
    cut: 0.19,
    stiffness: 1.82e9,
    toughness: 380.0,
    density: 1190.0,
    strength: 7.0e7,
    friction: 0.24,
    mass: 0.2082,
    radius: 0.0185,
};

impl Plain {
    fn config(&self) -> SplitBlockConfig {
        SplitBlockConfig {
            arm: fix(self.arm),
            width: fix(self.width),
            height: fix(self.height),
            notch: fix(self.notch),
            notch_depth: fix(self.notch_depth),
            cut: fix(self.cut),
            stiffness: fix(self.stiffness),
            toughness: fix(self.toughness),
            density: fix(self.density),
            strength: fix(self.strength),
            friction: fix(self.friction),
        }
    }

    fn arms(&self) -> Result<SplitArms, SplitBlockError> {
        SplitBlock::new(&self.config())?.with_ball(fix(self.mass), fix(self.radius))
    }

    /// `E I` of one arm.
    fn bend(&self) -> f64 {
        self.stiffness * self.width * self.arm.powi(3) / 12.0
    }

    /// Length of arms opened by `w` on each side with the crack in balance: the energy set free
    /// for a length of crack, `3 E H³ Δ² / (16 C⁴)` with `Δ = 2 w`, is the toughness.
    fn balance(&self, w: f64) -> f64 {
        let set_free = 3.0 * self.stiffness * self.arm.powi(3) * (2.0 * w).powi(2) / 16.0;
        (set_free / self.toughness).powf(0.25)
    }

    /// Whether some lean up to 64 lets two arms split to the block's end hold a ball whose centre
    /// is `down` below the top: there the bent beams lean at least as much as the contact asks.
    fn balances_at_the_end(&self, down: f64) -> bool {
        (1..=512).any(|i| {
            let lean = 64.0 * (f64::from(i) / 512.0).powi(2);
            let upright = 1.0 / (1.0 + lean * lean).sqrt();
            let depth = down + self.radius * lean * upright;
            let notch = (1.0 - depth.max(0.0) / self.notch_depth).max(0.0);
            let open = (self.radius * upright - self.notch * notch).max(0.0);
            let face = if notch > 0.0 {
                self.notch / self.notch_depth
            } else {
                0.0
            };
            let arm = self.height - depth + 0.677 * self.arm;
            depth >= 0.0 && arm > 0.0 && (lean - face) * arm >= 1.5 * open
        })
    }

    /// Which piece of the edge a depth is on (top edge, notch's face, its lower edge, below it),
    /// and the least and the greatest lean with which a ball can lie there on arms that `bent`
    /// leans over by themselves. Told by the place alone: on a face there is one lean, on an edge
    /// every one between those of the two faces that meet there.
    fn leans_at_rest(&self, depth: f64, bent: f64) -> (usize, f64, f64) {
        let notch = bent + self.notch / self.notch_depth;
        if depth < 1e-12 {
            (0, notch, f64::INFINITY)
        } else if depth < self.notch_depth - 1e-12 {
            (1, notch, notch)
        } else if depth <= self.notch_depth + 1e-12 {
            (2, bent, notch)
        } else {
            (3, bent, bent)
        }
    }

    /// Depth, opening and tip at the contact: the face of the block is followed downwards from
    /// the top until the ball's surface leans no more than the edge.
    fn face(&self, down: f64, tip: f64) -> (f64, f64, f64) {
        let at = |y: f64, below: bool| {
            let under = y - down;
            let half = (self.radius * self.radius - under * under).max(0.0).sqrt();
            let gap = self.notch * (1.0 - y / self.notch_depth).max(0.0);
            let open = (half - gap).max(0.0);
            let arm = (tip - y + 0.677 * self.arm).max(self.balance(open));
            let face = if below {
                0.0
            } else {
                self.notch / self.notch_depth
            };
            let lean = face + if open > 0.0 { 1.5 * open / arm } else { 0.0 };
            // the ball's surface leans by under / half; without a division
            (under - lean * half, open, arm)
        };
        let (mut low, mut high) = (0.0, down + self.radius);
        let mut below = false;
        if at(0.0, false).0 < 0.0 {
            if at(self.notch_depth, false).0 < 0.0 {
                low = self.notch_depth;
                below = true;
            } else {
                high = self.notch_depth;
            }
            if !below || at(low, true).0 < 0.0 {
                for _ in 0..200 {
                    let y = f64::midpoint(low, high);
                    if at(y, below).0 < 0.0 {
                        low = y;
                    } else {
                        high = y;
                    }
                }
            }
        }
        let (_, open, arm) = at(low, below);
        (low, open, (low + arm - 0.677 * self.arm).max(tip))
    }
}

/// Numbers in `0..1`, the same on every run.
struct Dice(u64);

impl Dice {
    fn part(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.part()
    }

    fn scaled(&mut self, low: f64, high: f64) -> f64 {
        low * (high / low).powf(self.part())
    }

    /// A block and a ball that may or may not be taken.
    fn block(&mut self) -> Plain {
        let arm = self.scaled(0.004, 0.03);
        let radius = arm * self.between(0.5, 2.2);
        let notch = (radius * self.between(0.2, 0.9)).min(arm * 0.95);
        let notch_depth = notch * self.between(0.7, 2.5);
        let cut = notch_depth + arm * self.between(6.0, 20.0);
        Plain {
            arm,
            width: arm * self.between(0.3, 1.2),
            height: cut + arm * self.between(5.0, 20.0),
            notch,
            notch_depth,
            cut,
            stiffness: self.scaled(5e8, 7e10),
            toughness: self.scaled(50.0, 2000.0),
            density: self.between(500.0, 3000.0),
            strength: 1e12,
            friction: self.between(0.0, 0.6),
            mass: self.scaled(0.005, 1.0),
            radius,
        }
    }
}

fn apart(a: f64, b: f64) -> f64 {
    (a - b).abs()
}

fn plain(at: &SplitTouch) -> [f64; 5] {
    [at.depth, at.open, at.lean, at.arm, at.tip].map(Fix128::to_f64)
}

#[test]
fn a_ball_touches_where_it_leans_like_the_edge() {
    let mut dice = Dice(11);
    // at the top corner, on the notch's face, at its lower corner, on the arm below
    let mut seen = [0_u32; 4];
    let (mut grown, mut face_first) = (0_u32, 0_u32);
    for i in 0..3000 {
        let mut p = dice.block();
        if i % 3 == 0 {
            // a flat notch: the ball meets its face before its corner
            p.notch_depth = p.notch * dice.scaled(0.25, 0.7);
        }
        let Ok(arms) = p.arms() else { continue };
        let first = arms.first_touch().to_f64();
        let down = first + (p.notch_depth + p.radius) * dice.scaled(1e-4, 1.5);
        let tip = p.cut + (p.height - p.cut) * dice.part() * 0.3;
        let (depth, open, end) = p.face(down, tip);
        if end > p.height {
            continue;
        }
        let at = arms
            .touch(fix(down), fix(tip))
            .expect("below the first touch");
        let [d, w, t, c, a] = plain(&at);
        // 64 halvings of a lean under 20 leave 1e-18, rounding in f64 some 1e-15 of a metre;
        // the place where the tip starts to go is a square root flat, so 1e-10
        assert!(apart(d, depth) < 1e-10, "{p:?} {down} depth {d} {depth}");
        assert!(apart(w, open) < 1e-10, "{p:?} {down} open {w} {open}");
        assert!(apart(a, end) < 1e-9, "{p:?} {down} tip {a} {end}");
        assert!(apart(c, end - depth + 0.677 * p.arm) < 1e-9);
        // the contact lies on the ball
        assert!(apart(d - down, p.radius * t / t.hypot(1.0)) < 1e-12);
        grown += u32::from(end > tip + 1e-9);
        let corner = (p.radius * p.radius - p.notch * p.notch).sqrt() / p.notch;
        face_first += u32::from(end > tip + 1e-9 && p.notch / p.notch_depth > corner);
        seen[if d < 1e-12 {
            0
        } else if apart(d, p.notch_depth) < 1e-12 {
            2
        } else {
            1 + 2 * usize::from(d > p.notch_depth)
        }] += 1;
    }
    println!(
        "compared by place {seen:?}, with the crack going on {grown}, {face_first} of them touched \
         on the notch's face first"
    );
    assert!(
        seen.iter().all(|n| *n >= 20) && grown >= 100 && face_first >= 40,
        "{seen:?} {grown} {face_first}"
    );
}

#[test]
fn nothing_is_touched_above_the_first_touch() {
    let mut dice = Dice(5);
    let mut compared = [0_u32; 2];
    for _ in 0..400 {
        let mut p = dice.block();
        if compared[1] < 20 {
            // a steep notch: the ball meets its faces before its edge
            p.notch_depth = p.notch * 0.3;
        }
        let Ok(arms) = p.arms() else { continue };
        let first = arms.first_touch().to_f64();
        // the gap between the ball and the two straight faces, closest at the corner or square
        // to the face
        let slant = p.notch.hypot(p.notch_depth);
        let corner = -(p.radius * p.radius - p.notch * p.notch).sqrt();
        let square = p.notch_depth - p.radius * slant / p.notch;
        let under = square + p.radius * p.notch / slant;
        let expected = if under > 0.0 { square } else { corner };
        assert!(apart(first, expected) < 1e-12, "{p:?} {first} {expected}");
        assert!(arms.touch(fix(first - 1e-9), fix(p.cut)).is_none());
        let at = arms.touch(fix(first + 1e-9), fix(p.cut)).expect("a touch");
        assert!(at.open.to_f64() < 1e-7 && at.tip == fix(p.cut));
        compared[usize::from(under > 0.0)] += 1;
    }
    println!(
        "compared: edge first {}, face first {}",
        compared[0], compared[1]
    );
    assert!(compared.iter().all(|n| *n >= 20), "{compared:?}");
}

#[test]
fn the_push_is_what_bending_and_splitting_take() {
    let mut dice = Dice(23);
    let mut compared = [0_u32; 2];
    for _ in 0..3000 {
        let mut p = dice.block();
        p.friction = 0.0;
        let Ok(arms) = p.arms() else { continue };
        let first = arms.first_touch().to_f64();
        let step = 1e-6;
        let down = first + (p.notch_depth + p.radius) * dice.between(0.02, 1.4);
        let cut = fix(p.cut);
        let spent = |s: f64| {
            let at = arms.touch(fix(s), cut).expect("below the first touch");
            let split = p.toughness * p.width * (at.tip.to_f64() - p.cut);
            (arms.held(&at).to_f64() + split, at)
        };
        let ((before, a), (after, b)) = (spent(down - step), spent(down + step));
        // not across a corner of the face, where the push jumps, nor past the block's end
        let corner = |y: f64| y < 1e-12 || apart(y, p.notch_depth) < 1e-12;
        let (ya, yb) = (a.depth.to_f64(), b.depth.to_f64());
        let side = |y: f64| y > p.notch_depth;
        let grown = |t: &SplitTouch| t.tip > cut;
        if corner(ya) != corner(yb)
            || (!corner(ya) && side(ya) != side(yb))
            || grown(&a) != grown(&b)
            || b.tip.to_f64() > p.height - 1e-3
        {
            continue;
        }
        let at = arms.touch(fix(down), cut).expect("below the first touch");
        let push = arms.down(&at).expect("no friction, no jam").to_f64();
        let expected = (after - before) / (2.0 * step);
        // differences over 2 µm in millimetres of geometry: (2e-6 / 1e-3)², and f64's last places
        let allowed = 1e-5 * expected.abs() + 1e-7;
        assert!(
            apart(push, expected) < allowed,
            "{p:?} {down} {push} {expected}"
        );
        assert_eq!(
            arms.down(&at),
            Some(arms.up(&at)),
            "without friction up is down"
        );
        compared[usize::from(grown(&at))] += 1;
    }
    println!(
        "compared: crack at rest {}, going on {}",
        compared[0], compared[1]
    );
    assert!(compared.iter().all(|n| *n >= 100), "{compared:?}");
}

#[test]
fn bent_arms_hold_the_energy_of_two_beams() {
    let arms = USUAL.arms().expect("the usual block");
    let mut compared = 0;
    for i in 0..40 {
        let down = -0.016 + 0.002 * f64::from(i);
        let Some(at) = arms.touch(fix(down), fix(USUAL.cut)) else {
            continue;
        };
        let [_, w, _, c, tip] = plain(&at);
        // each arm: a beam held at one end, 3 E I w / C³ at the other
        let press = 3.0 * USUAL.bend() * w / c.powi(3);
        assert!(apart(arms.press(&at).to_f64(), press) < 1e-9 * press + 1e-12);
        assert!(apart(arms.held(&at).to_f64(), press * w) < 1e-9 * press * w + 1e-12);
        if tip > USUAL.cut {
            let set_free =
                3.0 * USUAL.stiffness * USUAL.arm.powi(3) * (2.0 * w).powi(2) / (16.0 * c.powi(4));
            assert!(apart(set_free, USUAL.toughness) < 1e-6 * USUAL.toughness);
            compared += 1;
        }
    }
    assert!(compared >= 10, "with the crack going on: {compared}");
}

#[test]
fn friction_is_the_balance_of_one_contact() {
    let mut dice = Dice(31);
    let (mut free, mut stuck) = (0, 0);
    for _ in 0..1500 {
        let mut p = dice.block();
        p.friction = dice.between(0.01, 2.0);
        let Ok(arms) = p.arms() else { continue };
        let first = arms.first_touch().to_f64();
        let down = first + (p.notch_depth + p.radius) * dice.between(0.02, 1.4);
        let at = arms
            .touch(fix(down), fix(p.cut))
            .expect("below the first touch");
        let angle = at.lean.to_f64().atan();
        let press = arms.press(&at).to_f64();
        // normal force n and friction f along the face: n cos − f sin is what the arm takes
        // sideways, both faces carry 2 (n sin + f cos)
        let sideways = angle.cos() - p.friction * angle.sin();
        let Some(push) = arms.down(&at) else {
            assert!(sideways < 1e-12, "{p:?} {down} {sideways}");
            stuck += 1;
            continue;
        };
        assert!(sideways > 0.0);
        let n = press / sideways;
        let expected = 2.0 * n * (angle.sin() + p.friction * angle.cos());
        assert!(apart(push.to_f64(), expected) < 1e-6 * expected + 1e-9);
        let n = press / (angle.cos() + p.friction * angle.sin());
        let expected = 2.0 * n * (angle.sin() - p.friction * angle.cos());
        assert!(apart(arms.up(&at).to_f64(), expected) < 1e-9 * press + 1e-12);
        free += 1;
    }
    println!("compared: moving {free}, jammed {stuck}");
    assert!(free >= 100 && stuck >= 20, "{free} {stuck}");
}

#[test]
fn rubbing_is_the_force_along_the_face_times_the_way_along_it() {
    let mut dice = Dice(37);
    let (mut free, mut stuck) = (0, 0);
    for _ in 0..1500 {
        let mut p = dice.block();
        p.friction = dice.between(0.01, 2.0);
        let Ok(arms) = p.arms() else { continue };
        let first = arms.first_touch().to_f64();
        let down = first + (p.notch_depth + p.radius) * dice.between(0.02, 1.4);
        let at = arms
            .touch(fix(down), fix(p.cut))
            .expect("below the first touch");
        let angle = at.lean.to_f64().atan();
        let press = arms.press(&at).to_f64();
        // two faces, each slides 1 / cos for a metre of way down or up
        let along = 2.0 * p.friction / angle.cos();
        let up = along * press / (angle.cos() + p.friction * angle.sin());
        assert!(apart(arms.rubbed_up(&at).to_f64(), up) < 1e-9 * up + 1e-12);
        let sideways = angle.cos() - p.friction * angle.sin();
        let Some(rubbed) = arms.rubbed_down(&at) else {
            assert!(sideways < 1e-12, "{p:?} {down} {sideways}");
            stuck += 1;
            continue;
        };
        let expected = along * press / sideways;
        assert!(
            apart(rubbed.to_f64(), expected) < 1e-6 * expected + 1e-9,
            "{p:?} {down} {rubbed:?} {expected}"
        );
        // what goes in and does not rub away bends and splits: 2 P T for a metre
        let bends = 2.0 * press * at.lean.to_f64();
        let goes_in = arms.down(&at).expect("not jammed").to_f64();
        assert!(apart(goes_in - rubbed.to_f64(), bends) < 1e-6 * goes_in + 1e-9);
        free += 1;
    }
    println!("compared: moving {free}, jammed {stuck}");
    assert!(free >= 100 && stuck >= 20, "{free} {stuck}");
}

#[test]
fn a_ball_jams_where_the_friction_cone_holds_it() {
    let mut dice = Dice(43);
    // on the top corner and on the notch's face, moving and jammed
    let mut compared = [[0_u32; 2]; 2];
    for _ in 0..3000 {
        let mut p = dice.block();
        p.notch_depth = p.notch * dice.scaled(0.3, 2.5);
        // the corner is met at the angle whose sine is the height over the radius
        let corner = (p.notch / p.radius).acos();
        let face = (p.notch / p.notch_depth).atan();
        let limit = (std::f64::consts::FRAC_PI_2 - corner.max(face)).tan();
        p.friction =
            limit * (1.0 + dice.scaled(1e-6, 0.5) * if dice.part() < 0.5 { -1.0 } else { 1.0 });
        let Ok(arms) = p.arms() else { continue };
        let jammed = p.friction > limit;
        assert_eq!(arms.jams(), jammed, "{p:?} {limit}");
        compared[usize::from(face > corner)][usize::from(jammed)] += 1;
    }
    println!("compared: corner and face, moving and jammed {compared:?}");
    assert!(compared.iter().flatten().all(|n| *n >= 50), "{compared:?}");
}

#[test]
fn a_hand_may_let_go_down_to_where_two_thicknesses_are_left() {
    // by hand, the usual block: below the notch T⁴ (1 + T²) = (3 R / 4)² Γ B / (E I) gives
    // T = 0.14740, an opening of 18.302 mm and C = 186.25 mm. The tip may come down to
    // 280 mm, so the contact lies at 280 - 186.25 + 6.77 = 100.52 mm and the centre
    // R T / sqrt(1 + T²) = 2.70 mm above it
    let arms = USUAL.arms().expect("the usual block");
    let line = arms.deepest_by_hand().to_f64();
    assert!(apart(line, 0.097_825) < 1e-6, "{line}");

    // oracle: the contact itself, found at a place and not by this line: a hair above it the
    // crack leaves two thicknesses, a hair below it doesn't
    let mut dice = Dice(53);
    let hair = 1e-9;
    let (mut on, mut longer) = ([0; 4], 0);
    for p in (0..3000).map(|_| dice.block()) {
        let Ok(arms) = p.arms() else { continue };
        let first = arms.first_touch().to_f64();
        let tip_at = |down: f64| {
            arms.touch(fix(down), fix(p.cut))
                .map_or(p.cut, |at| at.tip.to_f64())
        };
        let last = 2.0f64.mul_add(-p.arm, p.height);
        let line = arms.deepest_by_hand().to_f64();
        assert!(line > first, "{p:?} {line}");
        assert!(tip_at(line - hair) < last, "{p:?} {line}");
        assert!(tip_at(line + hair) > last, "{p:?} {line}");
        let at = arms.touch(fix(line), fix(p.cut)).expect("touches");
        let depth = at.depth.to_f64();
        on[if depth < hair {
            0
        } else if depth < p.notch_depth - hair {
            1
        } else if depth < p.notch_depth + hair {
            2
        } else {
            3
        }] += 1;
        // a cut that is already longer counts in place of balance, at any place
        let down = fix(f64::midpoint(first, line));
        assert!(arms.may_let_go(down, fix(p.cut)));
        assert!(arms.may_let_go(down, fix(last - hair)));
        assert!(!arms.may_let_go(down, fix(last + hair)));
        assert!(!arms.may_let_go(fix(line + hair), fix(p.cut)));
        longer += 1;
    }
    println!("compared: top edge, face, lower edge, below {on:?}, longer cuts {longer}");
    assert!(
        on.iter().all(|n| *n >= 10) && longer >= 500,
        "{on:?} {longer}"
    );
}

#[test]
fn a_block_falls_apart_with_two_thicknesses_left() {
    let mut dice = Dice(47);
    let mut blocks = vec![USUAL];
    blocks.extend((0..400).map(|_| dice.block()));
    let (mut whole, mut fallen, mut ended, mut gone, mut short) = (0, 0, 0, 0, 0);
    let mut resting = [0; 4];
    for p in &blocks {
        let Ok(arms) = p.arms() else { continue };
        let first = arms.first_touch().to_f64();
        for i in 1..=60 {
            let down = first + (p.height - first) * f64::from(i) / 60.0;
            let found = arms.touch(fix(down), fix(p.cut));
            // nothing is touched exactly where no lean up to 64 gives a balance
            assert_eq!(found.is_some(), p.balances_at_the_end(down), "{p:?} {down}");
            let Some(at) = found else {
                // by hand: below the notch the arms hold the ball at a lean T with
                // `T (D + R (1 - sin)) = 3/2 R cos`, `D` what is left of the arm below the ball.
                // For D <= 0 there is none, for a small D it is T² = R / D, and 64² = 4096
                let left = p.height + 0.677 * p.arm - down - p.radius;
                assert!(left < p.radius / 4096.0 * 1.001, "{p:?} {down} {left}");
                gone += 1;
                continue;
            };
            assert!(at.arm > Fix128::ZERO, "{p:?} {down} {at:?}");
            let tip = at.tip.to_f64();
            let left = p.height - tip;
            if apart(left, 2.0 * p.arm) < 1e-9 {
                continue;
            }
            let Some(rest) = arms.falls_apart(&at) else {
                assert!(left > 2.0 * p.arm, "{p:?} {down} {left}");
                whole += 1;
                continue;
            };
            assert!(left < 2.0 * p.arm, "{p:?} {down} {left}");
            let [_, w, _, c, _] = plain(&at);
            short += u32::from(c < p.arm);
            // past the end the ball still rests on the arms only where they can hold it. On a
            // face the lean is that of two bent beams, 3 W / (2 C), in the notch plus the
            // notch's own; on an edge it lies between those of the faces that meet there
            if left < 1e-12 {
                let (place, least, most) = p.leans_at_rest(at.depth.to_f64(), 1.5 * w / c);
                let allowed = 1e-9 * p.radius;
                let off = |lean: f64| (least - lean).max(lean - most) * c;
                assert!(off(at.lean.to_f64()) < allowed, "{p:?} {down} {at:?}");
                // on an edge that is a range: the ball itself tells which lean it is
                let on_ball = |lean: f64| p.radius * lean / lean.hypot(1.0);
                let below = at.depth.to_f64() - down;
                assert!(
                    apart(below, on_ball(at.lean.to_f64())) < 1e-12,
                    "{p:?} {down} {at:?}"
                );
                // on the lower edge a lean half way between the two is seen
                assert!(
                    place != 2 || apart(below, on_ball(f64::midpoint(least, most))) > 1e-12,
                    "{p:?} {down} {at:?}"
                );
                // a lean just outside is seen; on the top edge none is too great
                let hair = 2.0 * allowed / c;
                assert!(off(least - hair) > allowed, "{p:?} {down} {at:?}");
                assert!(
                    place == 0 || off(most + hair) > allowed,
                    "{p:?} {down} {at:?}"
                );
                resting[place] += 1;
            }
            let held = 3.0 * p.bend() * w * w / c.powi(3);
            let split = p.toughness * p.width * left;
            assert!(apart(rest.split.to_f64(), split) < 1e-9 * split + 1e-12);
            // the cube of a short arm keeps fewer digits: its last place is 2^-64
            let digits = 1e-9 + 2f64.powi(-62) / c.powi(3);
            assert!(
                apart(rest.lost.to_f64(), held - split) < digits * held + 1e-12,
                "{p:?} {down} {at:?}"
            );
            fallen += 1;
            ended += u32::from(left < 1e-12);
        }
    }
    println!(
        "compared: whole {whole}, fallen apart {fallen}, split to the end {ended}, \
         arm shorter than its thickness {short}, passed {gone}; split to the end by place: \
         top edge, face, lower edge, below {resting:?}"
    );
    assert!(whole >= 1000 && fallen >= 500 && ended >= 100 && gone >= 100 && short >= 100);
    assert!(resting.iter().all(|n| *n >= 20), "{resting:?}");

    // the usual block by hand, at the moment it falls apart: 3 E I = 2.275 N m², an opening of
    // 18.3 mm, 9 E I W / (Γ B) = 0.0657 m² and so C = 185.9 mm hold 0.1179 J; the last 20 mm
    // cost 0.038 J
    let arms = USUAL.arms().expect("the usual block");
    let (mut low, mut high) = (0.0, USUAL.height);
    for _ in 0..50 {
        let down = f64::midpoint(low, high);
        let at = arms.touch(fix(down), fix(USUAL.cut)).expect("touches");
        if arms.falls_apart(&at).is_some() {
            high = down;
        } else {
            low = down;
        }
    }
    let at = arms.touch(fix(high), fix(USUAL.cut)).expect("touches");
    let rest = arms.falls_apart(&at).expect("falls apart");
    println!("the usual block: {rest:?}");
    assert!(apart(rest.split.to_f64(), 0.038) < 1e-6);
    assert!(apart(rest.lost.to_f64(), 0.0799) < 2e-4);
}

#[test]
fn the_fastest_ball_takes_the_arms_swing() {
    let mut dice = Dice(41);
    let (mut short, mut long) = (0, 0);
    for i in 0..600 {
        let mut p = dice.block();
        if i % 2 == 0 {
            // tough and stiff: the crack runs on past the cut when the arms are open
            p.toughness = 50.0;
            p.stiffness = 7e10;
        }
        let Ok(arms) = p.arms() else { continue };
        let balance = p.balance(p.radius);
        let old = p.cut + 0.677 * p.arm;
        let arm = balance.max(old);
        // from the first touch at the top edge to fully open, over C² √(ρ B H / (E I))
        let swing = arm * arm * (p.density * p.width * p.arm / p.bend()).sqrt();
        let way = (p.radius * p.radius - p.notch * p.notch).sqrt();
        let fastest = arms.fastest(fix(p.cut)).to_f64();
        assert!(
            apart(way / fastest / swing, 0.715) < 1e-9,
            "{p:?} {fastest}"
        );
        if balance > old {
            short += 1;
            // then stiffness and radius drop out
            let closed = (1.0 - (p.notch / p.radius).powi(2)).sqrt()
                * (p.toughness / (p.density * p.arm)).sqrt()
                / (3.0 * 0.715);
            assert!(apart(fastest, closed) < 1e-9 * closed);
        } else {
            long += 1;
        }
    }
    println!("compared: crack going on {short}, cut longer {long}");
    assert!(short >= 20 && long >= 20, "{short} {long}");
}

/// One number moved to a limit and past it.
type Case = (&'static str, fn(&mut Plain, f64), f64, f64, SplitBlockError);

#[test]
fn every_limit_lets_its_own_value_in_and_refuses_the_next() {
    use SplitBlockError as E;
    let up = BEYOND;
    let low = 1.0 / BEYOND;
    let cases: &[Case] = &[
        ("arm", |p, x| p.arm = x, 0.001, low, E::Arm),
        ("width", |p, x| p.width = x, 0.001, low, E::Arm),
        ("width", |p, x| p.width = x, 1.0, up, E::Arm),
        ("notch", |p, x| p.notch = x, 1e-4, low, E::Notch),
        ("depth", |p, x| p.notch_depth = x, 1e-4, low, E::Depth),
        ("height", |p, x| p.height = x, 10.0, up, E::Height),
        ("stiffness", |p, x| p.stiffness = x, 1e6, low, E::Stiffness),
        ("stiffness", |p, x| p.stiffness = x, 1e12, up, E::Stiffness),
        ("toughness", |p, x| p.toughness = x, 0.1, low, E::Toughness),
        ("toughness", |p, x| p.toughness = x, 1e6, up, E::Toughness),
        ("density", |p, x| p.density = x, 1.0, low, E::Density),
        ("density", |p, x| p.density = x, 1e5, up, E::Density),
        ("strength", |p, x| p.strength = x, 1e3, low, E::Strength),
        ("strength", |p, x| p.strength = x, 1e12, up, E::Strength),
        ("friction", |p, x| p.friction = x, 10.0, up, E::Friction),
        ("mass", |p, x| p.mass = x, 1e-5, low, E::Mass),
        ("mass", |p, x| p.mass = x, 1e4, up, E::Mass),
        ("radius", |p, x| p.radius = x, 1.0, up, E::Radius),
    ];
    for (name, set, limit, past, why) in cases {
        let with = |x: f64| {
            let mut p = USUAL;
            set(&mut p, x);
            p.arms().map(|_| ())
        };
        // the limit itself may meet another limit, but not this one
        assert_ne!(with(*limit), Err(*why), "{name} at {limit}");
        assert_eq!(with(limit * past), Err(*why), "{name} past {limit}");
        assert_eq!(with(-limit), Err(*why), "{name} below 0");
    }
}

#[test]
fn what_two_numbers_rule_out_is_refused_by_name() {
    use SplitBlockError as E;
    let with = |change: Change, x: f64| {
        let mut p = USUAL;
        change(&mut p, x);
        p.arms().map(|_| ())
    };
    let sides = |change: Change, limit: f64, over: f64, why: E| {
        assert_ne!(with(change, limit), Err(why), "{why:?} at {limit}");
        assert_eq!(with(change, limit * over), Err(why), "{why:?} past {limit}");
    };
    let (up, low) = (BEYOND, 1.0 / BEYOND);
    assert_eq!(with(|_, _| (), 0.0), Ok(()));
    // no friction is a friction
    assert_eq!(with(|p, x| p.friction = x, 0.0), Ok(()));
    // no value of 0 for anything else
    let zeros: [(Change, E); 9] = [
        (|p, x| p.arm = x, E::Arm),
        (|p, x| p.notch = x, E::Notch),
        (|p, x| p.notch_depth = x, E::Depth),
        (|p, x| p.cut = x, E::Depth),
        (|p, x| p.stiffness = x, E::Stiffness),
        (|p, x| p.toughness = x, E::Toughness),
        (|p, x| p.density = x, E::Density),
        (|p, x| p.mass = x, E::Mass),
        (|p, x| p.radius = x, E::Radius),
    ];
    for (set, why) in zeros {
        assert_eq!(with(set, 0.0), Err(why));
    }
    // a notch as wide as the arm is thick, a ball that fits the notch
    assert_eq!(with(|p, x| p.notch = x, USUAL.arm), Err(E::Notch));
    assert_eq!(with(|p, x| p.radius = x, USUAL.notch), Err(E::Radius));
    // the cut: two arms above the lower end, and six arms of length from the notch down
    sides(
        |p, x| p.cut = x,
        USUAL.height - 2.0 * USUAL.arm,
        up,
        E::Through,
    );
    let six = USUAL.notch_depth + (6.0 - 0.677) * USUAL.arm;
    sides(|p, x| p.cut = x, six, low, E::Short);
    // a notch deeper than the cut
    assert_eq!(
        with(|p, x| p.notch_depth = x, USUAL.cut * up),
        Err(E::Depth)
    );
    // a brittle block whose crack would stop at less than six arms: C⁴ goes with 1 / Γ
    let most = USUAL.toughness * (USUAL.balance(USUAL.radius) / (6.0 * USUAL.arm)).powi(4);
    let strong = |p: &mut Plain, x: f64| {
        p.toughness = x;
        p.strength = 1e12;
    };
    sides(strong, most, 1.0 + 1e-6, E::Short);
    // half the opening a tenth of the arm, here set by the cut
    let arm = USUAL.cut - USUAL.notch_depth + 0.677 * USUAL.arm;
    let wide = |p: &mut Plain, x: f64| {
        p.radius = x;
        p.strength = 1e12;
        // tough enough for the crack to stay where it was cut
        p.toughness = 1000.0;
    };
    sides(wide, arm / 10.0, up, E::Bent);
    // stress at the tip of a crack in balance
    let tip = (3.0 * USUAL.stiffness * USUAL.toughness / USUAL.arm).sqrt();
    sides(|p, x| p.strength = x, tip, low, E::Weak);
    // stress where the notch thins the arm: a notch nearly as wide as the arm
    let thin = |p: &mut Plain, x: f64| {
        p.notch = 0.0095;
        p.notch_depth = 0.06;
        p.strength = x;
    };
    let arm = USUAL
        .balance(USUAL.radius)
        .max(USUAL.cut - 0.06 + 0.677 * USUAL.arm);
    let press = 3.0 * USUAL.bend() * USUAL.radius / arm.powi(3);
    let there = 1.5 * press * 0.06 / (USUAL.width * 0.0095 * (USUAL.arm - 0.0095));
    assert!(there > tip, "the scene is about the notch: {there} {tip}");
    sides(thin, there, 1.0 - 1e-6, E::Weak);
}

/// The most the contact leans after the first touch (1), at an opening of at most `R / √(1 + T²)`
/// and a ball up to an arm's thickness aside: the root of `T = face + 3 l / (2 C)`, with `C` the
/// shorter of the two arms there can be.
fn steepest_later(p: &Plain, face: f64, shortest: f64) -> f64 {
    let (mut low, mut high) = (0.0, 1000.0);
    for _ in 0..200 {
        let lean = f64::midpoint(low, high);
        let open = p.radius / f64::hypot(1.0, lean);
        let long = if open > p.arm {
            open + p.arm * p.arm / open
        } else {
            2.0 * p.arm
        };
        let arm = (p.balance(long) / 2.0_f64.powf(0.25)).max(shortest);
        if lean < face + 1.5 * long / arm {
            low = lean;
        } else {
            high = lean;
        }
    }
    high
}

/// Where the usual block begins and ends to take friction, to the last place, against the root of
/// the closed form. Between 1.363 and 1.802 friction lets the ball in and closes deeper down; from
/// 1.802 on it jams on the corner and nowhere goes in; from 5.018 on it would close in the slit.
#[test]
fn friction_that_closes_after_the_first_touch_is_refused() {
    let take = |friction: Fix128| {
        let config = SplitBlockConfig {
            friction,
            ..USUAL.config()
        };
        SplitBlock::new(&config)
            .expect("the usual block")
            .with_ball(fix(USUAL.mass), fix(USUAL.radius))
            .map(|_| ())
    };
    let no = Err(SplitBlockError::Closing);
    for friction in [0.0, 0.2, 0.24, 0.26, 1.0, 1.2, 1.85, 5.0] {
        assert_eq!(take(fix(friction)), Ok(()), "{friction}");
    }
    for friction in [1.37, 1.5, 1.8, 5.02, 10.0] {
        assert_eq!(take(fix(friction)), no, "{friction}");
    }
    let face = USUAL.notch / USUAL.notch_depth;
    let arm = USUAL.cut - USUAL.notch_depth + 0.677 * USUAL.arm;
    let hair = 1.0 - 1e-9;
    let ends = [
        (1.3, 1.5, hair / steepest_later(&USUAL, face, arm)),
        (1.7, 1.9, 1.0 / face),
        (4.9, 5.1, hair / steepest_later(&USUAL, 0.0, 0.0)),
    ];
    for (low, high, expected) in ends {
        let (mut low, mut high) = (fix(low), fix(high));
        let at_low = take(low);
        assert_ne!(at_low, take(high));
        while high - low > Fix128::from_raw(0, 1) {
            let middle = low + (high - low).half();
            if take(middle) == at_low {
                low = middle;
            } else {
                high = middle;
            }
        }
        println!("friction {} for {expected}", high.to_f64());
        assert!(apart(high.to_f64(), expected) < 1e-12 * expected);
    }
}

/// Every block whose contact leans again after it has leant less, somewhere on the way down, is
/// refused with the friction that closes there. Nine tenths of the line is taken.
#[test]
fn no_block_is_taken_whose_friction_closes_later() {
    let mut dice = Dice(61);
    let (mut later, mut never, mut places) = (0_u32, 0_u32, 0_u32);
    for _ in 0..400 {
        let mut p = dice.block();
        p.notch_depth = p.notch * dice.scaled(0.3, 2.5);
        p.friction = 0.0;
        let Ok(arms) = p.arms() else { continue };
        let first = arms.first_touch().to_f64();
        let (mut least, mut most) = (f64::INFINITY, 0.0_f64);
        for j in 1..=200 {
            let part = f64::from(j) / 200.0;
            let down = first + (p.notch_depth + p.radius) * 3.0 * part * part;
            let (depth, open, end) = p.face(down, p.cut);
            if end > p.height - 2.0 * p.arm {
                break;
            }
            if open <= 1e-9 {
                continue;
            }
            places += 1;
            let under = depth - down;
            let lean = under / (p.radius * p.radius - under * under).sqrt();
            if lean > least * (1.0 + 1e-9) {
                most = most.max(lean);
            }
            least = least.min(lean);
        }
        p.friction = (1.0 + 1e-6) / most;
        let face = p.notch / p.notch_depth;
        if p.friction * face >= 1.0 || p.friction > 10.0 {
            never += 1;
            continue;
        }
        later += 1;
        assert_eq!(p.arms().err(), Some(SplitBlockError::Closing), "{p:?}");
        let arm = p.cut - p.notch_depth + 0.677 * p.arm;
        let line = steepest_later(&p, face, arm).max(steepest_later(&p, 0.0, 0.0));
        p.friction = 0.9 / line;
        assert!(p.arms().is_ok(), "{p:?}");
    }
    println!("compared {later} that close later over {places} places, {never} that never do");
    assert!(later >= 300 && places > 20_000, "{later} {places}");
}

#[test]
fn refusals_have_their_words() {
    use SplitBlockError as E;
    let words = [
        (E::Through, Some("through")),
        (E::Short, Some("short")),
        (E::Weak, Some("weak")),
        (E::Bent, Some("bent")),
        (E::Mass, Some("mass")),
        (E::Radius, Some("size")),
        (E::Closing, Some("closing")),
        (E::Arm, None),
        (E::Friction, None),
    ];
    for (why, word) in words {
        assert_eq!(why.word(), word);
        assert!(why.to_string().len() > 20, "{why:?}");
    }
}
