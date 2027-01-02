//! Which rule the speed pass of the position-based step solves each contact with.
//!
//! The contacts of a substep fall into groups: two contacts belong together when a body
//! that moves takes part in both, directly or over other contacts. A body that nothing
//! can move (inverse mass 0) passes no impulse on, so it joins nothing, and neither do
//! joints. A group is decided as a whole, from which contacts it has and not from their
//! order (see the velocity level in [`crate::xpbd_contact`]):
//!
//! - All its moving bodies are balls: a contact may take back what the position solve
//!   pushed too far, down to a whole push of 0 over the substep, and the group gets
//!   [`SPEED_PASSES`] passes. A contact that bounces in this substep only adds, and a
//!   group that has one keeps the configured number of passes: with more, the ground's
//!   bounce and the pair's would feed each other.
//! - Any other group only adds, with the configured number of passes.

#[cfg(not(feature = "std"))]
use alloc::vec;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// Speed passes of a group of balls in which nothing bounces. The smallest of 1, 4 and 8
/// that leaves a ball landing on one of an eighth of its mass at most a tenth of its
/// speed: `q⁸` of it with `q = 8/9` and the push limited, 5.8 %.
pub(super) const SPEED_PASSES: usize = 8;

/// One contact as the grouping sees it.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SpeedContact {
    /// Its bodies that can move; none for a contact that takes no part.
    pub(super) moving: [Option<usize>; 2],
    /// Whether those bodies are all balls.
    pub(super) balls: bool,
}

/// How the speed pass solves one contact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SpeedRule {
    /// Number of passes.
    pub(super) passes: usize,
    /// Whether the contact may take back what the position solve gave it.
    pub(super) takes_back: bool,
}

/// The group of every contact, named by its lowest body, if all bodies of the group that
/// can move are balls; `None` for any other contact. `bodies` is the number of bodies.
pub(super) fn ball_groups(bodies: usize, contacts: &[SpeedContact]) -> Vec<Option<usize>> {
    if !contacts.iter().any(|c| c.balls) {
        return vec![None; contacts.len()];
    }
    let mut parent: Vec<usize> = (0..bodies).collect();
    for c in contacts {
        if let [Some(a), Some(b)] = c.moving {
            let (a, b) = (root(&mut parent, a), root(&mut parent, b));
            parent[a.max(b)] = a.min(b);
        }
    }
    let groups: Vec<Option<usize>> = contacts
        .iter()
        .map(|c| c.moving[0].or(c.moving[1]).map(|i| root(&mut parent, i)))
        .collect();
    let mut other = vec![false; bodies];
    for (c, group) in contacts.iter().zip(&groups) {
        if let Some(g) = group {
            other[*g] |= !c.balls;
        }
    }
    groups
        .into_iter()
        .map(|group| group.filter(|&g| !other[g]))
        .collect()
}

/// The rule of every contact: its group of balls ([`ball_groups`]), whether its target speed
/// is above 0, and the configured number of passes.
pub(super) fn speed_rules(
    bodies: usize,
    groups: &[Option<usize>],
    bounces: &[bool],
    iterations: usize,
) -> Vec<SpeedRule> {
    let mut bounced = vec![false; bodies];
    for (group, &hit) in groups.iter().zip(bounces) {
        if let Some(g) = group {
            bounced[*g] |= hit;
        }
    }
    groups
        .iter()
        .zip(bounces)
        .map(|(group, &hit)| SpeedRule {
            passes: match group {
                Some(g) if !bounced[*g] => iterations.max(SPEED_PASSES),
                _ => iterations,
            },
            takes_back: group.is_some() && !hit,
        })
        .collect()
}

/// The root of `i`; every second node on the way is hung one higher.
fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

#[cfg(test)]
mod tests {
    use super::{ball_groups, SpeedContact, SpeedRule, SPEED_PASSES};

    /// A contact's group of balls and its rule.
    type Found = (Option<usize>, SpeedRule);

    /// Both steps: the groups, and the rules of contacts of which `bounces` bounce.
    fn speed_rules(contacts: &[(SpeedContact, bool)], iterations: usize) -> Vec<Found> {
        let (contacts, bounces): (Vec<SpeedContact>, Vec<bool>) = contacts.iter().copied().unzip();
        let bodies = 12;
        let groups = ball_groups(bodies, &contacts);
        let rules = super::speed_rules(bodies, &groups, &bounces, iterations);
        groups.into_iter().zip(rules).collect()
    }

    const PLAIN: SpeedRule = SpeedRule {
        passes: 1,
        takes_back: false,
    };

    fn contact(a: usize, b: Option<usize>, balls: bool, bounces: bool) -> (SpeedContact, bool) {
        let moving = [Some(a), b];
        (SpeedContact { moving, balls }, bounces)
    }

    /// Steps of a linear congruential generator, for shuffles and draws.
    struct Draw(u64);

    impl Draw {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            usize::try_from((self.0 >> 33) % n as u64).expect("below a usize")
        }

        fn shuffle<T>(&mut self, v: &mut [T]) {
            for i in (1..v.len()).rev() {
                v.swap(i, self.below(i + 1));
            }
        }
    }

    #[test]
    fn a_chain_of_balls_is_one_group_and_one_bounce_keeps_its_passes() {
        let chain = |last_bounces: bool| {
            [
                contact(0, None, true, false),
                contact(0, Some(1), true, false),
                contact(1, Some(2), true, last_bounces),
                contact(3, None, true, false),
            ]
        };
        let free = SpeedRule {
            passes: SPEED_PASSES,
            takes_back: true,
        };
        let (one, alone) = (Some(0), Some(3));
        assert_eq!(
            speed_rules(&chain(false), 1),
            [(one, free), (one, free), (one, free), (alone, free)]
        );
        let held = SpeedRule {
            passes: 1,
            takes_back: true,
        };
        let bouncing = SpeedRule {
            takes_back: false,
            ..held
        };
        assert_eq!(
            speed_rules(&chain(true), 1),
            [(one, held), (one, held), (one, bouncing), (alone, free)]
        );
        // More passes asked for than the group's own number: that many.
        assert_eq!(speed_rules(&chain(false), 20)[0].1.passes, 20);
    }

    #[test]
    fn a_body_that_is_no_ball_keeps_its_whole_group_as_it_was() {
        let contacts = [
            contact(0, None, true, false),
            contact(0, Some(1), true, false),
            contact(1, Some(2), false, false),
            contact(3, None, true, false),
            (SpeedContact::default(), false),
        ];
        let rules = speed_rules(&contacts, 1);
        let (plain, full) = ((None, PLAIN), (SPEED_PASSES, true));
        assert_eq!(rules[..3], [plain; 3]);
        assert_eq!(rules[3].0, Some(3));
        assert_eq!((rules[3].1.passes, rules[3].1.takes_back), full);
        assert_eq!(rules[4], plain);
    }

    /// 200 orders of the bodies and of the contacts of random heaps give every contact the
    /// same rule, and the rule the connected parts of the heap ask for (found here by
    /// spreading marks until nothing changes, not by joining sets).
    #[test]
    fn the_rules_do_not_depend_on_the_order_of_insertion() {
        let mut draw = Draw(20);
        let (mut compared, mut kinds) = (0, [0; 4]);
        for _ in 0..20 {
            let n = 12;
            let ball: Vec<bool> = (0..n).map(|_| draw.below(8) > 0).collect();
            let heap: Vec<(usize, Option<usize>, bool)> = (0..14)
                .map(|_| {
                    let a = draw.below(n);
                    let b = (a + 1 + draw.below(n - 1)) % n;
                    (a, (draw.below(3) > 0).then_some(b), draw.below(10) == 0)
                })
                .collect();
            let mut near = vec![vec![false; n]; n];
            for (i, row) in near.iter_mut().enumerate() {
                row[i] = true;
            }
            for _ in 0..n {
                for row in &mut near {
                    for &(a, b, _) in &heap {
                        if let Some(b) = b {
                            let any = row[a] || row[b];
                            row[a] = any;
                            row[b] = any;
                        }
                    }
                }
            }
            let want: Vec<(bool, SpeedRule)> = heap
                .iter()
                .map(|&(a, _, bounces)| {
                    let balls = (0..n).all(|i| !near[a][i] || ball[i]);
                    let quiet = heap.iter().all(|&(i, _, hit)| !near[a][i] || !hit);
                    let passes = if balls && quiet { SPEED_PASSES } else { 1 };
                    let takes_back = balls && !bounces;
                    (balls, SpeedRule { passes, takes_back })
                })
                .collect();
            for _ in 0..10 {
                let mut name: Vec<usize> = (0..n).collect();
                let mut order: Vec<usize> = (0..heap.len()).collect();
                draw.shuffle(&mut name);
                draw.shuffle(&mut order);
                let contacts: Vec<(SpeedContact, bool)> = order
                    .iter()
                    .map(|&k| {
                        let (a, b, bounces) = heap[k];
                        let balls = ball[a] && b.is_none_or(|b| ball[b]);
                        let mut moving = [Some(name[a]), b.map(|b| name[b])];
                        if draw.below(2) == 0 {
                            moving.swap(0, 1);
                        }
                        (SpeedContact { moving, balls }, bounces)
                    })
                    .collect();
                for ((group, rule), &k) in speed_rules(&contacts, 1).into_iter().zip(&order) {
                    assert_eq!((group.is_some(), rule), want[k], "contact {k} of {heap:?}");
                    compared += 1;
                    let kind = usize::from(rule.passes > 1) * 2 + usize::from(rule.takes_back);
                    kinds[kind] += 1;
                }
            }
        }
        assert_eq!(compared, 20 * 10 * 14);
        // Old rule, taking back beside a bounce, and the full one all occur.
        assert!(kinds[0] > 0 && kinds[1] > 0 && kinds[3] > 0, "{kinds:?}");
    }
}
