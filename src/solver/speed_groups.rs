//! Which contacts of the speed pass are between balls only.
//!
//! The contacts of a substep fall into groups: two contacts belong together when a body
//! that moves takes part in both, directly or over other contacts. A body that nothing
//! can move (inverse mass 0) passes no impulse on, so it joins nothing, and neither do
//! joints. A group is decided as a whole, from which contacts it has and not from their
//! order (see the velocity level in [`crate::xpbd_contact`]).

#[cfg(not(feature = "std"))]
use alloc::vec;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// One contact as the grouping sees it.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SpeedContact {
    /// Its bodies that can move; none for a contact that takes no part.
    pub(super) moving: [Option<usize>; 2],
    /// Whether those bodies are all balls.
    pub(super) balls: bool,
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
    use super::{ball_groups, SpeedContact};

    fn contact(a: usize, b: Option<usize>, balls: bool) -> SpeedContact {
        let moving = [Some(a), b];
        SpeedContact { moving, balls }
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
    fn a_body_that_is_no_ball_takes_its_whole_group_out() {
        let mut contacts = [
            contact(0, None, true),
            contact(0, Some(1), true),
            contact(2, Some(1), true),
            contact(3, None, true),
            SpeedContact::default(),
        ];
        let (one, alone) = (Some(0), Some(3));
        assert_eq!(ball_groups(4, &contacts), [one, one, one, alone, None]);
        contacts[2].balls = false;
        assert_eq!(ball_groups(4, &contacts), [None, None, None, alone, None]);
    }

    /// 200 orders of the bodies and of the contacts of random heaps give every contact the
    /// same group, the one of the connected parts of the heap (found here by spreading
    /// marks until nothing changes, not by joining sets).
    #[test]
    fn the_groups_do_not_depend_on_the_order_of_insertion() {
        let mut draw = Draw(20);
        let (mut compared, mut kinds) = (0, [0; 2]);
        for _ in 0..20 {
            let n = 12;
            let ball: Vec<bool> = (0..n).map(|_| draw.below(8) > 0).collect();
            let heap: Vec<(usize, Option<usize>)> = (0..14)
                .map(|_| {
                    let a = draw.below(n);
                    let b = (a + 1 + draw.below(n - 1)) % n;
                    (a, (draw.below(3) > 0).then_some(b))
                })
                .collect();
            let mut near = vec![vec![false; n]; n];
            for (i, row) in near.iter_mut().enumerate() {
                row[i] = true;
            }
            for _ in 0..n {
                for row in &mut near {
                    for &(a, b) in &heap {
                        if let Some(b) = b {
                            let any = row[a] || row[b];
                            row[a] = any;
                            row[b] = any;
                        }
                    }
                }
            }
            for _ in 0..10 {
                let mut name: Vec<usize> = (0..n).collect();
                let mut order: Vec<usize> = (0..heap.len()).collect();
                draw.shuffle(&mut name);
                draw.shuffle(&mut order);
                let contacts: Vec<SpeedContact> = order
                    .iter()
                    .map(|&k| {
                        let (a, b) = heap[k];
                        let balls = ball[a] && b.is_none_or(|b| ball[b]);
                        let mut moving = [Some(name[a]), b.map(|b| name[b])];
                        if draw.below(2) == 0 {
                            moving.swap(0, 1);
                        }
                        SpeedContact { moving, balls }
                    })
                    .collect();
                for (group, &k) in ball_groups(n, &contacts).into_iter().zip(&order) {
                    let near = &near[heap[k].0];
                    let all_balls = (0..n).all(|i| !near[i] || ball[i]);
                    let lowest = (0..n).filter(|&i| near[i]).map(|i| name[i]).min();
                    let want = if all_balls { lowest } else { None };
                    assert_eq!(group, want, "contact {k} of {heap:?}");
                    compared += 1;
                    kinds[usize::from(group.is_some())] += 1;
                }
            }
        }
        assert_eq!(compared, 20 * 10 * 14);
        assert!(kinds[0] > 0 && kinds[1] > 0, "{kinds:?}");
    }
}
