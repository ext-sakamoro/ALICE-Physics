# Temporary.
p='tests/world_snapshot_xv_b79b260a.rs'; s=open(p).read()
def one(a,b):
    global s
    assert s.count(a)==1,(s.count(a),a[:80]); s=s.replace(a,b)
i=s.index('//! Stored worlds of'); j=s.index('//! # The writers')
s=s[:i]+'''//! Stored worlds of `b79b260a…` and `bdb72ddc…`, the stepping semantics identifiers of 8.0.0 and
//! 8.1.0, and a header with `40110118…`, the one of 8.2.0, are refused by this build.
//!
//! # Why
//!
//! The particle fluid of those builds could miss a pair of particles from one side: the
//! viscosity, the cohesion and the vorticity read a neighbour grid built before the last thing
//! that moved a particle, and a particle outside a periodic range looked for its neighbours from
//! there (`tests/analytic_fluid_pair_balance.rs`). A world whose fluid meets such a step does not
//! step here to the bits of those builds, so none of the three is in
//! `PREVIOUS_PHYSICS_SEMANTICS_IDS`. The world of this file meets no such step: built and stepped
//! here from its start it still gives the bits of both files, which is checked, so what is refused
//! is the claim for every world and not this one.
//!
//! # History
//!
//! Up to `40110118…` this file was the cross-version oracle of the first two identifiers: the
//! friction of 8.1.0 and the hanging drops of 8.2.0 had moved no other pin, and `a` restored and
//! stepped there gave `b` byte for byte.
//!
'''+s[j:]
i=s.index('//! touches nothing yet, and meets a ball and a slab in the steps after the restore.'); j=s.index('use alice_physics_core::fluid_participant')
s=s[:i]+'''//! touches nothing yet, and meets a ball and a slab in the steps from `a` to `b`.
//!
//! oracle: the bytes the writing builds wrote and the identifiers they printed, not anything this
//! build derives from the files. The header fields that name the writing build (its identifier,
//! its law identifier, the checksum over both) are compared apart from the state.

'''+s[j:]
one('''use alice_physics_core::fluid_participant::FluidParticipant;
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::{
    LawCheck, LegacyPolicy, PhysicsConfig, PhysicsWorld, PHYSICS_SEMANTICS_ID,
    PREVIOUS_PHYSICS_SEMANTICS_IDS,
};''','''use alice_physics_core::fluid_participant::FluidParticipant;
use alice_physics_core::{
    LegacyPolicy, PhysicsConfig, WorldSnapshotError, PHYSICS_SEMANTICS_ID,
    PREVIOUS_PHYSICS_SEMANTICS_IDS,
};''')
one('''const WRITERS: [&Writer; 2] = [&W_8_0_0, &W_8_1_0];
''','''const WRITERS: [&Writer; 2] = [&W_8_0_0, &W_8_1_0];

/// The identifier of 8.2.0, of which no stored world is kept
const SEMANTICS_8_2_0: &str = "40110118b5361f4f7a49fb9c8b1b46df78282ee1a0bbd0b2ad059db0d1123cf5";
''')
i=s.index('/// The impulse the fluid gave the coupled bodies'); j=s.index('#[test]\nfn the_files_are_what_the_writers_wrote')
s=s[:i]+s[j:]
one('''        assert!(PREVIOUS_PHYSICS_SEMANTICS_IDS.contains(&writer));
''','')
i=s.index('/// In `a` every particle moves')
s=s[:i]+'''/// The world of the files, built and stepped here from its start, still gives the state of both
/// files of both builds: it meets no step in which a pair was missed
#[test]
fn the_world_of_the_files_steps_here_to_the_bits_of_both() {
    let mut w = scene();
    let mut compared = 0;
    for (steps, k) in [(BEFORE, 0), (AFTER, 1)] {
        for step in 0..steps {
            assert_eq!(w.step(dt()), Ok(()), "step {step}");
        }
        let here = w.snapshot_world();
        for writer in WRITERS {
            let theirs = [writer.a, writer.b][k];
            assert_eq!(here.len(), theirs.len());
            assert!(state(&here) == state(theirs), "file {k} of {}", writer.law);
            compared += 1;
        }
    }
    assert_eq!(compared, 4);
    // the fluid is in it and has taken a step a substep of the world
    let fluid = w.participant_state(0).expect("the fluid is participant 0");
    let particles = FluidParticipant::particles(&fluid).expect("a state of the fluid");
    assert_eq!(particles.len(), PARTICLES);
    let taken = u64::from_le_bytes(fluid[12..20].try_into().expect("8 bytes"));
    let substeps = PhysicsConfig::default().substeps;
    assert_eq!(taken, ((BEFORE + AFTER) * substeps) as u64);
    // the two files are different states
    for writer in WRITERS {
        assert_ne!(state(writer.a), state(writer.b));
    }
}

/// `blob` with the identifier `id` in its header and the checksum made good
fn under(blob: &[u8], id: &[u8; 32]) -> Vec<u8> {
    let mut out = blob.to_vec();
    out[SEMANTICS_AT..SEMANTICS_AT + 32].copy_from_slice(id);
    let end = out.len() - CHECKSUM;
    let sum = checksum(&out[..end]);
    out[end..].copy_from_slice(&sum);
    out
}

fn unhex(s: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex");
    }
    out
}

/// Every way of restoring `blob` refuses it, names the identifier it carries and this build's, and
/// leaves the world as it was; the number of ways tried
fn refused_every_way(blob: &[u8]) -> usize {
    let want = || WorldSnapshotError::SemanticsMismatch {
        stored: id_at(blob, SEMANTICS_AT),
        expected: PHYSICS_SEMANTICS_ID,
    };
    let mut target = scene();
    let before = target.snapshot_world();
    assert_eq!(target.restore_world(blob), Err(want()));
    assert_eq!(target.restore_world_legacy_damping(blob, dt()), Err(want()));
    let mut ways = 2;
    let own = target.law_id(&PHYSICS_SEMANTICS_ID);
    let header = id_at(blob, LAW_AT);
    for expected in [None, Some(own), Some(header)] {
        for policy in [LegacyPolicy::AcceptUnpinned, LegacyPolicy::RequirePinned] {
            assert_eq!(
                target.restore_world_checked(blob, expected.as_ref(), policy),
                Err(want()),
                "expected {expected:?}, policy {policy:?}"
            );
            ways += 1;
        }
    }
    assert_eq!(target.snapshot_world(), before);
    ways
}

fn a_state_is_refused(writer: &Writer) {
    assert!(!PREVIOUS_PHYSICS_SEMANTICS_IDS.contains(&unhex(writer.semantics)));
    for blob in [writer.a, writer.b] {
        assert_eq!(refused_every_way(blob), 8);
    }
}

#[test]
fn a_state_of_8_0_0_is_refused() {
    a_state_is_refused(&W_8_0_0);
}

#[test]
fn a_state_of_8_1_0_is_refused() {
    a_state_is_refused(&W_8_1_0);
}

/// The identifier alone decides: the same bytes under this build's identifier restore
#[test]
fn a_state_under_the_identifier_of_8_2_0_is_refused() {
    let id = unhex(SEMANTICS_8_2_0);
    assert!(!PREVIOUS_PHYSICS_SEMANTICS_IDS.contains(&id));
    assert_eq!(refused_every_way(&under(W_8_1_0.a, &id)), 8);
    let ours = under(W_8_1_0.a, &PHYSICS_SEMANTICS_ID);
    let mut w = scene();
    assert_eq!(w.restore_world(&ours), Ok(()));
    assert!(state(&w.snapshot_world()) == state(W_8_1_0.a));
}
'''
open(p,'w').write(s)
