//! Writes a stored fluid state of the cube scene of `tests/support/fluid_cube_fixture.rs` (cube
//! 2 h above the floor): frame 124, read by `tests/analytic_fluid_newton_fixture.rs`, or frame
//! 840 of the unshifted run and of the three runs whose starting lattice is shifted, read by
//! `tests/analytic_fluid_sdf_body.rs`, stepped from the lattice in frames of 1/60 s; positions
//! and velocities in the form described there. The state is picked by the frame and the output
//! file's name, which must be the stored file's.
//!
//! `cargo run --release --example fluid_cube_state -- 124 tests/fixtures/fluid_newton_cube_f124.bin`
//! `cargo run --release --example fluid_cube_state -- 840 tests/fixtures/fluid_cube_f840.bin`
//! `cargo run --release --example fluid_cube_state -- 840 tests/fixtures/fluid_cube_f840_x.bin`
//! (also `_y` and `_d`)
//!
//! Prints the byte count and the SHA-256 of what it wrote. Without arguments it writes nothing:
//! it reads every stored file back into the scene and checks that their stored form is the same
//! bytes again (the header, the particle count and every coordinate; the stepping itself is what
//! the two tests above check).
//!
//! Author: Moroya Sakamoto

#[path = "../tests/support/fluid_cube_fixture.rs"]
mod fixture;

use sha2::{Digest, Sha256};

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let usage = "usage: fluid_cube_state [<124 | 840> <output file named as a stored state>]";
    let Some(frame) = args.next() else {
        for stored in fixture::ALL {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(stored.file);
            let kept = std::fs::read(&path).expect("read the stored state");
            let sc = stored.restore(&kept);
            let again = stored.encode(&sc.fluid);
            assert!(again == kept, "{} is not its own stored form", stored.file);
            println!(
                "{}: {} particles, frame {}, {} bytes, sha256 {}",
                stored.file,
                sc.n,
                stored.frame,
                kept.len(),
                sha256(&kept)
            );
        }
        return;
    };
    let frame: usize = frame.parse().expect(usage);
    let out = args.next().expect(usage);
    let name = std::path::Path::new(&out).file_name().expect(usage);
    let stored = fixture::ALL
        .into_iter()
        .find(|s| s.frame == frame && std::path::Path::new(s.file).file_name() == Some(name))
        .expect(usage);
    let sc = stored.run();
    let bytes = stored.encode(&sc.fluid);
    std::fs::write(&out, &bytes).expect("write the state");
    println!(
        "{} particles, frame {frame}, {} bytes, sha256 {}",
        sc.n,
        bytes.len(),
        sha256(&bytes)
    );
}
