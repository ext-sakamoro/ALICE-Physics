#!/usr/bin/env python3
"""Hand-written mutants of the hanging drops, each against the three test files. Not a gate: run by hand.

held_drops_mutants.py list            checks that every edit fits exactly once
held_drops_mutants.py run I N [NAME]  runs shard I of N; prints KILLED / SURVIVED / UNVIABLE with the failing tests
"""
import pathlib, re, subprocess, sys

H, D, P = "src/hanging_drop.rs", "src/particle/held.rs", "src/particle.rs"
JOIN = "mass > drop.state.limit && !drop.fell"
WHOLE = "if particle.mass > drop.state.limit && !drop.joined {"
M = [
    ("travel_not_read", [(D, "if max_travel <= Fix128::ZERO {", "if false {")]),
    ("travel_of_zero_taken", [(D, "if max_travel <= Fix128::ZERO {", "if max_travel < Fix128::ZERO {")]),
    ("alone_above_the_limit_split", [(D, "                particle.age = Fix128::ZERO;\n                events.fallen.push(HeldFall {\n                    particle: drop.particle,\n                    mass: particle.mass,", "                particle.age = Fix128::ZERO;\n                particle.mass = HoldRule::falls(scale, drop.state.limit);\n                events.fallen.push(HeldFall {\n                    particle: drop.particle,\n                    mass: particle.mass,")]),
    ("share_one", [(H, "* r * share / hangs", "* r / hangs")]),
    ("length_without_root_two", [(H, "let root = Fix128::from_int(2).sqrt();", "let root = Fix128::ONE;")]),
    ("pi_for_two_pi", [(H, "Fix128::TWO_PI * r", "Fix128::PI * r")]),
    ("radius_as_diameter", [(H, "Fix128::TWO_PI * r *", "Fix128::TWO_PI * r.half() *")]),
    ("falls_at_what_falls", [(D, "if " + JOIN, "if mass > HoldRule::falls(scale, drop.state.limit) && !drop.fell")]),
    ("rest_zero", [(D, "rest.mass = mass - falls;", "rest.mass = Fix128::ZERO;")]),
    ("one_parcel_late", [(D, "if " + JOIN, "if mass - given > drop.state.limit && !drop.fell")]),
    ("joined_mass_dropped", [(D, "self.particles[drop.particle].mass = mass;", "self.particles[drop.particle].mass = mass - given;")]),
    ("not_sorted", [(D, "(&self.particles[a.particle], &self.particles[b.particle]);", "(&self.particles[a.particle], &self.particles[b.particle]);\n            if true { return Ordering::Equal; }")]),
    ("not_sorted_by_place", [(D, ".then_with(|| by_place(a.place, b.place))\n", "\n")]),
    ("not_sorted_by_mass", [(D, ".then_with(|| p.mass.cmp(&q.mass))\n", "\n")]),
    ("tie_to_the_larger_place", [(D, "by_place(drops[x.1].place, drops[y.1].place)", "by_place(drops[y.1].place, drops[x.1].place)")]),
    ("nearest_not_sought", [(D, "x.0.cmp(&y.0)\n", "y.0.cmp(&x.0)\n")]),
    ("reach_halved", [(D, "let reach = step.rule.reach();", "let reach = step.rule.reach().half();")]),
    ("reach_closed", [(D, "*far < reach", "*far <= reach")]),
    ("own_normal_only", [(D, "if outside && (own", "if false && outside && (own")]),
    ("place_left_on_the_wall", [(D, "return Decision::Hang(place, n);", "return Decision::Hang(at, n);")]),
    ("place_from_below_every_step", [(D, "if let Decision::Hang(_, normal) =", "if let Decision::Hang(at, normal) ="), (D, "                                    drops.push(Drop {\n                                        target: t,", "                                    particle.position = at;\n                                    drops.push(Drop {\n                                        target: t,")]),
    ("level_test_left_out", [(D, "if way.dot(self.down).abs() > self.rule.held_slope() * length + tolerance {", "if false {")]),
    ("line_not_read", [(D, "(1..pieces).all(", "(1..1).all(")]),
    ("line_read_in_the_middle_only", [(D, "(1..pieces).all(", "(pieces / 2..pieces / 2 + 1).filter(|k| *k > 0).all(")]),
    ("line_middle_left_out", [(D, "(1..pieces).all(", "(1..pieces).filter(|k| 2 * k != pieces).all(")]),
    ("joined_twice", [(D, "self.particles[drop.particle].mass + given;", "self.particles[drop.particle].mass + given + given;"), (D, "mass: given,", "mass: given + given,")]),
    ("at_the_limit", [(D, "if " + JOIN, "if mass >= drop.state.limit && !drop.fell")]),
    ("at_the_limit_alone", [(D, WHOLE, "if particle.mass >= drop.state.limit && !drop.joined {")]),
    ("narrow_side_not_read", [(H, "let d = mean(narrow, l)?;", "let d = (d0 + d90).half() + (((d0 - d90) * (d0 - d90) + (d45 - d135) * (d45 - d135)).sqrt()).half();")]),
    ("narrow_side_turned", [(H, "let narrow = e1 * c + e2 * s;", "let narrow = e2 * c - e1 * s;")]),
    ("slanting_pair_left_out", [(H, "atan2(d45 - d135, d0 - d90)", "atan2(Fix128::ZERO, d0 - d90)")]),
    ("basis_always_plate", [(D, "Some((self.rule.round_limit(scale, r), basis))", "Some((self.rule.round_limit(scale, r), if true { LimitBasis::Plate } else { basis }))")]),
    ("radius_from_the_mean", [(H, "let d = mean(narrow, l)?;", "let d = (d0 + d90 + d45 + d135).half().half();")]),
    ("offset_is_the_capillary_length", [(H, "foot: self.foot * length,", "foot: length,")]),
    ("one_side_read_twice", [(H, "distance(n * -s)?", "distance(n * s)?")]),
    ("rest_falls_instead", [
        (D, "let falling = &mut self.particles[drop.particle];", "let falling = &mut self.particles[a.particle];\n                falling.position = drop.place;"),
        (D, "particle: drop.particle,\n                    mass: falls,\n                    rest: Some(a.particle),", "particle: a.particle,\n                    mass: falls,\n                    rest: Some(drop.particle),"),
        (D, "let rest = &mut self.particles[a.particle];", "let rest = &mut self.particles[drop.particle];"),
        (D, "(drop.particle, drop.fell, drop.new) = (a.particle, true, true);", "(drop.fell, drop.new) = (true, true);")]),
    ("held_not_in_the_digest", [(P, "if r.held.is_none() && r.carried == Vec3Fix::ZERO {", "if true {")]),
    ("limit_not_in_the_digest", [(P, "fix(&mut h, held.limit);", "")]),
    ("records_not_in_the_working_copy", [(P, "core::mem::swap(&mut self.on_surface, &mut self.scratch_on_surface);", "")]),
    ("record_not_guarded", [(P, "(p.alive && p.age == record.age && p.position == record.position).then_some(record)", "p.alive.then_some(record)")]),
    ("target_zero_for_all", [(D, "let holding = held[a.target].holding;", "let holding = held[0].holding;")]),
    ("falls_from_the_surface", [(D, "particle.position = particle.position + self.down * self.rule.radius(particle.mass);", "")]),
    ("table_not_linear", [(H, "entry(i) + (entry(i + 1) - entry(i)) * part", "if part > Fix128::ONE.half() { entry(i + 1) } else { entry(i) }")]),
    ("upper_bound_left_out", [(H, " && n <= r * Fix128::from_ratio(133, 100)", "")]),
    ("lower_bound_left_out", [(H, "n >= r * Fix128::from_ratio(3, 4) && ", "")]),
    ("normal_at_the_edge", [(D, "let Some((c, n)) = target.surface(end, self.max_travel) else {\n                    return Ran::Off;\n                };", "let Some((c, n)) = target.surface(end, self.max_travel) else {\n                    return Ran::Off;\n                };\n                let n = target.surface(c, self.max_travel).map_or(n, |x| x.1);")]),
    ("overshoot_not_moved", [(D, "c + v * (time * over.min(Fix128::ONE)),", "c,")]),
    ("overshoot_whole_step", [(D, "over.min(Fix128::ONE)", "over.max(Fix128::ONE)")]),
    ("pull_into_the_solid_allowed", [(D, "if self.pull(n).dot(own) >= least {", "if true || self.pull(n).dot(own) >= least {")]),
    ("pull_asked_before_the_hold", [(D, "                if self.holds(n) {\n                    let (place", "                if self.holds(n) && self.pull(n).dot(own) >= -self.gravity.length().shr_bits(20) {\n                    let (place")]),
    ("own_normal_not_asked", [(D, "if outside && (own.dot(self.down) >= -self.rule.held_slope() || own_place()) {", "if outside {")]),
    ("own_place_not_waived", [(D, " || own_place()", "")]),
    ("whole_drop_kept", [(D, WHOLE, "if false {")]),
    ("part_of_a_lone_drop_lost", [(D, WHOLE, WHOLE + "\n                particle.mass = HoldRule::falls(scale, drop.state.limit);")]),
    ("put_back_without_a_floor", [(D, "\n                .max(self.tolerance(target, after));", ";")]),
    ("speed_kept_after_no_motion", [(D, "return Some(Vec3Fix::ZERO);", "return Some(record.carried);")]),
    ("motion_ignored", [(D, "let Some(motion) = motion else {", "let Some(motion) = motion.filter(|_| false) else {")]),
    ("motion_twice", [(D, "particle.position = after;", "particle.position = match motion(after) {\n            Carried::To(p) => p,\n            Carried::Gone => after,\n        };")]),
    ("motion_on_free_drops", [(D, "                None => None,\n            };\n            // the target it is still on", "                None => {\n                    if let Some(Carried::To(p)) = held.iter().find_map(|h| h.motion).map(|m| m(particle.position)) {\n                        particle.position = p;\n                    }\n                    None\n                }\n            };\n            // the target it is still on")]),
    ("room_velocity_is_relative", [(D, "Some(p.velocity + carried)", "Some(p.velocity + carried - carried)")]),
    ("direction_not_turned", [(D, "particle.velocity = turned * (speed / length);", "")]),
    ("fall_leaves_the_speed_behind", [(D, "particle.velocity = carried;", "particle.velocity = Vec3Fix::ZERO;")]),
    ("run_off_leaves_the_speed_behind", [(D, "                            particle.velocity = particle.velocity + carried;\n                            events.dripped", "                            events.dripped")]),
    ("drip_leaves_the_speed_behind", [(D, "                } else {\n                    particle.velocity = particle.velocity + carried;\n                    events.dripped", "                } else {\n                    events.dripped")]),
    ("off_the_surface_leaves_the_speed_behind", [(D, "                particle.velocity = particle.velocity + carried;\n                events.set_free", "                events.set_free")]),
    ("gone_leaves_the_speed_behind", [(D, "particle.velocity = particle.velocity + record.carried;", "")]),
    ("landing_keeps_the_speed", [(D, "let v = particle.velocity - carried;", "let v = particle.velocity;")]),
    ("gone_is_not_moved", [(D, "let Carried::To(after) = motion(before) else {", "let Carried::To(after) = (match motion(before) { Carried::Gone => Carried::To(before), c => c }) else {")]),
    ("put_back_within_max_travel", [(D, "let bound = self\n                .rule\n                .radius(particle.mass)", "let bound = self\n                .max_travel")]),
    ("enclosed_mass_not_reported", [(D, "        mass: particle.mass,\n    });", "        mass: Fix128::ZERO,\n    });")]),
    ("copy_without_held", [(D, "self.on_surface.clone_from(on_surface);", "self.on_surface = on_surface.iter().map(|r| r.map(|r| SurfaceRecord { held: None, ..r })).collect();")]),
    ("copy_without_carried", [(D, "self.on_surface.clone_from(on_surface);", "self.on_surface = on_surface.iter().map(|r| r.map(|r| SurfaceRecord { carried: Vec3Fix::ZERO, ..r })).collect();")]),
    ("copy_without_the_fraction", [(D, "self.emitters.clone_from(emitters);", "self.emitters.clone_from(emitters);\n        for e in &mut self.emitters {\n            e.emission_accumulator = Fix128::ZERO;\n        }")]),
    ("limit_not_read_after_a_motion", [(D, "(h.motion.is_some() || matches!", "(false || matches!")]),
    ("tip_not_read_again", [(D, "(h.motion.is_some() || matches!(h.holding, Holding::Tip(_)))", "h.motion.is_some()")]),
    ("limit_not_read_on_joining", [(D, "if !drop.read {\n", "if false {\n")]),
    ("refusal_in_the_drops_ignored", [(D, "        match refused.get() {\n            Some(r) => Err(r),", "        match refused.get().filter(|_| false) {\n            Some(r) => Err(r),")]),
    ("refusal_in_the_pass_ignored", [(D, "        if let Some(r) = refused.get() {\n            return Err(r);\n        }\n        let Some(scale)", "        let Some(scale)")]),
    ("foot_not_refused", [(D, "if scale.foot > max_travel {", "if false {")]),
    ("more_than_allowed", [(D, "if drops.len() >= step.rule.max_held() {", "if false {")]),
    ("two_falls_a_step", [(D, "if " + JOIN, "if mass > drop.state.limit")]),
    ("landing_place_speed_forward", [(D, "match motion(before) {\n        Carried::To(now) => (now - before) / dt,", "match motion(before) {\n        Carried::To(_) => (next - at) / dt,")]),
    ("covered_drop_not_seen", [(D, "                if covered {", "                if false && covered {")]),
    ("expired_on_the_way_still_arrives", [(D, "if arrivals.last().is_some_and(|a| a.particle == index) {", "if false {")]),
    ("expired_not_reported", [(D, "events.expired.push(HeldLoss {\n                    particle: index,\n                    mass: particle.mass,", "events.expired.push(HeldLoss {\n                    particle: index,\n                    mass: Fix128::ZERO,")]),
    ("age_kept_on_a_fall", [(D, "falling.age = Fix128::ZERO;", "")]),
    ("age_kept_when_all_falls", [(D, "step.let_go(particle, drop.carried);\n                particle.age = Fix128::ZERO;", "step.let_go(particle, drop.carried);")]),
    ("edge_step_too_short", [(D, "(d + tolerance * Fix128::from_int(8)) / (speed * time)", "d / (speed * time)")]),
    ("speed_not_split_at_the_edge", [(D, "base = base - n * base.dot(n);", "")]),
    ("ball_radius_wrong", [(H, "cbrt_fix(mass * Fix128::from_int(3) / ball)", "cbrt_fix(mass / ball)")]),
    ("step_without_the_joining", [(D, "        self.join(\n            step,\n            scale,\n            targets,\n            held,\n            &mut drops,\n            arrivals,\n            &mut events,\n        );", "        if false {\n            self.join(step, scale, targets, held, &mut drops, arrivals, &mut events);\n        }")]),
    ("step_without_keeping_the_drops", [(D, "        self.settle_drops(step, scale, targets, held, drops, &mut events);", "")]),
    ("drag_left_out", [(D, "slowing: Fix128::ONE / (Fix128::ONE + run_off.drag * dt),", "slowing: Fix128::ONE,")]),
]
TESTS = ["analytic_particle_held_drops", "analytic_particle_held_moving", "analytic_particle_run_off"]


def edited(edits):
    out = {}
    for path, a, b in edits:
        text = out.get(path) or pathlib.Path(path).read_text(encoding="utf-8")
        if text.count(a) != 1:
            raise SystemExit(f"{path}: {text.count(a)} times: {a[:80]!r}")
        out[path] = text.replace(a, b)
    return out


def test(names=TESTS):
    args = ["cargo", "test", "--profile", "ci-test", "--no-fail-fast"]
    for n in names:
        args += ["--test", n]
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return None, ["(did not end in 900 s)"], ""
    text = r.stdout + r.stderr
    ran = sum(int(a) + int(b) for a, b in re.findall(r"test result: \w+\. (\d+) passed; (\d+) failed", text))
    return ran, re.findall(r"^test (\S+) \.\.\. FAILED", text, re.M), text


def main():
    assert len({n for n, _ in M}) == len(M)
    for name, edits in M:
        edited(edits)
    if sys.argv[1] == "list":
        print(len(M), "mutants, every edit fits once")
        return
    i, n = int(sys.argv[2]), int(sys.argv[3])
    ran, failed, _ = test()
    print("BASE", ran, failed, flush=True)
    if not ran or failed:
        raise SystemExit("the base does not pass")
    count = 0
    for k, (name, edits) in enumerate(M):
        if k % n != i or (len(sys.argv) > 4 and name not in sys.argv[4:]):
            continue
        count += 1
        new = edited(edits)
        old = {p: pathlib.Path(p).read_text(encoding="utf-8") for p in new}
        for p, t in new.items():
            pathlib.Path(p).write_text(t, encoding="utf-8")
        got, failed, text = test()
        for p, t in old.items():
            pathlib.Path(p).write_text(t, encoding="utf-8")
        if got is None:
            print("KILLED", name, failed, flush=True)
        elif not got:
            print("UNVIABLE", name, "\n".join(re.findall(r"^error.*\n.*", text, re.M)[:3]), flush=True)
        elif failed:
            print("KILLED", name, len(failed), " ".join(failed[:4]), flush=True)
        else:
            print("SURVIVED", name, got, flush=True)
    print("SHARD", i, n, "mutants", count)
    if not count:
        raise SystemExit("nothing compared")


main()
