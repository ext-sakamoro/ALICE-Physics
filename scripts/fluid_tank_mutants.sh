#!/usr/bin/env bash
# Mutants of the tank wall (Fluid::with_tank): each must turn a named test red.
# Runs on a copy of the tree, so the working tree is never mutated.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
rsync -a --exclude target --exclude .git "$ROOT/" "$WORK/tree/"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$WORK/target}"

# id | file | old | new | test that must fail
MUTANTS=$(cat <<'M'
T1|src/fluid.rs|            if let Some(tank) = self.tank {|            if let Some(tank) = self.tank.xor(self.tank) {|the_tank_wall_inside_the_solver_loop_is_the_residents_wall_impulse
T2|src/fluid.rs|        self.hold_in_tank();\n        mark|        mark|a_solid_that_pushes_centres_through_the_wall_does_not_take_them_out
T3|src/fluid.rs|            self.hold_in_tank();|            let _ = 0;|a_collider_that_pushes_centres_through_the_wall_does_not_take_them_out
T4|src/fluid.rs|    pub fn escaped(&self) -> usize {|    pub fn escaped(&self) -> usize {\n        if self.tank.is_some() { return 0; }|escaped_counts_a_centre_written_outside_the_tank
T5|src/fluid.rs|                lo - v|                v - lo|water_stays_in_the_tank_at_one_iteration
T6|src/fluid.rs|            axis(p.z, self.min.z, Some(self.max.z)),|            Fix128::ZERO,|a_solid_that_pushes_centres_through_the_wall_does_not_take_them_out
T7|src/fluid_participant.rs|        if self.fluid.escaped() > 0 {\n            return Err(ParticipantFault::InvalidState);\n        }\n        // a solid whose|        // a solid whose|a_centre_outside_the_tank_before_a_step_is_a_fault
T8|src/fluid_participant.rs|        if let Some(tank) = self.fluid.tank() {|        if let Some(tank) = self.fluid.tank().xor(self.fluid.tank()) {|a_tank_world_snapshot_is_refused_by_water_without_the_tank
M
)

killed=0; total=0
while IFS='|' read -r id file old new want; do
  [ -z "$id" ] && continue
  total=$((total + 1))
  if [ -z "$want" ] || [[ "$want" == *" "* ]] || [[ "$want" == *"|"* ]]; then echo "$id BAD ROW (a field holds the separator)"; exit 2; fi
  rm -rf "$WORK/m"; cp -R "$WORK/tree" "$WORK/m"
  python3 - "$WORK/m/$file" "$old" "$new" <<'PY'
import sys
p, old, new = sys.argv[1], sys.argv[2].replace('\\n', '\n').replace('\\|', '|'), sys.argv[3].replace('\\n', '\n').replace('\\|', '|')
t = open(p).read()
n = t.count(old)
if n != 1:
    sys.exit(f"anchor found {n} times: {old!r}")
open(p, 'w').write(t.replace(old, new))
PY
  log="$WORK/$id.log"
  ( cd "$WORK/m" && cargo test -q --release --no-fail-fast \
      --test fluid_tank_wall --test analytic_fluid_tank_containment \
      -- --skip the_tank_keeps_the_hydrostatic_column ) > "$log" 2>&1 || true
  if grep -qE "could not compile|^error\[E" "$log"; then
    echo "$id INVALID (does not compile)"; continue
  fi
  results=$(grep -c "^test result" "$log" || true)
  if [ "$results" != 2 ]; then echo "$id INVALID ($results test results)"; continue; fi
  if grep -qE "^    $want\$|^---- $want " "$log"; then
    echo "$id KILLED by $want"; killed=$((killed + 1))
  else
    echo "$id SURVIVED (expected $want to fail)"; grep -E "^test result|^    [a-z_]+$" "$log" | head
  fi
done <<< "$MUTANTS"
echo "killed $killed of $total"
[ "$total" -gt 0 ] && [ "$killed" = "$total" ]
