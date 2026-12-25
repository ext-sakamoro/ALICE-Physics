# Temporary: prints, for each substep, the pairs that the grid read by the viscosity does not give.
import pathlib
p = pathlib.Path("src/fluid.rs"); t = p.read_text(encoding="utf-8")
a = "        self.apply_viscosity();\n"
assert t.count(a) == 1
p.write_text(t.replace(a, """        {
            let (n, h) = (self.particle_count(), self.config.kernel_radius);
            let (mut near, mut missed, mut buf) = (0_usize, 0_usize, Vec::new());
            for i in 0..n {
                self.grid.query_neighbors_into(self.positions[i], &mut buf);
                let seen: std::collections::BTreeSet<usize> =
                    buf.iter().map(|&j| self.entry_base(j)).collect();
                for j in 0..n {
                    let d = self.positions[i] - self.positions[j];
                    if i != j && d.length_squared() < h * h {
                        near += 1;
                        missed += usize::from(!seen.contains(&j));
                    }
                }
            }
            let sum = |f: &Self| {
                let mut s = 0xcbf2_9ce4_8422_2325_u64;
                for v in f.positions.iter().chain(&f.velocities) {
                    for c in [v.x, v.y, v.z] {
                        for w in [c.hi as u64, c.lo] {
                            s = (s ^ w).wrapping_mul(0x0000_0100_0000_01b3);
                        }
                    }
                }
                s
            };
            println!("STATE before the viscosity {:016x}", sum(self));
            println!("PAIRS near {near} missed {missed} viscosity {}", self.config.viscosity.to_f64());
        }
""" + a + """        {
            let mut s = 0xcbf2_9ce4_8422_2325_u64;
            for v in self.positions.iter().chain(&self.velocities) {
                for c in [v.x, v.y, v.z] {
                    for w in [c.hi as u64, c.lo] {
                        s = (s ^ w).wrapping_mul(0x0000_0100_0000_01b3);
                    }
                }
            }
            println!("STATE after the viscosity {s:016x}");
        }
"""), encoding="utf-8")
