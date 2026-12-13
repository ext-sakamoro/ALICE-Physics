//! Benchmarks for ALICE-Physics
//!
//! Run with: `cargo bench`

use criterion::{black_box, criterion_group, criterion_main, Criterion};

use alice_physics_core::bvh::BvhPrimitive;
use alice_physics_core::collider::AABB;
use alice_physics_core::{Fix128, LinearBvh, PhysicsConfig, PhysicsWorld, RigidBody, Vec3Fix};

// ============================================================================
// Physics step benchmarks
// ============================================================================

fn bench_physics_step(c: &mut Criterion) {
    let mut group = c.benchmark_group("physics_step");

    group.bench_function("single_body_60_steps", |b| {
        b.iter(|| {
            let config = PhysicsConfig::default();
            let mut world = PhysicsWorld::new(config);
            world.add_body(RigidBody::new_dynamic(
                Vec3Fix::from_int(0, 100, 0),
                Fix128::ONE,
            ));
            let dt = Fix128::from_ratio(1, 60);
            for _ in 0..60 {
                world
                    .step(black_box(dt))
                    .expect("nothing in this scene is refused");
            }
            world.bodies[0].position
        });
    });

    group.bench_function("ten_bodies_60_steps", |b| {
        b.iter(|| {
            let config = PhysicsConfig::default();
            let mut world = PhysicsWorld::new(config);
            for i in 0..10 {
                world.add_body(RigidBody::new_dynamic(
                    Vec3Fix::from_int(i * 3, 50, 0),
                    Fix128::ONE,
                ));
            }
            let dt = Fix128::from_ratio(1, 60);
            for _ in 0..60 {
                world
                    .step(black_box(dt))
                    .expect("nothing in this scene is refused");
            }
            world.bodies[0].position
        });
    });

    // 1000 overlapping spheres on a 10³ grid (the external-review scene,
    // 2026-09-15): exercises BVH build + find_pairs + sphere narrow phase +
    // contact solve in every substep (Small Steps, 8 × per frame at defaults).
    // 1.1.0 measured 432 ms/frame (dead broad phase + Newton sqrt).
    group.sample_size(20);
    group.bench_function("thousand_overlapping_spheres_1_step", |b| {
        b.iter_batched(
            || {
                let mut world = PhysicsWorld::new(PhysicsConfig::default());
                for x in 0..10i64 {
                    for y in 0..10i64 {
                        for z in 0..10i64 {
                            // spacing 1.5 < diameter 2 → every neighbour pair overlaps
                            let pos = Vec3Fix::new(
                                Fix128::from_ratio(3 * x, 2),
                                Fix128::from_ratio(3 * y, 2) + Fix128::from_int(20),
                                Fix128::from_ratio(3 * z, 2),
                            );
                            world.add_body_with_radius(
                                RigidBody::new_dynamic(pos, Fix128::ONE),
                                Fix128::ONE,
                            );
                        }
                    }
                }
                world
            },
            |mut world| {
                world
                    .step(black_box(Fix128::from_ratio(1, 60)))
                    .expect("nothing in this scene is refused");
                world.bodies[0].position
            },
            criterion::BatchSize::LargeInput,
        );
    });

    // The same scene through `step_parallel` (rayon, every core): the numbers
    // above are one core; this one shows what the parallel constraint batches
    // and island dispatch add. Run with `--features parallel`.
    #[cfg(feature = "parallel")]
    group.bench_function("thousand_overlapping_spheres_1_step_parallel", |b| {
        b.iter_batched(
            thousand_overlapping_spheres,
            |mut world| {
                world
                    .step_parallel(black_box(Fix128::from_ratio(1, 60)))
                    .expect("nothing in this scene is refused");
                world.bodies[0].position
            },
            criterion::BatchSize::LargeInput,
        );
    });

    group.finish();
}

/// 1000 spheres of radius 1 on a 10³ grid with spacing 1.5 (every neighbour
/// pair overlaps).
#[cfg(feature = "parallel")]
fn thousand_overlapping_spheres() -> PhysicsWorld {
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    for x in 0..10i64 {
        for y in 0..10i64 {
            for z in 0..10i64 {
                let pos = Vec3Fix::new(
                    Fix128::from_ratio(3 * x, 2),
                    Fix128::from_ratio(3 * y, 2) + Fix128::from_int(20),
                    Fix128::from_ratio(3 * z, 2),
                );
                world.add_body_with_radius(RigidBody::new_dynamic(pos, Fix128::ONE), Fix128::ONE);
            }
        }
    }
    world
}

// ============================================================================
// Math operation benchmarks
// ============================================================================

fn bench_math_ops(c: &mut Criterion) {
    let mut group = c.benchmark_group("math_ops");

    let a = Fix128::from_raw(12_345, 0xABCD_EF01_2345_6789);
    let b = Fix128::from_raw(67_890, 0x9876_5432_10FE_DCBA);

    group.bench_function("fix128_mul", |bench| {
        bench.iter(|| black_box(black_box(a) * black_box(b)));
    });

    group.bench_function("fix128_div", |bench| {
        let divisor = Fix128::from_raw(67, 0x9876_5432_10FE_DCBA);
        bench.iter(|| black_box(black_box(a) / black_box(divisor)));
    });

    group.bench_function("fix128_sqrt", |bench| {
        let val = Fix128::from_int(12345);
        bench.iter(|| black_box(black_box(val).sqrt()));
    });

    let va = Vec3Fix::from_int(3, 4, 5);
    let vb = Vec3Fix::from_int(6, 7, 8);

    group.bench_function("vec3_dot", |bench| {
        bench.iter(|| black_box(black_box(va).dot(black_box(vb))));
    });

    group.bench_function("vec3_cross", |bench| {
        bench.iter(|| black_box(black_box(va).cross(black_box(vb))));
    });

    group.bench_function("vec3_normalize", |bench| {
        bench.iter(|| black_box(black_box(va).normalize()));
    });

    group.bench_function("fix128_sin_cos", |bench| {
        let angle = Fix128::from_ratio(1, 4); // ~0.25 radians
        bench.iter(|| black_box(black_box(angle).sin_cos()));
    });

    group.finish();
}

// ============================================================================
// BVH query benchmarks
// ============================================================================

fn bench_bvh_query(c: &mut Criterion) {
    let mut group = c.benchmark_group("bvh_query");

    // Build BVH with 100 primitives
    let prims: Vec<BvhPrimitive> = (0u32..100)
        .map(|i| {
            let x = Fix128::from_int(i64::from(i) * 2);
            BvhPrimitive {
                aabb: AABB::new(
                    Vec3Fix::new(x, Fix128::ZERO, Fix128::ZERO),
                    Vec3Fix::new(x + Fix128::ONE, Fix128::ONE, Fix128::ONE),
                ),
                index: i,
                morton: 0,
            }
        })
        .collect();
    let bvh = LinearBvh::build(prims);

    group.bench_function("query_100_prims", |bench| {
        let q = AABB::new(Vec3Fix::from_int(10, 0, 0), Vec3Fix::from_int(20, 1, 1));
        bench.iter(|| black_box(bvh.query(black_box(&q))));
    });

    // Build BVH with 1000 primitives
    let prims_1k: Vec<BvhPrimitive> = (0u32..1000)
        .map(|i| {
            let x = Fix128::from_int(i64::from(i) * 2);
            let z = Fix128::from_int(i64::from(i / 32) * 2);
            BvhPrimitive {
                aabb: AABB::new(
                    Vec3Fix::new(x, Fix128::ZERO, z),
                    Vec3Fix::new(x + Fix128::ONE, Fix128::ONE, z + Fix128::ONE),
                ),
                index: i,
                morton: 0,
            }
        })
        .collect();
    let bvh_1k = LinearBvh::build(prims_1k);

    group.bench_function("query_1000_prims", |bench| {
        let q = AABB::new(Vec3Fix::from_int(50, 0, 0), Vec3Fix::from_int(60, 1, 5));
        bench.iter(|| black_box(bvh_1k.query(black_box(&q))));
    });

    group.finish();
}

// ============================================================================
// Turn D next-step: LinearBvh refit vs full rebuild
// ============================================================================

fn bench_bvh_refit(c: &mut Criterion) {
    let mut group = c.benchmark_group("bvh_refit_vs_build");

    let prims_1k: Vec<BvhPrimitive> = (0..1000_i64)
        .map(|i| BvhPrimitive {
            aabb: AABB::new(Vec3Fix::from_int(i, 0, 0), Vec3Fix::from_int(i + 1, 1, 1)),
            index: i as u32,
            morton: 0,
        })
        .collect();
    let new_aabbs_1k: Vec<AABB> = (0..1000_i64)
        .map(|i| AABB::new(Vec3Fix::from_int(i, 10, 0), Vec3Fix::from_int(i + 1, 11, 1)))
        .collect();

    group.bench_function("refit_1000_prims", |b| {
        let mut bvh = LinearBvh::build(prims_1k.clone());
        b.iter(|| {
            bvh.refit_leaves(black_box(&new_aabbs_1k));
        });
    });

    group.bench_function("full_rebuild_1000_prims", |b| {
        b.iter(|| {
            let _bvh = LinearBvh::build(black_box(prims_1k.clone()));
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_physics_step,
    bench_math_ops,
    bench_bvh_query,
    bench_bvh_refit,
);
criterion_main!(benches);
