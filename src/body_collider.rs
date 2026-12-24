//! The convex colliders a body can carry and the narrow-phase between them.
//!
//! A body's collider is either one convex [`Shape`] or a [`CompoundShape`] — a
//! union of convex children, which is **not** convex and so cannot go through GJK as
//! one piece (its support function is the support of its convex hull, which fills
//! the gaps between children). A collider is therefore broken into *pieces*, each
//! convex, and two colliders are in contact when any pair of their pieces is; the
//! contact reported is the deepest pair's.
//!
//! Author: Moroya Sakamoto

#[cfg(feature = "std")]
use crate::box_collider::OrientedBox;
use crate::collider::{contact, gjk, Contact, Sphere, Support, AABB};
use crate::compound::{CompoundChild, CompoundShape, ShapeRef};
use crate::heightfield::HeightField;
use crate::math::{Fix128, Mat3Fix, QuatFix, Vec3Fix};
use crate::plane_collider::PlaneCollider;
#[cfg(feature = "std")]
use crate::sdf_collider::{
    box_sample_points, collide_aabb_checked, collide_capsule_checked, collide_point_checked,
    collide_points_checked, collide_sphere_checked, CheckedReach, SdfCollider, WalledFieldRefusal,
};
use crate::shape::{PosedShape, Shape};
use crate::static_collider::StaticCollider;
use crate::trimesh::TriMesh;
use crate::world_shape_query::TriangleSupport;

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

/// What a body collides as, beyond its collision sphere.
#[derive(Clone, Debug)]
pub(crate) enum BodyCollider {
    /// One convex solid.
    Shape(Shape),
    /// A union of convex children, in the body's frame with its centre of mass at the
    /// origin.
    Compound(CompoundShape),
}

/// One convex piece of a collider, placed in the world.
enum Piece<'a> {
    Shape(PosedShape),
    Child {
        child: &'a CompoundChild,
        position: Vec3Fix,
        rotation: QuatFix,
    },
}

impl Support for Piece<'_> {
    fn support(&self, direction: Vec3Fix) -> Vec3Fix {
        match self {
            Self::Shape(posed) => posed.support(direction),
            Self::Child {
                child,
                position,
                rotation,
            } => child.support_world(direction, *position, *rotation),
        }
    }
}

impl Piece<'_> {
    /// Whether the piece has flat faces (or a flat cap) it can rest on: a box, a
    /// wedge, a cylinder, a cone, a compound's box or convex hull. Such a piece
    /// touches a floor along a face, so it gets a contact manifold
    /// ([`face_manifold`]); a round piece touches at one point.
    fn has_flat_faces(&self) -> bool {
        match self {
            Self::Shape(posed) => matches!(
                posed.shape,
                Shape::Box { .. }
                    | Shape::Wedge { .. }
                    | Shape::Cylinder { .. }
                    | Shape::Cone { .. }
                    | Shape::Torus { .. }
            ),
            Self::Child { child, .. } => {
                matches!(child.shape, ShapeRef::Box(_) | ShapeRef::ConvexHull(_))
            }
        }
    }

    /// This piece as a ball, when it is one: a compound's sphere child, or an
    /// ellipsoid with equal semi-axes.
    fn as_ball(&self) -> Option<Sphere> {
        match self {
            Self::Shape(PosedShape {
                shape: Shape::Ellipsoid { radii },
                position,
                ..
            }) if radii.x == radii.y && radii.y == radii.z => Some(Sphere::new(*position, radii.x)),
            Self::Child {
                child,
                position,
                rotation,
            } => match &child.shape {
                ShapeRef::Sphere(sphere) => {
                    let body_rot = rotation.unit_rotation();
                    let child_rot = body_rot.mul(child.local_rotation);
                    let child_pos = *position + body_rot.rotate_vec(child.local_position);
                    Some(Sphere::new(
                        child_pos + child_rot.rotate_vec(sphere.center),
                        sphere.radius,
                    ))
                }
                _ => None,
            },
            Self::Shape(_) => None,
        }
    }
}

impl BodyCollider {
    /// A box that contains the whole collider, for a body at `position` turned by
    /// `rotation`: the shape's own closed-form world box, or the union of a
    /// compound's children's world boxes. Tighter than the cube of the bounding
    /// sphere for any collider that is not round.
    pub(crate) fn world_aabb(&self, position: Vec3Fix, rotation: QuatFix) -> AABB {
        match self {
            Self::Shape(shape) => PosedShape {
                shape: *shape,
                position,
                rotation,
            }
            .world_aabb(),
            Self::Compound(compound) => compound.world_aabb(position, rotation),
        }
    }

    /// The convex pieces of this collider for a body at `position` turned by
    /// `rotation`, each with a box that contains it. Only the pieces whose box meets
    /// `against` are returned: a piece outside it cannot touch whatever `against`
    /// bounds.
    fn pieces(
        &self,
        position: Vec3Fix,
        rotation: QuatFix,
        against: &AABB,
    ) -> Vec<(Piece<'_>, AABB)> {
        match self {
            Self::Shape(shape) => vec![(
                Piece::Shape(PosedShape {
                    shape: *shape,
                    position,
                    rotation,
                }),
                self.world_aabb(position, rotation),
            )],
            Self::Compound(compound) => compound
                .overlapping_children(against, position, rotation)
                .into_iter()
                .map(|i| {
                    (
                        Piece::Child {
                            child: &compound.children[i],
                            position,
                            rotation,
                        },
                        compound.child_world_aabb(i, position, rotation),
                    )
                })
                .collect(),
        }
    }

    /// Radius of a sphere about the body's origin (its centre of mass) that contains
    /// the whole collider, or `None` when it does not fit `Fix128` (the lengths are
    /// formed without squaring out of the range, as [`Shape::checked_bounding_radius`]).
    pub(crate) fn checked_bounding_radius(&self) -> Option<Fix128> {
        match self {
            Self::Shape(shape) => shape.checked_bounding_radius(),
            Self::Compound(compound) => {
                // The corners of each child's box in the body's own frame bound it;
                // the farthest corner from the origin bounds the union.
                let mut radius = Fix128::ZERO;
                for i in 0..compound.children.len() {
                    let b = compound.child_world_aabb(i, Vec3Fix::ZERO, QuatFix::IDENTITY);
                    for &x in &[b.min.x, b.max.x] {
                        for &y in &[b.min.y, b.max.y] {
                            for &z in &[b.min.z, b.max.z] {
                                let d = Vec3Fix::new(x, y, z).checked_length_scaled()?;
                                if d > radius {
                                    radius = d;
                                }
                            }
                        }
                    }
                }
                Some(radius)
            }
        }
    }
}

/// How many times the support point is chased along the SDF's gradient.
#[cfg(feature = "std")]
const SDF_SUPPORT_ITERATIONS: usize = 6;

/// Keeps the deeper of two optional contacts.
#[cfg(feature = "std")]
fn deeper(best: &mut Option<Contact>, candidate: Option<Contact>) {
    if let Some(c) = candidate {
        if best.is_none_or(|b| c.depth > b.depth) {
            *best = Some(c);
        }
    }
}

/// A convex solid against an SDF by its support function: the point of the solid
/// furthest *into* the field is found by repeatedly taking the support point
/// against the field's outward normal (at the centre first, then at each support
/// point found). That is exact for a flat field (the normal does not change, so
/// the first support point is the deepest) and follows the surface for a curved
/// one, where it finds a point on the solid that is locally deepest.
#[cfg(feature = "std")]
fn convex_sdf_contact(
    solid: &impl Support,
    centre: Vec3Fix,
    sdf: &SdfCollider,
    margin: f32,
    token: &CheckedReach,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    let outward = |at: Vec3Fix| {
        let (lx, ly, lz) = sdf.world_to_local(at);
        token.read_collider(sdf, margin)?;
        let (nx, ny, nz) = sdf.field.normal(lx, ly, lz);
        Ok::<Vec3Fix, WalledFieldRefusal>(sdf.local_normal_to_world(nx, ny, nz))
    };
    let mut at = centre;
    let mut best = None;
    let frame = sdf.frame();
    for _ in 0..SDF_SUPPORT_ITERATIONS {
        let point = solid.support(-outward(at)?);
        deeper(
            &mut best,
            collide_point_checked(point, &*sdf.field, &frame, margin, token)?,
        );
        if point == at {
            break;
        }
        at = point;
    }
    Ok(best)
}

/// A box against an SDF: the deepest of the 27 points that
/// `collide_aabb_sdf` samples (an axis-aligned box goes through it), turned with
/// the box. Exact for a flat field, whose deepest point of a box is a corner.
#[cfg(feature = "std")]
fn box_sdf_contact(
    b: &OrientedBox,
    sdf: &SdfCollider,
    margin: f32,
    token: &CheckedReach,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    // The axis-aligned box reads `collide_aabb_sdf`'s 27 points.
    if b.rotation == QuatFix::IDENTITY && margin == 0.0 {
        let aabb = b.aabb();
        return collide_aabb_checked(aabb.min, aabb.max, sdf, token);
    }
    collide_points_checked(
        &box_sample_points(b.center, b.half_extents, b.rotation),
        sdf,
        margin,
        token,
    )
}

/// One shape, placed in the world, against an SDF.
#[cfg(feature = "std")]
fn posed_sdf_contact(
    posed: &PosedShape,
    sdf: &SdfCollider,
    margin: f32,
    token: &CheckedReach,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    match posed.shape {
        Shape::Box { half_extents } => box_sdf_contact(
            &OrientedBox::new(posed.position, half_extents, posed.rotation),
            sdf,
            margin,
            token,
        ),
        Shape::Ellipsoid { radii } if radii.x == radii.y && radii.y == radii.z => {
            collide_sphere_checked(
                posed.position,
                radii.x,
                &*sdf.field,
                &sdf.frame(),
                margin,
                token,
            )
        }
        _ => convex_sdf_contact(posed, posed.position, sdf, margin, token),
    }
}

/// One child of a compound, placed in the world by its body's pose, against an SDF.
#[cfg(feature = "std")]
fn child_sdf_contact(
    child: &CompoundChild,
    body_position: Vec3Fix,
    body_rotation: QuatFix,
    sdf: &SdfCollider,
    margin: f32,
    token: &CheckedReach,
) -> Result<Option<Contact>, WalledFieldRefusal> {
    let body_rotation = body_rotation.unit_rotation();
    let position = body_position + body_rotation.rotate_vec(child.local_position);
    let rotation = body_rotation.mul(child.local_rotation);
    match &child.shape {
        ShapeRef::Sphere(s) => collide_sphere_checked(
            position + rotation.rotate_vec(s.center),
            s.radius,
            &*sdf.field,
            &sdf.frame(),
            margin,
            token,
        ),
        ShapeRef::Capsule(c) => collide_capsule_checked(
            position + rotation.rotate_vec(c.a),
            position + rotation.rotate_vec(c.b),
            c.radius,
            sdf,
            margin,
            token,
        ),
        ShapeRef::Box(b) => box_sdf_contact(
            &OrientedBox::new(
                position + rotation.rotate_vec(b.center),
                b.half_extents,
                rotation.mul(b.rotation),
            ),
            sdf,
            margin,
            token,
        ),
        ShapeRef::ConvexHull(hull) => {
            let world: Vec<Vec3Fix> = hull
                .vertices
                .iter()
                .map(|&v| position + rotation.rotate_vec(v))
                .collect();
            collide_points_checked(&world, sdf, margin, token)
        }
    }
}

#[cfg(feature = "std")]
impl BodyCollider {
    /// How far from the points it reads ([`Self::sdf_contact_within`] and
    /// [`Self::sdf_manifold`]) this collider trusts an SDF's distance, beyond the
    /// margin: the radius of a sphere (an ellipsoid with equal radii, a sphere
    /// child) or a capsule child, which are read at their centres or axis; 0 for
    /// every other piece, which is read at points on it (box corners and centre,
    /// hull vertices, the support point of a convex shape, the face corners of a
    /// manifold). The largest over the pieces, in world units: a walled
    /// collider's clearance times its scale must be at least this.
    #[cfg(feature = "std")]
    #[must_use]
    pub(crate) fn sdf_shape_reach(&self) -> Fix128 {
        match self {
            Self::Shape(Shape::Ellipsoid { radii }) if radii.x == radii.y && radii.y == radii.z => {
                radii.x
            }
            Self::Shape(_) => Fix128::ZERO,
            Self::Compound(compound) => compound
                .children
                .iter()
                .map(|child| match &child.shape {
                    ShapeRef::Sphere(s) => s.radius,
                    ShapeRef::Capsule(c) => c.radius,
                    ShapeRef::Box(_) | ShapeRef::ConvexHull(_) => Fix128::ZERO,
                })
                .fold(Fix128::ZERO, |a, b| if b > a { b } else { a }),
        }
    }

    /// The deepest contact of this collider, for a body at `position` turned
    /// by `rotation`, with an SDF, or `None` when no piece reaches into it;
    /// a piece short of the field by less than `margin` (world units) is
    /// reported as a contact with a gap (negative `depth`, a speculative
    /// contact). The normal pushes the collider out of the field; `depth` is
    /// how far.
    ///
    /// A sphere, an ellipsoid with equal radii and a capsule child use their
    /// own sphere / capsule tests, a box its corners and centre, a hull its
    /// vertices, and any other convex shape its support point against the
    /// field's normal ([`convex_sdf_contact`]). Against a flat field every
    /// one of these is exact; against a curved one a face or an edge can
    /// reach deeper than the points sampled.
    ///
    /// `token` is made for `sdf` ([`crate::sdf_collider::checked_reach_of`])
    /// with a reach of [`Self::sdf_shape_reach`] plus `margin`; each piece
    /// reads the walls and clearance again with its own radius plus `margin`
    /// and the first refusal is returned.
    // LIMITATION(COV-RIGID-068): against a curved one a face or an edge can reach deeper than the points sampled.
    pub(crate) fn sdf_contact_within(
        &self,
        position: Vec3Fix,
        rotation: QuatFix,
        sdf: &SdfCollider,
        margin: f32,
        token: &CheckedReach,
    ) -> Result<Option<Contact>, WalledFieldRefusal> {
        match self {
            Self::Shape(shape) => posed_sdf_contact(
                &PosedShape {
                    shape: *shape,
                    position,
                    rotation,
                },
                sdf,
                margin,
                token,
            ),
            Self::Compound(compound) => {
                let mut best = None;
                for child in &compound.children {
                    deeper(
                        &mut best,
                        child_sdf_contact(child, position, rotation, sdf, margin, token)?,
                    );
                }
                Ok(best)
            }
        }
    }

    /// The contact manifold of this collider against an SDF: each touching
    /// piece's deepest point (as [`Self::sdf_contact`] finds it), widened for a
    /// piece with flat faces to the corners of the face it rests on: the support
    /// points along the four directions of [`face_manifold`] about the deepest
    /// point's normal, each tested against the field itself (its own depth and
    /// normal; kept when it reaches into the field, or comes within `margin`
    /// of it as a speculative point). Feature numbers are
    /// `4 · piece + direction`.
    #[cfg(feature = "std")]
    pub(crate) fn sdf_manifold(
        &self,
        position: Vec3Fix,
        rotation: QuatFix,
        sdf: &SdfCollider,
        margin: f32,
        token: &CheckedReach,
    ) -> Result<Vec<(Contact, u32)>, WalledFieldRefusal> {
        let own = self.world_aabb(position, rotation);
        let mut out = Vec::new();
        for (index, (piece, _)) in self
            .pieces(position, rotation, &own)
            .into_iter()
            .enumerate()
        {
            let deepest = match &piece {
                Piece::Shape(posed) => posed_sdf_contact(posed, sdf, margin, token)?,
                Piece::Child { child, .. } => {
                    child_sdf_contact(child, position, rotation, sdf, margin, token)?
                }
            };
            let Some(deepest) = deepest else {
                continue;
            };
            let base = 4 * index as u32;
            if !piece.has_flat_faces() {
                out.push((deepest, base));
                continue;
            }
            let n = deepest.normal;
            let (t1, t2) = crate::math::tangent_basis(n);
            let mut points: Vec<(Contact, u32)> = Vec::with_capacity(4);
            for (k, (s1, s2)) in [(1, 1), (-1, 1), (-1, -1), (1, -1)].into_iter().enumerate() {
                let p = lean_support(
                    &piece,
                    -n,
                    t1 * Fix128::from_int(s1) + t2 * Fix128::from_int(s2),
                );
                if near_any(points.iter().map(|(c, _)| c.point_a), p) {
                    continue;
                }
                if let Some(c) = collide_point_checked(p, &*sdf.field, &sdf.frame(), margin, token)?
                {
                    points.push((c, base + k as u32));
                }
            }
            if points.is_empty() {
                out.push((deepest, base));
            } else {
                out.extend(points);
            }
        }
        Ok(out)
    }
}

/// The deepest contact between two colliders, or `None`: GJK/EPA on every pair of
/// pieces whose boxes meet. The normal points from `b` to `a`.
#[cfg(test)]
pub(crate) fn contact_between(
    a: &BodyCollider,
    (position_a, rotation_a): (Vec3Fix, QuatFix),
    b: &BodyCollider,
    (position_b, rotation_b): (Vec3Fix, QuatFix),
) -> Option<Contact> {
    let (box_a, box_b) = (
        a.world_aabb(position_a, rotation_a),
        b.world_aabb(position_b, rotation_b),
    );
    if !box_a.intersects(&box_b) {
        return None;
    }
    let pieces_a = a.pieces(position_a, rotation_a, &box_b);
    let pieces_b = b.pieces(position_b, rotation_b, &box_a);
    let mut deepest: Option<Contact> = None;
    for (pa, box_a) in &pieces_a {
        for (pb, box_b) in &pieces_b {
            if !box_a.intersects(box_b) {
                continue;
            }
            if let Some(hit) = contact(pa, pb) {
                if deepest.is_none_or(|d| hit.depth > d.depth) {
                    deepest = Some(hit);
                }
            }
        }
    }
    deepest
}

/// The contact manifold between two colliders: for every pair of pieces whose
/// boxes meet and which touch, the box–box clipping manifold
/// ([`box_box_manifold`], about the pair's deepest GJK/EPA normal) when both
/// pieces are boxes, the deepest point otherwise. Feature numbers are
/// `64 · pair + point` (pairs in the order of the two piece lists). The normal
/// points from `b` to `a`.
pub(crate) fn contact_manifold_between(
    a: &BodyCollider,
    (position_a, rotation_a): (Vec3Fix, QuatFix),
    b: &BodyCollider,
    (position_b, rotation_b): (Vec3Fix, QuatFix),
    margin: Fix128,
) -> Vec<(Contact, u32)> {
    let grow = |bx: AABB| {
        AABB::new(
            bx.min - Vec3Fix::new(margin, margin, margin),
            bx.max + Vec3Fix::new(margin, margin, margin),
        )
    };
    let (box_a, box_b) = (
        grow(a.world_aabb(position_a, rotation_a)),
        b.world_aabb(position_b, rotation_b),
    );
    if !box_a.intersects(&box_b) {
        return Vec::new();
    }
    let pieces_a = a.pieces(position_a, rotation_a, &box_b);
    let pieces_b = b.pieces(position_b, rotation_b, &box_a);
    let mut out = Vec::new();
    let mut pair = 0u32;
    for (pa, box_a) in &pieces_a {
        for (pb, box_b) in &pieces_b {
            let base = 64 * pair;
            pair += 1;
            if !box_a.intersects(box_b) {
                continue;
            }
            // Overlapping: EPA's deepest point. Apart by less than `margin`: the
            // nearest points (a speculative contact with a gap, depth `−dist`).
            let deepest = match contact(pa, pb) {
                Some(c) => c,
                None if margin > Fix128::ZERO => {
                    let Some((dist, wa, wb)) = crate::world_shape_query::gjk_distance(pa, pb)
                    else {
                        continue;
                    };
                    if dist >= margin || dist.is_zero() {
                        continue;
                    }
                    Contact {
                        depth: -dist,
                        normal: (wa - wb) / dist,
                        point_a: wa,
                        point_b: wb,
                    }
                }
                None => continue,
            };
            let points = match (placed_box(pa), placed_box(pb)) {
                (Some(ba), Some(bb)) => box_box_manifold(&ba, &bb, deepest.normal, margin),
                _ if pa.has_flat_faces() || pb.has_flat_faces() => {
                    support_face_manifold(pa, pb, deepest, margin)
                }
                _ => Vec::new(),
            };
            if points.is_empty() {
                out.push((deepest, base));
            } else {
                out.extend(points.into_iter().map(|(c, f)| (c, base + f)));
            }
        }
    }
    out
}

/// Whether any piece of `a` meets any piece of `b` (GJK; touching counts).
pub(crate) fn colliders_meet(
    a: &BodyCollider,
    (position_a, rotation_a): (Vec3Fix, QuatFix),
    b: &BodyCollider,
    (position_b, rotation_b): (Vec3Fix, QuatFix),
) -> bool {
    let (box_a, box_b) = (
        a.world_aabb(position_a, rotation_a),
        b.world_aabb(position_b, rotation_b),
    );
    if !box_a.intersects(&box_b) {
        return false;
    }
    let pieces_a = a.pieces(position_a, rotation_a, &box_b);
    let pieces_b = b.pieces(position_b, rotation_b, &box_a);
    pieces_a.iter().any(|(pa, box_a)| {
        pieces_b
            .iter()
            .any(|(pb, box_b)| box_a.intersects(box_b) && gjk(pa, pb).colliding)
    })
}

/// The deepest contact between a collider and a plain sphere (a body that has a
/// collision radius but no collider): GJK/EPA on every piece of the collider whose
/// box meets the sphere's box, with the sphere as its own support. When
/// `collider_is_a` the collider is body A and the normal points from the sphere to
/// the collider; otherwise the sphere is body A and the normal points from the
/// collider to the sphere (B to A either way, the [`Contact`] contract).
/// [`contact_with_sphere`] within `margin`: the sphere grown by `margin`, the
/// contact then moved back to the sphere's own surface (depth `−gap` for a
/// sphere apart by `gap < margin`).
pub(crate) fn contact_with_sphere_within(
    collider: &BodyCollider,
    pose: (Vec3Fix, QuatFix),
    sphere: Sphere,
    collider_is_a: bool,
    margin: Fix128,
) -> Option<Contact> {
    if margin.is_zero() {
        return contact_with_sphere(collider, pose, sphere, collider_is_a);
    }
    let grown = Sphere::new(sphere.center, sphere.radius + margin);
    let c = contact_with_sphere(collider, pose, grown, collider_is_a)?;
    let depth = c.depth - margin;
    // The sphere's point moves back across the normal by the margin.
    Some(if collider_is_a {
        Contact {
            depth,
            point_b: c.point_b - c.normal * margin,
            ..c
        }
    } else {
        Contact {
            depth,
            point_a: c.point_a + c.normal * margin,
            ..c
        }
    })
}

pub(crate) fn contact_with_sphere(
    collider: &BodyCollider,
    (position, rotation): (Vec3Fix, QuatFix),
    sphere: Sphere,
    collider_is_a: bool,
) -> Option<Contact> {
    let r = sphere.radius;
    let sphere_box = AABB::from_center_half(sphere.center, Vec3Fix::new(r, r, r));
    if !collider
        .world_aabb(position, rotation)
        .intersects(&sphere_box)
    {
        return None;
    }
    let mut deepest: Option<Contact> = None;
    for (piece, piece_box) in collider.pieces(position, rotation, &sphere_box) {
        if !piece_box.intersects(&sphere_box) {
            continue;
        }
        let hit = match ellipsoid_sphere_contact(&piece, sphere, collider_is_a) {
            Some(exact) => exact,
            None if collider_is_a => contact(&piece, &sphere),
            None => contact(&sphere, &piece),
        };
        if let Some(hit) = hit {
            if deepest.is_none_or(|d| hit.depth > d.depth) {
                deepest = Some(hit);
            }
        }
    }
    deepest
}

/// The point of a box's surface nearest to `c` and the outward normal there,
/// exactly: outside, `c` clamped into the box (the normal from the clamped point
/// to `c`); inside, the nearest face (its normal, the point `c` moved onto it).
/// `None` when `c` is on the surface or equally near two faces from inside (no
/// unique normal).
fn box_nearest_point(
    position: Vec3Fix,
    half: Vec3Fix,
    rotation: QuatFix,
    c: Vec3Fix,
) -> Option<(Vec3Fix, Vec3Fix)> {
    let q = rotation.unit_rotation();
    let l = q.conjugate().rotate_vec(c - position);
    let clamp = |v: Fix128, h: Fix128| v.max(-h).min(h);
    let k = Vec3Fix::new(clamp(l.x, half.x), clamp(l.y, half.y), clamp(l.z, half.z));
    let (n_local, x_local) = if k != l {
        let (n, d) = (l - k).normalize_with_length();
        if d.is_zero() {
            return None;
        }
        (n, k)
    } else {
        // Inside: the face with the smallest gap, in axis order on ties.
        let gaps = [half.x - l.x.abs(), half.y - l.y.abs(), half.z - l.z.abs()];
        let mut best = 0;
        for i in 1..3 {
            if gaps[i] < gaps[best] {
                best = i;
            }
        }
        if (0..3).any(|i| i != best && gaps[i] == gaps[best]) {
            return None;
        }
        let comp = [l.x, l.y, l.z][best];
        let sign = if comp.is_negative() {
            -Fix128::ONE
        } else {
            Fix128::ONE
        };
        let mut n = [Fix128::ZERO; 3];
        n[best] = sign;
        let mut x = [l.x, l.y, l.z];
        x[best] = sign * [half.x, half.y, half.z][best];
        (
            Vec3Fix::new(n[0], n[1], n[2]),
            Vec3Fix::new(x[0], x[1], x[2]),
        )
    };
    Some((position + q.rotate_vec(x_local), q.rotate_vec(n_local)))
}

/// The exact contact of a curved piece with a plain sphere: `Some(contact)`
/// (the inner `None` when they do not touch) for an ellipsoid with unequal
/// semi-axes or a torus, `None` for any other piece (GJK/EPA decides it), and
/// for a sphere centre where the nearest point is not unique (a torus's axis or
/// tube centreline).
///
/// The sphere's centre `c` has the nearest surface point `x` and the outward
/// normal `n` there; the signed distance is `(c − x) · n` and the depth `r`
/// minus it.
/// - Ellipsoid: [`crate::ellipsoid::Ellipsoid::nearest_point`] (Eberly's exact
///   algorithm) and the quadric's gradient.
/// - Box: [`box_nearest_point`].
/// - Torus (around local `Y`, ring radius `R`, tube radius `ρ`): the nearest
///   point of the ring circle `R (q_x, 0, q_z) / |(q_x, 0, q_z)|`, then `ρ` along
///   the unit vector from it to `q`.
///
/// GJK/EPA's normal for these pairs wobbled about `1e-3` off the exact one,
/// which rolled a ball off an apex where it should stay.
fn ellipsoid_sphere_contact(
    piece: &Piece<'_>,
    sphere: Sphere,
    collider_is_a: bool,
) -> Option<Option<Contact>> {
    let c = sphere.center;
    let (shape, position, rotation) = match piece {
        Piece::Shape(PosedShape {
            shape,
            position,
            rotation,
        }) => (*shape, *position, *rotation),
        // A compound's box child: its box placed by the body's pose and the
        // child's own (as `Piece::as_ball` places a sphere child).
        Piece::Child {
            child,
            position,
            rotation,
        } => match &child.shape {
            ShapeRef::Box(ob) => {
                let body_rot = rotation.unit_rotation();
                let child_rot = body_rot.mul(child.local_rotation);
                let child_pos = *position + body_rot.rotate_vec(child.local_position);
                (
                    Shape::Box {
                        half_extents: ob.half_extents,
                    },
                    child_pos + child_rot.rotate_vec(ob.center),
                    child_rot.mul(ob.rotation),
                )
            }
            _ => return None,
        },
    };
    let (position, rotation) = (&position, &rotation);
    let (x, n) = match shape {
        Shape::Ellipsoid { radii } if !(radii.x == radii.y && radii.y == radii.z) => {
            let ellipsoid = crate::ellipsoid::Ellipsoid::with_rotation(*position, radii, *rotation);
            let (x, _) = ellipsoid.nearest_point(c);
            (x, ellipsoid.normal_at(x))
        }
        Shape::Torus {
            major_radius,
            minor_radius,
        } => {
            let q_rot = rotation.unit_rotation();
            let q = q_rot.conjugate().rotate_vec(c - *position);
            let flat = Vec3Fix::new(q.x, Fix128::ZERO, q.z);
            let (dir, rho) = flat.normalize_with_length();
            if rho.is_zero() {
                return None;
            }
            let ring = dir * major_radius;
            let (n_local, dist) = (q - ring).normalize_with_length();
            if dist.is_zero() {
                return None;
            }
            let x_local = ring + n_local * minor_radius;
            (
                *position + q_rot.rotate_vec(x_local),
                q_rot.rotate_vec(n_local),
            )
        }
        Shape::Box { half_extents } => box_nearest_point(*position, half_extents, *rotation, c)?,
        _ => return None,
    };
    let depth = sphere.radius - (c - x).dot(n);
    if depth <= Fix128::ZERO {
        return Some(None);
    }
    let on_sphere = c - n * sphere.radius;
    Some(Some(if collider_is_a {
        Contact {
            depth,
            normal: -n,
            point_a: x,
            point_b: on_sphere,
        }
    } else {
        Contact {
            depth,
            normal: n,
            point_a: on_sphere,
            point_b: x,
        }
    }))
}

/// Whether any piece of a collider meets a plain sphere (GJK; touching counts).
pub(crate) fn collider_meets_sphere(
    collider: &BodyCollider,
    (position, rotation): (Vec3Fix, QuatFix),
    sphere: Sphere,
) -> bool {
    let r = sphere.radius;
    let sphere_box = AABB::from_center_half(sphere.center, Vec3Fix::new(r, r, r));
    if !collider
        .world_aabb(position, rotation)
        .intersects(&sphere_box)
    {
        return false;
    }
    collider
        .pieces(position, rotation, &sphere_box)
        .iter()
        .any(|(piece, piece_box)| {
            piece_box.intersects(&sphere_box) && gjk(piece, &sphere).colliding
        })
}

/// The unit quaternion of a rotation matrix (Shepperd's method: the largest of the
/// four candidates is divided by, so no division by a small number).
pub(crate) fn quat_from_rotation(m: Mat3Fix) -> QuatFix {
    let (r00, r10, r20) = (m.col0.x, m.col0.y, m.col0.z);
    let (r01, r11, r21) = (m.col1.x, m.col1.y, m.col1.z);
    let (r02, r12, r22) = (m.col2.x, m.col2.y, m.col2.z);
    let one = Fix128::ONE;
    let trace = r00 + r11 + r22;
    let q = if trace > Fix128::ZERO {
        let s = (trace + one).sqrt().double();
        QuatFix::new(
            (r21 - r12) / s,
            (r02 - r20) / s,
            (r10 - r01) / s,
            s / Fix128::from_int(4),
        )
    } else if r00 >= r11 && r00 >= r22 {
        let s = (one + r00 - r11 - r22).sqrt().double();
        QuatFix::new(
            s / Fix128::from_int(4),
            (r01 + r10) / s,
            (r02 + r20) / s,
            (r21 - r12) / s,
        )
    } else if r11 >= r22 {
        let s = (one + r11 - r00 - r22).sqrt().double();
        QuatFix::new(
            (r01 + r10) / s,
            s / Fix128::from_int(4),
            (r12 + r21) / s,
            (r02 - r20) / s,
        )
    } else {
        let s = (one + r22 - r00 - r11).sqrt().double();
        QuatFix::new(
            (r02 + r20) / s,
            (r12 + r21) / s,
            s / Fix128::from_int(4),
            (r10 - r01) / s,
        )
    };
    q.normalize()
}

/// How many times the tangent plane under a piece is taken again at the piece's
/// lowest point, against a height field.
const FIELD_SUPPORT_ITERATIONS: usize = 2;

impl BodyCollider {
    /// The deepest point of [`Self::static_manifold`] (what the unit tests of
    /// the single-point contact compare).
    #[cfg(test)]
    pub(crate) fn static_contact(
        &self,
        position: Vec3Fix,
        rotation: QuatFix,
        collider: &StaticCollider,
    ) -> Option<Contact> {
        self.static_manifold(position, rotation, collider, Fix128::ZERO)
            .into_iter()
            .map(|(c, _)| c)
            .max_by(|x, y| x.depth.cmp(&y.depth))
    }

    // LIMITATION(COV-RIGID-065): a height field whose bilinear cells curve under a piece is met at the tangent plane under its lowest point
    /// The contacts of this collider, for a body at `position` turned by `rotation`,
    /// with a static collider (empty when no piece reaches into it). Each normal
    /// points from the surface toward the body; translating the body by
    /// `depth · normal` moves that point out. Each touching piece's deepest point:
    ///
    /// - **Plane**: closed form. The plane is two-sided, as for a sphere: the side
    ///   is the one the body's centre of mass is on, and the piece's support point
    ///   against that side's normal is its deepest point.
    /// - **Triangle mesh**: GJK/EPA of each piece with every triangle whose box
    ///   meets the piece's box (the mesh's BVH), the deepest kept.
    /// - **Height field**: the tangent plane of the field under the piece's lowest
    ///   point, taken again at the new lowest point ([`FIELD_SUPPORT_ITERATIONS`]),
    ///   as for a sphere (the distance along the surface normal). Exact where the
    ///   field is planar under the piece (flat, or one constant slope).
    ///
    /// A piece with flat faces is widened from its deepest point by
    /// [`face_manifold`] to the corners of the face it rests on. Feature numbers are `4 · piece + direction` (piece in the
    /// order [`Self::pieces`] gives them).
    #[cfg(test)]
    pub(crate) fn static_manifold(
        &self,
        position: Vec3Fix,
        rotation: QuatFix,
        collider: &StaticCollider,
        margin: Fix128,
    ) -> Vec<(Contact, u32)> {
        self.static_manifold_on(position, rotation, collider, margin, None)
    }

    /// [`Self::static_manifold`] with a plane met on a given side (`front`:
    /// the side its normal points to) instead of the side the centre is on.
    pub(crate) fn static_manifold_on(
        &self,
        position: Vec3Fix,
        rotation: QuatFix,
        collider: &StaticCollider,
        margin: Fix128,
        plane_side: Option<bool>,
    ) -> Vec<(Contact, u32)> {
        let own = self.world_aabb(position, rotation);
        let mut out = Vec::new();
        for (index, (piece, piece_box)) in self
            .pieces(position, rotation, &own)
            .into_iter()
            .enumerate()
        {
            let hit = match collider {
                StaticCollider::Plane(plane) => {
                    plane_piece_contact(&piece, position, plane, margin, plane_side)
                }
                StaticCollider::TriMesh(mesh) => {
                    mesh_piece_contact(&piece, &piece_box, position, mesh)
                }
                StaticCollider::HeightField(field) => {
                    field_piece_contact(&piece, &piece_box, field, margin)
                }
            };
            let Some(deepest) = hit else {
                continue;
            };
            let base = 4 * index as u32;
            if piece.has_flat_faces() {
                for (c, k) in face_manifold(&piece, deepest, margin) {
                    out.push((c, base + k));
                }
            } else {
                out.push((deepest, base));
            }
        }
        out
    }
}

/// How far the manifold's search directions lean off the floor normal: `1/4`
/// (14°). A face tilted less than that from the floor gives its corners, one per
/// direction; a piece tilted more rests on an edge or a corner and the directions
/// meet the same points (kept once).
const FACE_LEAN: (i64, i64) = (1, 4);

/// The lean (`2⁻¹⁶`) a curved support set is sampled at, and the distance
/// (`2⁻¹⁴` m) under which two of its points are one.
const CURVED_LEAN: Fix128 = Fix128 { hi: 0, lo: 1 << 48 };
const SAME_POINT: Fix128 = Fix128 { hi: 0, lo: 1 << 50 };
/// How far (`2⁻³²` m) a support point may move when its lean doubles and still
/// be a vertex.
const VERTEX_SLACK: Fix128 = Fix128 { hi: 0, lo: 1 << 32 };

/// The support point of `piece` for the direction `dir` leaning towards
/// `lean_dir`: at the lean `FACE_LEAN` when that point is a vertex (it does
/// not move when the lean doubles: a face's corner, a line's end, a rim point
/// at its azimuth), so a face tilted less than `FACE_LEAN` gives its corners;
/// otherwise the surface is curved across the lean (a ball, a cylinder's side
/// across its axis, a torus's tube) and the point is taken at the lean
/// `CURVED_LEAN`, which is the support set's own point in that direction (a
/// ball's lowest point, a cylinder's line end, a torus's ring point), at most
/// `CURVED_LEAN · R` from it, instead of a point `atan(FACE_LEAN)` around the
/// curve that is no part of the contact.
fn lean_support(piece: &impl Support, dir: Vec3Fix, lean_dir: Vec3Fix) -> Vec3Fix {
    let lean = Fix128::from_ratio(FACE_LEAN.0, FACE_LEAN.1);
    let p = piece.support(dir + lean_dir * lean);
    let q = piece.support(dir + lean_dir * (lean + lean));
    if (p - q).length() <= VERTEX_SLACK {
        p
    } else {
        piece.support(dir + lean_dir * CURVED_LEAN)
    }
}

/// Whether `p` is within `SAME_POINT` of one of `points`.
fn near_any(points: impl IntoIterator<Item = Vec3Fix>, p: Vec3Fix) -> bool {
    points.into_iter().any(|q| (q - p).length() <= SAME_POINT)
}

/// The points of a flat-faced piece on a floor, from its deepest contact
/// `deepest` (normal out of the floor, `point_b` on the floor surface).
///
/// Method (the support-perturbation manifold): the piece's support point is taken
/// along four directions leaning `FACE_LEAN` off `−n` towards the diagonals of
/// the floor's tangent plane (`±t₁ ± t₂`); each lies on the face the piece rests
/// on, at its corner nearest that diagonal. A point lower than the floor surface
/// through `deepest.point_b` (the plane `n · (p − point_b) = 0`) is a contact of
/// depth `−n · (p − point_b)`. Exact for a flat floor (a plane, a flat triangle
/// or height-field cell, a box's face); on a curved floor it is the tangent plane
/// at the deepest point. Each point carries its direction `0..4` as its feature
/// number, so a corner keeps its number while it touches. A piece that gives no
/// point below the plane (not flat-faced at the contact) keeps `deepest`.
fn face_manifold(piece: &impl Support, deepest: Contact, margin: Fix128) -> Vec<(Contact, u32)> {
    let n = deepest.normal;
    let (t1, t2) = crate::math::tangent_basis(n);
    let mut out: Vec<(Contact, u32)> = Vec::with_capacity(4);
    for (k, (s1, s2)) in [(1, 1), (-1, 1), (-1, -1), (1, -1)].into_iter().enumerate() {
        let lean_dir = t1 * Fix128::from_int(s1) + t2 * Fix128::from_int(s2);
        let p = lean_support(piece, -n, lean_dir);
        if near_any(out.iter().map(|(c, _)| c.point_a), p) {
            continue;
        }
        let height = n.dot(p - deepest.point_b);
        if height < margin {
            out.push((
                Contact {
                    depth: -height,
                    normal: n,
                    point_a: p,
                    point_b: p - n * height,
                },
                k as u32,
            ));
        }
    }
    if out.is_empty() {
        out.push((deepest, 0));
    }
    out
}

/// The support polygon of `piece` in direction `dir`: the supports of the four
/// directions leaning `FACE_LEAN` off it (as [`face_manifold`]), duplicates
/// dropped, in their fixed order (a face gives 4 corners, an edge 2, a
/// vertex or a smooth point 1).
fn support_polygon(piece: &impl Support, dir: Vec3Fix, t1: Vec3Fix, t2: Vec3Fix) -> Vec<Vec3Fix> {
    let mut out: Vec<Vec3Fix> = Vec::with_capacity(4);
    for (s1, s2) in [(1, 1), (-1, 1), (-1, -1), (1, -1)] {
        let lean_dir = t1 * Fix128::from_int(s1) + t2 * Fix128::from_int(s2);
        let p = lean_support(piece, dir, lean_dir);
        if !near_any(out.iter().copied(), p) {
            out.push(p);
        }
    }
    out
}

/// The contact manifold of two convex pieces by clipping their support
/// polygons (Sutherland–Hodgman, as [`box_box_manifold`] does for two boxes):
/// `a`'s polygon facing `b` (`−n`) and `b`'s facing `a` (`+n`), projected on
/// the plane across `n`. The polygon with at least three corners clips the
/// other (`a`'s when both have); each surviving point of the clipped polygon
/// is a point of its body, and its depth is its distance past the other's
/// face (the plane through the deepest point across `n`). A face resting on
/// a face gives the corners of their overlap; an edge on a face the edge's
/// part over the face; a point the deepest point alone. At most four points
/// (`reduce_to_four`); the feature is the point's origin (a corner `k` of
/// the clipped polygon, or the crossing of its edge `i` with clip edge `j`).
fn support_face_manifold(
    a: &Piece<'_>,
    b: &Piece<'_>,
    deepest: Contact,
    margin: Fix128,
) -> Vec<(Contact, u32)> {
    let n = deepest.normal;
    let (t1, t2) = crate::math::tangent_basis(n);
    let poly_a = support_polygon(a, -n, t1, t2);
    let poly_b = support_polygon(b, n, t1, t2);
    // The clipped polygon (its points stay on its body) and the clip.
    let (subject, clip, subject_is_a) = if poly_b.len() >= 3 {
        (poly_a, poly_b, true)
    } else if poly_a.len() >= 3 {
        (poly_b, poly_a, false)
    } else {
        return Vec::new();
    };
    let flat = |p: Vec3Fix| (t1.dot(p), t2.dot(p));
    // The clip's orientation, so "inside" is on the same side of every edge.
    let c: Vec<(Fix128, Fix128)> = clip.iter().map(|p| flat(*p)).collect();
    let mut area = Fix128::ZERO;
    for i in 0..c.len() {
        let (p, q) = (c[i], c[(i + 1) % c.len()]);
        area = area + (p.0 * q.1 - q.0 * p.1);
    }
    if area.is_zero() {
        return Vec::new();
    }
    let side = |p: (Fix128, Fix128), e0: (Fix128, Fix128), e1: (Fix128, Fix128)| {
        let s = (e1.0 - e0.0) * (p.1 - e0.1) - (e1.1 - e0.1) * (p.0 - e0.0);
        if area < Fix128::ZERO {
            -s
        } else {
            s
        }
    };
    // (3D point on its body, feature).
    let mut poly: Vec<(Vec3Fix, u32)> = subject
        .iter()
        .enumerate()
        .map(|(k, p)| (*p, k as u32))
        .collect();
    for j in 0..c.len() {
        let (e0, e1) = (c[j], c[(j + 1) % c.len()]);
        let input = core::mem::take(&mut poly);
        let m = input.len();
        if m == 0 {
            break;
        }
        let closed = m >= 3;
        for i in 0..m {
            let (p, fp) = input[i];
            let sp = side(flat(p), e0, e1);
            if sp >= Fix128::ZERO {
                poly.push((p, fp));
            }
            if !closed && i + 1 == m {
                break;
            }
            let (q, _) = input[(i + 1) % m];
            let sq = side(flat(q), e0, e1);
            if (sp < Fix128::ZERO) != (sq < Fix128::ZERO) {
                let t = sp / (sp - sq);
                poly.push((p + (q - p) * t, 8 + 4 * (i as u32 % 4) + j as u32 % 4));
            }
        }
    }
    let points: Vec<(Vec3Fix, Fix128, u32)> = poly
        .into_iter()
        .map(|(p, f)| {
            let depth = if subject_is_a {
                n.dot(deepest.point_b - p)
            } else {
                n.dot(p - deepest.point_a)
            };
            (p, depth, f)
        })
        .filter(|(_, d, _)| *d > -margin && !(margin.is_zero() && d.is_zero()))
        .collect();
    if points.len() < 2 {
        return Vec::new();
    }
    let points = if points.len() > 4 {
        reduce_to_four(points, n)
    } else {
        points
    };
    points
        .into_iter()
        .map(|(p, depth, f)| {
            let (point_a, point_b) = if subject_is_a {
                (p, p + n * depth)
            } else {
                (p - n * depth, p)
            };
            (
                Contact {
                    depth,
                    normal: n,
                    point_a,
                    point_b,
                },
                f,
            )
        })
        .collect()
}

/// A convex piece against a two-sided plane: the side is the one `reference` (the
/// body's centre of mass) is on.
fn plane_piece_contact(
    piece: &Piece<'_>,
    reference: Vec3Fix,
    plane: &PlaneCollider,
    margin: Fix128,
    front: Option<bool>,
) -> Option<Contact> {
    let front = front.unwrap_or(!(plane.distance_to_point(reference) < Fix128::ZERO));
    let side = if front { plane.normal } else { -plane.normal };
    let lowest = piece.support(-side);
    // the signed height of the lowest point over the plane, on the body's side
    let height = if side == plane.normal {
        plane.distance_to_point(lowest)
    } else {
        -plane.distance_to_point(lowest)
    };
    (height < margin).then(|| Contact {
        depth: -height,
        normal: side,
        point_a: lowest,
        point_b: lowest - side * height,
    })
}

/// A convex piece against a triangle mesh: GJK/EPA with each candidate triangle.
fn mesh_piece_contact(
    piece: &Piece<'_>,
    piece_box: &AABB,
    reference: Vec3Fix,
    mesh: &TriMesh,
) -> Option<Contact> {
    let mut best: Option<Contact> = None;
    for index in mesh.bvh.query(piece_box) {
        let Some(triangle) = mesh.triangles.get(index as usize) else {
            continue;
        };
        if !triangle.aabb().intersects(piece_box) {
            continue;
        }
        let hit = match triangle_face_contact(piece, reference, triangle) {
            Face::Clear => None,
            Face::Hit(c) => Some(c),
            Face::Outside => match piece.as_ball() {
                Some(ball) => ball_triangle_boundary_contact(ball, reference, triangle),
                None => contact(piece, &TriangleSupport(triangle)),
            },
        };
        if let Some(hit) = hit {
            if hit.depth > Fix128::ZERO && best.is_none_or(|d| hit.depth > d.depth) {
                best = Some(hit);
            }
        }
    }
    best
}

/// How a convex piece meets one triangle's face
enum Face {
    /// The piece lies wholly on the reference's side of the triangle's plane: it
    /// cannot meet the triangle
    Clear,
    /// The piece's deepest point below the plane projects inside the triangle:
    /// the contact is the face's, exactly (the face normal, the depth below it)
    Hit(Contact),
    /// The deepest point projects outside the triangle: an edge or a corner is
    /// met, left to GJK/EPA
    Outside,
}

/// A convex piece against the face of one triangle, two-sided like a plane (the
/// side is the one `reference`, the body's centre of mass, is on). On a face the
/// answer is exact: GJK/EPA on a curved piece only bounds the depth and its
/// normal, and a normal a little off the face's pushes a body resting on a mesh
/// sideways every substep.
fn triangle_face_contact(
    piece: &Piece<'_>,
    reference: Vec3Fix,
    triangle: &crate::trimesh::Triangle,
) -> Face {
    let n = triangle.unit_normal();
    if n.length_squared().is_zero() {
        return Face::Outside;
    }
    let above = |p: Vec3Fix| (p - triangle.v0).dot(n);
    let side = if above(reference) < Fix128::ZERO {
        -n
    } else {
        n
    };
    let lowest = piece.support(-side);
    let height = (lowest - triangle.v0).dot(side);
    if height >= Fix128::ZERO {
        return Face::Clear;
    }
    let on_plane = lowest - side * height;
    let (a, b, c) = (triangle.v0, triangle.v1, triangle.v2);
    let inside = [(a, b), (b, c), (c, a)]
        .iter()
        .all(|&(p, q)| (q - p).cross(on_plane - p).dot(n) >= Fix128::ZERO);
    if inside {
        Face::Hit(Contact {
            depth: -height,
            normal: side,
            point_a: lowest,
            point_b: on_plane,
        })
    } else {
        Face::Outside
    }
}

/// The point of the segment `a`-`b` closest to `p`; `a` when the segment has no length.
fn closest_on_segment(a: Vec3Fix, b: Vec3Fix, p: Vec3Fix) -> Vec3Fix {
    let e = b - a;
    let len2 = e.length_squared();
    if len2.is_zero() {
        return a;
    }
    let t = (p - a).dot(e) / len2;
    if t <= Fix128::ZERO {
        a
    } else if t >= Fix128::ONE {
        b
    } else {
        a + e * t
    }
}

/// The normal of a ball whose centre lies on the triangle's boundary, where the offset
/// to the closest point has no direction: the face's on the reference's side; for a
/// triangle with no area, perpendicular to its longest edge, built from the unit axis
/// least along that edge (the first such, in the order X, Y, Z); for a triangle that
/// is a single point, +Y.
fn centre_on_boundary_normal(reference: Vec3Fix, tri: &crate::trimesh::Triangle) -> Vec3Fix {
    let n = tri.unit_normal();
    if !n.length_squared().is_zero() {
        return if (reference - tri.v0).dot(n) < Fix128::ZERO {
            -n
        } else {
            n
        };
    }
    let mut edge = tri.v1 - tri.v0;
    for e in [tri.v2 - tri.v1, tri.v0 - tri.v2] {
        if e.length_squared() > edge.length_squared() {
            edge = e;
        }
    }
    if edge.length_squared().is_zero() {
        return Vec3Fix::UNIT_Y;
    }
    let (x, y, z) = (edge.x.abs(), edge.y.abs(), edge.z.abs());
    let axis = if x <= y && x <= z {
        Vec3Fix::UNIT_X
    } else if y <= z {
        Vec3Fix::UNIT_Y
    } else {
        Vec3Fix::UNIT_Z
    };
    edge.cross(axis).normalize()
}

/// A ball against the boundary of a triangle (its edges and corners, and the whole of
/// a triangle with no area), in closed form: the closest point of the three edges, the
/// depth `r - d` to it and the normal along the offset, where GJK/EPA stops once its
/// polytope is within 2^-16 and leaves the normal up to about `sqrt(2 · 2^-16 / d)`
/// radians off, `d` being the distance from the centre to the triangle (0.45 degrees at
/// `d = 0.5`, more for a deeper contact). Edges are
/// taken in order and a later one must be strictly closer, so a tie has one answer.
fn ball_triangle_boundary_contact(
    ball: Sphere,
    reference: Vec3Fix,
    tri: &crate::trimesh::Triangle,
) -> Option<Contact> {
    let c = ball.center;
    let mut closest = closest_on_segment(tri.v0, tri.v1, c);
    let mut best = (c - closest).length_squared();
    for (p, q) in [(tri.v1, tri.v2), (tri.v2, tri.v0)] {
        let on_edge = closest_on_segment(p, q, c);
        let d2 = (c - on_edge).length_squared();
        if d2 < best {
            best = d2;
            closest = on_edge;
        }
    }
    let d = best.sqrt();
    if d >= ball.radius {
        return None;
    }
    let normal = if d.is_zero() {
        centre_on_boundary_normal(reference, tri)
    } else {
        (c - closest).rescaled_direction().normalize()
    };
    Some(Contact {
        depth: ball.radius - d,
        normal,
        point_a: c - normal * ball.radius,
        point_b: closest,
    })
}

/// A convex piece against a height field, at the tangent plane under its lowest
/// point. Outside the grid (by more than the 2 cells a sphere is also tested in)
/// there is no surface.
fn field_piece_contact(
    piece: &Piece<'_>,
    piece_box: &AABB,
    field: &HeightField,
    speculative: Fix128,
) -> Option<Contact> {
    if field.width == 0 || field.depth == 0 || field.spacing <= Fix128::ZERO {
        return None;
    }
    let mid = (piece_box.min + piece_box.max) * Fix128::from_ratio(1, 2);
    let mut normal = field.sample_normal(mid.x, mid.z);
    let mut lowest = piece.support(-normal);
    for _ in 0..FIELD_SUPPORT_ITERATIONS {
        normal = field.sample_normal(lowest.x, lowest.z);
        lowest = piece.support(-normal);
    }
    let (gx, gz) = field.world_to_grid(lowest);
    let margin = Fix128::from_int(2);
    let last = |n: u32| Fix128::from_int(i64::from(n) - 1);
    if gx < -margin
        || gx > last(field.width) + margin
        || gz < -margin
        || gz > last(field.depth) + margin
    {
        return None;
    }
    let ground = field.sample_height(lowest.x, lowest.z);
    // distance from the lowest point to the tangent plane at the point below it
    let height = (lowest.y - ground) * normal.y;
    (height < speculative).then(|| Contact {
        depth: -height,
        normal,
        point_a: lowest,
        point_b: lowest - normal * height,
    })
}

#[cfg(test)]
mod tests {
    /// The contact queries with a token made as the world makes it: for the
    /// collider's shape reach plus the margin.
    #[cfg(feature = "std")]
    trait TestContacts {
        fn test_contact(&self, p: Vec3Fix, q: QuatFix, sdf: &SdfCollider) -> Option<Contact>;
        fn test_manifold(
            &self,
            p: Vec3Fix,
            q: QuatFix,
            sdf: &SdfCollider,
            margin: f32,
        ) -> Vec<(Contact, u32)>;
    }

    #[cfg(feature = "std")]
    impl TestContacts for BodyCollider {
        fn test_contact(&self, p: Vec3Fix, q: QuatFix, sdf: &SdfCollider) -> Option<Contact> {
            let token = crate::sdf_collider::checked_reach_of(sdf, self.sdf_shape_reach().to_f32())
                .expect("the test field is read within its clearance");
            self.sdf_contact_within(p, q, sdf, 0.0, &token)
                .expect("checked")
        }
        fn test_manifold(
            &self,
            p: Vec3Fix,
            q: QuatFix,
            sdf: &SdfCollider,
            margin: f32,
        ) -> Vec<(Contact, u32)> {
            let token = crate::sdf_collider::checked_reach_of(
                sdf,
                self.sdf_shape_reach().to_f32() + margin,
            )
            .expect("the test field is read within its clearance");
            self.sdf_manifold(p, q, sdf, margin, &token)
                .expect("checked")
        }
    }

    /// [`box_sdf_contact`] with a token for reach `margin`.
    #[cfg(feature = "std")]
    fn test_box(b: &OrientedBox, sdf: &SdfCollider, margin: f32) -> Option<Contact> {
        let token = crate::sdf_collider::checked_reach_of(sdf, margin)
            .expect("the test field is read within its clearance");
        box_sdf_contact(b, sdf, margin, &token).expect("checked")
    }
    use super::*;

    // Manifolds against closed forms. Sizes are dyadic (halves, quarters,
    // 1/64), so the depths are exact in `Fix128` and compared bit for bit.

    fn at_y(y: Fix128) -> (Vec3Fix, QuatFix) {
        (
            Vec3Fix::new(Fix128::ZERO, y, Fix128::ZERO),
            QuatFix::IDENTITY,
        )
    }

    const fn sink() -> Fix128 {
        // 1/64
        Fix128 { hi: 0, lo: 1 << 58 }
    }

    /// "A point exactly on the plane counts as front" (`plane_collider`): a cube whose
    /// centre is on the plane is met from the side the normal points to, its lowest
    /// face the half size 1/2 deep along `+n`, whichever way the plane faces.
    #[test]
    fn a_cube_centred_on_a_plane_is_met_from_the_front() {
        use crate::plane_collider::PlaneCollider;
        let (position, rotation) = at_y(Fix128::ONE);
        let mut compared = 0;
        for (normal, offset) in [
            (Vec3Fix::UNIT_Y, Fix128::ONE),
            (-Vec3Fix::UNIT_Y, -Fix128::ONE),
        ] {
            let plane = StaticCollider::Plane(PlaneCollider::new(normal, offset));
            let points =
                cube(Fix128::ONE.half()).static_manifold(position, rotation, &plane, Fix128::ZERO);
            assert_eq!(points.len(), 4);
            for (c, _) in points {
                assert_eq!(c.normal, normal);
                assert_eq!(c.depth, Fix128::ONE.half());
                compared += 1;
            }
        }
        assert_eq!(compared, 8);
    }

    /// A cube of half size 1/2 sunk 1/64 into the top face of a wider cube
    /// (half size 1): four points, the top cube's bottom corners, each 1/64
    /// deep along the vertical.
    #[test]
    fn a_box_resting_on_a_wider_box_meets_it_at_four_corners() {
        let half = Fix128::from_ratio(1, 2);
        let top = at_y(half - sink());
        let ground = at_y(-Fix128::ONE);
        let pts =
            contact_manifold_between(&cube(half), top, &cube(Fix128::ONE), ground, Fix128::ZERO);
        assert_eq!(pts.len(), 4, "{pts:?}");
        for (c, _) in &pts {
            assert_eq!(c.depth, sink());
            assert_eq!(c.normal.y.abs(), Fix128::ONE);
            assert_eq!((c.point_a.x.abs(), c.point_a.z.abs()), (half, half));
        }
    }

    /// A wide cube (half size 1) turned 45 degrees about the vertical, resting
    /// 1/64 deep on a small cube (half size 1/2): the overlap of the two faces
    /// is an octagon (the small square clipped by the turned large one, whose
    /// edges cut each corner), more than four points, so the manifold keeps
    /// four of them, each 1/64 deep and inside the small face.
    #[test]
    fn an_octagon_of_overlap_is_reduced_to_four_points() {
        let half = Fix128::from_ratio(1, 2);
        let turn = QuatFix::from_axis_angle(Vec3Fix::UNIT_Y, Fix128::PI / Fix128::from_int(4));
        let top = (
            Vec3Fix::new(Fix128::ZERO, half + Fix128::ONE - sink(), Fix128::ZERO),
            turn,
        );
        let pts = contact_manifold_between(
            &cube(Fix128::ONE),
            top,
            &cube(half),
            at_y(Fix128::ZERO),
            Fix128::ZERO,
        );
        assert_eq!(pts.len(), 4, "{pts:?}");
        let tolerance = Fix128::from_ratio(1, 1 << 40);
        for (c, _) in &pts {
            assert!((c.depth - sink()).abs() <= tolerance, "{c:?}");
            for p in [c.point_a, c.point_b] {
                assert!(
                    p.x.abs() <= half + tolerance && p.z.abs() <= half + tolerance,
                    "{p:?}"
                );
            }
        }
    }

    /// Two equal cubes (half size 1/2), the top one turned 45 degrees about the
    /// vertical and sunk 1/64: the faces overlap in a regular octagon (each
    /// square cuts the other's corners), eight clipped points, which the
    /// manifold reduces to four, each 1/64 deep and inside both squares.
    #[test]
    fn equal_squares_turned_by_an_eighth_overlap_in_an_octagon_cut_to_four() {
        let half = Fix128::from_ratio(1, 2);
        let turn = QuatFix::from_axis_angle(Vec3Fix::UNIT_Y, Fix128::PI / Fix128::from_int(4));
        let top = (
            Vec3Fix::new(Fix128::ZERO, Fix128::ONE - sink(), Fix128::ZERO),
            turn,
        );
        let pts = contact_manifold_between(
            &cube(half),
            top,
            &cube(half),
            at_y(Fix128::ZERO),
            Fix128::ZERO,
        );
        assert_eq!(pts.len(), 4, "{pts:?}");
        let tolerance = Fix128::from_ratio(1, 1 << 40);
        let edge = half * Fix128::from_int(2).sqrt();
        for (c, _) in &pts {
            assert!((c.depth - sink()).abs() <= tolerance, "{c:?}");
            let p = c.point_b;
            assert!(
                p.x.abs() <= half + tolerance && p.z.abs() <= half + tolerance,
                "{p:?}"
            );
            assert!(
                p.x.abs() + p.z.abs() <= edge + tolerance,
                "{p:?} outside the turned square"
            );
        }
    }

    /// A sphere of radius 1/4 above an ellipsoid with semi-axes (1/2, 1, 1/2),
    /// its centre on the long axis 9/8 up: the nearest surface point is the
    /// axis end, so the depth is `1 + 1/4 − 9/8 = 1/8` along the vertical; the
    /// sphere 3/2 up is apart.
    #[test]
    fn a_sphere_meets_an_ellipsoid_at_its_exact_nearest_point() {
        let half = Fix128::from_ratio(1, 2);
        let ellipsoid = BodyCollider::Shape(Shape::Ellipsoid {
            radii: Vec3Fix::new(half, Fix128::ONE, half),
        });
        let s = Sphere::new(
            Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(9, 8), Fix128::ZERO),
            Fix128::from_ratio(1, 4),
        );
        let c = contact_with_sphere(&ellipsoid, at_y(Fix128::ZERO), s, true).expect("touches");
        assert_eq!(c.depth, Fix128::from_ratio(1, 8));
        assert_eq!(
            (c.normal.x, c.normal.y.abs(), c.normal.z),
            (Fix128::ZERO, Fix128::ONE, Fix128::ZERO)
        );
        let c = contact_with_sphere(&ellipsoid, at_y(Fix128::ZERO), s, false).expect("touches");
        assert_eq!(c.depth, Fix128::from_ratio(1, 8));
        let apart = Sphere::new(
            Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(3, 2), Fix128::ZERO),
            Fix128::from_ratio(1, 4),
        );
        assert!(contact_with_sphere(&ellipsoid, at_y(Fix128::ZERO), apart, true).is_none());
    }

    /// A sphere of radius 1/4 resting on a torus (major radius 1, tube radius
    /// 1/4) over the tube's centre line, its centre 3/8 above the ring: the
    /// nearest tube point is straight below it, so the depth is
    /// `1/4 + 1/4 − 3/8 = 1/8` along the vertical.
    #[test]
    fn a_sphere_on_a_torus_meets_the_tube_below_it() {
        let quarter = Fix128::from_ratio(1, 4);
        let torus = BodyCollider::Shape(Shape::Torus {
            major_radius: Fix128::ONE,
            minor_radius: quarter,
        });
        let s = Sphere::new(
            Vec3Fix::new(Fix128::ONE, Fix128::from_ratio(3, 8), Fix128::ZERO),
            quarter,
        );
        let c = contact_with_sphere(&torus, at_y(Fix128::ZERO), s, true).expect("touches");
        assert_eq!(c.depth, Fix128::from_ratio(1, 8));
        assert_eq!(
            (c.normal.x, c.normal.y.abs(), c.normal.z),
            (Fix128::ZERO, Fix128::ONE, Fix128::ZERO)
        );
    }

    /// A sphere of radius 1/2 above a compound whose one child is a cube of half
    /// size 1/2 set 1/2 up in the compound: the child's top face is at 1, so the
    /// sphere centred 5/4 up is `1/2 − 1/4 = 1/4` deep along the vertical, as
    /// against the same cube placed alone.
    #[test]
    fn a_sphere_meets_a_compound_box_child_at_its_exact_nearest_point() {
        let half = Fix128::from_ratio(1, 2);
        let mut compound = CompoundShape::default();
        compound.add_box(
            OrientedBox::new(
                Vec3Fix::ZERO,
                Vec3Fix::new(half, half, half),
                QuatFix::IDENTITY,
            ),
            Vec3Fix::new(Fix128::ZERO, half, Fix128::ZERO),
            QuatFix::IDENTITY,
        );
        let collider = BodyCollider::Compound(compound);
        let s = Sphere::new(
            Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(5, 4), Fix128::ZERO),
            half,
        );
        let c = contact_with_sphere(&collider, at_y(Fix128::ZERO), s, true).expect("touches");
        assert_eq!(c.depth, Fix128::from_ratio(1, 4));
        assert_eq!(
            (c.normal.x, c.normal.y.abs(), c.normal.z),
            (Fix128::ZERO, Fix128::ONE, Fix128::ZERO)
        );
    }

    /// A sphere of radius 1/2 against a cube of half size 1: outside the top
    /// face, the sphere's centre 5/4 up is 1/4 deep (1/2 − (5/4 − 1)); inside
    /// near the top face, 7/8 up, the nearest face is the top one and the depth
    /// is the radius plus the centre's distance under the face (1/2 + 1/8).
    #[test]
    fn a_sphere_meets_a_box_at_its_exact_nearest_point() {
        let half = Fix128::from_ratio(1, 2);
        let pose = at_y(Fix128::ZERO);
        let outside = Sphere::new(
            Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(5, 4), Fix128::ZERO),
            half,
        );
        let c = contact_with_sphere(&cube(Fix128::ONE), pose, outside, true).expect("touches");
        assert_eq!(c.depth, Fix128::from_ratio(1, 4));
        assert_eq!(
            (c.normal.x, c.normal.y.abs(), c.normal.z),
            (Fix128::ZERO, Fix128::ONE, Fix128::ZERO)
        );
        let inside = Sphere::new(
            Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(7, 8), Fix128::ZERO),
            half,
        );
        let c = contact_with_sphere(&cube(Fix128::ONE), pose, inside, false).expect("inside");
        assert_eq!(c.depth, half + Fix128::from_ratio(1, 8));
        assert_eq!(c.normal.y.abs(), Fix128::ONE);
        let apart = Sphere::new(
            Vec3Fix::new(Fix128::ZERO, Fix128::from_int(2), Fix128::ZERO),
            half,
        );
        assert!(contact_with_sphere(&cube(Fix128::ONE), pose, apart, true).is_none());
    }

    /// A cylinder (radius 1/2, half height 1/2, axis vertical) standing 1/64
    /// deep on a cube: the base rests flat, so every point of the manifold is
    /// 1/64 deep, on the base circle's rim or inside it, at least three of them.
    #[test]
    fn a_standing_cylinder_rests_on_its_base() {
        let half = Fix128::from_ratio(1, 2);
        let cylinder = BodyCollider::Shape(Shape::Cylinder {
            radius: half,
            half_height: half,
        });
        let pts = contact_manifold_between(
            &cylinder,
            at_y(half - sink()),
            &cube(Fix128::ONE),
            at_y(-Fix128::ONE),
            Fix128::ZERO,
        );
        assert!(pts.len() >= 3, "{pts:?}");
        let tolerance = Fix128::from_ratio(1, 1 << 40);
        for (c, _) in &pts {
            assert!((c.depth - sink()).abs() <= tolerance, "{c:?}");
            let p = c.point_a;
            assert!((p.x * p.x + p.z * p.z) <= half * half + tolerance, "{p:?}");
        }
    }

    /// A cube of half size 1/2 sunk 1/64 into a floor of two triangles: four
    /// points at its bottom corners, each 1/64 deep.
    #[test]
    fn a_box_on_a_mesh_floor_meets_it_at_four_corners() {
        use crate::trimesh::{TriMesh, Triangle};
        let v =
            |x: i64, z: i64| Vec3Fix::new(Fix128::from_int(x), Fix128::ZERO, Fix128::from_int(z));
        let floor = StaticCollider::TriMesh(TriMesh::from_triangles(vec![
            Triangle {
                v0: v(-4, -4),
                v1: v(-4, 4),
                v2: v(4, 4),
            },
            Triangle {
                v0: v(-4, -4),
                v1: v(4, 4),
                v2: v(4, -4),
            },
        ]));
        let half = Fix128::from_ratio(1, 2);
        let (p, q) = at_y(half - sink());
        let pts = cube(half).static_manifold(p, q, &floor, Fix128::ZERO);
        assert_eq!(pts.len(), 4, "{pts:?}");
        for (c, _) in &pts {
            assert_eq!(c.depth, sink());
            assert_eq!(c.normal.y.abs(), Fix128::ONE);
        }
    }

    /// A cube of half size 1/2 sunk 1/64 into the SDF plane `y = 0`: four
    /// points at its bottom corners, each 1/64 deep to the `f32` resolution of
    /// the field near 1/64 (`2⁻³⁰`).
    #[cfg(feature = "std")]
    #[test]
    fn a_box_on_an_sdf_plane_meets_it_at_four_corners() {
        let plane = crate::sdf_collider::SdfCollider::new_static(
            Box::new(crate::sdf_collider::ClosureSdf::new(
                |_x, y, _z| y,
                |_x, _y, _z| (0.0, 1.0, 0.0),
            )),
            Vec3Fix::ZERO,
            QuatFix::IDENTITY,
        )
        .expect("a field without walls or with positive clearance");
        let half = Fix128::from_ratio(1, 2);
        let (p, q) = at_y(half - sink());
        let pts = cube(half).test_manifold(p, q, &plane, 0.0);
        assert_eq!(pts.len(), 4, "{pts:?}");
        let tolerance = Fix128::from_ratio(1, 1 << 30);
        for (c, _) in &pts {
            assert!((c.depth - sink()).abs() <= tolerance, "{c:?}");
        }
    }

    /// A box with a non-unit orientation (norm 2) meets a plane SDF exactly as
    /// the unit one does: its sample points are not scaled by |q|^2.
    #[cfg(feature = "std")]
    #[test]
    fn box_sdf_contact_ignores_the_orientation_norm() {
        let plane = || {
            crate::sdf_collider::SdfCollider::new_static(
                Box::new(crate::sdf_collider::ClosureSdf::new(
                    |_x, y, _z| y,
                    |_x, _y, _z| (0.0, 1.0, 0.0),
                )),
                Vec3Fix::ZERO,
                QuatFix::IDENTITY,
            )
            .expect("a field without walls or with positive clearance")
        };
        let half = Vec3Fix::new(Fix128::ONE, Fix128::from_ratio(1, 2), Fix128::ONE);
        let center = Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(1, 4), Fix128::ZERO);
        let turn = QuatFix::from_axis_angle(Vec3Fix::UNIT_Z, Fix128::from_ratio(1, 5));
        let doubled = QuatFix::new(
            turn.x.double(),
            turn.y.double(),
            turn.z.double(),
            turn.w.double(),
        );
        let unit = test_box(&OrientedBox::new(center, half, turn), &plane(), 0.0);
        let scaled = test_box(&OrientedBox::new(center, half, doubled), &plane(), 0.0);
        let (u, s) = (unit.expect("touches"), scaled.expect("touches"));
        assert!(
            (u.depth - s.depth).abs() < Fix128::from_ratio(1, 1_000_000),
            "{u:?} {s:?}"
        );
    }

    fn matrix(q: QuatFix) -> Mat3Fix {
        Mat3Fix::from_cols(
            q.rotate_vec(Vec3Fix::UNIT_X),
            q.rotate_vec(Vec3Fix::UNIT_Y),
            q.rotate_vec(Vec3Fix::UNIT_Z),
        )
    }

    fn same_rotation(a: QuatFix, b: QuatFix) -> bool {
        // Two unit quaternions are the same rotation up to overall sign.
        let dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        (dot.abs() - Fix128::ONE).abs() < Fix128::from_ratio(1, 1_000_000_000)
    }

    /// A matrix built from a quaternion returns the same rotation, on each of
    /// Shepperd's four branches: a small turn (trace branch) and half turns about
    /// each axis (the three largest-diagonal branches).
    #[test]
    fn a_rotation_matrix_round_trips_through_the_quaternion_on_every_branch() {
        let axes = [
            Vec3Fix::UNIT_X,
            Vec3Fix::UNIT_Y,
            Vec3Fix::UNIT_Z,
            Vec3Fix::new(Fix128::ONE, Fix128::ONE, Fix128::ZERO),
            Vec3Fix::new(Fix128::ONE, -Fix128::ONE, Fix128::from_int(2)),
        ];
        let angles = [
            Fix128::from_ratio(3, 10),
            Fix128::PI,
            Fix128::HALF_PI,
            Fix128::from_ratio(5, 2),
        ];
        for axis in axes {
            for angle in angles {
                let q = QuatFix::from_axis_angle(axis, angle);
                let back = quat_from_rotation(matrix(q));
                assert!(
                    same_rotation(q, back),
                    "axis {axis:?} angle {angle:?}: {q:?} vs {back:?}"
                );
            }
        }
        assert!(same_rotation(
            quat_from_rotation(Mat3Fix::IDENTITY),
            QuatFix::IDENTITY
        ));
    }

    use crate::collider::{Capsule, ConvexHull};

    fn fx(num: i64, den: i64) -> Fix128 {
        Fix128::from_ratio(num, den)
    }

    fn v(x: Fix128, y: Fix128, z: Fix128) -> Vec3Fix {
        Vec3Fix::new(x, y, z)
    }

    fn assert_near(actual: Fix128, expected: f64, tol: f64, what: &str) {
        let a = actual.to_f64();
        assert!(
            (a - expected).abs() <= tol,
            "{what}: {a} vs expected {expected} (tol {tol})"
        );
    }

    fn assert_vec_near(actual: Vec3Fix, expected: [f64; 3], tol: f64, what: &str) {
        assert_near(actual.x, expected[0], tol, what);
        assert_near(actual.y, expected[1], tol, what);
        assert_near(actual.z, expected[2], tol, what);
    }

    fn cube(half: Fix128) -> BodyCollider {
        BodyCollider::Shape(Shape::Box {
            half_extents: v(half, half, half),
        })
    }

    /// A quarter turn about `Z` halved: the box turned into a diamond in `XY`.
    fn eighth_turn_z() -> QuatFix {
        QuatFix::from_axis_angle(Vec3Fix::UNIT_Z, Fix128::HALF_PI.half())
    }

    /// Two unit compound spheres (radius 1/2) at body-local `x = ±2`: a dumbbell
    /// with an empty gap at the origin that its convex hull would fill.
    fn dumbbell() -> BodyCollider {
        let mut c = CompoundShape::new();
        for x in [-2, 2] {
            c.add_sphere(
                Sphere::new(Vec3Fix::ZERO, fx(1, 2)),
                Vec3Fix::from_int(x, 0, 0),
                QuatFix::IDENTITY,
            );
        }
        BodyCollider::Compound(c)
    }

    /// A ball apart from a box's top by a gap under the margin is a contact of
    /// depth `−gap` with its points on the two surfaces, whichever side the
    /// box is on: the box's top `(0, 1, 0)` and the ball's bottom `(0, 1 +
    /// gap, 0)` (ball radius 1/4, box half-height 1, gap 1/100, margin 1/20).
    #[test]
    fn a_ball_within_the_margin_of_a_box_has_its_gap_and_surface_points() {
        let c = BodyCollider::Shape(Shape::Box {
            half_extents: Vec3Fix::from_int(4, 1, 4),
        });
        let pose = (Vec3Fix::ZERO, QuatFix::IDENTITY);
        let ball = Sphere::new(v(Fix128::ZERO, fx(126, 100), Fix128::ZERO), fx(1, 4));
        for collider_is_a in [true, false] {
            let hit = contact_with_sphere_within(&c, pose, ball, collider_is_a, fx(1, 20))
                .expect("within the margin");
            assert_near(hit.depth, -0.01, 1e-12, "depth");
            let (on_box, on_ball) = if collider_is_a {
                (hit.point_a, hit.point_b)
            } else {
                (hit.point_b, hit.point_a)
            };
            assert_vec_near(on_box, [0.0, 1.0, 0.0], 1e-12, "box point");
            assert_vec_near(on_ball, [0.0, 1.01, 0.0], 1e-12, "ball point");
        }
        assert!(
            contact_with_sphere_within(&c, pose, ball, true, fx(1, 200)).is_none(),
            "beyond a margin of 1/200"
        );
    }

    /// The bounding radius of a box collider is the length of its half-extent
    /// vector (the corner is the farthest point): `|(1, 2, 2)| = 3`.
    #[test]
    fn a_box_colliders_bounding_radius_is_its_corner_distance() {
        let c = BodyCollider::Shape(Shape::Box {
            half_extents: Vec3Fix::from_int(1, 2, 2),
        });
        assert_near(
            c.checked_bounding_radius().expect("in range"),
            3.0,
            1e-12,
            "box bounding radius",
        );
    }

    /// Two axis-aligned unit cubes whose centres are 9/10 apart along `X` overlap
    /// by `1 - 9/10 = 1/10` (sum of half-extents minus the distance), and the
    /// normal points from `b` (at the origin) to `a` (at `+x`): `(1, 0, 0)`.
    /// Moved to 12/10 apart the gap is 1/5 and there is no contact.
    #[test]
    fn two_overlapping_cubes_report_the_face_overlap_and_the_b_to_a_normal() {
        let (a, b) = (cube(fx(1, 2)), cube(fx(1, 2)));
        let at = |x: Fix128| (v(x, Fix128::ZERO, Fix128::ZERO), QuatFix::IDENTITY);
        let origin = (Vec3Fix::ZERO, QuatFix::IDENTITY);

        let hit = contact_between(&a, at(fx(9, 10)), &b, origin).expect("cubes overlap");
        assert_near(hit.depth, 0.1, 1e-9, "depth");
        assert_vec_near(hit.normal, [1.0, 0.0, 0.0], 1e-9, "normal");
        assert!(colliders_meet(&a, at(fx(9, 10)), &b, origin));

        assert!(contact_between(&a, at(fx(12, 10)), &b, origin).is_none());
        assert!(!colliders_meet(&a, at(fx(12, 10)), &b, origin));
    }

    /// Two unit cubes turned 1/8 turn about `Z` are diamonds `|x| + |y| <= √2/2`
    /// in `XY`; their world boxes have half-width `√2/2 ≈ 0.707`. With centres at
    /// the origin and at `(1, 1, 0)` the boxes overlap (`1 < 2·0.707`) but the
    /// diamonds do not: along the diagonal the L1 distance 2 exceeds the sum of the
    /// L1 radii `√2`. The box test alone would report a contact; the shapes must not.
    #[test]
    fn turned_cubes_whose_world_boxes_overlap_but_whose_solids_do_not_are_apart() {
        let (a, b) = (cube(fx(1, 2)), cube(fx(1, 2)));
        let pose_a = (Vec3Fix::from_int(1, 1, 0), eighth_turn_z());
        let pose_b = (Vec3Fix::ZERO, eighth_turn_z());
        assert!(a
            .world_aabb(pose_a.0, pose_a.1)
            .intersects(&b.world_aabb(pose_b.0, pose_b.1)));
        assert!(contact_between(&a, pose_a, &b, pose_b).is_none());
        assert!(!colliders_meet(&a, pose_a, &b, pose_b));

        // Moved to (1/2, 1/2, 0) the L1 distance is 1 < √2: the diamonds overlap
        // along the diagonal by (√2 - 1) in L1, i.e. (√2 - 1)/√2 = 1 - √2/2 along
        // the unit diagonal normal (the faces are perpendicular to (1, 1)/√2).
        let near = (v(fx(1, 2), fx(1, 2), Fix128::ZERO), eighth_turn_z());
        let hit = contact_between(&a, near, &b, pose_b).expect("diamonds overlap");
        let s = 0.5 * core::f64::consts::SQRT_2;
        assert_near(hit.depth, 1.0 - s, 1e-9, "diamond depth");
        assert_vec_near(hit.normal, [s, s, 0.0], 1e-9, "diamond normal");
        assert!(colliders_meet(&a, near, &b, pose_b));
    }

    /// A compound is the union of its children, not their hull: a sphere sitting
    /// in the dumbbell's gap touches nothing, although the hull would contain it.
    /// The same sphere at `x = 2.8` overlaps the `x = 2` child by
    /// `1/2 + 1/2 - 0.8 = 0.2`; the normal points from body B to body A, so it is
    /// `-x` when the collider is A and `+x` when the sphere is A.
    #[test]
    fn a_compound_meets_a_sphere_through_its_children_not_its_hull() {
        let c = dumbbell();
        let pose = (Vec3Fix::ZERO, QuatFix::IDENTITY);
        let in_gap = Sphere::new(Vec3Fix::ZERO, fx(1, 2));
        assert!(!collider_meets_sphere(&c, pose, in_gap));
        assert!(contact_with_sphere(&c, pose, in_gap, true).is_none());
        assert!(contact_with_sphere(&c, pose, in_gap, false).is_none());

        let far = Sphere::new(Vec3Fix::from_int(5, 0, 0), fx(1, 2));
        assert!(!collider_meets_sphere(&c, pose, far));
        assert!(contact_with_sphere(&c, pose, far, true).is_none());

        let touching = Sphere::new(v(fx(28, 10), Fix128::ZERO, Fix128::ZERO), fx(1, 2));
        assert!(collider_meets_sphere(&c, pose, touching));
        // EPA approximates two round surfaces by a polytope: the depth agrees to
        // 1e-3 and the normal to 1e-2 (measured 4.6e-3 off axis).
        let as_a = contact_with_sphere(&c, pose, touching, true).expect("overlap");
        assert_near(as_a.depth, 0.2, 1e-3, "depth (collider is A)");
        assert_vec_near(
            as_a.normal,
            [-1.0, 0.0, 0.0],
            1e-2,
            "normal (collider is A)",
        );
        let as_b = contact_with_sphere(&c, pose, touching, false).expect("overlap");
        assert_near(as_b.depth, 0.2, 1e-3, "depth (sphere is A)");
        assert_vec_near(as_b.normal, [1.0, 0.0, 0.0], 1e-2, "normal (sphere is A)");
    }

    /// A compound against a convex collider: a unit cube centred at `x = 2.9`
    /// reaches down to `x = 2.4` and overlaps the dumbbell's `x = 2` child (which
    /// reaches `x = 2.5`) by `0.1`, pushing the compound (A) towards `-x`. Turning
    /// the dumbbell a quarter turn about `Z` swings that child to `y = 2`, out of
    /// the cube's reach, so the turned compound is clear of it.
    #[test]
    fn a_compound_against_a_box_uses_its_posed_children() {
        let c = dumbbell();
        let block = cube(fx(1, 2));
        let pose_c = (Vec3Fix::ZERO, QuatFix::IDENTITY);
        let pose_block = (v(fx(29, 10), Fix128::ZERO, Fix128::ZERO), QuatFix::IDENTITY);
        let hit = contact_between(&c, pose_c, &block, pose_block).expect("child overlaps");
        assert_near(hit.depth, 0.1, 1e-3, "depth");
        assert_vec_near(hit.normal, [-1.0, 0.0, 0.0], 1e-3, "normal");
        assert!(colliders_meet(&c, pose_c, &block, pose_block));

        let turned = (
            Vec3Fix::ZERO,
            QuatFix::from_axis_angle(Vec3Fix::UNIT_Z, Fix128::HALF_PI),
        );
        assert!(contact_between(&c, turned, &block, pose_block).is_none());
        assert!(!colliders_meet(&c, turned, &block, pose_block));
        // Both sides compound: the other dumbbell shifted by 4.8 along x puts its
        // x = -2 child at 2.8, 0.2 into this one's x = 2 child.
        let other = (v(fx(48, 10), Fix128::ZERO, Fix128::ZERO), QuatFix::IDENTITY);
        let hit = contact_between(&c, pose_c, &dumbbell(), other).expect("children overlap");
        assert_near(hit.depth, 0.2, 1e-3, "compound-compound depth");
        assert!(colliders_meet(&c, pose_c, &dumbbell(), other));
    }

    /// The half-space `y < 0` (distance `y`, outward normal `+y`), fixed at the
    /// origin.
    #[cfg(feature = "std")]
    fn floor() -> SdfCollider {
        SdfCollider::new_static(
            Box::new(crate::sdf_collider::ClosureSdf::new(
                |_, y, _| y,
                |_, _, _| (0.0, 1.0, 0.0),
            )),
            Vec3Fix::ZERO,
            QuatFix::IDENTITY,
        )
        .expect("a field without walls or with positive clearance")
    }

    /// Each convex shape against a flat floor reports its lowest point's depth
    /// below `y = 0` with the floor's normal `+y`:
    /// - an upright unit cube centred at `y = 0.4` reaches `0.4 - 1/2 = -0.1`;
    /// - the same cube turned 1/8 turn about `Z` at `y = 0.6` stands on an edge at
    ///   `0.6 - √2/2`;
    /// - a ball (ellipsoid of equal radii 1/2) at `y = 0.3` reaches `-0.2`;
    /// - an ellipsoid of radii `(1, 1/2, 1)` at `y = 0.4` reaches `-0.1` (its
    ///   support point along `-y`);
    /// - a cylinder of radius 1/2 and half-height 1/2 at `y = 0.45` reaches `-0.05`;
    /// - the upright cube lifted to `y = 2` does not reach the floor.
    ///
    /// The field is evaluated in `f32`, hence the tolerance.
    #[cfg(feature = "std")]
    #[test]
    fn convex_shapes_on_a_flat_floor_report_their_lowest_points_depth() {
        let floor = floor();
        let up = |y: Fix128| v(Fix128::ZERO, y, Fix128::ZERO);
        let cases: [(BodyCollider, Fix128, QuatFix, f64); 5] = [
            (cube(fx(1, 2)), fx(4, 10), QuatFix::IDENTITY, 0.1),
            (
                cube(fx(1, 2)),
                fx(6, 10),
                eighth_turn_z(),
                0.5 * core::f64::consts::SQRT_2 - 0.6,
            ),
            (
                BodyCollider::Shape(Shape::Ellipsoid {
                    radii: v(fx(1, 2), fx(1, 2), fx(1, 2)),
                }),
                fx(3, 10),
                QuatFix::IDENTITY,
                0.2,
            ),
            (
                BodyCollider::Shape(Shape::Ellipsoid {
                    radii: v(Fix128::ONE, fx(1, 2), Fix128::ONE),
                }),
                fx(4, 10),
                QuatFix::IDENTITY,
                0.1,
            ),
            (
                BodyCollider::Shape(Shape::Cylinder {
                    radius: fx(1, 2),
                    half_height: fx(1, 2),
                }),
                fx(45, 100),
                QuatFix::IDENTITY,
                0.05,
            ),
        ];
        for (i, (collider, y, rotation, depth)) in cases.iter().enumerate() {
            let hit = collider
                .test_contact(up(*y), *rotation, &floor)
                .unwrap_or_else(|| panic!("case {i}: no contact"));
            assert_near(hit.depth, *depth, 1e-5, "floor depth");
            assert_vec_near(hit.normal, [0.0, 1.0, 0.0], 1e-6, "floor normal");
        }
        assert!(cube(fx(1, 2))
            .test_contact(up(Fix128::from_int(2)), QuatFix::IDENTITY, &floor)
            .is_none());
    }

    /// Each kind of compound child against the floor, placed by the body's pose:
    /// - a sphere child (radius 1/4) at body-local `(-3/2, 0, 0)` on a body at
    ///   `y = 1` turned a quarter turn about `Z` lands at world `(0, -1/2, 0)`
    ///   (the turn maps local `-x` to world `-y`): depth `1/2 + 1/4 = 3/4`
    ///   (unturned it would sit at `y = 1`, clear of the floor);
    /// - a capsule child along `y` from `-1/2` to `1/2`, radius 1/4, body at
    ///   `y = 0.6`: lowest point `0.6 - 1/2 - 1/4 = -0.15`;
    /// - a unit-cube child turned 1/8 turn about `Z`, body at `y = 0.6`: lowest
    ///   edge at `0.6 - √2/2`;
    /// - a hull child with vertices `(0, -1, 0), (±1, 0, 0), (0, 0, 1)`, body at
    ///   `y = 0.75`: lowest vertex at `-0.25`.
    ///
    /// A compound holding the capsule and the hull reports the deeper (the hull).
    #[cfg(feature = "std")]
    #[test]
    fn compound_children_on_a_flat_floor_report_the_deepest_child() {
        let floor = floor();
        let up = |y: Fix128| v(Fix128::ZERO, y, Fix128::ZERO);
        let half = fx(1, 2);
        let quarter = fx(1, 4);

        let mut sphere = CompoundShape::new();
        sphere.add_sphere(
            Sphere::new(Vec3Fix::ZERO, quarter),
            v(fx(-3, 2), Fix128::ZERO, Fix128::ZERO),
            QuatFix::IDENTITY,
        );
        let sphere = BodyCollider::Compound(sphere);
        let quarter_turn = QuatFix::from_axis_angle(Vec3Fix::UNIT_Z, Fix128::HALF_PI);
        let hit = sphere
            .test_contact(up(Fix128::ONE), quarter_turn, &floor)
            .expect("turned sphere child reaches the floor");
        assert_near(hit.depth, 0.75, 1e-5, "sphere child depth");
        assert!(sphere
            .test_contact(up(Fix128::ONE), QuatFix::IDENTITY, &floor)
            .is_none());

        let capsule = Capsule::new(v(Fix128::ZERO, -half, Fix128::ZERO), up(half), quarter);
        let mut c = CompoundShape::new();
        c.add_capsule(capsule, Vec3Fix::ZERO, QuatFix::IDENTITY);
        let hit = BodyCollider::Compound(c)
            .test_contact(up(fx(6, 10)), QuatFix::IDENTITY, &floor)
            .expect("capsule child reaches the floor");
        assert_near(hit.depth, 0.15, 1e-5, "capsule child depth");

        let mut c = CompoundShape::new();
        c.add_box(
            OrientedBox::new(Vec3Fix::ZERO, v(half, half, half), eighth_turn_z()),
            Vec3Fix::ZERO,
            QuatFix::IDENTITY,
        );
        let hit = BodyCollider::Compound(c)
            .test_contact(up(fx(6, 10)), QuatFix::IDENTITY, &floor)
            .expect("box child reaches the floor");
        assert_near(
            hit.depth,
            0.5 * core::f64::consts::SQRT_2 - 0.6,
            1e-5,
            "box child depth",
        );

        let hull = || {
            ConvexHull::new(vec![
                Vec3Fix::from_int(0, -1, 0),
                Vec3Fix::from_int(1, 0, 0),
                Vec3Fix::from_int(-1, 0, 0),
                Vec3Fix::from_int(0, 0, 1),
            ])
        };
        let mut both = CompoundShape::new();
        both.add_capsule(capsule, Vec3Fix::ZERO, QuatFix::IDENTITY);
        both.add_convex_hull(hull(), Vec3Fix::ZERO, QuatFix::IDENTITY);
        // Body at y = 0.75: capsule bottom at 0.75 - 3/4 = 0 (touching, no
        // contact), hull bottom at -0.25.
        let hit = BodyCollider::Compound(both)
            .test_contact(up(fx(3, 4)), QuatFix::IDENTITY, &floor)
            .expect("hull child reaches the floor");
        assert_near(hit.depth, 0.25, 1e-5, "deepest child depth");
        assert_vec_near(hit.normal, [0.0, 1.0, 0.0], 1e-6, "floor normal");
    }

    /// Compound children against the floor for a body whose orientation is not a
    /// unit quaternion (norm 2 and 1/2): each child is placed by the rotation the
    /// quaternion stands for, so the contact is the normalized orientation's, bit
    /// for bit, and the unit orientation's up to the normalization's rounding.
    /// Unnormalized, a child at body-local `x = 1` would sit `|q|^2` times as far
    /// from the body origin.
    #[cfg(feature = "std")]
    #[test]
    fn compound_sdf_contact_ignores_the_orientation_norm() {
        let floor = floor();
        let position = v(Fix128::ZERO, fx(1, 2), Fix128::ZERO);
        let turn = QuatFix::from_axis_angle(Vec3Fix::UNIT_Z, fx(-6, 10));
        let local = QuatFix::from_axis_angle(Vec3Fix::UNIT_Y, fx(3, 10));
        let at = v(Fix128::ONE, Fix128::ZERO, Fix128::ZERO);
        let quarter = fx(1, 4);
        let mut kinds = Vec::new();
        let mut c = CompoundShape::new();
        c.add_sphere(
            Sphere::new(v(quarter, Fix128::ZERO, Fix128::ZERO), quarter),
            at,
            local,
        );
        kinds.push(("sphere", c));
        let mut c = CompoundShape::new();
        c.add_capsule(
            Capsule::new(
                v(-quarter, Fix128::ZERO, Fix128::ZERO),
                v(quarter, Fix128::ZERO, Fix128::ZERO),
                quarter,
            ),
            at,
            local,
        );
        kinds.push(("capsule", c));
        let mut c = CompoundShape::new();
        c.add_box(
            OrientedBox::new(
                v(Fix128::ZERO, Fix128::ZERO, quarter),
                v(quarter, quarter, quarter),
                eighth_turn_z(),
            ),
            at,
            local,
        );
        kinds.push(("box", c));
        let mut c = CompoundShape::new();
        c.add_convex_hull(
            ConvexHull::new(vec![
                Vec3Fix::from_int(0, -1, 0),
                Vec3Fix::from_int(1, 0, 0),
                Vec3Fix::from_int(-1, 0, 0),
                Vec3Fix::from_int(0, 0, 1),
            ]),
            at,
            local,
        );
        kinds.push(("hull", c));
        for (name, c) in kinds {
            let collider = BodyCollider::Compound(c);
            let unit = collider
                .test_contact(position, turn, &floor)
                .unwrap_or_else(|| panic!("{name}: the unit orientation reaches the floor"));
            for s in [Fix128::from_int(2), fx(1, 2)] {
                let scaled = QuatFix::new(turn.x * s, turn.y * s, turn.z * s, turn.w * s);
                let got = collider.test_contact(position, scaled, &floor);
                assert_eq!(
                    got,
                    collider.test_contact(position, scaled.normalize(), &floor),
                    "{name}, s = {}",
                    s.to_f64()
                );
                let got = got.unwrap_or_else(|| panic!("{name}: no contact"));
                assert_near(got.depth, unit.depth.to_f64(), 1e-6, name);
            }
        }
    }

    /// A compound of one sphere of radius `r` at the body origin: its lowest point
    /// along any direction is unique (a box's face has many).
    fn ball(r: Fix128) -> BodyCollider {
        let mut c = CompoundShape::new();
        c.add_sphere(
            Sphere::new(Vec3Fix::ZERO, r),
            Vec3Fix::ZERO,
            QuatFix::IDENTITY,
        );
        BodyCollider::Compound(c)
    }

    fn ground_plane() -> StaticCollider {
        StaticCollider::Plane(PlaneCollider::new(Vec3Fix::UNIT_Y, Fix128::ZERO))
    }

    fn tri(a: [i64; 3], b: [i64; 3], c: [i64; 3]) -> crate::trimesh::Triangle {
        crate::trimesh::Triangle {
            v0: Vec3Fix::from_int(a[0], a[1], a[2]),
            v1: Vec3Fix::from_int(b[0], b[1], b[2]),
            v2: Vec3Fix::from_int(c[0], c[1], c[2]),
        }
    }

    /// The square `[-10, 10]^2` at `y = 0` as two triangles, normals up.
    fn floor_mesh() -> StaticCollider {
        StaticCollider::TriMesh(TriMesh::from_triangles(vec![
            tri([-10, 0, -10], [-10, 0, 10], [10, 0, 10]),
            tri([-10, 0, -10], [10, 0, 10], [10, 0, -10]),
        ]))
    }

    /// A unit cube (half 1/2) sunk 1/4 into the plane `y = 0` from either side
    /// meets it 1/4 deep with the normal on its own side; clear of it, no contact.
    #[test]
    fn a_box_meets_a_two_sided_plane_on_its_own_side() {
        let c = cube(fx(1, 2));
        let up = c
            .static_contact(
                v(Fix128::ZERO, fx(1, 4), Fix128::ZERO),
                QuatFix::IDENTITY,
                &ground_plane(),
            )
            .expect("sunk from above");
        assert_eq!(up.normal, Vec3Fix::UNIT_Y);
        assert_eq!(up.depth, fx(1, 4));
        let down = c
            .static_contact(
                v(Fix128::ZERO, -fx(1, 4), Fix128::ZERO),
                QuatFix::IDENTITY,
                &ground_plane(),
            )
            .expect("sunk from below");
        assert_eq!(down.normal, -Vec3Fix::UNIT_Y);
        assert_eq!(down.depth, fx(1, 4));
        assert!(c
            .static_contact(
                Vec3Fix::from_int(0, 2, 0),
                QuatFix::IDENTITY,
                &ground_plane()
            )
            .is_none());
    }

    /// A box sunk into a mesh's face meets it exactly as a plane: the face normal
    /// on the box's side and the depth below the face. Above the face, or away
    /// from the mesh (no BVH candidate), there is no contact.
    #[test]
    fn a_box_meets_a_mesh_face_exactly() {
        let c = cube(fx(1, 2));
        let mesh = floor_mesh();
        let up = c
            .static_contact(v(fx(1, 3), fx(1, 4), fx(2, 7)), QuatFix::IDENTITY, &mesh)
            .expect("on the face");
        assert_eq!(up.normal, Vec3Fix::UNIT_Y);
        assert_eq!(up.depth, fx(1, 4));
        let down = c
            .static_contact(v(fx(1, 3), -fx(1, 4), fx(2, 7)), QuatFix::IDENTITY, &mesh)
            .expect("under the face");
        assert_eq!(down.normal, -Vec3Fix::UNIT_Y);
        assert_eq!(down.depth, fx(1, 4));
        // the box straddles the face's plane only when sunk: 1/2 above is clear
        // although its box touches the triangle's
        assert!(c
            .static_contact(
                v(Fix128::ZERO, fx(1, 2), Fix128::ZERO),
                QuatFix::IDENTITY,
                &mesh
            )
            .is_none());
        assert!(c
            .static_contact(Vec3Fix::from_int(50, 0, 0), QuatFix::IDENTITY, &mesh)
            .is_none());
    }

    /// A ball beside a triangle's edge, its lowest point projecting outside the
    /// triangle, is met at the edge: depth `r − d` where `d` is the
    /// distance from the centre to the edge line, along the centre's offset.
    #[test]
    fn a_ball_beside_a_triangle_edge_meets_the_edge() {
        let mesh = StaticCollider::TriMesh(TriMesh::from_triangles(vec![tri(
            [0, 0, 0],
            [0, 0, 4],
            [4, 0, 0],
        )]));
        let r = fx(1, 2);
        // centre (−1/5, 3/10, 1): the edge x = y = 0 is at d = √(1/25 + 9/100)
        let hit = ball(r)
            .static_contact(
                v(-fx(1, 5), fx(3, 10), Fix128::ONE),
                QuatFix::IDENTITY,
                &mesh,
            )
            .expect("the edge is within r");
        let d = (0.04_f64 + 0.09).sqrt();
        assert_near(hit.depth, 0.5 - d, 1e-15, "edge depth");
        let n = [-0.2 / d, 0.3 / d, 0.0];
        assert_vec_near(hit.normal, n, 1e-15, "edge normal");
    }

    /// A degenerate (zero-area) triangle has no face: the ball is met on the
    /// segment it is.
    #[test]
    fn a_degenerate_triangle_is_met_as_its_segment() {
        let mesh = StaticCollider::TriMesh(TriMesh::from_triangles(vec![tri(
            [0, 0, 0],
            [2, 0, 0],
            [4, 0, 0],
        )]));
        let hit = ball(fx(1, 2))
            .static_contact(
                v(Fix128::ONE, fx(3, 10), Fix128::ZERO),
                QuatFix::IDENTITY,
                &mesh,
            )
            .expect("the segment is within r");
        assert_near(hit.depth, 0.2, 1e-15, "segment depth");
        assert_vec_near(hit.normal, [0.0, 1.0, 0.0], 1e-15, "segment normal");
    }

    /// A ball off a triangle in a general orientation, each case built so the closest
    /// point is known without computing it: the centre is `q + o`, with `q` on an edge or
    /// a corner and `o` in the normal cone there (`o · (p - q) <= 0` for every corner
    /// `p`, checked below). Depth `r - |o|`, normal `o / |o|`. The f64 reference is good
    /// to about 1e-15 at these sizes and Fix128 rounds at 2^-64, so 1e-14 is the bound.
    #[test]
    fn a_ball_off_a_general_triangle_is_met_at_the_known_closest_point() {
        let corners = [[1_i64, 2, -1], [4, 3, 0], [2, 5, 3]];
        let mesh = StaticCollider::TriMesh(TriMesh::from_triangles(vec![tri(
            corners[0], corners[1], corners[2],
        )]));
        // twice q (to stay in integers), then o before its scale of 1/10
        let cases: [([i64; 3], [i64; 3]); 6] = [
            ([5, 5, -1], [1, -3, 0]),  // edge v0-v1
            ([6, 8, 3], [1, 1, 0]),    // edge v1-v2
            ([3, 7, 2], [-3, 1, 0]),   // edge v2-v0
            ([2, 4, -2], [-1, -1, 0]), // corner v0
            ([8, 6, 0], [1, 0, -1]),   // corner v1
            ([4, 10, 6], [0, 1, 1]),   // corner v2
        ];
        let r = 0.5_f64;
        for (twice_q, o) in cases {
            for p in corners {
                let dot: i64 = (0..3).map(|i| o[i] * (2 * p[i] - twice_q[i])).sum();
                assert!(dot <= 0, "{o:?} is not in the normal cone at {twice_q:?}");
            }
            let centre = v(
                fx(5 * twice_q[0] + o[0], 10),
                fx(5 * twice_q[1] + o[1], 10),
                fx(5 * twice_q[2] + o[2], 10),
            );
            let hit = ball(fx(1, 2))
                .static_contact(centre, QuatFix::IDENTITY, &mesh)
                .expect("the closest point is within r");
            let o = o.map(|c| c as f64 / 10.0);
            let d = (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt();
            let what = format!("q/2 {twice_q:?}");
            assert_near(hit.depth, r - d, 1e-14, &what);
            assert_vec_near(hit.normal, [o[0] / d, o[1] / d, o[2] / d], 1e-14, &what);
            let q = [
                twice_q[0] as f64 / 2.0,
                twice_q[1] as f64 / 2.0,
                twice_q[2] as f64 / 2.0,
            ];
            assert_vec_near(hit.point_b, q, 1e-14, &what);
            let n = hit.normal;
            let surface = centre - n * fx(1, 2);
            assert_eq!(hit.point_a, surface, "{what}");
        }
    }

    /// An ellipsoid with equal semi-axes is a ball, and goes the same way as a sphere
    /// child; one with unequal semi-axes is not one.
    #[test]
    fn only_a_round_piece_is_a_ball() {
        let radii = |a: i64, b: i64| Shape::Ellipsoid {
            radii: Vec3Fix::from_int(a, b, a),
        };
        let at = Vec3Fix::from_int(1, 2, 3);
        let piece = |shape| {
            Piece::Shape(PosedShape {
                shape,
                position: at,
                rotation: QuatFix::IDENTITY,
            })
        };
        let round = piece(radii(2, 2)).as_ball().expect("round");
        assert_eq!((round.center, round.radius), (at, Fix128::from_int(2)));
        assert!(piece(radii(2, 3)).as_ball().is_none());
        // one pair equal is not enough, whichever pair
        for radii in [Vec3Fix::from_int(2, 2, 3), Vec3Fix::from_int(3, 2, 2)] {
            assert!(piece(Shape::Ellipsoid { radii }).as_ball().is_none());
        }
        assert!(piece(radii(3, 2)).as_ball().is_none());
        assert!(piece(Shape::Box {
            half_extents: Vec3Fix::from_int(1, 1, 1)
        })
        .as_ball()
        .is_none());
    }

    /// A sphere child is placed by the body's pose, its local offset and turn, and the
    /// sphere's own centre: the same point its support mapping is about.
    #[test]
    fn a_sphere_child_as_a_ball_sits_where_its_support_says() {
        let mut c = CompoundShape::new();
        c.add_sphere(
            Sphere::new(Vec3Fix::from_int(1, 0, 0), fx(1, 2)),
            Vec3Fix::from_int(0, 2, 0),
            QuatFix::from_axis_angle(Vec3Fix::UNIT_Z, Fix128::HALF_PI),
        );
        let position = Vec3Fix::from_int(3, 0, -1);
        let rotation = QuatFix::from_axis_angle(Vec3Fix::UNIT_X, Fix128::HALF_PI);
        let piece = Piece::Child {
            child: &c.children[0],
            position,
            rotation,
        };
        let b = piece.as_ball().expect("a sphere child");
        // +X in the child turns to +Y, offset (0, 3, 0) in the body; the body's quarter
        // turn about X takes that to (0, 0, 3). The quarter turns are built from a
        // rounded sine, measured off by 1.1e-14 here, so the bound is 1e-12
        assert_vec_near(b.center, [3.0, 0.0, 2.0], 1e-12, "centre");
        let top = piece.support(Vec3Fix::UNIT_X);
        assert_vec_near(top, [3.5, 0.0, 2.0], 1e-12, "support about the centre");
        assert_eq!(b.radius, fx(1, 2));
    }

    /// A centre exactly on the segment of an area-free triangle has no offset direction:
    /// the normal is fixed by the edge alone, unit and perpendicular to it, the same
    /// bits each time, and the depth is the whole radius.
    #[test]
    fn a_centre_on_a_degenerate_triangle_has_one_normal() {
        let r = fx(1, 2);
        let reference = Vec3Fix::ZERO;
        let along_x = tri([0, 0, 0], [2, 0, 0], [4, 0, 0]);
        let ball_at = |c: Vec3Fix| Sphere::new(c, r);
        let hit = ball_triangle_boundary_contact(
            ball_at(Vec3Fix::from_int(1, 0, 0)),
            reference,
            &along_x,
        )
        .expect("on the segment");
        assert_eq!(hit.depth, r);
        // the longest edge is v2-v0, so the edge runs along -X
        assert_eq!(hit.normal, (-Vec3Fix::UNIT_X).cross(Vec3Fix::UNIT_Y));
        // the axis is the one least along the edge, whichever that is
        let along_y = tri([0, 0, 0], [0, 2, 0], [0, 4, 0]);
        let hit = ball_triangle_boundary_contact(
            ball_at(Vec3Fix::from_int(0, 1, 0)),
            reference,
            &along_y,
        )
        .expect("on the segment");
        assert_eq!(hit.normal, (-Vec3Fix::UNIT_Y).cross(Vec3Fix::UNIT_X));
        let along_z = tri([0, 0, 0], [0, 0, 2], [0, 0, 4]);
        let hit = ball_triangle_boundary_contact(
            ball_at(Vec3Fix::from_int(0, 0, 1)),
            reference,
            &along_z,
        )
        .expect("on the segment");
        assert_eq!(hit.normal, (-Vec3Fix::UNIT_Z).cross(Vec3Fix::UNIT_X));
        let along_xz = tri([0, 0, 0], [3, 1, 4], [6, 2, 8]);
        let hit = ball_triangle_boundary_contact(
            ball_at(Vec3Fix::from_int(3, 1, 4)),
            reference,
            &along_xz,
        )
        .expect("on the segment");
        let e = Vec3Fix::from_int(3, 1, 4).normalize();
        assert!(hit.normal.dot(e).abs() < fx(1, 1_000_000_000));
        // the longest edge is (-6, -2, -8), least along Y: e x Y = (8, 0, -6), and Y is
        // chosen only when X is not least against both of the others
        assert_vec_near(hit.normal, [0.8, 0.0, -0.6], 1e-15, "built from Y");
        assert_near(hit.normal.length(), 1.0, 1e-15, "unit");
        // the longest edge decides, not the first: v0 = v1 leaves v1-v2 to be used
        let repeated = tri([1, 0, 0], [1, 0, 0], [1, 4, 0]);
        let hit = ball_triangle_boundary_contact(
            ball_at(Vec3Fix::from_int(1, 2, 0)),
            reference,
            &repeated,
        )
        .expect("on the segment");
        assert_eq!(hit.point_b, Vec3Fix::from_int(1, 2, 0));
        assert_eq!(hit.normal, Vec3Fix::UNIT_Y.cross(Vec3Fix::UNIT_X));
        // one point: +Y
        let point = tri([1, 1, 1], [1, 1, 1], [1, 1, 1]);
        let hit =
            ball_triangle_boundary_contact(ball_at(Vec3Fix::from_int(1, 1, 1)), reference, &point)
                .expect("on the point");
        assert_eq!(hit.normal, Vec3Fix::UNIT_Y);
    }

    /// The side of the face is measured from the face's plane, not from the origin, and
    /// a reference in that plane has the normal as the corners wind it. The plane is
    /// `y = 5` with winding normal +Y.
    #[test]
    fn a_centre_on_an_edge_takes_the_side_from_the_plane_of_the_face() {
        let t = tri([0, 5, 0], [2, 5, 0], [0, 5, -2]);
        let ball = Sphere::new(Vec3Fix::from_int(1, 5, 0), fx(1, 2));
        let below = Vec3Fix::from_int(0, 1, 0);
        let hit = ball_triangle_boundary_contact(ball, below, &t).expect("on the edge");
        assert_eq!(hit.normal, -Vec3Fix::UNIT_Y);
        let in_plane = Vec3Fix::from_int(5, 5, 5);
        let hit = ball_triangle_boundary_contact(ball, in_plane, &t).expect("on the edge");
        assert_eq!(hit.normal, Vec3Fix::UNIT_Y);
    }

    /// Two edges at the same distance at different points: the earlier edge keeps it.
    /// The centre (1, 0, 1) is 1 from (1, 0, 0) on v0-v1 and 1 from (0, 0, 1) on v2-v0;
    /// v1-v2 is farther, at sqrt(2).
    #[test]
    fn a_tie_between_edges_goes_to_the_earlier_edge() {
        let t = tri([0, 0, 0], [4, 0, 0], [0, 0, 4]);
        let ball = Sphere::new(Vec3Fix::from_int(1, 0, 1), Fix128::from_int(2));
        let hit =
            ball_triangle_boundary_contact(ball, Vec3Fix::ZERO, &t).expect("within the radius");
        assert_eq!(hit.point_b, Vec3Fix::from_int(1, 0, 0));
        assert_eq!(hit.normal, Vec3Fix::UNIT_Z);
        assert_eq!(hit.depth, Fix128::ONE);
    }

    /// A centre on the boundary of a triangle with area takes the face's normal on the
    /// reference's side.
    #[test]
    fn a_centre_on_a_real_edge_takes_the_face_on_the_reference_side() {
        let t = tri([0, 0, 0], [0, 0, 4], [4, 0, 0]);
        let ball = Sphere::new(Vec3Fix::from_int(2, 0, 0), fx(1, 2));
        let above = Vec3Fix::from_int(0, 3, 0);
        let hit = ball_triangle_boundary_contact(ball, above, &t).expect("on the edge");
        assert_eq!(hit.normal, Vec3Fix::UNIT_Y);
        assert_eq!(hit.depth, fx(1, 2));
        let below = Vec3Fix::from_int(0, -3, 0);
        let hit = ball_triangle_boundary_contact(ball, below, &t).expect("on the edge");
        assert_eq!(hit.normal, -Vec3Fix::UNIT_Y);
    }

    /// A ball just out of reach of the boundary, or exactly touching it, has no contact.
    #[test]
    fn a_ball_at_or_past_its_radius_from_the_boundary_has_no_contact() {
        let t = tri([0, 0, 0], [2, 0, 0], [4, 0, 0]);
        let r = fx(1, 2);
        let reference = Vec3Fix::ZERO;
        let touching = Sphere::new(v(Fix128::ONE, r, Fix128::ZERO), r);
        assert!(ball_triangle_boundary_contact(touching, reference, &t).is_none());
        let past = Sphere::new(v(Fix128::ONE, fx(6, 10), Fix128::ZERO), r);
        assert!(ball_triangle_boundary_contact(past, reference, &t).is_none());
        let within = Sphere::new(v(Fix128::ONE, fx(4, 10), Fix128::ZERO), r);
        assert!(ball_triangle_boundary_contact(within, reference, &t).is_some());
    }

    /// Past the end of an edge the closest point clamps to the corner, and a segment
    /// with no length is its one point.
    #[test]
    fn the_closest_point_on_a_segment_clamps_to_its_ends() {
        let a = Vec3Fix::from_int(1, 0, 0);
        let b = Vec3Fix::from_int(3, 0, 0);
        assert_eq!(closest_on_segment(a, b, Vec3Fix::from_int(0, 1, 0)), a);
        assert_eq!(closest_on_segment(a, b, Vec3Fix::from_int(5, 1, 0)), b);
        assert_eq!(closest_on_segment(a, b, a), a);
        assert_eq!(closest_on_segment(a, b, b), b);
        assert_eq!(
            closest_on_segment(a, b, Vec3Fix::from_int(2, 7, 0)),
            Vec3Fix::from_int(2, 0, 0)
        );
        assert_eq!(closest_on_segment(a, a, b), a);
    }

    /// GJK/EPA run out of their 64 iterations on a ball very near a segment (measured at
    /// all four offsets here), and then return their best upper bound, not a converged
    /// depth; the normal is not bounded on this exit (measured up to 11 degrees off at
    /// 1/10000, and arbitrary at 1/100000). A piece that is not a ball can take this exit,
    /// so its depth is pinned: never short of the true depth by more than the threshold,
    /// and no more than the radius and the threshold.
    #[test]
    fn epa_out_of_iterations_returns_an_upper_bound() {
        const EPA_THRESHOLD: f64 = 1.0 / 65536.0;
        let t = tri([0, 0, 0], [2, 0, 0], [4, 0, 0]);
        for den in [100_i64, 1_000, 10_000, 100_000] {
            let ball = Sphere::new(v(Fix128::ONE, fx(1, den), Fix128::ZERO), fx(1, 2));
            let hit = contact(&ball, &TriangleSupport(&t)).expect("overlap");
            let want = 0.5 - 1.0 / den as f64;
            let got = hit.depth.to_f64();
            assert!(got >= want - EPA_THRESHOLD, "1/{den}: {got} vs {want}");
            assert!(got <= 0.5 + EPA_THRESHOLD, "1/{den}: {got} vs {want}");
        }
    }

    /// A piece that is not a ball stays on GJK/EPA at an edge, which stops once its
    /// polytope is within 2^-16: a capsule along Z, its side over the edge x = y = 0.
    /// Depth `r - d`, the capsule's flat side keeps the normal exact to the same bound.
    #[test]
    fn a_capsule_beside_a_triangle_edge_stays_within_the_epa_threshold() {
        const EPA_THRESHOLD: f64 = 1.0 / 65536.0;
        let mesh = StaticCollider::TriMesh(TriMesh::from_triangles(vec![tri(
            [0, 0, 0],
            [0, 0, 4],
            [4, 0, 0],
        )]));
        let mut c = CompoundShape::new();
        c.add_capsule(
            Capsule::new(
                Vec3Fix::from_int(0, 0, -1),
                Vec3Fix::from_int(0, 0, 1),
                fx(1, 2),
            ),
            Vec3Fix::ZERO,
            QuatFix::IDENTITY,
        );
        let collider = BodyCollider::Compound(c);
        let hit = collider
            .static_contact(v(-fx(1, 5), fx(3, 10), fx(2, 1)), QuatFix::IDENTITY, &mesh)
            .expect("the edge is within r");
        let d = (0.04_f64 + 0.09).sqrt();
        assert_near(hit.depth, 0.5 - d, EPA_THRESHOLD, "capsule depth");
    }

    /// The deepest of several pieces is the contact: a dumbbell tilted so its
    /// right ball sits lower meets the plane at that ball's depth.
    #[test]
    fn the_deepest_piece_is_the_static_contact() {
        // body origin at y = 1/4; balls (radius 1/2) at local x = ±2 turned by a
        // about z: heights 1/4 ∓ 2 sin a for the right and left ball
        let a = fx(1, 10);
        let turn = QuatFix::from_axis_angle(Vec3Fix::UNIT_Z, -a);
        let hit = dumbbell()
            .static_contact(
                v(Fix128::ZERO, fx(1, 4), Fix128::ZERO),
                turn,
                &ground_plane(),
            )
            .expect("both balls sunk");
        let deeper = 0.5 - (0.25 - 2.0 * 0.099_833_416_646_828_15); // sin(1/10)
        assert_near(hit.depth, deeper, 1e-9, "the lower ball's depth");
        assert!(hit.point_a.x > Fix128::ZERO, "{hit:?}");
    }

    /// A box sunk into a flat height field meets it at the tangent plane; above
    /// it, beyond the grid's two-cell margin on each side, or on an empty or
    /// zero-spacing field there is no contact.
    #[test]
    fn a_box_meets_a_height_field_inside_its_grid_only() {
        let field = |w: u32, d: u32, spacing: Fix128| {
            StaticCollider::HeightField(HeightField::flat(
                w,
                d,
                spacing,
                Vec3Fix::ZERO,
                Fix128::ZERO,
            ))
        };
        let c = cube(fx(1, 2));
        let grid = field(5, 5, Fix128::ONE);
        let hit = c
            .static_contact(
                v(Fix128::from_int(2), fx(1, 4), Fix128::from_int(2)),
                QuatFix::IDENTITY,
                &grid,
            )
            .expect("inside the grid");
        assert_vec_near(hit.normal, [0.0, 1.0, 0.0], 1e-12, "field normal");
        assert_near(hit.depth, 0.25, 1e-12, "field depth");
        assert!(c
            .static_contact(Vec3Fix::from_int(2, 3, 2), QuatFix::IDENTITY, &grid)
            .is_none());
        // the grid spans 0..4 in x and z; the margin is 2 cells
        for (x, z) in [(-10, 2), (20, 2), (2, -10), (2, 20)] {
            assert!(
                c.static_contact(
                    v(Fix128::from_int(x), fx(1, 4), Fix128::from_int(z)),
                    QuatFix::IDENTITY,
                    &grid
                )
                .is_none(),
                "({x}, {z}) is outside the grid"
            );
        }
        let at = v(Fix128::ZERO, fx(1, 4), Fix128::ZERO);
        assert!(c
            .static_contact(at, QuatFix::IDENTITY, &field(0, 5, Fix128::ONE))
            .is_none());
        assert!(c
            .static_contact(at, QuatFix::IDENTITY, &field(5, 0, Fix128::ONE))
            .is_none());
        assert!(c
            .static_contact(at, QuatFix::IDENTITY, &field(5, 5, Fix128::ZERO))
            .is_none());
    }
}

/// A box placed in the world: centre, rotation, half extents.
#[derive(Clone, Copy)]
struct PlacedBox {
    centre: Vec3Fix,
    rotation: QuatFix,
    half: Vec3Fix,
}

impl PlacedBox {
    fn axis(&self, i: usize) -> Vec3Fix {
        let e = [Vec3Fix::UNIT_X, Vec3Fix::UNIT_Y, Vec3Fix::UNIT_Z][i];
        self.rotation.unit_rotation().rotate_vec(e)
    }
    fn half_along(&self, i: usize) -> Fix128 {
        [self.half.x, self.half.y, self.half.z][i]
    }
}

/// The piece as a box in the world, when it is one (a box shape, or a compound's
/// box child placed by the body's pose and its own).
fn placed_box(piece: &Piece<'_>) -> Option<PlacedBox> {
    match piece {
        Piece::Shape(PosedShape {
            shape: Shape::Box { half_extents },
            position,
            rotation,
        }) => Some(PlacedBox {
            centre: *position,
            rotation: *rotation,
            half: *half_extents,
        }),
        Piece::Child {
            child,
            position,
            rotation,
        } => match &child.shape {
            ShapeRef::Box(ob) => {
                let body_rot = rotation.unit_rotation();
                let child_rot = body_rot.mul(child.local_rotation);
                let child_pos = *position + body_rot.rotate_vec(child.local_position);
                Some(PlacedBox {
                    centre: child_pos + child_rot.rotate_vec(ob.center),
                    rotation: child_rot.mul(ob.rotation),
                    half: ob.half_extents,
                })
            }
            _ => None,
        },
        Piece::Shape(_) => None,
    }
}

/// The face of `b` whose outward normal is closest to `dir`: `(axis, sign)`,
/// the lowest axis on ties.
fn face_towards(b: &PlacedBox, dir: Vec3Fix) -> (usize, Fix128, Fix128) {
    let mut best = (0, Fix128::ONE, Fix128::NEG_ONE);
    for i in 0..3 {
        let d = b.axis(i).dot(dir);
        let (mag, sign) = if d.is_negative() {
            (-d, Fix128::NEG_ONE)
        } else {
            (d, Fix128::ONE)
        };
        if mag > best.2 {
            best = (i, sign, mag);
        }
    }
    best
}

/// The contact manifold of two boxes (face clipping, Ericson "Real-Time
/// Collision Detection" §5.3 and Catto's Box2D): the reference face is the face
/// of either box most aligned with the contact normal `n` (from B to A; B's
/// face on ties), the incident face the other box's face most opposed to it;
/// the incident face is clipped against the reference face's four side planes
/// (Sutherland–Hodgman) and every clipped point below the reference plane is a
/// contact of that depth, with the reference normal (oriented from B to A). At
/// most four points are kept: the deepest, the farthest from it, and the two of
/// largest signed area on either side of that pair. A point's feature number
/// names where it came from (an incident vertex `0..4`, or an incident edge cut
/// by a side plane `32 + 4·plane + edge`), so it keeps its number while the
/// boxes rest. Empty when no clipped point is below the plane.
fn box_box_manifold(
    a: &PlacedBox,
    b: &PlacedBox,
    n: Vec3Fix,
    margin: Fix128,
) -> Vec<(Contact, u32)> {
    let (ia, sa, va) = face_towards(a, -n);
    let (ib, sb, vb) = face_towards(b, n);
    // Reference: B (normal along +n) unless A's face is strictly better aligned.
    let (reference, incident, ref_axis, ref_sign, ref_is_b) = if va > vb {
        (a, b, ia, sa, false)
    } else {
        (b, a, ib, sb, true)
    };
    let ref_n = reference.axis(ref_axis) * ref_sign;
    let ref_c = reference.centre + ref_n * reference.half_along(ref_axis);
    let (inc_axis, inc_sign, _) = face_towards(incident, -ref_n);
    let inc_n = incident.axis(inc_axis) * inc_sign;
    let others = |i: usize| -> (usize, usize) { ((i + 1) % 3, (i + 2) % 3) };
    let (j, k) = others(inc_axis);
    let (uj, uk) = (incident.axis(j), incident.axis(k));
    let (hj, hk) = (incident.half_along(j), incident.half_along(k));
    let fc = incident.centre + inc_n * incident.half_along(inc_axis);
    let mut poly: Vec<(Vec3Fix, u32)> = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
        .iter()
        .enumerate()
        .map(|(v, (s1, s2))| {
            (
                fc + uj * (hj * Fix128::from_int(*s1)) + uk * (hk * Fix128::from_int(*s2)),
                v as u32,
            )
        })
        .collect();
    // The reference face's side planes: normal `±u`, offset `u·c_ref ± h`.
    let (rj, rk) = others(ref_axis);
    let mut planes = Vec::with_capacity(4);
    for axis in [rj, rk] {
        let u = reference.axis(axis);
        let h = reference.half_along(axis);
        let c = u.dot(reference.centre);
        planes.push((u, c + h));
        planes.push((-u, -c + h));
    }
    for (pi, (pn, off)) in planes.iter().enumerate() {
        if poly.is_empty() {
            break;
        }
        let mut out = Vec::with_capacity(poly.len() + 1);
        for e in 0..poly.len() {
            let (p, fp) = poly[e];
            let (q, _) = poly[(e + 1) % poly.len()];
            let dp = pn.dot(p) - *off;
            let dq = pn.dot(q) - *off;
            if dp <= Fix128::ZERO {
                out.push((p, fp));
            }
            if (dp <= Fix128::ZERO) != (dq <= Fix128::ZERO) {
                let t = dp / (dp - dq);
                out.push((p + (q - p) * t, 32 + 4 * pi as u32 + (fp & 3)));
            }
        }
        poly = out;
    }
    let mut points: Vec<(Vec3Fix, Fix128, u32)> = poly
        .into_iter()
        .filter_map(|(p, f)| {
            let s = ref_n.dot(p - ref_c);
            (s < margin && !(margin.is_zero() && s.is_zero())).then_some((p, -s, f))
        })
        .collect();
    if points.len() > 4 {
        points = reduce_to_four(points, ref_n);
    }
    points
        .into_iter()
        .map(|(p, depth, f)| {
            let on_ref = p + ref_n * depth;
            let contact = if ref_is_b {
                Contact {
                    depth,
                    normal: ref_n,
                    point_a: p,
                    point_b: on_ref,
                }
            } else {
                Contact {
                    depth,
                    normal: -ref_n,
                    point_a: on_ref,
                    point_b: p,
                }
            };
            (contact, f)
        })
        .collect()
}

/// Four of the clipped points that keep the support area: the deepest, the
/// farthest from it, then the largest positive and the largest negative signed
/// area with that pair about `n` (the first in order on ties).
fn reduce_to_four(points: Vec<(Vec3Fix, Fix128, u32)>, n: Vec3Fix) -> Vec<(Vec3Fix, Fix128, u32)> {
    let mut i0 = 0;
    for (i, p) in points.iter().enumerate() {
        if p.1 > points[i0].1 {
            i0 = i;
        }
    }
    let p0 = points[i0].0;
    let mut i1 = if i0 == 0 { 1 } else { 0 };
    for (i, p) in points.iter().enumerate() {
        if i != i0 && (p.0 - p0).length_squared() > (points[i1].0 - p0).length_squared() {
            i1 = i;
        }
    }
    let p1 = points[i1].0;
    let area = |p: Vec3Fix| (p1 - p0).cross(p - p0).dot(n);
    let (mut i2, mut i3): (Option<usize>, Option<usize>) = (None, None);
    for (i, p) in points.iter().enumerate() {
        if i == i0 || i == i1 {
            continue;
        }
        let s = area(p.0);
        if s > Fix128::ZERO && i2.is_none_or(|j| s > area(points[j].0)) {
            i2 = Some(i);
        }
        if s < Fix128::ZERO && i3.is_none_or(|j| s < area(points[j].0)) {
            i3 = Some(i);
        }
    }
    let mut keep = vec![i0, i1];
    keep.extend(i2);
    keep.extend(i3);
    keep.sort_unstable();
    keep.into_iter().map(|i| points[i]).collect()
}
