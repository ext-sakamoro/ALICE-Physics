commit 3a3d71a990fe2a68b71e32f41036aadfc3214ab1
Author: Moroya Sakamoto <sakamoro@alicelaw.net>
Date:   Tue Dec 29 11:50:39 2026 +0900

    feat: setSubsteps が住民の仕事量の上限を越える数を断る
    
    対の数 × substep 数 × 重みを world の住民で合計し、上限を越える時は名前つきの Error (仕事量と上限を書く) を投げて何も変えない
    Rust の set_substeps は署名と動作を保ち、非推奨にした
    JavaScript からは、引力を足す入口が次の commit で入るまで断られる world を作れないので、Error の名前と数が変わらないことの JavaScript の試験は次の commit にある

diff --git a/CHANGELOG.md b/CHANGELOG.md
index f883916a..90ba816e 100644
--- a/CHANGELOG.md
+++ b/CHANGELOG.md
@@ -16,6 +16,7 @@ were introduced during that release window.
 ## [Unreleased]
 
 ### Changed
+- wasm の `setSubsteps` は、world の住民 (相互の引力) の 1 step の仕事量 (対の数 × substep 数 × 対 1 つの重み) の合計が上限 65,536 を越える時に、名前が `WorkRefusal` の `Error` を投げ、何も変えない その住民が居ない world はこれまで通り任意の数を受け取る 風・浮力・rope・布・水の塊は数えない Rust の `WasmPhysicsWorld::set_substeps` は署名と動作を保ち、非推奨にした (検査をする方は `try_set_substeps`) 試験 `src/binding_api.rs` の `substeps_are_refused_past_the_work_of_the_residents`
 - 試験: 圧力の分散計算の試験で、子の process の 1 つが先に終わった時、残りの子をすぐ kill せず、自分で終わるのを最大 5 秒待つ (それでも残る子は kill する) 終了の途中で kill された子は coverage の profile を途中までしか書かず、その 1 つで `llvm-profdata` の merge 全体が失敗する 測定 (Linux x86_64、同じ binary): kill すると 600 回中 55 回で切れた profile が残り、kill しないと 600 回中 0 回 試験 `a_rank_that_is_leaving_when_the_broker_fails_is_not_cut_short` 製品の code は変わらない
 - CI: 公開 repo の ci の経路の取り込み (`scripts/land.py`) は、取り込む機の gate の設定がその repo を per-land と答えた時、arm64 Mac の full preflight の受領を求めない (Mac の網羅は週 1 回の macOS leg が持ち、red や未実行の週次は表示して直すか戻す) per-land 以外の答え、読めない設定、週次の検査を持たない設定、repo を名指さない origin はどれも従来どおり受領を求める CI の受領と `scripts/local_receipt.py cover` の対応の検査は変わらない private な repo と `--direct` の取り込みは class を読まない 答えは取り込みの記録に残る 試験 9 件 (`scripts/test_land.py` の `ReceiptClass`、読めない設定 6 形と repo を名指さない origin 5 形を含む) と、class を読まない・読めない時に per-land にする・private と `--direct` で読む・対応の検査を落とす・名指さない origin を per-land にする・週次の検査を見ない・任意の答えを受け入れるの 7 変異が red
 - CI: 公開 repo の取り込み (`scripts/land.py` の ci の経路) は手元の受領 (`scripts/local_receipt.py` の local と slow) を求めず、代わりに `scripts/local_receipt.py cover` を求める これまでは CI の受領で取り込むと表示しながら手元の受領も求めていた `cover` は手元で走らせる step のそれぞれについて、同じ command を取り込む SHA の上で走らせ CI の受領が green を求める job を示す (ci/** の push のたびに走る job、変更が patterns file に触れた時に走る job ならその step が名指す path と lib の coverage の入力がすべて patterns file に入っていること、取り込みが走らせない workflow の step なら同じ command を走らせる対応済みの step があること) 対応の無い step が 1 つでもあるか、比べた step が 0 なら取り込まない private な repo と `--direct` の取り込みは従来どおり手元の受領を求め、arm64 Mac の full preflight の受領も従来どおり求める 式の読み手 (`scripts/ci_triggers_check.py`) は呼び出し側が渡した時だけ `contains` / `startsWith` / `endsWith` を読む (matrix の検査は従来どおり読めない式を誤りとする)
diff --git a/src/binding_api.rs b/src/binding_api.rs
index 69a0c5fd..ebe0a864 100644
--- a/src/binding_api.rs
+++ b/src/binding_api.rs
@@ -19,6 +19,8 @@ use crate::heightfield::HeightField;
 use crate::joint::Joint;
 use crate::material::{MaterialId, PhysicsMaterial};
 use crate::math::{Fix128, QuatFix, Vec3Fix};
+#[cfg(any(feature = "wasm", test))]
+use crate::nbody::NBODY_PARTICIPANT_KIND;
 use crate::plane_collider::PlaneCollider;
 use crate::rope::Rope;
 use crate::rope_participant::{RopeAnchor, RopeParticipant, ROPE_PARTICIPANT_KIND};
@@ -26,6 +28,8 @@ use crate::rope_participant::{RopeAnchor, RopeParticipant, ROPE_PARTICIPANT_KIND
 use crate::sdf_collider::{ClosureSdf, SdfCollider};
 use crate::shape::Shape;
 use crate::shape_raycast::{RayFilter, RayTarget};
+#[cfg(any(feature = "wasm", test))]
+use crate::solver::BodyType;
 use crate::solver::PhysicsWorld;
 use crate::static_collider::StaticCollider;
 use crate::trimesh::TriMesh;
@@ -576,6 +580,53 @@ pub(crate) fn rope_particles(w: &PhysicsWorld, index: usize) -> Option<Vec<(Vec3
     RopeParticipant::particles(&w.participant_state(index)?)
 }
 
+/// The most work the counted residents of one world may take in one step, summed over all of
+/// them ([`residents_work`]). It bounds work, not time.
+#[cfg(any(feature = "wasm", test))]
+pub(crate) const RESIDENT_MAX_WORK: usize = 65_536;
+
+/// Units of work of one attracting pair in one substep. One number for the three forms of the
+/// pull, set for the dearest. Measured in WebAssembly on an x86-64 server, 64 bodies with 8
+/// substeps, median time of a pair in a substep: 452 ns near, 532 ns far apart, 598 ns beyond
+/// 3.04e9 units, so a step at the cap takes 5.9, 7.0 and 7.9 ms.
+#[cfg(any(feature = "wasm", test))]
+pub(crate) const NBODY_PAIR_WORK: usize = 5;
+
+/// Set the world's substeps. `false`, and nothing changes, when the counted residents of the
+/// world would then take more than [`RESIDENT_MAX_WORK`] together. A world without a counted
+/// resident takes any number.
+#[cfg(any(feature = "wasm", test))]
+pub(crate) fn set_substeps(w: &mut PhysicsWorld, substeps: usize) -> bool {
+    match residents_work(w, substeps) {
+        Some(work) if work <= RESIDENT_MAX_WORK => {
+            w.config.substeps = substeps;
+            true
+        }
+        _ => false,
+    }
+}
+
+/// The work of the world's counted residents in one step of `substeps` substeps, `None` when
+/// it does not fit. Counted: the mutual attraction (`NBDY`), its pairs of dynamic bodies times
+/// [`NBODY_PAIR_WORK`]. Wind, buoyancy, ropes, cloth and water blocks are not counted.
+#[cfg(any(feature = "wasm", test))]
+pub(crate) fn residents_work(w: &PhysicsWorld, substeps: usize) -> Option<usize> {
+    let substeps = substeps.max(1);
+    let mut work = 0_usize;
+    for kind in w.participant_kinds() {
+        if kind == NBODY_PARTICIPANT_KIND {
+            let bodies = w
+                .bodies
+                .iter()
+                .filter(|b| b.body_type == BodyType::Dynamic && b.inv_mass > Fix128::ZERO)
+                .count();
+            let pairs = bodies.checked_mul(bodies.saturating_sub(1))? / 2;
+            work = work.checked_add(pairs.checked_mul(NBODY_PAIR_WORK)?.checked_mul(substeps)?)?;
+        }
+    }
+    Some(work)
+}
+
 /// The arguments of [`add_water_block`].
 #[derive(Clone, Copy, Debug)]
 #[cfg(any(feature = "wasm", test))]
@@ -1394,6 +1445,59 @@ mod tests {
         assert_eq!(compared, 8);
     }
 
+    /// A world of `n` dynamic bodies in a row with `residents` mutual attractions
+    fn attracting_row(n: usize, residents: usize) -> PhysicsWorld {
+        use crate::nbody::{DirectSum, NBodyParticipant};
+        use crate::solver::{RigidBody, SolverConfig};
+        let mut w = PhysicsWorld::new(SolverConfig::default());
+        for i in 0..n {
+            let x = Fix128::from_int(i64::try_from(i).unwrap());
+            w.add_body(RigidBody::new_dynamic(
+                Vec3Fix::new(x, Fix128::ZERO, Fix128::ZERO),
+                Fix128::ONE,
+            ));
+        }
+        for _ in 0..residents {
+            let law = DirectSum::new(Fix128::ONE, Fix128::ONE).unwrap();
+            w.add_participant(Box::new(NBodyParticipant::new(law)))
+                .unwrap();
+        }
+        w
+    }
+
+    /// The work of a world is the sum over its attractions of pairs, substeps and the units of
+    /// a pair: the number of substeps that meets the cap exactly is taken, one more is refused
+    /// and leaves the old number, and with two residents the same number is refused.
+    #[test]
+    fn substeps_are_refused_past_the_work_of_the_residents() {
+        let most = RESIDENT_MAX_WORK / NBODY_PAIR_WORK;
+        assert!((most + 1) * NBODY_PAIR_WORK > RESIDENT_MAX_WORK);
+        // one pair
+        let mut w = attracting_row(2, 1);
+        assert!(set_substeps(&mut w, most));
+        assert_eq!(w.config.substeps, most);
+        for over in [most + 1, 1 << 40, usize::MAX] {
+            assert!(!set_substeps(&mut w, over), "{over}");
+            assert_eq!(w.config.substeps, most);
+        }
+        let mut two = attracting_row(2, 2);
+        let before = two.config.substeps;
+        assert!(!set_substeps(&mut two, most));
+        assert_eq!(two.config.substeps, before);
+        assert!(set_substeps(&mut two, most / 2));
+        // 33 bodies are 528 pairs
+        let mut row = attracting_row(33, 1);
+        assert!(set_substeps(&mut row, most / 528));
+        assert!(!set_substeps(&mut row, most / 528 + 1));
+        // none, or a single body: no work, any number
+        for mut free in [attracting_row(40, 0), attracting_row(1, 1)] {
+            for any in [0, 1, usize::MAX] {
+                assert!(set_substeps(&mut free, any));
+                assert_eq!(free.config.substeps, any);
+            }
+        }
+    }
+
     fn block_of(cells: [i64; 3]) -> WaterBlockArgs {
         block_in(cells, cells[1] + 1)
     }
diff --git a/src/wasm.rs b/src/wasm.rs
index d4baad88..64a3dbc7 100644
--- a/src/wasm.rs
+++ b/src/wasm.rs
@@ -392,10 +392,26 @@ impl WasmPhysicsWorld {
         );
     }
 
-    /// Set number of substeps per frame.
+    /// Set number of substeps per frame. Throws an `Error` named `WorkRefusal`, and changes
+    /// nothing, when the world's residents would then take more work in a step than one world
+    /// may have; a world without such a resident takes any number.
     #[wasm_bindgen(js_name = "setSubsteps")]
-    pub fn set_substeps(&mut self, substeps: u32) {
-        self.inner.config.substeps = substeps as usize;
+    pub fn try_set_substeps(&mut self, substeps: u32) -> Result<(), JsValue> {
+        if binding_api::set_substeps(&mut self.inner, substeps as usize) {
+            return Ok(());
+        }
+        let most = binding_api::RESIDENT_MAX_WORK;
+        let message = match binding_api::residents_work(&mut self.inner, substeps as usize) {
+            Some(work) => format!(
+                "{substeps} substeps take {work} units of work for the residents of this world, at most {most} are allowed"
+            ),
+            None => format!(
+                "the work of {substeps} substeps can't be counted: it is far over {most}"
+            ),
+        };
+        let err = js_sys::Error::new(&message);
+        err.set_name("WorkRefusal");
+        Err(err.into())
     }
 
     // ========================================================================
@@ -1480,6 +1496,17 @@ impl WasmPhysicsWorld {
     }
 }
 
+// Rust only: no `#[wasm_bindgen]`, so nothing here reaches JavaScript.
+impl WasmPhysicsWorld {
+    /// Set number of substeps per frame. It does not check the work of the world's residents:
+    /// past their cap the next step can take very long. JavaScript's `setSubsteps` is
+    /// [`Self::try_set_substeps`], which refuses such a number.
+    #[deprecated(note = "use `try_set_substeps`, which checks the work of the residents")]
+    pub fn set_substeps(&mut self, substeps: u32) {
+        self.inner.config.substeps = substeps as usize;
+    }
+}
+
 // ============================================================================
 // Utility Functions
 // ============================================================================
