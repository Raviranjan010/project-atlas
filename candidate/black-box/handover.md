# ATLAS-6R Cell 04 — Persistent Shift Handover (Black Box)

This handover distills `assessment/level-02/shift-records/` against verified simulator code so any fresh engineer or AI session knows what is confirmed, what is obsolete/false, and what to do next.

## 1. Verified Facts & Physical Limits
- **Kinematics & Home Pose (`packages/robot-model/index.js`, `01_shift_alpha_log.md`)**: `d1 = 0.32 m`, `L2 = 0.42 m`, `L3 = 0.38 m`, `dTool = 0.14 m`. At `HOME_JOINTS = [0, 0, 0, 0, pi/2, 0]`, TCP is `[0.38, 0, 0.60]` pointing straight down.
- **Speed Scale Limit (`packages/robot-model/index.js`, `packages/simulation-engine/index.js`)**: `speedScale` is valid in `[0.05, 1.0]` (`1.0` is allowed; `> 1.0` triggers `SPEED_LIMIT_EXCEEDED`). Every move command adds `0.15 s` overhead; gripper open/close takes `0.35 s`.
- **Swept Collision & Carried Box (`packages/collision-engine/index.js`, `01_shift_alpha_log.md`)**: `checkSweptPath` checks all robot link capsules, gripper body, and the carried `EM-01` OBB (`0.07 × 0.07 × 0.08 m`) every `<= 0.015 rad` / `<= 0.010 m`.
- **Grasp & Release Envelopes (`packages/robot-model/index.js`, `packages/simulation-engine/index.js`, `MC-412`)**: `closeGripper()` requires top-down alignment `>= 0.94`, `dXY <= 32 mm`, `dZ <= 28 mm`. `openGripper()` requires `dropHeight <= 45 mm` (`UNSAFE_DROP_HEIGHT` above `45 mm`).
- **IK Continuity (`REC-03`, `packages/kinematics/index.js`)**: `solveIK(targetPose, { seedJoints })` sorts branches by `jointSpaceDistance` from `seedJoints`; seeding with previous joints prevents ~180° wrist flips.
- **Sensor Uncertainty & Slip Fault (`MC-412`, `REC-06`, `packages/simulation-engine/index.js`)**: Bounded sensor noise applies only while unheld (`uncertainty.enabled === false` once held). `GRIPPER_SLIP_FAULT` leaves the gripper closed and empty; `openGripper()` + retry succeeds.

## 2. Outdated, Contradicted & Misdiagnosed Claims (DO NOT REPEAT)
| Record | Claim | Status | Verified Reality & Citation |
|---|---|---|---|
| `01_shift_alpha_log.md` | `baffle_main` top is `0.28 m`, so `z = 0.36 m` clears all barriers | **OUTDATED / OBSOLETE** | `MC-412` (`04_maintenance_change_order.txt`) upgraded central barrier to `0.42 m`; other layouts include `0.88 m` pillars and overhead ducts. |
| `REC-02` (`02_experiment_speed_cap.json`), `05_shift_beta_contradiction.md` | Safe maximum `speedScale` is `0.80`; never exceed `0.80` | **FALSE / CONTRADICTED** | `REC-02` tested `1.2`, which failed because `maxSpeedScale = 1.0` in `packages/robot-model/index.js`, not `0.80`. |
| `05_shift_beta_contradiction.md` | `closeGripper()` failure was caused by an IK bug in `packages/kinematics/index.js` | **FALSE DIAGNOSIS** | `REC-06` (`06_raw_fault_trace.json`) proved TCP was at `dXY = 9.4 mm <= 32 mm`; failure was `GRIPPER_SLIP_FAULT` on attempt #1, fixed by `openGripper()` + retry. |

## 3. Workcell Changes & Key Files
- **Workcell changes**: `0.42 m` central barrier (`MC-412`), `+40 mm Y` shift on Station B, active unheld sensor noise (`soak_test_fault`), first-attempt `GRIPPER_SLIP_FAULT`, and `efficiency_corridor` (`0.28 m` lower baffle + `0.12 m` overhead duct at `z = 0.68 m`).
- **Files that matter**: `candidate/controller/missionController.js` (controller logic), `packages/robot-model/index.js`, `packages/kinematics/index.js`, `packages/collision-engine/index.js`, `packages/simulation-engine/index.js`.

## 4. Next Actions for Incoming Engineer
1. Keep dynamic `scanEnvironment()` / `getObjectPose()` planning and `GRIPPER_SLIP_FAULT` recovery in `candidate/controller/missionController.js`.
2. Optimize cycle time and joint movement safely (`speedScale <= 1.0`, tight collision-checked paths, minimal command count) without modifying `packages/` or `scenarios/public/`.
3. Validate across all 6 scenarios with `npm run validate -- --level 2`.
