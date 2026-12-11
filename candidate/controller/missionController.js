/**
 * PROJECT ATLAS — Candidate Mission Controller (Level 2 Optimized)
 *
 * Pure, deterministic mission controller for ATLAS-6R.
 * Reads workspace, objects, destination, and obstacles dynamically,
 * plans swept-collision-free joint-space paths via Lazy A* roadmap + RRT-Connect fallback
 * with discrete shortcutting and elastic joint-space smoothing, and recovers from
 * sensor uncertainty and GRIPPER_SLIP_FAULT.
 *
 * @param {ReturnType<import('../../packages/robot-tools/index.js').createRobotTools>} tools
 * @param {{ scenarioId?: string, seed?: number }} [context]
 */

const JOINT_WEIGHTS = [1.4, 1.2, 1.0, 0.7, 0.7, 0.5];

function vecDist(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function jointDistance(qA, qB) {
  let sum = 0;
  for (let i = 0; i < 6; i++) {
    const d = qA[i] - qB[i];
    sum += JOINT_WEIGHTS[i] * d * d;
  }
  return Math.sqrt(sum);
}

function maxJointDiff(qA, qB) {
  let m = 0;
  for (let i = 0; i < 6; i++) {
    const d = Math.abs(qA[i] - qB[i]);
    if (d > m) m = d;
  }
  return m;
}

function createDeterministicRng(seed = 1337) {
  let a = (seed >>> 0) || 1;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function isConfigFree(tools, joints, safetyMargin = 0) {
  const opts = safetyMargin > 0 ? { safetyMargin } : {};
  const res = tools.checkCollision(joints, opts);
  return Boolean(res.ok && res.data && !res.data.colliding);
}

function isSegmentFree(tools, fromJoints, toJoints, safetyMargin = 0) {
  const opts = safetyMargin > 0 ? { safetyMargin } : {};
  const res = tools.checkCollision({ fromJoints, toJoints }, opts);
  return Boolean(res.ok && res.data && !res.data.colliding);
}

function clampToWorkspace(pos, workspace, margin = 0.04) {
  return [
    Math.max(workspace.xMin + margin, Math.min(workspace.xMax - margin, pos[0])),
    Math.max(workspace.yMin + margin, Math.min(workspace.yMax - margin, pos[1])),
    Math.max(workspace.zMin + margin, Math.min(workspace.zMax - margin, pos[2])),
  ];
}

function inWorkspace(pos, workspace, margin = 0.035) {
  return (
    pos[0] >= workspace.xMin + margin &&
    pos[0] <= workspace.xMax - margin &&
    pos[1] >= workspace.yMin + margin &&
    pos[1] <= workspace.yMax - margin &&
    pos[2] >= workspace.zMin + margin &&
    pos[2] <= workspace.zMax - margin
  );
}

/**
 * Solve IK and return all collision-free solutions sorted by proximity to seedJoints.
 */
function findValidIKSolutions(tools, targetPose, seedJoints, safetyMargin = 0) {
  const ik = tools.solveIK(targetPose, { seedJoints });
  if (!ik.ok || !ik.data || !Array.isArray(ik.data.allSolutions)) {
    return [];
  }
  const valid = [];
  for (const sol of ik.data.allSolutions) {
    if (isConfigFree(tools, sol.joints, safetyMargin)) {
      valid.push(sol);
    }
  }
  return valid;
}

/**
 * Find a collision-free (approachJoints, targetJoints) pair for a vertical pick or place.
 */
function findApproachAndTarget(tools, targetPos, yaw, seedJoints, workspace) {
  const targetPose = { position: targetPos, yaw };
  const targetSols = findValidIKSolutions(tools, targetPose, seedJoints, 0);
  if (targetSols.length === 0) {
    throw new Error(`No collision-free IK solution for target pose [${targetPos.map((v) => v.toFixed(3)).join(', ')}]`);
  }

  const hoverOffsets = [0.09, 0.14, 0.06, 0.18, 0.24];
  for (const dz of hoverOffsets) {
    const prePos = [
      targetPos[0],
      targetPos[1],
      Math.min(workspace.zMax - 0.08, targetPos[2] + dz),
    ];
    for (const tSol of targetSols) {
      const preSols = findValidIKSolutions(tools, { position: prePos, yaw }, tSol.joints, 0);
      for (const pSol of preSols) {
        if (isSegmentFree(tools, pSol.joints, tSol.joints, 0)) {
          return {
            prePos,
            preJoints: pSol.joints,
            targetJoints: tSol.joints,
            allTargetJoints: targetSols.map((s) => s.joints),
          };
        }
      }
    }
  }

  return {
    prePos: targetPos,
    preJoints: targetSols[0].joints,
    targetJoints: targetSols[0].joints,
    allTargetJoints: targetSols.map((s) => s.joints),
  };
}

/**
 * Generate deterministic collision-free roadmap configurations across reachable workspace
 * and obstacle bypass corridors.
 */
function generateRoadmapNodes(tools, qStart, qGoal, env, yawHint, safetyMargin) {
  const nodes = [qStart, qGoal];
  const workspace = env.workspace;
  const pStart = tools.computeFK(qStart).data.tcp.position;
  const pGoal = tools.computeFK(qGoal).data.tcp.position;
  const midSeed = qStart.map((v, i) => 0.5 * (v + qGoal[i]));

  const candidatePositions = [];
  const pushPos = (pos) => {
    if (inWorkspace(pos, workspace, 0.035)) {
      candidatePositions.push(pos);
    }
  };

  // 1. Mid-corridor and overhead points between start and goal
  const midX = 0.5 * (pStart[0] + pGoal[0]);
  const midY = 0.5 * (pStart[1] + pGoal[1]);
  for (const z of [0.24, 0.34, 0.42, 0.50, 0.60, 0.72, 0.84]) {
    pushPos([midX, midY, z]);
    pushPos([midX - 0.10, midY, z]);
    pushPos([midX + 0.10, midY, z]);
    pushPos([midX + 0.16, midY, z]);
    pushPos([pStart[0], pStart[1], z]);
    pushPos([pGoal[0], pGoal[1], z]);
  }

  // 2. Obstacle-aware bypass waypoints around every obstacle in the environment
  for (const obs of env.obstacles || []) {
    const [ox, oy, oz] = obs.position;
    let rx, ry, zTop, zBot;
    if (obs.type === 'cylinder') {
      rx = obs.radius;
      ry = obs.radius;
      zTop = oz + obs.height * 0.5;
      zBot = oz - obs.height * 0.5;
    } else {
      const size = obs.size || [0.1, 0.1, 0.1];
      const halfDiag = 0.5 * Math.hypot(size[0], size[1]);
      rx = obs.yaw ? halfDiag : size[0] * 0.5;
      ry = obs.yaw ? halfDiag : size[1] * 0.5;
      zTop = oz + size[2] * 0.5;
      zBot = oz - size[2] * 0.5;
    }

    for (const pad of [0.11, 0.20]) {
      for (const z of [0.22, 0.34, 0.46, 0.62]) {
        pushPos([ox - rx - pad, oy, z]);
        pushPos([ox + rx + pad, oy, z]);
        pushPos([ox, oy - ry - pad, z]);
        pushPos([ox, oy + ry + pad, z]);
      }
    }
    for (const zClear of [zTop + 0.09, zTop + 0.16]) {
      pushPos([ox, oy, zClear]);
    }
    if (zBot > 0.30) {
      pushPos([ox, oy, zBot - 0.14]);
    }
  }

  // 3. Polar arc sweeps between start and goal angles across multiple radii & heights
  const thetaA = Math.atan2(pStart[1], pStart[0]);
  const thetaB = Math.atan2(pGoal[1], pGoal[0]);
  let dTheta = thetaB - thetaA;
  while (dTheta > Math.PI) dTheta -= 2 * Math.PI;
  while (dTheta < -Math.PI) dTheta += 2 * Math.PI;

  const arcAngles = [];
  for (const frac of [0.2, 0.4, 0.5, 0.6, 0.8]) {
    arcAngles.push(thetaA + dTheta * frac);
  }
  for (const ang of [0, Math.PI * 0.25, -Math.PI * 0.25, Math.PI * 0.5, -Math.PI * 0.5]) {
    arcAngles.push(ang);
  }

  const radii = [0.24, 0.34, 0.44, 0.54, 0.64];
  const heights = [0.22, 0.36, 0.50, 0.68];
  for (const r of radii) {
    for (const ang of arcAngles) {
      const x = r * Math.cos(ang);
      const y = r * Math.sin(ang);
      for (const z of heights) {
        pushPos([x, y, z]);
      }
    }
  }

  const addUniqueNode = (joints) => {
    for (const existing of nodes) {
      if (maxJointDiff(existing, joints) < 0.08) return;
    }
    nodes.push(joints);
  };

  for (const pos of candidatePositions) {
    if (nodes.length >= 165) break;
    const sols = findValidIKSolutions(tools, { position: pos, yaw: yawHint }, midSeed, safetyMargin);
    for (let k = 0; k < Math.min(2, sols.length); k++) {
      addUniqueNode(sols[k].joints);
    }
  }

  // 4. Pure joint-space tucked/raised sweep waypoints keeping gripper roughly downward
  const q1Mid = 0.5 * (qStart[0] + qGoal[0]);
  const q1Candidates = [qStart[0], q1Mid, qGoal[0], 0];
  const elbowPresets = [
    [-0.5, 0.4],
    [-0.8, 0.6],
    [-0.2, -0.3],
    [0.0, 0.0],
    [0.3, -0.8],
  ];
  for (const q1 of q1Candidates) {
    for (const [q2, q3] of elbowPresets) {
      const q5 = Math.max(-2.0, Math.min(2.0, Math.PI / 2 - (q2 + q3)));
      const qCand = [q1, q2, q3, 0, q5, 0];
      if (isConfigFree(tools, qCand, safetyMargin)) {
        addUniqueNode(qCand);
      }
    }
  }

  return nodes;
}

/**
 * Lazy A* search over roadmap nodes: validates swept collisions only when expanding edges.
 */
function lazyAStarSearch(tools, nodes, safetyMargin) {
  const n = nodes.length;
  const hopPenalty = 0.25; // accounts for 0.15s per-command overhead

  const neighbors = new Array(n);
  for (let i = 0; i < n; i++) {
    const kLimit = i <= 1 ? Math.min(n - 1, 50) : Math.min(n - 1, 28);
    const list = [];
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      list.push({ idx: j, d: jointDistance(nodes[i], nodes[j]) });
    }
    list.sort((a, b) => a.d - b.d);
    const picked = list.slice(0, kLimit);
    if (i !== 1 && !picked.some((item) => item.idx === 1)) {
      picked.push({ idx: 1, d: jointDistance(nodes[i], nodes[1]) });
    }
    neighbors[i] = picked;
  }

  const h = nodes.map((q) => jointDistance(q, nodes[1]));
  const closed = new Uint8Array(n);
  const parent = new Int32Array(n).fill(-1);
  const edgeCache = new Map();

  const queue = [{ f: h[0], g: 0, from: -1, to: 0 }];

  while (queue.length > 0) {
    let bestIdx = 0;
    for (let i = 1; i < queue.length; i++) {
      if (queue[i].f < queue[bestIdx].f) bestIdx = i;
    }
    const cur = queue[bestIdx];
    queue[bestIdx] = queue[queue.length - 1];
    queue.pop();

    if (closed[cur.to]) continue;

    if (cur.from !== -1) {
      const key = cur.from < cur.to ? `${cur.from},${cur.to}` : `${cur.to},${cur.from}`;
      let free = edgeCache.get(key);
      if (free === undefined) {
        free = isSegmentFree(tools, nodes[cur.from], nodes[cur.to], safetyMargin);
        edgeCache.set(key, free);
      }
      if (!free) continue;
    }

    closed[cur.to] = 1;
    parent[cur.to] = cur.from;

    if (cur.to === 1) {
      const path = [];
      let trace = 1;
      while (trace !== -1) {
        path.push(nodes[trace]);
        trace = parent[trace];
      }
      path.reverse();
      return path;
    }

    for (const nb of neighbors[cur.to]) {
      if (closed[nb.idx]) continue;
      const ng = cur.g + nb.d + hopPenalty;
      queue.push({ f: ng + h[nb.idx], g: ng, from: cur.to, to: nb.idx });
    }
  }

  return null;
}

/**
 * Deterministic RRT-Connect fallback in joint space for heavily cluttered environments.
 */
function rrtConnectFallback(tools, qStart, qGoal, spec, safetyMargin) {
  const rng = createDeterministicRng(424242);
  const treeA = [{ q: qStart, parent: -1 }];
  const treeB = [{ q: qGoal, parent: -1 }];
  const stepSize = 0.28;

  const nearestIdx = (tree, qTarget) => {
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < tree.length; i++) {
      const d = jointDistance(tree[i].q, qTarget);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    return best;
  };

  const steer = (qFrom, qTo) => {
    const d = jointDistance(qFrom, qTo);
    if (d <= stepSize) return qTo;
    const alpha = stepSize / d;
    return qFrom.map((v, i) => v + (qTo[i] - v) * alpha);
  };

  const sampleJoints = () => spec.joints.map((j) => j.min + rng() * (j.max - j.min));

  const extractTreePath = (tree, idx) => {
    const res = [];
    let cur = idx;
    while (cur !== -1) {
      res.push(tree[cur].q);
      cur = tree[cur].parent;
    }
    res.reverse();
    return res;
  };

  for (let iter = 0; iter < 300; iter++) {
    const qRand = iter % 5 === 0 ? treeB[Math.floor(rng() * treeB.length)].q : sampleJoints();
    const nearA = nearestIdx(treeA, qRand);
    const qNewA = steer(treeA[nearA].q, qRand);

    if (isSegmentFree(tools, treeA[nearA].q, qNewA, safetyMargin)) {
      const newAIdx = treeA.length;
      treeA.push({ q: qNewA, parent: nearA });

      let nearB = nearestIdx(treeB, qNewA);
      while (true) {
        const qCurB = treeB[nearB].q;
        if (isSegmentFree(tools, qCurB, qNewA, safetyMargin)) {
          const pathA = extractTreePath(treeA, newAIdx);
          const pathB = extractTreePath(treeB, nearB).reverse();
          const combined = [...pathA, ...pathB];
          if (maxJointDiff(combined[0], qStart) > 1e-4) combined.reverse();
          return combined;
        }
        const qNextB = steer(qCurB, qNewA);
        if (maxJointDiff(qNextB, qCurB) < 1e-4) break;
        if (!isSegmentFree(tools, qCurB, qNextB, safetyMargin)) break;
        const nextBIdx = treeB.length;
        treeB.push({ q: qNextB, parent: nearB });
        nearB = nextBIdx;
      }
    }

    if (treeA.length > treeB.length) {
      const tmp = treeA.splice(0, treeA.length);
      treeA.push(...treeB);
      treeB.splice(0, treeB.length, ...tmp);
    }
  }

  return null;
}

/**
 * Remove redundant waypoints via discrete shortcutting, then apply elastic
 * joint-space pulling to tighten interior waypoints around obstacles.
 */
function smoothJointPath(tools, path, safetyMargin) {
  if (!path || path.length <= 2) return path;

  const shortcutPass = (pts) => {
    let current = [...pts];
    let changed = true;
    while (changed) {
      changed = false;
      const next = [current[0]];
      let i = 0;
      while (i < current.length - 1) {
        let jumped = false;
        for (let j = current.length - 1; j > i + 1; j--) {
          if (isSegmentFree(tools, current[i], current[j], safetyMargin)) {
            next.push(current[j]);
            i = j;
            jumped = true;
            changed = true;
            break;
          }
        }
        if (!jumped) {
          next.push(current[i + 1]);
          i++;
        }
      }
      current = next;
    }
    return current;
  };

  let current = shortcutPass(path);

  // Elastic midpoint pulling: pull each interior waypoint toward chord midpoint
  for (let pass = 0; pass < 3 && current.length > 2; pass++) {
    for (let i = 1; i < current.length - 1; i++) {
      const qPrev = current[i - 1];
      const qCur = current[i];
      const qNext = current[i + 1];
      const target = qPrev.map((v, k) => 0.5 * (v + qNext[k]));
      for (const alpha of [1.0, 0.75, 0.5, 0.25]) {
        const cand = qCur.map((v, k) => v + alpha * (target[k] - v));
        if (
          isSegmentFree(tools, qPrev, cand, safetyMargin) &&
          isSegmentFree(tools, cand, qNext, safetyMargin)
        ) {
          current[i] = cand;
          break;
        }
      }
    }
    current = shortcutPass(current);
  }

  return current;
}

/**
 * Plan a swept-collision-free joint-space path from qStart to qGoal.
 */
function planJointPath(tools, qStart, qGoal, env, yawHint = 0) {
  if (maxJointDiff(qStart, qGoal) < 1e-5) {
    return [qStart];
  }
  if (isSegmentFree(tools, qStart, qGoal, 0)) {
    return [qStart, qGoal];
  }

  const spec = tools.getRobotSpec();
  for (const margin of [0.004, 0]) {
    const nodes = generateRoadmapNodes(tools, qStart, qGoal, env, yawHint, margin);
    let path = lazyAStarSearch(tools, nodes, margin);
    if (!path) {
      path = rrtConnectFallback(tools, qStart, qGoal, spec, margin);
    }
    if (path) {
      return smoothJointPath(tools, path, margin);
    }
  }

  throw new Error('Planner could not find a collision-free joint path.');
}

/**
 * Execute a planned joint path via moveJoints.
 */
function executeJointPath(tools, path, speedScale = 1.0) {
  for (let i = 1; i < path.length; i++) {
    const res = tools.moveJoints(path[i], { speedScale });
    if (!res.ok) {
      throw new Error(`moveJoints failed at segment ${i}/${path.length - 1}: ${res.code} — ${res.message}`);
    }
  }
}

export async function runMission(tools, context = {}) {
  const env = tools.scanEnvironment().data;
  const targetId = env.destination?.targetObjectId || env.objects?.[0]?.id || 'EM-01';
  const objRes = tools.getObjectPose(targetId);
  if (!objRes.ok) {
    throw new Error(`Target object "${targetId}" not found: ${objRes.message}`);
  }

  let measuredObj = objRes.data;
  let pickYaw = measuredObj.yaw || 0;
  const workspace = env.workspace;

  // 1. Plan & execute approach + descent to object
  const initJoints = tools.getJointPositions().data;
  const pickPlan = findApproachAndTarget(tools, measuredObj.position, pickYaw, initJoints, workspace);
  const toPreGraspPath = planJointPath(tools, initJoints, pickPlan.preJoints, env, pickYaw);
  const fullPickPath = [...toPreGraspPath, pickPlan.targetJoints];

  tools.setPlannedPath(fullPickPath.map((q) => tools.computeFK(q).data.tcp.position));

  executeJointPath(tools, toPreGraspPath, 1.0);
  executeJointPath(tools, [pickPlan.preJoints, pickPlan.targetJoints], 1.0);

  // 2. Grasp with fault recovery (GRIPPER_SLIP_FAULT / OBJECT_NOT_IN_RANGE)
  let grasped = false;
  let graspAttempts = 0;
  const maxGraspAttempts = 5;

  while (!grasped && graspAttempts < maxGraspAttempts) {
    graspAttempts++;
    const closeRes = tools.closeGripper();
    if (closeRes.ok) {
      const grip = tools.inspectGripper().data;
      if (grip.holdingObjectId === targetId) {
        grasped = true;
        break;
      }
    }

    tools.inspectGripper();
    tools.openGripper();

    const refreshed = tools.getObjectPose(targetId);
    if (refreshed.ok) {
      const curTcp = tools.getEndEffectorPose().data.position;
      if (vecDist(curTcp, refreshed.data.position) > 0.002) {
        measuredObj = refreshed.data;
        pickYaw = measuredObj.yaw || 0;
        const curJoints = tools.getJointPositions().data;
        const reTarget = findValidIKSolutions(
          tools,
          { position: measuredObj.position, yaw: pickYaw },
          curJoints,
          0
        );
        if (reTarget.length > 0 && isSegmentFree(tools, curJoints, reTarget[0].joints, 0)) {
          executeJointPath(tools, [curJoints, reTarget[0].joints], 1.0);
        }
      }
    }
  }

  if (!grasped) {
    throw new Error(`Failed to grasp "${targetId}" after ${maxGraspAttempts} attempts.`);
  }

  // 3. Compensate for any grasp offset (when held object pose has zero sensor uncertainty)
  const dest = env.destination;
  const heldObjRes = tools.getObjectPose(targetId);
  const tcpAfterGrasp = tools.getEndEffectorPose().data;
  const objSize = heldObjRes.ok ? heldObjRes.data.size : measuredObj.size;
  const restingCenterZ = dest.surfaceZ != null
    ? dest.surfaceZ + objSize[2] * 0.5
    : dest.position[2];

  const targetObjCenter = [dest.position[0], dest.position[1], restingCenterZ + 0.004];

  let placeYaw = pickYaw;
  let deltaYaw = 0;
  if (dest.yawTolerance != null && heldObjRes.ok) {
    const desiredObjYaw = dest.yaw || 0;
    deltaYaw = desiredObjYaw - (heldObjRes.data.yaw || 0);
    placeYaw = pickYaw + deltaYaw;
  }

  let placeTcpPos = targetObjCenter;
  if (heldObjRes.ok && heldObjRes.data.held && !heldObjRes.data.uncertainty?.enabled) {
    const dx = heldObjRes.data.position[0] - tcpAfterGrasp.position[0];
    const dy = heldObjRes.data.position[1] - tcpAfterGrasp.position[1];
    const dz = heldObjRes.data.position[2] - tcpAfterGrasp.position[2];
    const c = Math.cos(deltaYaw);
    const s = Math.sin(deltaYaw);
    const offX = c * dx - s * dy;
    const offY = s * dx + c * dy;
    placeTcpPos = [
      targetObjCenter[0] - offX,
      targetObjCenter[1] - offY,
      targetObjCenter[2] - dz,
    ];
  }

  // 4. Lift cleanly from source station (collision checked WITH held object OBB)
  const graspJoints = tools.getJointPositions().data;
  const graspTcp = tools.getEndEffectorPose().data.position;
  let liftJoints = null;
  for (const dz of [0.09, 0.14, 0.06, 0.18, 0.24]) {
    const liftPos = clampToWorkspace([graspTcp[0], graspTcp[1], graspTcp[2] + dz], workspace, 0.04);
    const sols = findValidIKSolutions(tools, { position: liftPos, yaw: pickYaw }, graspJoints, 0);
    for (const s of sols) {
      if (isSegmentFree(tools, graspJoints, s.joints, 0)) {
        liftJoints = s.joints;
        break;
      }
    }
    if (liftJoints) break;
  }

  const placePlan = findApproachAndTarget(
    tools,
    placeTcpPos,
    placeYaw,
    liftJoints || graspJoints,
    workspace
  );

  // Plan carry path from lift (or grasp) to pre-place, checking held-object swept collisions
  const carryStartJoints = liftJoints || graspJoints;
  const carryPath = planJointPath(tools, carryStartJoints, placePlan.preJoints, env, placeYaw);
  const fullCarryPath = [
    ...(liftJoints ? [graspJoints, ...carryPath] : carryPath),
    placePlan.targetJoints,
  ];
  tools.setPlannedPath(fullCarryPath.map((q) => tools.computeFK(q).data.tcp.position));

  if (liftJoints) {
    executeJointPath(tools, [graspJoints, liftJoints], 1.0);
  }
  executeJointPath(tools, carryPath, 1.0);
  executeJointPath(tools, [placePlan.preJoints, placePlan.targetJoints], 1.0);

  // 5. Open gripper cleanly at destination (no redundant post-release retract)
  const openRes = tools.openGripper();
  if (!openRes.ok) {
    throw new Error(`openGripper failed: ${openRes.code} — ${openRes.message}`);
  }

  return {
    controller: 'atlas-level2-optimized',
    scenarioId: env.scenarioId,
    seed: context.seed ?? env.seed,
    graspAttempts,
    missionStatus: tools.getMissionStatus().data,
  };
}

export default runMission;
