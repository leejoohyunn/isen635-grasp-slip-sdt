"""Scripted grasp-and-lift in robosuite Lift with a controllable mid-lift grip loosening.

One rollout renders every camera condition from the *same* physics, so the
conditions show identical events and differ only in the view.

Slip mechanism
--------------
The Panda fingers are stiff position servos (kp=1000 N/m, 20 N limit) and the
pad friction is high (mu=2), so a 76 g cube is held by ~0.2 N of squeeze: any
finger target inside the cube holds it firmly. To loosen, we set the finger
target ``open_mm`` beyond the *measured* contact width for ``loosen_ms``
milliseconds and then re-close. While loose, the cube free-falls relative to the
gripper, so slip size grows roughly as 1/2*g*t^2 (10 ms ~ 0.5 mm, 30 ms ~ 4 mm,
50 ms ~ 12 mm). A sub-millimetre target change does not visibly open the
fingers, so the loosening itself is not a giveaway cue.

Control runs at 100 Hz (10 ms resolution for loosening); frames are rendered
every ``CONTROL_HZ / FPS`` steps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import robosuite as suite
from robosuite.utils import camera_utils as CU

CAMERAS = {
    "default": "agentview",
    "wrist": "robot0_eye_in_hand",
}
CONTROL_HZ = 100
FPS = 20
STEPS_PER_FRAME = CONTROL_HZ // FPS
DT = 1.0 / CONTROL_HZ

FINGER_RANGE = 0.02  # finger target q = FINGER_RANGE * (1 - g); g = 1 closed, -1 open


@dataclass
class TrialParams:
    seed: int
    loosen_ms: int = 0             # duration of grip loosening (0 = no loosening)
    open_mm: float = 0.5           # finger target during loosening, mm beyond first-touch opening
    loosen_onset_s: float = 0.6    # seconds after lift start at which loosening begins
    lift_height: float = 0.15      # metres
    lift_s: float = 2.0            # lift duration
    hold_s: float = 0.8            # hold at the top after lifting
    max_yaw: float = 0.25          # cube yaw range (rad) at placement


@dataclass
class TrialResult:
    params: TrialParams
    success_grasp: bool
    slip_mm: float                 # max displacement of cube relative to gripper after grasp (mm)
    slip_end_mm: float             # displacement at the end of the clip (mm)
    dropped: bool                  # cube left the gripper entirely
    q_contact_mm: float            # finger opening at grasp (per finger)
    n_frames: int
    lift_start_frame: int
    frames: dict = field(default_factory=dict, repr=False)      # cam -> (N,H,W,3) uint8
    contacts: list = field(default_factory=list, repr=False)    # per-frame list of world contact points
    anchors: list = field(default_factory=list, repr=False)     # per-frame cube-anchored grasp points (world)
    rel_disp: list = field(default_factory=list, repr=False)    # per-frame displacement (mm), for QA
    world_to_px: np.ndarray | None = field(default=None, repr=False)

    def summary(self) -> dict:
        d = asdict(self.params)
        d.update(
            success_grasp=self.success_grasp,
            slip_mm=round(self.slip_mm, 3),
            slip_end_mm=round(self.slip_end_mm, 3),
            dropped=self.dropped,
            q_contact_mm=round(self.q_contact_mm, 3),
            n_frames=self.n_frames,
            lift_start_frame=self.lift_start_frame,
        )
        return d


def make_env(cube_size=None, seed: int = 0):
    """Build the Lift env.

    robosuite's Lift draws the cube half-size uniformly from [0.020, 0.022] m when the
    model is built, using the env's RNG. Without a fixed size every new env gets a
    different cube, so rollouts are only reproducible within one env instance. Pass
    ``cube_size`` (3 half-sizes in m, e.g. the value stored in stimuli/plan.json) to
    build the exact cube; otherwise the size is drawn from ``seed`` (deterministic).
    """
    from robosuite.environments.manipulation import lift as lift_mod

    orig_box = lift_mod.BoxObject
    if cube_size is not None:
        def fixed_box(*args, **kwargs):
            kwargs["size_min"] = kwargs["size_max"] = [float(v) for v in cube_size]
            return orig_box(*args, **kwargs)
        lift_mod.BoxObject = fixed_box
    try:
        env = suite.make(
            "Lift",
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=False,
            control_freq=CONTROL_HZ,
            horizon=100000,
            ignore_done=True,
            hard_reset=False,  # keep the same placement_initializer so we can seed it
            seed=seed,
        )
    finally:
        lift_mod.BoxObject = orig_box
    gripper = env.robots[0].gripper["right"]
    # direct position target instead of the stock incremental +-0.2 per step
    gripper.format_action = lambda a: np.array([-1.0, 1.0]) * float(np.clip(a[0], -1, 1))
    return env


def cube_half_size(env) -> list[float]:
    """Half-sizes (m) of the cube actually built in this env."""
    gid = env.sim.model.geom_name2id(env.cube.contact_geoms[0])
    return [float(v) for v in env.sim.model.geom_size[gid]]


class _Runner:
    def __init__(self, env, img_size, render):
        self.env, self.img_size, self.render = env, img_size, render
        self.frames = {k: [] for k in CAMERAS}
        self.contacts, self.anchors, self.rel_disp = [], [], []
        self.recording = False
        self.step_count = 0
        m = env.sim.model
        self.cube_bid = m.body_name2id(env.cube.root_body)
        self.cube_geom_ids = {m.geom_name2id(g) for g in env.cube.contact_geoms}
        fg = env.robots[0].gripper["right"].important_geoms
        self.finger_geom_ids = {
            m.geom_name2id(g) for k in ("left_finger", "right_finger") for g in fg[k]
        }
        self.eef_sid = env.robots[0].eef_site_id["right"]
        self.grip_qidx = env.robots[0]._ref_gripper_joint_pos_indexes["right"]
        self.anchor_local = None
        self.rel0 = None

    # --- state helpers -------------------------------------------------
    def eef(self):
        return np.array(self.env.sim.data.site_xpos[self.eef_sid])

    def eef_mat(self):
        return np.array(self.env.sim.data.site_xmat[self.eef_sid]).reshape(3, 3)

    def cube_pos(self):
        return np.array(self.env.sim.data.body_xpos[self.cube_bid])

    def cube_mat(self):
        return np.array(self.env.sim.data.body_xmat[self.cube_bid]).reshape(3, 3)

    def cube_in_eef(self):
        return self.eef_mat().T @ (self.cube_pos() - self.eef())

    def finger_q(self):
        return float(np.mean(np.abs(self.env.sim.data.qpos[self.grip_qidx])))

    def finger_cube_contacts(self):
        d = self.env.sim.data
        pts = []
        for i in range(d.ncon):
            c = d.contact[i]
            pair = {c.geom1, c.geom2}
            if pair & self.cube_geom_ids and pair & self.finger_geom_ids:
                pts.append(np.array(c.pos))
        return pts

    # --- stepping ------------------------------------------------------
    def step(self, target, g):
        delta = np.clip((target - self.eef()) / 0.05 * 0.5, -1, 1)
        self.env.step(np.concatenate([delta, np.zeros(3), [g]]))
        self.step_count += 1
        if self.recording and self.step_count % STEPS_PER_FRAME == 0:
            self._record()

    def _record(self):
        if self.render:
            for k, cam in CAMERAS.items():
                img = self.env.sim.render(camera_name=cam, width=self.img_size, height=self.img_size)
                self.frames[k].append(img[::-1].copy())  # MuJoCo renders bottom-up
        self.contacts.append(self.finger_cube_contacts())
        if self.anchor_local is not None:
            R, p = self.cube_mat(), self.cube_pos()
            self.anchors.append([R @ a + p for a in self.anchor_local])
            self.rel_disp.append(1000 * np.linalg.norm(self.cube_in_eef() - self.rel0))
        else:
            self.anchors.append([])
            self.rel_disp.append(0.0)

    def goto(self, target, g, max_s, tol=0.005):
        for _ in range(int(max_s * CONTROL_HZ)):
            self.step(target, g)
            if np.linalg.norm(target - self.eef()) < tol:
                break

    def wait(self, target, g, seconds):
        for _ in range(int(round(seconds * CONTROL_HZ))):
            self.step(target, g)


def run_trial(env, p: TrialParams, img_size: int = 480, render: bool = True,
              pre_roll_s: float = 0.4) -> TrialResult:
    np.random.seed(p.seed)
    # robosuite draws robot init noise and object placement from env.rng
    rng = np.random.default_rng(p.seed)
    env.rng = rng
    sampler = env.placement_initializer
    sampler.rng = rng
    sampler.rotation = (-p.max_yaw, p.max_yaw)
    env.reset()

    r = _Runner(env, img_size, render)

    # approach (not recorded)
    r.goto(r.cube_pos() + [0, 0, 0.10], -1.0, 1.5)
    r.goto(r.cube_pos() + [0, 0, 0.005], -1.0, 1.5, tol=0.003)
    hold = r.eef().copy()
    r.wait(hold, -1.0, 0.2)

    # recorded clip: short pre-roll, close, lift (with optional loosening), hold
    r.recording = True
    r.wait(hold, -1.0, pre_roll_s)
    close_steps = int(0.3 * CONTROL_HZ)
    q_contact = None  # finger opening at first touch (contacts are soft: fingers sink ~2 mm under squeeze)
    for i in range(close_steps):
        r.step(hold, -1.0 + 2.0 * (i + 1) / close_steps)
        if q_contact is None and len(r.finger_cube_contacts()) >= 2:
            q_contact = r.finger_q()
    r.wait(hold, 1.0, 0.3)
    if q_contact is None:
        q_contact = r.finger_q()
    pts = r.finger_cube_contacts()
    success = len(pts) >= 2
    R, c = r.cube_mat(), r.cube_pos()
    r.anchor_local = [R.T @ (q - c) for q in pts] if pts else None
    r.rel0 = r.cube_in_eef()
    lift_start_frame = len(r.contacts)

    lift_n = int(p.lift_s * CONTROL_HZ)
    total_n = lift_n + int(p.hold_s * CONTROL_HZ)
    on = int(round(p.loosen_onset_s * CONTROL_HZ))
    off = on + int(round(p.loosen_ms / 1000 * CONTROL_HZ))
    g_loose = 1.0 - (q_contact + p.open_mm / 1000.0) / FINGER_RANGE
    max_slip = 0.0
    for i in range(total_n):
        # smooth (cosine) lift profile so the motion itself has no jerks
        s = 0.5 - 0.5 * np.cos(np.pi * min(1.0, (i + 1) / lift_n))
        target = hold + [0, 0, p.lift_height * s]
        r.step(target, g_loose if on <= i < off else 1.0)
        max_slip = max(max_slip, np.linalg.norm(r.cube_in_eef() - r.rel0))

    end_disp = np.linalg.norm(r.cube_in_eef() - r.rel0)
    world_to_px = CU.get_camera_transform_matrix(env.sim, CAMERAS["default"], img_size, img_size)
    return TrialResult(
        params=p,
        success_grasp=success,
        slip_mm=1000 * max_slip,
        slip_end_mm=1000 * end_disp,
        dropped=bool(end_disp > 0.03),
        q_contact_mm=1000 * q_contact,
        n_frames=len(r.contacts),
        lift_start_frame=lift_start_frame,
        frames={k: np.stack(v) for k, v in r.frames.items()} if render else {},
        contacts=r.contacts,
        anchors=r.anchors,
        rel_disp=r.rel_disp,
        world_to_px=world_to_px,
    )
