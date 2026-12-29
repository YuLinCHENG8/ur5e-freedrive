"""Run a headless, fixed-base UR5e gravity compensation comparison."""

import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np

from controller import GravityController


JOINTS = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
INITIAL_Q_RAD = np.deg2rad([0.0, -60.0, 75.0, -35.0, 45.0, 10.0])
DURATION_S = 2.0
TIMESTEP_S = 0.002
MODEL_PATH = Path(__file__).resolve().with_name("ur5e.xml")


def simulate(model, controller, enabled):
    """Sample joint state and the torque command at each simulation time."""
    data = mujoco.MjData(model)
    data.qpos[:] = INITIAL_Q_RAD
    mujoco.mj_forward(model, data)
    steps = round(DURATION_S / model.opt.timestep)
    time = np.empty(steps + 1)
    q = np.empty((steps + 1, model.nq))
    qd = np.empty((steps + 1, model.nv))
    tau = np.empty((steps + 1, model.nu))

    for index in range(steps + 1):
        if enabled:
            # With unit actuator gears, the generalized torque is the motor command.
            data.ctrl[:] = controller.gravity(data.qpos)
        time[index] = data.time
        q[index] = data.qpos
        qd[index] = data.qvel
        tau[index] = data.ctrl
        if index < steps:
            mujoco.mj_step(model, data)

    if not all(np.isfinite(array).all() for array in (time, q, qd, tau)):
        raise RuntimeError("The simulation produced a non-finite value.")
    if not np.isclose(time[-1], DURATION_S):
        raise RuntimeError("The simulation ended before it reached the requested time.")
    return time, q, qd, tau


def metrics(run):
    _, q, qd, tau = run
    drift_deg = np.rad2deg(q - q[0])
    return {
        "max_joint_drift_deg": float(np.max(np.abs(drift_deg))),
        "max_abs_drift_by_joint_deg": dict(zip(JOINTS, np.max(np.abs(drift_deg), axis=0).tolist())),
        "final_drift_by_joint_deg": dict(zip(JOINTS, drift_deg[-1].tolist())),
        "peak_joint_speed_deg_s": float(np.max(np.abs(np.rad2deg(qd)))),
        "initial_command_by_joint_nm": dict(zip(JOINTS, tau[0].tolist())),
    }


def save_trace(path, runs):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        fields = ["mode", "time_s"]
        for quantity in ("q_rad", "qd_rad_s", "torque_nm"):
            fields.extend(f"{joint}_{quantity}" for joint in JOINTS)
        writer.writerow(fields)
        for mode, (time, q, qd, tau) in runs.items():
            for index, stamp in enumerate(time):
                writer.writerow([mode, stamp, *q[index], *qd[index], *tau[index]])


def save_plot(path, runs):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
    for axis, (mode, (time, q, _, _)) in zip(axes, runs.items()):
        drift_deg = np.rad2deg(q - q[0])
        for joint, displacement in zip(JOINTS, drift_deg.T):
            axis.plot(time, displacement, label=joint)
        axis.set_title(f"Gravity compensation {mode}")
        axis.set_ylabel("Joint drift (deg)")
        axis.grid(alpha=0.25)
        axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useOffset=False)
        if np.max(np.abs(drift_deg)) < 1e-6:
            axis.set_ylim(-1e-6, 1e-6)
    axes[0].legend(ncol=3, fontsize="small")
    axes[-1].set_xlabel("Simulation time (s)")
    figure.suptitle("UR5e joint drift from the same initial pose")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    count = len(JOINTS)
    if (model.nq, model.nv, model.nu) != (count, count, count):
        raise ValueError("Expected six hinge coordinates and six torque motors.")
    if not np.allclose(model.actuator_gear[:, 0], 1) or not np.array_equal(
        model.actuator_trnid[:, 0], np.arange(count)
    ):
        raise ValueError("Expected unit-gear torque motors in joint order.")
    model.opt.timestep = TIMESTEP_S
    controller = GravityController(model, {})
    runs = {
        "off": simulate(model, controller, enabled=False),
        "on": simulate(model, controller, enabled=True),
    }
    summary = {
        "model": MODEL_PATH.name,
        "mujoco_version": mujoco.__version__,
        "duration_s": DURATION_S,
        "timestep_s": model.opt.timestep,
        "initial_q_deg": dict(zip(JOINTS, np.rad2deg(INITIAL_Q_RAD).round(12).tolist())),
        "initial_qd_rad_s": [0.0] * count,
        "modes": {mode: metrics(run) for mode, run in runs.items()},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_text = json.dumps(summary, indent=2, allow_nan=False)
    (args.output_dir / "summary.json").write_text(summary_text + "\n", encoding="utf-8")
    save_trace(args.output_dir / "trace.csv", runs)
    save_plot(args.output_dir / "comparison.png", runs)
    print(summary_text)


if __name__ == "__main__":
    main()
