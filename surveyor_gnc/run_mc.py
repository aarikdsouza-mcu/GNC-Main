import os

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import contextlib
import io
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import mujoco
import numpy as np
import run_gnc

_MODEL = None
_DATA = None
_ORIG_MASS = None
_ORIG_INERTIA = None

TD_PATTERN = re.compile(
    r"TOUCHDOWN CONFIRMED at t=\s*([\d.]+)s \| True Pad Error=\s*([\d.]+)m \| "
    r"EKF Pos Err=\s*([\d.]+)m \| Gyro Bias Err=\s*([\d.]+)°/s \| Prop Left=\s*([\d.]+)kg"
)


def _init_worker() -> None:
    global _MODEL, _DATA, _ORIG_MASS, _ORIG_INERTIA
    _MODEL = mujoco.MjModel.from_xml_path("surveyor_halfscale.xml")
    run_gnc.build_mars_environment(_MODEL)
    _DATA = mujoco.MjData(_MODEL)
    _ORIG_MASS = _MODEL.body_mass.copy()
    _ORIG_INERTIA = _MODEL.body_inertia.copy()


def _run_single_trial(args: tuple[int, str]) -> dict:
    seed, weather_mode = args
    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    _MODEL.body_mass[:] = _ORIG_MASS
    _MODEL.body_inertia[:] = _ORIG_INERTIA

    # Randomize initial propellant load (±1.5 kg) per trial
    prop_id = _MODEL.body("propellant_load").id
    _MODEL.body_mass[prop_id] += rng.uniform(-1.5, 1.5)

    mujoco.mj_resetData(_MODEL, _DATA)
    mujoco.mj_forward(_MODEL, _DATA)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gnc = run_gnc.SurveyorGuidanceGNC(_MODEL, weather_mode=weather_mode, seed=seed, headless=True)
        if hasattr(gnc, "true_gyro_bias"):
            gnc.true_gyro_bias = np.radians(rng.normal(0.0, 0.45, size=3))

        step_count = 0
        while _DATA.time < 60.0:
            gnc.step(_MODEL, _DATA)
            mujoco.mj_step(_MODEL, _DATA)
            step_count += 1
            if step_count % 200 == 0 and "TOUCHDOWN CONFIRMED" in buf.getvalue():
                break

    log_text = buf.getvalue()
    m = TD_PATTERN.search(log_text)
    if m:
        return {
            "seed": seed,
            "success": True,
            "dx": float(_DATA.qpos[0] - run_gnc.SAFE_PAD_XY[0]),
            "dy": float(_DATA.qpos[1] - run_gnc.SAFE_PAD_XY[1]),
            "t_td": float(m.group(1)),
            "pad_err": float(m.group(2)),
            "ekf_err": float(m.group(3)),
            "bias_err": float(m.group(4)),
            "prop_left": float(m.group(5)),
            "retargeted": "HAZARD DETECTED" in log_text,
        }
    return {"seed": seed, "success": False}


def main() -> None:
    n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    weather_mode = sys.argv[2] if len(sys.argv) > 2 else "gusty"
    workers = min(os.cpu_count() or 4, 8)

    print(f"Launching {n_runs} randomized headless runs [{weather_mode.upper()}] across {workers} workers...")
    t0 = time.perf_counter()

    tasks = [(2000 + i, weather_mode) for i in range(n_runs)]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        results = list(pool.map(_run_single_trial, tasks))

    elapsed = time.perf_counter() - t0
    ok = [r for r in results if r["success"]]
    pad_errs = np.array([r["pad_err"] for r in ok])
    ekf_errs = np.array([r["ekf_err"] for r in ok])
    props = np.array([r["prop_left"] for r in ok])
    times = np.array([r["t_td"] for r in ok])
    retargets = sum(1 for r in ok if r["retargeted"])

    print(f"\n=== MONTE CARLO SUMMARY ({n_runs} RUNS in {elapsed:.2f}s | {n_runs / elapsed:.2f} runs/s) ===")
    print(f"Success Rate      : {len(ok)}/{n_runs} ({100.0 * len(ok) / n_runs:.1f}%)")
    if len(ok) > 0:
        cep50 = float(np.percentile(pad_errs, 50))
        cep95 = float(np.percentile(pad_errs, 95))
        print(f"Hazard Re-Targets : {retargets}/{len(ok)} ({100.0 * retargets / len(ok):.1f}%)")
        print(f"Touchdown CEP50   : {cep50:.3f} m")
        print(f"Touchdown CEP95   : {cep95:.3f} m (Max: {pad_errs.max():.3f} m)")
        print(f"Mean EKF Pos Err  : {ekf_errs.mean():.4f} m (Max: {ekf_errs.max():.4f} m)")
        print(f"Mean Prop Left    : {props.mean():.2f} kg (Min: {props.min():.2f} kg)")
        print(f"Mean Flight Time  : {times.mean():.2f} s")

        try:
            import matplotlib.pyplot as plt

            dxs = np.array([r["dx"] for r in ok])
            dys = np.array([r["dy"] for r in ok])
            fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

            ax = axes[0]
            ax.scatter(dxs, dys, s=22, alpha=0.75, color="#1f77b4", label="Touchdowns")
            for rad, lbl, ls in [(cep50, f"CEP50 ({cep50:.2f}m)", "--"), (cep95, f"CEP95 ({cep95:.2f}m)", "-"), (2.35, "Pad Edge (2.35m)", ":")]:
                circ = plt.Circle((0, 0), rad, fill=False, linestyle=ls, linewidth=1.4, label=lbl)
                ax.add_patch(circ)
            ax.set_aspect("equal")
            ax.set_xlim(-0.8, 0.8)
            ax.set_ylim(-0.8, 0.8)
            ax.set_xlabel("Cross-Range X Error (m)")
            ax.set_ylabel("Down-Range Y Error (m)")
            ax.set_title(f"Safe Pad Dispersion ({weather_mode.upper()})")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)

            axes[1].hist(pad_errs, bins=16, color="#2ca02c", edgecolor="black", alpha=0.8)
            axes[1].axvline(cep50, color="k", linestyle="--", label=f"CEP50 = {cep50:.3f} m")
            axes[1].axvline(cep95, color="r", linestyle="-", label=f"CEP95 = {cep95:.3f} m")
            axes[1].set_xlabel("Radial Pad Error (m)")
            axes[1].set_ylabel("Count")
            axes[1].set_title("Touchdown Miss Distance")
            axes[1].legend(fontsize=8)
            axes[1].grid(True, alpha=0.3)

            axes[2].hist(props, bins=16, color="#ff7f0e", edgecolor="black", alpha=0.8)
            axes[2].set_xlabel("Remaining Propellant (kg)")
            axes[2].set_ylabel("Count")
            axes[2].set_title("Propellant Reserve Margin")
            axes[2].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig("mc_dispersion.png", dpi=160)
            print("Saved dispersion plots to mc_dispersion.png")
        except ImportError:
            pass


if __name__ == "__main__":
    main()
