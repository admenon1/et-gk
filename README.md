# ET-GK

ET-GK is a simulation for comparing safety controllers on a disturbed unicycle moving through circular obstacles. A pure-pursuit controller drives toward the goal, while a nonlinear MPC controller provides a safe backup.

The repository includes three controller modes:

- `et_gk` — event-triggered gatekeeper; runs the full safety search only when needed.
- `tt_gk` — time-triggered gatekeeper; runs the safety search at every control step.
- `backup` — uses the backup MPC controller at every step.

## Setup

Python 3.10 or newer is recommended. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`. Install [FFmpeg](https://ffmpeg.org/) if you want the simulation to produce an MP4.

## Run a simulation

```bash
python main_sim.py --algo et_gk
python main_sim.py --algo tt_gk
python main_sim.py --algo backup
```

`et_gk` is used when `--algo` is omitted. The simulation stops when the robot reaches the goal, collides, or reaches the 50-second limit. It shows the trajectory, saves frames and plots under `figures/`, and prints timing and safety statistics at the end.

The default start, goal, obstacles, disturbance, and controller parameters are set near the top of `main_sim.py`.

## Run the benchmark

Use the benchmark to compare ET-GK and TT-GK across randomized environments:

```bash
python scripts/benchmark.py --n_trials 10 --n_obs 3 --seed 42
```

Add `--no_plot` to print the summary without saving a figure for each trial.

## Fit the disturbance bound

Run the offline fit to estimate the empirical disturbance-bound coefficient:

```bash
python scripts/fit_rho.py
```

Copy the printed `b_emp` value into the configuration near the top of `main_sim.py`. Add `--plot` to also save the fitted bound visualization as `rho_fit.png`.
