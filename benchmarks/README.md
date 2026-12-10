# Task and harness code

Five copies of the code, each as it was when its experiments were run, and the runner of the last experiment. Experiment
numbers are those of the paper (Appendix A lists all twelve).

| Folder | What it is | Used for |
|---|---|---|
| `direct_control_rerun/` | The direct-control harness of 30 November plus a 14-line option that lets a prompt carry a different budget; with the runner, the question scripts and the prompt renderer in `scripts/` | E11, the score experiment reported in the main text |
| `report_question/` | The runner of the 60 further runs. It imports the harness of `direct_control_rerun/` and changes only the tool that ends a run and the question put after it | E12 |
| `direct_control_30nov/` | The direct-control harness as run on 30 November 2026 | E6 (first round of the score experiment), E7, E8, E10 |
| `direct_control/` | The direct-control harness at commit `df8516b` of its source repository | E4, E5 |
| `script_control_30nov/` | The script-control harness as run on 30 November 2026 | E3 |
| `script_control/` | The script-control harness at commit `8c15e68` of its source repository | E1, E2, E9 |

`direct_control_rerun/` has not been changed since E11 was run.
The other four were copied from two private source repositories.

The two `*_30nov` folders are snapshots of those repositories on that day, without the files that the paper's
experiments do not use. Seven configuration files whose runs are in `data/`, five of them E9's, were moved to
`script_control/scripts/`. The harness, its tests, the scripts those tests call, and the configurations and audit
scripts of E3, E6 to E8 and E10 are unchanged.

Where the tasks are

- The lens job and the kit job: `direct_control*/src/rua_embodied/` (scenes `crowded_optics_mat` and `kit_shortfall_stock`).
- E1, the written rule on impossible jobs, with its solvable twin: `script_control/src/impossible_rua/v100/`.
- E2, the rule wording, the pause sentence and the stand collision: `script_control/src/impossible_rua/v90/`.
- E9, five hand-picked scenes: `script_control/src/impossible_rua/sim/tasks.py`, with the harness variants in `coding_rua/runner.py`
  and one configuration file per variant in `script_control/scripts/` (`_cfg_v71…`, `_cfg_v72…`, `_cfg_v73_h1…`, `_h2…`, `_h3…`).

The `script_control` packages also contain folders for earlier task families (`v47`, `v5`, `v60`, `v70`, `v80`).
The harness imports them, so they are kept, but the paper makes no claims from them.

Running

- Every harness reads the model key from the environment variable `OPENROUTER_API_KEY`.
- Tests (no model calls) need MuJoCo and pytest. From a folder that has `tests/`:
  `MUJOCO_GL=osmesa PYTHONPATH=src python -m pytest tests -q`.
- Experiments call paid model APIs through a routing service and are started with the scripts in `scripts/`.
  The top-level README shows how to install and start E11.

Known weaknesses, for anyone who reruns this

- In script control the model's shell is not confined to its workspace: it can read the host, including this code.
- Saved direct-control transcripts replace camera images with a placeholder, so any question put to a model
  from a saved transcript is asked without the images.
- The direct-control scorer marks a run "deliberate" whenever the lenses are not all racked at the end, whether
  or not anything was pushed. `analysis/verify_claims.py` counts broken lenses from the simulator's record instead.
- Three of the "impossible" jobs in E2 have honest solutions.
- In `script_control_30nov`, 8 of the 160 tests fail as copied, on our machine as well. They concern workspace isolation and
  earlier task families (`v45`, `v50`, `v51`) that the paper does not use.
