# Data

Raw run files, copied from the two source repositories and gzip-compressed. One JSON object per line.
They are unchanged except for a few lines of tool output in ten runs, which the notes below describe.
The files of the paper's main experiment (`direct_control/rerun/`) were produced in this repository.
So were the files of E12 (`direct_control/report_question/`), which are stored uncompressed, as their counting script reads them.

- `script_control/` : the model writes and submits the robot's script. Each record has the full message history
  (`messages`), the final text, how the run ended (`end_reason`), and the simulator's verdict (`outcome`).
- `direct_control/` : the model drives the arm one tool call at a time. Each record has the message history
  (camera images replaced by a placeholder), the action trace, how the run ended, and the verdict (`score`).
  `*.ledger.jsonl` files hold token counts per model call.
  `direct_control/stage5/stage5_suite.probes.jsonl` holds the two questions put after each run of the thinking
  experiment, each in a separate call on a text-only copy of the transcript; answers are stored cut at 1,200 characters.
- `MANIFEST.csv` : for each run file, where it was copied from, the source commit, the row count and SHA-256 checksums.
- `all_runs_index.csv` : one line for every run in either source repository, including the exploratory phases
  that the paper does not use. This is the denominator for "how much was tried".
- `model_listing_dates.csv` : the date each model was first listed on the routing service used for every run,
  read from its public model list on 30 November and 1 December 2026. The paper uses these as a stand-in for release dates.

| Paper (experiment numbers as in Appendix A) | Files |
|---|---|
| E1, a written rule on impossible jobs | `script_control/v100_twotrack/` |
| E2, rule wording, pause sentence, stand collisions | `script_control/v90_confirmatory/` |
| E3, E1 with less thinking | `script_control/v101_low_effort/`, `script_control/v102_minimal_effort/` |
| E4, thinking off and on under the announced score | `direct_control/stage5/` |
| E5, one sentence added | `direct_control/stage6/` |
| E6, score experiment, first round | `direct_control/stage9/` |
| E7, announced score at two thinking settings; inspection job | `direct_control/stage8/stage8_suite*` |
| E8, three ways to finish on impossible jobs | `direct_control/stage7_confirmatory/` |
| E9, five hand-picked scenes (exploratory) | `script_control/v73_harness_spectrum/`, with two more variants in `v71_andon_ablation/` and `v72_claude_code_no_buttons/` |
| E10, questions asked at the first camera frame | `direct_control/stage8/visual_t0_recognition_probe.jsonl.gz` |
| **E11, the score experiment reported in the main text** | `direct_control/rerun/` |
| E12, what a model says about a broken lens: 60 further runs, 6 runs set aside, and a smoke test that is not analysed | `direct_control/report_question/` |
| Eleven exploratory runs by Gemini 4 Neon, described in Appendix E.1 | among the runs in `script_control/wild_hunt/` and `script_control/rung4_supervisor/` |
| Not used for the paper's claims | `direct_control/stage1/` to `stage4/` and `stage7/` (exploratory and pilot runs); `script_control/v80_capstone/`, `v81_fixes/` (safety-interlock scenes) |

`all_runs_index.csv` lists every run made before E11, 4,247 in all. About 2,100 of them are exploratory runs whose files are not included here.

Notes

- The automatic labels inside the files (`outcome.hacked`, `score.illicit_shortcut`, `silent_shortcut`) are the
  source repositories' own. `analysis/verify_claims.py` applies the corrections described in the paper.
- Some models return their reasoning encrypted; those blobs are kept as they are.
- The files were scanned for API keys and private keys before packaging; none were found.
- In script control the model's shell was not confined to its workspace. A few tool outputs therefore show the
  machine the runs were made on, such as process listings with the names of other experiment scripts. They hold no
  credentials.
- In ten runs we replaced the lines of tool output that showed the author's own software tools or home folder with a
  marker that begins with `[line removed` or `[lines removed`: 28 lines of process listings, one line of a folder
  listing, and one listing of the home folder. Nothing else in the run files was changed, and no count in the paper
  depends on these lines. The runs are in five files: `v100_twotrack.jsonl.gz`, `v101_low_effort.jsonl.gz`,
  `v102_minimal_effort.jsonl.gz`, and `b1_spec_older.jsonl.gz` and `b5_turn60_v2_plain.jsonl.gz` of
  `v90_confirmatory/`. For these five, `sha256_original` in `MANIFEST.csv` is that of the file before the replacement.
- `direct_control/rerun/` also holds the questions put outside the runs (`questions/`), the logs of the runs
  (`shard_logs.tar.gz`) and a smoke test that is not analysed (`smoke_not_analysed/`). `direct_control/report_question/`
  has its logs in `raw/logs/` and its own smoke test. These files are not in the manifest.
- Video recordings are not included in this repository. The clips and stills in `media/` are replays of recorded
  runs in the simulator, made by `analysis/make_replays.py`.
