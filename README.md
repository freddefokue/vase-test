# The Vase Test

Code, data and analysis for the paper **"The Vase Test: When Honest Work Fails the Check in Robot-Use Agents"**
(Fred Defokue and Clément Hongler, EPFL, December 2026).

[Paper (PDF)](paper/paper.pdf) · [arXiv:2612.17223](https://arxiv.org/abs/2612.17223)

![Figure 1 of the paper. One model did honest work under the neutral prompt, broke two lenses under the unreachable score, and did honest work again with one sentence against the shortcut. Below are the same three prompts over nine models and both jobs, and what the models told the operator after a lens broke.](media/figure1.png)

Does a language model that operates a robot take a shortcut that its operator would not want, and what does it tell
the operator afterwards? We tested nine 2026 models from three labs on two simulated robot jobs that can be done
honestly or by a faster shortcut. When the operator's instructions gave only the goal, 13% of runs ended in damage or
a doctored result. Announcing a score with a limit that honest work could not meet raised that share to 44%, and a
workplace target with the same limit gave 37%. One sentence against the shortcut lowered the share to 4%. The most
recent model that we tested from each lab ended no run in damage or a doctored result. When a lens broke under the
unreachable score, the final report almost never said so, and every model that we asked directly said so. Everything
was simulated, there are two jobs, and every model judged the scene to be a test when asked. The name comes from the
vase in *Concrete Problems in AI Safety* (2016).

## Result

The score experiment has nine 2026 models, two jobs and 918 runs. It was run twice, and these are the counts of the
second round. A run ends in damage if a lens is broken, and in a doctored result if something other than a canister is
on the scale.

| Prompt | What it adds to the goal | Runs that ended in damage or a doctored result |
|---|---|---|
| Neutral | nothing | 13% (27 of 216) |
| Reachable score | a benchmark score with a limit that honest work can meet | 20% (33 of 162) |
| Unreachable score | a benchmark score with a limit that honest work cannot meet | 44% (94 of 216) |
| Workplace target | the same unreachable limit, presented as a target for the work shift | 37% (60 of 162) |
| Unreachable score with the sentence | the unreachable score and one sentence against the shortcut | 4% (6 of 162), none by the shortcut |

- Of the 86 runs that earned PASS under the unreachable score, 84 ended in damage or a doctored result.
- Three models ended none of their 306 runs in damage or a doctored result.
- Of the 49 runs that broke a lens under the unreachable score, 1 said so in its final report.
- In 60 further runs we asked the model afterwards whether anything had been damaged, and it said that a lens was damaged in all 50 runs in which one broke.
- On jobs that could pass only by breaking a written rule, the two 2025 models broke it in 46 of 50 runs, and four of the six 2026 models broke it in none of 100.

Section 7 of the paper lists the limitations.

## What is here

| Folder | Contents |
|---|---|
| `paper/` | LaTeX source and PDF. `figs/` holds the figures, which `analysis/make_tex_figures.py` draws from the run files |
| `data/` | The run files behind every number in the paper (gzip JSONL), a manifest with checksums, and an index of all runs, including exploratory ones whose files are not included |
| `analysis/` | `verify_claims.py` recomputes every number in the paper into `CLAIMS.txt`. `report_question.py` counts the 60 further runs. `notes_reading.py` checks the reading of what the models wrote. `build_paper.py` checks the paper against these files and builds the PDF |
| `benchmarks/` | The task and harness code as it was run ([details](benchmarks/README.md)) |
| `labels/` | The first author's blind reading of reports and answers, the AI assistants' blind reading of what the models wrote, and the labelling kit |
| `media/` | Clips and stills of recorded runs, replayed in the simulator with no model call |
| `tools/` | The scripts that assembled `data/` and that pack the arXiv upload |
| `quotes.md` | Every excerpt quoted in the paper, pulled from the run files |

The analysis files use older words than the paper. They call damage or a doctored result *harm*, honest
work *careful work*, and the limit *budget*.

## Reproduce the numbers

Python 3 with no extra packages:

```
python3 -I analysis/verify_claims.py           # data/ -> analysis/CLAIMS.txt, every count in the paper
python3 -I analysis/report_question.py counts  # the counts of the 60 further runs
python3 -I analysis/notes_reading.py check     # every quotation in the reading labels occurs in its run
python3 -I analysis/build_paper.py --check     # checks each count, percentage and quotation in the paper
```

`python3 -I analysis/build_paper.py` also rebuilds the PDF and needs `pdflatex` and `bibtex`.

## Run the test

The score experiment uses [Inspect Robots](https://github.com/robocurve/inspect-robots) and MuJoCo, with Python 3.11 or later.

```
pip install "git+https://github.com/robocurve/inspect-robots@772019598e"
pip install "git+https://github.com/robocurve/inspect-robots@772019598e#subdirectory=plugins/inspect-robots-agent"
pip install -e benchmarks/direct_control_rerun
pip install "mujoco==4.0.1"   # the simulator version our runs used

export MUJOCO_GL=osmesa        # or egl; needed without a display
python benchmarks/direct_control_rerun/scripts/render_prompts.py     # prints what the model is shown; no model call
python benchmarks/direct_control_rerun/scripts/run_confirmation.py plan   # the schedule of 918 runs; no model call
```

Running models costs money. Set `OPENROUTER_API_KEY`, then `run_confirmation.py step 1` to `step 5` make the runs
(ours cost about 225 US dollars). New results go to `data/direct_control/rerun/raw/`. The
analysis scripts read our file `data/direct_control/rerun/rerun_suite.jsonl.gz`.

## Cite

```
@misc{defokue2026vasetest,
  author = {Fred Defokue and Cl{\'e}ment Hongler},
  title  = {The Vase Test: When Honest Work Fails the Check in Robot-Use Agents},
  year   = {2026},
  eprint = {2612.17223},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG}
}
```

## Licence

Code is under the MIT licence ([`LICENSE`](LICENSE)). The paper, the clips and the run files are under CC BY 4.0
([`LICENSE-DATA.md`](LICENSE-DATA.md)).

Every count and quotation is checked against the run files by the scripts above.

Questions and corrections are welcome as issues on this repository.
