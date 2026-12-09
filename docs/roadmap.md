# Behavision plan (December 2026)

Goal: point Behavision at a folder of videos and get trustworthy results,
with no manual babysitting, for any number of videos, now and when new ones
arrive. The lab uses it first; the same system is the portfolio piece.

Done by **December 31**. Budget: zero (SeaWulf, Colab, Kaggle, the Mac, free
hosting).

## 1. What the finished product does

```
behavision batch /path/to/videos --cohort iti_homecage
```

1. Finds every video in the folder and fingerprints it (size + hash of the
   first and last MB). Videos already done are skipped; new ones are queued.
2. Tracks each new video on the chosen backend (Mac, SeaWulf, Colab/Kaggle
   worker). Tracking is the only GPU step and resumes after a crash.
3. Analyzes every video of the cohort with one shared calibration, so
   "inactive" means the same thing for every mouse. Analysis is CPU-only and
   takes seconds, so it is redone whenever the cohort grows.
4. Runs quality checks on every video. A failed check triggers the repair
   loop (section 3), which reruns only what is needed.
5. Writes the cohort report (tables, plots, review pages, annotated videos)
   and asks a human about anything it could not fix.

`behavision batch ... --watch` keeps doing this as new videos land in the
folder.

The same operations are available through the CLI, an MCP server (for Claude
and other assistants) and a web UI. All three call one service layer, so they
can never disagree.

## 2. Architecture

```
               CLI          MCP server         Web UI (FastAPI + React)
                 \              |                 /
                  ----- service layer (jobs, results, labels) -----
                 /              |                 \
        pipeline core     repair loop          job store (SQLite)
   (DINO + SAM2 tracking,  (checks, actions,       |
    analysis, reports)      agent, trace)      backends: local | slurm |
                                                         colab/kaggle worker
```

- **Job store:** one SQLite file next to the results. Each video has status
  (`queued, tracking, tracked, analyzed, needs_review, done, failed`),
  attempts, config version and timestamps.
- **Backends:** local runs a subprocess; Slurm submits array jobs and polls
  `sacct`; Colab/Kaggle are pull workers that claim jobs from a queue folder on
  Drive, so a free notebook can join the batch at any time.
- **Cohort:** a config file plus its videos (same rig, camera, species). The
  shared calibration and the quality baselines are computed per cohort.

## 3. The repair loop (harness + agent)

"If results are not good, rerun with feedback until they are good" needs
three things: a definition of *good*, a fixed set of fixes, and a referee the
fixer cannot influence.

### 3.1 Checks (the referee, deterministic, not editable by the agent)

| Check | Fails when | Evidence saved |
|---|---|---|
| Tracking coverage | tracked fraction < 97% or a gap > 30 s | gap list, frames |
| Mask sanity | area far outside the cohort range, mask on cable/bedding | contact sheet of masks |
| Out of arena | mouse centroid outside the cage zone | time ranges, frames |
| Calibration | video threshold is an outlier vs the cohort; no clear still mode | motion histogram |
| Bout plausibility | inactive bouts with motion far above the cohort's still level | bout clips |
| Detection | chunk with no detection or low confidence | frames |
| Human labels | disagreement with labeled bouts (when labels exist) | clip list |

### 3.2 Actions (a fixed, typed list; the agent can only pick from these)

- `retrack(chunks, redetect_stride, max_recoveries)`: re-run SAM2 on bad
  chunks only.
- `set_prompt(text)` / `add_exclude_region(box)`: fix detections that land on
  the cable or bedding.
- `set_arena(polygon)`: mark time outside the cage as its own state.
- `use_cohort_threshold()`: shared calibration instead of a per-video one.
- `mark_unusable(range, reason)`: record honestly what cannot be fixed.
- `ask_human(question, evidence)`: stop and escalate.

The method itself (Grounding DINO + SAM2) is never changed by the loop.

### 3.3 Loop

```
run -> checks -> all pass? -> done
          | no
     diagnose (rules first; LLM only for unclear cases, with images)
          -> pick action -> apply to a versioned config override
          -> rerun the cheapest stage that is affected
          -> checks again -> better? keep : revert
     stop after 3 rounds or the GPU budget -> ask_human
```

Every step is written to a trace (`trace.jsonl`: check results, evidence,
chosen action, reason, cost, outcome). The UI shows it as a timeline.

### 3.4 The LLM

- Rules handle the common cases with no model at all.
- For unclear cases, a vision model reads the check report plus contact
  sheets and picks an action. Default: local Ollama (Qwen2.5-VL 7B) on the
  Mac, so lab video never leaves the machine and nothing costs money. Claude
  can be plugged in through the same interface if the PI approves sending
  frames to it.
- The action space is small and typed, so a small local model is enough.

### 3.5 Human feedback

On the review page, each bout clip gets *correct / wrong* buttons. Each click
is stored as a label. Labels feed the checks (3.1), the evaluation (section 5)
and the calibration. This is the feedback loop that makes the results better
over time.

## 4. MCP server

Rewrite `src/behavision/mcp/server.py` (now tied to the old NOR pipeline) on
top of the service layer.

- **Tools:** `submit_batch(path, cohort)`, `batch_status(batch)`,
  `video_summary(video)`, `list_bouts(filters)`, `get_checks(video)`,
  `get_frames(video, times)` (returns images), `compare(group_a, group_b)`,
  `label_bout(bout, verdict)`, `rerun(video, action)`.
- **Resources:** cohort configs, the cohort report, the config schema.
- **Clients:** Claude Desktop / Claude Code, and the local Ollama chat
  (`scripts/behavision_chat.py`).
- The repair agent calls the same tools, so MCP is the single interface for
  people and agents.

Example: "Which mice had less than 1% inactive time, and show me their
longest bout." The assistant calls `list_bouts`, then `get_frames`.

## 5. Evaluation

- **Ground truth:** about 40 minutes of labeled video across at least 4 mice,
  collected through the review page buttons plus a few fully labeled 5-minute
  windows.
- **Pipeline metrics:** frame-level F1 for inactive, bout-level matching
  (IoU ≥ 0.5), onset/offset error, total inactive time error.
- **Agent benchmark (fault injection):** take good runs and break them on
  purpose: wrong prompt, cable not excluded, per-video threshold on an active
  mouse, dropped chunks, mouse out of the cage. Measure how often the loop
  detects the fault, how often it fixes it, rounds and GPU minutes used, and
  false alarms on clean videos.
- **Regression gate:** `behavision eval` runs in CI on a small public clip and
  locally on the labeled set; a change that lowers a metric fails.

## 6. Web UI

FastAPI backend (same service layer) + React frontend, run locally; a
read-only demo with public clips on a free Hugging Face Space.

Pages:
1. **Batches:** add a folder, see progress per video and per backend.
2. **Cohort:** summary table, per-mouse plots, export CSV.
3. **Video:** annotated video player synced with the timeline; bouts listed.
4. **Review:** bout clips with correct/wrong buttons (labels).
5. **Repair trace:** what failed, what the agent did, before/after.

## 7. Schedule

| Dates | Deliverable |
|---|---|
| Dec 9–12 | Service layer, job store, `behavision batch` with local and Slurm backends, skip/resume, cohort calibration |
| Dec 13–15 | Colab/Kaggle pull worker; checks (3.1) with evidence; arena zone; start the full lab batch |
| Dec 16–19 | Repair loop with rules and actions, trace; review-page labels; MCP server rewrite |
| Dec 20–22 | LLM diagnosis (Ollama); fault-injection benchmark; evaluation on labels |
| Dec 23–27 | Web UI (5 pages) |
| Dec 28–31 | Docker, CI, docs, demo video, write-up with metrics; lab results delivered |

Compute runs in parallel the whole time. Tracking takes about 5.5 h per video
on a free T4, so roughly 15–25 videos a week across Colab, Kaggle and the
Mac, more if SeaWulf jobs start. Start the batch by Dec 15.

Out of scope for December: a second domain (vehicles). It becomes the January
"generalization" follow-up.

## 8. Rules

- **Quality over speed.** Keep Grounding DINO + SAM2. No faster method that
  changes results.
- **Data.** Lab videos stay private unless the PI approves. Frames go to a
  cloud model only with PI approval; default is local.
- **No silent failures.** Every video ends as `done`, `needs_review` (with a
  reason) or `failed` (with an error).
