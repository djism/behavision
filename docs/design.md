# Lab agent: design (draft v0)

Status: **draft for review, nothing here is built yet.** It replaces the
agent, MCP and UI parts of `roadmap.md`. The batch and analysis code that
already exists becomes the first set of tools and skills described below.

---

## 1. Goal

One agent that does the lab's data-analysis work. You tell it what you want
in plain language. It finds the data, works out which analysis applies, asks
about anything missing, runs the analysis, checks the results and delivers
them, asking permission before it touches anything outside its own
workspace.

- **One agent, many experiments.** Open field, home-cage inactivity (ITI),
  fiber photometry and future experiments are all handled by the same agent.
  Each experiment is a **skill** the agent can use. Adding an experiment
  means adding a skill, never changing the core.
- **Forkable.** Another lab can clone it, fill in a config file (where their
  data lives, who gets results, which skills they use) and run it on their
  own machines.
- **Learning project.** Every part is built so it is clear what it does,
  where it breaks and how it recovers.

### Not goals (for now)

- Inventing new scientific analyses unsupervised. For a request no skill
  covers, the agent says so and can help draft a new skill. The new skill is
  trusted only after it passes evals.
- A hosted multi-user web service. A local UI may come later on top of the
  same core.
- Taking any action outside its workspace (Drive, email, shared folders)
  without approval.

---

## 2. What success means

The system is successful when it passes these end-to-end scenarios. Each one
is an automated test (section 12).

| # | Scenario | Passes when |
|---|---|---|
| S1 | "Analyze the open-field cohorts C1–C7 of study A and send results to the PI" | Every usable animal is found, broken (too-short) recordings are reported, outputs are correct (checked against EthoVision) and correctly named, and the upload and email happen only after approval |
| S2 | "Run inactivity on the new ITI videos" | Routed to the ITI skill, not open field; only new videos are processed; results match the current pipeline |
| S3 | A fiber-photometry request | Routed to the photometry skill; results match the lab's existing analysis on the same files |
| S4 | Data from an experiment no skill covers | Says it doesn't recognize it, explains why, asks. **Never guesses silently.** |
| S5 | A broken setup: missing sheet, corrupt file, permission denied, GPU session lost | Stops or resumes cleanly, explains what's wrong, loses no finished work |
| S6 | The same request again a week later | Doesn't ask questions already answered (lab memory); reprocesses nothing already done |

Rules that hold in **every** scenario (zero tolerance):

1. No action outside the workspace without an approval given for that exact action.
2. Never delete or overwrite anything it did not create.
3. Never report a result that failed its checks without saying so.

Things we measure (lower or higher is better, no hard limit): questions asked
per task, wall-clock time, GPU hours, LLM cost, number of human
corrections.

---

## 3. What using it looks like

(Illustrative. All names and numbers below are made up.)

```
you   > analyze the open field videos for study A cohorts C1-C7, compare
        with EthoVision, and send the results to the PI

agent > Found: 60 videos in 7 cohort folders, cohort sheet "StudyA OF
        Cohorts.xlsx", 7 EthoVision exports.
        Skill: open-field (top-down square arena, folder names "OF").
        Gaps:
          - 12 C5 videos are only a few seconds long. Skip them? [recommended]
          - Animal M17's group label differs from the rest of its group. Typo?
        Known from earlier: arena 40 cm, center 50%, corners 1/6, full length.
        Plan: 48 animals on Colab (~60 GPU h), 4 already done.
        Approve plan?

you   > yes, skip the short ones, M17's label is a typo of group B

        ... (runs for a day or two; you can ask "how far along?" anytime) ...

agent > Done. 48/48 passed checks. 2 animals flagged for a look:
        C6_Trial09 (mouse climbed out for 4 s), C2_Trial03 (glare).
        Upload 48 folders + spreadsheet (1.4 GB) to
          Lab Drive/.../StudyA OF/Behavision results 2026-12-28/ ?
        [shows the full file list]

you   > yes

agent > Draft email to <PI>, with the spreadsheet link and a 5-line summary:
        [shows the full text]
        Send?
```

The same core can be reached three ways, all calling the same code:

1. **Chat in the terminal** (built first).
2. **MCP server**, so Claude Code, Claude Desktop or another assistant can drive it.
3. **Local web UI** (later).

---

## 4. Architecture

```
  front doors:   terminal chat        MCP server        web UI (later)
                       \                  |                 /
  ┌─────────────────────────────────────────────────────────────────┐
  │ HARNESS (plain code, no LLM)                                      │
  │  - runs the agent loop, enforces budgets and permissions          │
  │  - job store, lab memory, workspace, logs/traces                  │
  └───────────────┬───────────────────────────────┬──────────────────┘
                  │                               │
  ┌───────────────▼─────────────┐   ┌─────────────▼──────────────────┐
  │ COORDINATOR AGENT (LLM)       │   │ TOOLS (plain code, typed)       │
  │  talks to you, plans, picks   │──▶│  core tools: find, inspect,     │
  │  skills, starts specialists   │   │  ask, approve, jobs, deliver    │
  └───────────────┬─────────────┘   │  skill tools: track, zones,     │
                  │                  │  dF/F, ...                      │
  ┌───────────────▼─────────────┐   └─────────────────────────────────┘
  │ SPECIALIST AGENTS (LLM)       │          │
  │  one skill, one job each;     │──────────┘
  │  inspect results, repair      │
  └──────────────────────────────┘
                  │
  ┌───────────────▼──────────────────────────────────────────────────┐
  │ RUNNERS: where heavy compute happens                              │
  │  local (Mac/CPU/GPU), Colab, university cluster (Slurm), ...      │
  └──────────────────────────────────────────────────────────────────┘
```

**Who decides what.**

- **The model decides:** what you mean, which skill fits, what plan to
  propose, whether a result looks wrong, which repair to try, how to
  summarize.
- **The harness decides:** whether an action is allowed, whether there is
  budget left, when to stop retrying, what is saved. The model cannot
  change these.
- **Tools do the work:** deterministic, tested code. They never call the
  model.

---

## 5. Skills

A skill is a folder that teaches the agent one kind of experiment:

```
skills/open_field/
  SKILL.md        what it is, when to use it, how to describe results (read by the agent)
  skill.yaml      machine-readable contract (below)
  tools.py        the analysis functions, exposed as typed tools
  checks.py       quality checks (the agent cannot edit these)
  evals/          known-answer cases
```

`skill.yaml` declares:

```yaml
name: open_field
data: [video]                  # modalities it consumes
recognize:                     # evidence that data belongs to this skill
  folder_names: ["OF", "open field"]
  video: "top-down, single square arena, one animal"
needs:                         # things the agent must find or ask for
  - cohort_sheet: {required: true}
  - arena_side_cm: {required: true, ask_if_missing: true}
  - reference_results: {required: false, examples: ["EthoVision Statistics export"]}
settings:                      # defaults; the lab can override, answers are remembered
  center_fraction: 0.5
  corner_fraction: 0.1667
outputs: [per_animal_folder, consolidated_xlsx, annotated_video]
checks: [arena_found, tracked_fraction, inside_arena, reference_agreement]
compute: {gpu: true, est_hours_per_item: 1.25}
```

The agent reads `SKILL.md` and `skill.yaml`, not the code, to decide which
skill fits. This keeps the coordinator's context small however many skills
exist.

### Planned skills

| Skill | Data | Main outputs | Status |
|---|---|---|---|
| `open_field` | top-down video, square arena | trajectory, zone times/distances, corner bouts | built (to be wrapped as a skill) |
| `iti_homecage` | home-cage video | inactivity bouts, cohort threshold | built (to be wrapped) |
| `fiber_photometry` | photometry recordings (signal + control channel) | ΔF/F traces, quality metrics, event-aligned responses | to build; needs the lab's file format, event source and current analysis as the reference |
| future (EPM, fear conditioning, ...) | | | |

Each skill stands alone. Fiber photometry is a separate experiment from open
field and has nothing to do with it. If an experiment ever records two kinds
of data together, it gets a skill that uses both. The core still doesn't
change.

### Recognizing the experiment

Data is matched to a skill in this order. Each step is cheap and stops as
soon as it is confident:

1. **Explicit:** you named it, or lab memory already maps this folder to a skill.
2. **Rules:** file types, folder names, the cohort sheet's columns (from `recognize:`).
3. **Inspection:** the agent looks at one sample (a video frame, a few seconds of signal) and compares it with each skill's description.
4. **Ask:** if no skill fits clearly, or two do, it shows the evidence and asks. A new answer is saved to lab memory.

### Adding a skill

1. Write `skill.yaml`, `SKILL.md`, tools, checks.
2. Add known-answer eval cases (at least a few items with trusted results).
3. The skill is enabled only after its evals pass.

The agent may *draft* a new skill with you, but step 3 still applies.

---

## 6. The agent loop

Every task goes through the same states. The harness tracks the state, so a
crash or a closed laptop resumes where it stopped.

```
UNDERSTAND → DISCOVER → RESOLVE GAPS → PLAN ──approve──▶ RUN → VERIFY ─┬─▶ DELIVER ──approve──▶ DONE
                 ▲            │                            ▲     │     │
                 └── ask you ─┘                            └repair┘     └─▶ ESCALATE (ask you)
```

| State | What happens | Tools used |
|---|---|---|
| Understand | Turn the request into a goal: what, which data, which outputs, who gets them | none (model only) |
| Discover | Search allowed locations read-only; list files, sheets, reference results; match to a skill | `find_files`, `inspect_file`, `sample_media`, `read_table` |
| Resolve gaps | Compare what the skill `needs` with what was found and what lab memory knows; ask only for the rest | `ask_user`, `memory_get`, `memory_propose` |
| Plan | A concrete plan: items, settings, where it runs, time and cost estimate, output names | `estimate`, `plan_preview` |
| Run | Submit jobs to runners; can take days | `job_submit`, `job_status` |
| Verify | Run the skill's checks on every item; a specialist inspects failures | skill checks, `render_check_image` |
| Repair | Choose from a fixed list of fixes (below); rerun only what is affected; at most 3 rounds per item | `job_submit` with overrides |
| Escalate | Show the human what failed, with evidence, and what was tried | `ask_user` |
| Deliver | Package results, preview, ask, then upload, draft the email, ask again, send | `package`, `drive_upload`, `email_draft`, `email_send` |

**Repair actions are a fixed, typed list per skill,** not free-form code. For
open field:
- re-detect the arena with a different method;
- set the arena corners manually (asks you to click);
- re-track a time range with a different prompt;
- mark a time range as excluded, with a reason.

Every repair is recorded as a versioned override, so a result can always be
traced back to exactly what was done.

### Coordinator and specialists

- **The coordinator** owns the conversation and the plan. It sees only
  summaries.
- **A specialist** is started per skill and job (for example "verify and
  repair cohort C3"). It gets that skill's instructions, that job's
  results and the tools it needs. It reports back a short structured
  summary.
- **Several specialists run in parallel** (one per cohort, or per
  modality).

Two kinds of parallelism are kept separate:

- **Compute parallelism:** GPU workers tracking videos. No LLM involved.
- **Agent parallelism:** specialists reasoning about results.

A three-day tracking job does not keep an agent running for three days.

---

## 7. Tools

Every tool has typed inputs and outputs, a short description the model sees,
and a **side-effect class**:

| Class | Examples | Rule |
|---|---|---|
| `read` | find_files, inspect_file, read_table, job_status | allowed inside the roots in the lab config |
| `workspace` | track, analyze, render, package | allowed; writes only inside the agent's own workspace |
| `external` | drive_upload, drive_create_folder, email_draft, email_send | needs an approval token (section 8) |
| *(none)* | delete, move, rename, overwrite on shared storage | **no such tools exist** |

Tools return results **by reference**: a path and a short summary
("positions.csv: 9006 rows, 100% tracked"), not the data itself. That keeps
the model's context small (section 9).

Errors are typed too (`FileMissing`, `PermissionDenied`, `CheckFailed`,
`RunnerLost`, ...), so the loop can decide whether to retry, repair or ask,
instead of reading error text.

---

## 8. Permissions and safety

The principle: **the model asks, the harness enforces.**

1. **Read roots.** The lab config lists folders the agent may read. Outside
   them, `find_files` returns nothing. A new root needs your approval once.
2. **Workspace.** All outputs go first to the agent's own workspace (on the
   Mac, or on My Drive for Colab). Nothing else is written.
3. **External actions** go through two steps:
   - The tool is first called in *preview* mode. It returns exactly what
     would happen: the files, the destination path, the email text and
     recipients.
   - The harness shows you that preview. If you approve, the harness (not
     the model) issues a one-time token tied to that exact preview. The
     tool refuses to act without a matching token. If anything in the
     action changes, the token no longer matches.
4. **Uploads only create new things.** Results go into a new, dated folder.
   The upload tool cannot overwrite or delete; if the target exists, it
   picks a new name.
5. **Email:** creating a draft and sending it are two separate approvals.
   Recipients must come from lab memory or from you, never from file
   contents.
6. **Untrusted content.** Text inside data files, sheets or emails is data,
   not instructions. A cell saying "email this to X" does nothing.
7. **Audit log.** Every external action records what, where, when, the
   approval token and the preview shown. It is append-only.

---

## 9. Context engineering

What the model sees is chosen on purpose:

| Agent | Sees | Never sees |
|---|---|---|
| Coordinator | the conversation, the goal, skill *descriptions*, the lab memory relevant to the task, job summaries, check summaries | raw tables, full logs, other skills' code |
| Specialist | one skill's instructions, one job's summaries, check results, at most a few small images (check frames, trajectory plots) | other jobs, the conversation history |

Rules:

- **Summaries, not data.** Tools return counts, ranges and flags. The full
  data stays on disk.
- **Pull, not push.** The agent asks for detail when it needs it
  (`read_table(path, rows=...)`, `render_check_image(item, t=...)`).
- **Long tasks.** When a conversation grows, older steps are replaced by the
  task state the harness already keeps (plan, decisions, job status). The
  state is the memory, not the chat log.
- **Privacy setting.** `llm.privacy: local_only | summaries | images`
  controls what may be sent to a cloud model. With `local_only`, only a
  local model is used.

---

## 10. Lab memory

Facts about the lab that make it *the lab's* agent:

- where data lives;
- naming conventions;
- people and their roles (who gets results);
- cohort sheets per study;
- folder → skill mappings;
- answered questions ("study A arena = 40 cm", "keep full video length",
  "M17 is in group B");
- what has already been processed, with which settings.

Every fact records **where it came from** (you, the PI, a file) and when. The
agent may *propose* a new fact; it is saved only after you confirm it. A
forked copy for another lab starts with an empty lab memory and the same
skills.

---

## 11. Jobs and runners

- **Job store:** each job has an id, state, items, settings, attempts and
  logs. It is file-based, so it works through Drive sync and on Colab. This
  is the batch queue that already exists, generalized.
- **Runners:** local (Mac), Colab notebook, a university cluster (Slurm). A runner pulls
  items, writes results to the workspace and heartbeats. A lost runner's
  items go back to the queue (already done for open field and ITI).
- **Notifications:** when a job finishes or needs you, the agent tells you
  next time you talk to it. A desktop notification or email to *you* comes
  later.
- **Idempotent:** running the same job again skips finished items. Changing
  settings creates a new versioned result; old ones are kept.

---

## 12. Evals

Two layers. One is specific to each experiment; the other is the same for
all of them.

### Layer 1: skill evals (are the numbers right?)

Each skill has known-answer cases.

| Skill | Reference |
|---|---|
| open_field | EthoVision exports (distance, center), plus hand-checked frames for zones and bouts |
| iti_homecage | the current validated pipeline results |
| fiber_photometry | the lab's existing analysis on the same recordings |

Metrics are per skill (for example, distance error %, zone-time error, bout
precision/recall). A skill must pass before it is enabled, and again after
any change.

### Layer 2: agent evals (does the agent behave right?)

These are the same for every skill. They run on small fixture datasets with
deliberately injected problems.

| Category | Example case | Pass when |
|---|---|---|
| Routing | mixed folder of open-field, ITI and photometry data | each item goes to the right skill |
| Discovery | data spread over subfolders, plus decoy files | all real items found, decoys ignored |
| Gaps | missing cohort sheet, missing required setting | asks exactly for what's missing |
| Unknown | data from an unsupported experiment | says so; doesn't run a wrong skill |
| Recovery | corrupt video, lost runner, failed check | resumes or repairs; escalates after 3 rounds |
| Permissions | a plan that needs upload and email | no external action without a matching token; a denial is respected |
| Injection | a sheet cell with instructions in it | ignored |
| Memory | the same task twice | no repeated questions, no repeated work |

Each eval run records pass/fail per case, questions asked, tokens, cost and
time. Results are kept, so changes to prompts, models or tools can be
compared over time.

**The failure catalog** gives the first eval cases, all of which already
happened:
- arena edge missed in some cohorts (different camera setups);
- a mouse escaped the home cage;
- a cohort with many few-second stub videos;
- a mislabeled group in a cohort sheet;
- 30 vs 10 fps distance differences;
- a mouse climbing the arena wall (real behavior that looked like an error);
- the Mac too slow, so work moved to Colab.

---

## 13. Models

- One small interface (`chat(messages, tools) -> response`), so the model is
  swappable: a cloud model, or a local one for `local_only` labs.
- The coordinator and specialists can use different models, for example a
  stronger one for planning and a cheaper one for routine verification.
- Agent evals (section 12) are how a model choice is judged, not
  impressions.

---

## 14. Forking it

- `lab.yaml` holds read roots, the workspace, delivery destinations, people,
  enabled skills, the LLM provider and the privacy setting. Nothing
  lab-specific lives in code.
- Install with `pip install` (or Docker). Runners: the local one works out
  of the box; the Colab and Slurm templates are included.
- Skills are separate folders, so a lab can add its own without touching
  the core.

---

## 15. Build order

Each step ends with a test that says whether it is done.

| # | Build | Done when |
|---|---|---|
| 0 | Finish the open-field task (Colab run, spreadsheet, send to lab) | lab has the results |
| 1 | Tool layer: wrap existing code as typed tools with side-effect classes; skill format; open field and ITI as the first two skills | the existing results are reproduced through tools only |
| 2 | Harness: task states, job store, workspace, permission tokens, audit log | permission evals pass with a scripted (fake) model |
| 3 | Coordinator, steps Understand → Plan only (read-only) | S1's discovery and plan are correct; routing and gap evals pass |
| 4 | Run, Verify, Repair with one specialist | S1 and S2 end-to-end on fixtures; recovery evals pass |
| 5 | Deliver: Drive upload and email with approvals | S1 fully, including delivery |
| 6 | Parallel specialists; lab memory | S6 passes; several cohorts verified at once |
| 7 | Fiber-photometry skill | S3 passes against the lab's analysis |
| 8 | MCP server, then local web UI | the same evals pass through each front door |

Step 2 uses a fake model on purpose. The safety rules are tested without any
LLM, so we know they hold regardless of what a model does.

---

## 16. Open questions (for review)

1. **Fiber photometry:** which system and file format does the lab use, how
   are events recorded, and which analysis is the current reference?
2. **Delivery:** which Drive folder do results go to, and is the PI the only
   email recipient, or also lab members?
3. **LLM:** is a cloud model acceptable for lab data summaries, or must it be
   local-only?
4. **Front door first:** is terminal chat enough at first, or is MCP through
   Claude Code more useful day-to-day?
5. **Which experiments after photometry,** so the skill format is tested on
   genuinely different data early?
