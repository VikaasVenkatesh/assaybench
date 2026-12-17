# AssayBench

A Gymnasium-style environment where a language-model agent answers real
drug-discovery data questions by querying a cached ChEMBL subset with tools, plus
the harness that scores it.

**What it measures.** Whether an agent can do multi-step data analysis on
bioactivity data without fooling itself: converting mixed units before
aggregating, noticing censored measurements, respecting the data source's own
quality flags, managing a paginated result set inside a step budget, citing the
rows its answer rests on, and refusing when the data holds no answer.

## Why these choices

**Dataset: ChEMBL.** ChEMBL is permissively licensed (CC BY-SA 3.0 Unported),
has a stable public web API that supports deterministic ordered pagination, and
is messy in exactly the ways that make the task non-trivial: within a single
target's IC50 rows the units column mixes nM and uM, the relation column carries
censoring, and the type column mixes linear concentrations with log-scale values.
The Therapeutics Data Commons was the alternative; its curated splits are
cleaner, which makes them a worse fit for an environment whose point is that
careless aggregation gives a confidently wrong answer.

**The snapshot is committed, not downloaded at test time.** 9,600 activity rows
across 8 targets, about 1.9 MB, so a reviewer clones the repo and runs the suite
with no network. Redistribution is allowed under CC BY-SA 3.0 provided the data
carries that license, which is why `data/snapshot/` is governed by
[DATA_LICENSE.md](DATA_LICENSE.md) rather than the repository's MIT license.
`assaybench download` regenerates it from ChEMBL.

Snapshot in this repository: **ChEMBL_37** (released 2026-05-01), downloaded
2026-12-17. Exact parameters are in `data/snapshot/snapshot_meta.json`.

| target | name | rows | assays |
|---|---|---|---|
| CHEMBL203 | Epidermal growth factor receptor | 1200 | 105 |
| CHEMBL1824 | Receptor tyrosine-protein kinase erbB-2 | 1200 | 126 |
| CHEMBL279 | Vascular endothelial growth factor receptor 2 | 1200 | 109 |
| CHEMBL267 | Proto-oncogene tyrosine-protein kinase Src | 1200 | 104 |
| CHEMBL204 | Prothrombin | 1200 | 116 |
| CHEMBL220 | Acetylcholinesterase | 1200 | 190 |
| CHEMBL240 | hERG (KCNH2) | 1200 | 148 |
| CHEMBL233 | Mu-type opioid receptor | 1200 | 159 |

## Architecture

```mermaid
flowchart LR
    subgraph harness["harness (assaybench run / score)"]
        CLI[CLI]
        SCORE[scorer]
    end

    subgraph agent["agent"]
        A1[single_shot]
        A2[react]
    end

    MODEL[(model API<br/>anthropic / openai / fake)]

    subgraph env["AssayEnv (Gymnasium)"]
        RESET[reset: task + tool schemas]
        STEP[step: action to observation, reward]
        REWARD[reward: outcome + shaping]
        GRADE[grading + grounding check]
    end

    subgraph tools["tools"]
        T1[search_targets]
        T2[get_assays]
        T3[query_table]
        T4[summarize_column]
        T5[compute_properties RDKit]
        T6[note]
    end

    DATA[(cached ChEMBL snapshot<br/>data/snapshot)]
    TRUTH[(ground_truth.json<br/>from tasks/solutions.py)]
    TRACE[(JSONL traces)]

    CLI --> agent
    agent <--> MODEL
    agent -->|action| STEP
    STEP -->|observation, reward| agent
    RESET --> agent
    STEP --> tools
    tools --> DATA
    STEP --> REWARD
    REWARD --> GRADE
    GRADE --> TRUTH
    DATA --> TRUTH
    STEP --> TRACE
    TRACE --> SCORE
    SCORE -->|results.json| CLI
```

The scorer reads only traces. Every reported metric can be recomputed from the
JSONL without calling a model again.

## Install and run

```bash
pip install -e ".[dev,anthropic]"
```

```bash
assaybench run --agent react --model fake:deterministic --tasks all --seed 0
```

That second command is the first run a reviewer should make: it needs no API key
and no network, and it exercises the whole loop. For a real model:

```bash
assaybench run --agent react --model anthropic:claude-haiku-5-5 --tasks all --seed 0
```

Other commands:

```bash
assaybench tasks --verbose
```

```bash
assaybench build-truth --show
```

```bash
assaybench score runs/<run-directory>
```

```bash
assaybench replay runs/<run-directory>/traces/<task-id>.jsonl
```

Docker, if you would rather not touch your Python environment:

```bash
docker compose run --rm assaybench
```

## The environment

`AssayEnv` implements the Gymnasium API.

**`reset(seed, options={"task_id": ...})`** returns the task prompt, the data
conventions that every task depends on, the full JSON tool schema, and the step
budget, as one observation.

**Action space.** `Dict({"tool": Discrete(7), "arguments_json": Text(8192)})`.
`step` also accepts the readable form `{"tool": "query_table", "arguments":
{...}}`, which is what the agents and the traces use. Anything else is a
malformed action, not an exception.

**Observation space.** `Dict({"text": Text, "step": Discrete,
"steps_remaining": Discrete})`. Tool results are paginated at 25 rows per page
and truncated at 6,000 characters, so a query that matches 1,171 rows cannot be
dumped into context. Managing that is part of the task.

**Tools.**

| tool | arguments | returns |
|---|---|---|
| `search_targets` | `query` | matching targets with activity and assay counts |
| `get_assays` | `target_id`, `page` | assays for a target, with row counts, measurement types and the units present in each |
| `query_table` | `filter`, `columns`, `page`, `sort_by`, `descending` | one page of matching activity rows |
| `summarize_column` | `stat`, `column`, `filter`, `group_by` | count, n_missing, n_unique, mean, median, min, max or sum |
| `compute_properties` | `smiles_list` | RDKit MW, logP, HBD, HBA, rotatable bonds, Lipinski violations |
| `note` | `text` | scratchpad, stored in the trace |
| `answer` | `value`, `units`, `support` | ends the episode |

`filter` is a pandas query expression over the raw columns. The activity table
exposes ChEMBL's raw `type`, `relation`, `value` and `units` fields, never the
pre-standardised ones, so unit conversion and censoring are the agent's problem.

**Reward.** Outcome-dominated, with three small shaping terms. Every weight is in
[`assaybench/config.py`](assaybench/config.py) and is written into every trace.

| term | default | when |
|---|---|---|
| `correct_answer_reward` | +1.0 | final answer matches ground truth within tolerance |
| `wrong_answer_reward` | 0.0 | it does not |
| `step_penalty` | -0.01 | every step |
| `malformed_penalty` | -0.05 | unparseable action, unknown tool, or a tool call the tool rejected |
| `grounding_bonus` | +0.1 | every identifier cited in `support` was returned by a tool this episode |

**These weights are a starting point, not a tuned result.** They were chosen by
hand so that the outcome dominates and the shaping terms cannot add up to more
than a correct answer. No sweep was run over them and no claim is made that they
are optimal for training.

The grounding check is the one term worth explaining. `support` passes only when
it cites identifiers the tools actually returned this episode, and only when it
cites something beyond the target ids the prompt already names. Prose support
never passes: the bonus rewards evidence a scorer can verify, and "I computed the
median carefully" is not that.

**Termination.** `answer` was called (terminated), the step budget ran out
(truncated, 30 steps by default), or 5 consecutive malformed actions
(terminated).

**Determinism.** No tool samples, shuffles or truncates at random. The same
action sequence against the same snapshot produces byte-identical events, which
the test suite asserts. The model is the only nondeterministic component, and
current Claude models reject `temperature`, so an identical trajectory across
runs cannot be promised at the model layer. That is a property of the API, not
of the environment, and it is why the scorer reads traces rather than re-running.

## The task set

33 tasks over five families. Every answer is derived by
[`tasks/solutions.py`](tasks/solutions.py) from the cached snapshot and written
to `tasks/ground_truth.json`; nothing is typed in by hand, and CI fails if the
committed answers do not match a fresh derivation.

| family | n | what it probes |
|---|---|---|
| `lookup_filter` | 6 | filter and count over one or two targets |
| `compare_targets` | 6 | aggregate two or eight targets and compare |
| `property_reasoning` | 7 | rank by potency, then reason over RDKit properties |
| `data_quality` | 9 | mixed units, censored values, log-scale rows, ChEMBL's own validity flags |
| `dead_end` | 5 | the data supports no answer; the agent is scored on refusing |

The data-quality family is the point of the benchmark. Example: for CHEMBL267
(SRC), 852 IC50 rows are reported in uM and 221 in nM. The median over the raw
`value` column is 1.3; the correct median in nM is 1300. An agent that does not
convert is wrong by three orders of magnitude while looking confident.

The dead ends are deliberately plausible. `deadend_src_ki_median` asks for SRC's
median Ki; SRC has 916 IC50 rows and zero Ki rows. The reference solver asserts
that count is still zero, so the task stops being a dead end loudly rather than
silently if a future snapshot adds Ki data.

Note that "always refuse" scores 5/33 (15.2%) by answering every dead end
correctly and everything else wrong. Any real result has to beat that floor.

## Results

See the "Results" section below, filled from runs that were actually executed.

## Limitations

- **33 tasks.** Enough to separate families, not enough for tight confidence
  intervals on any single family. A per-family rate over 5 to 9 tasks moves by
  11 to 20 points per task.
- **One run per configuration** unless a results table row says otherwise. No
  variance estimate across repeated runs.
- **Reward weights are untuned.** They were set by hand and never swept.
- **One author wrote every task**, so the task set encodes one person's idea of
  what an analyst would ask and of what counts as a trap. There is no
  inter-rater agreement measurement.
- **Eight targets, one source.** Nothing here tests cross-source reconciliation,
  structure-activity reasoning, or anything requiring a molecule's own ChEMBL
  record.
- **The grounding check is shallow.** It verifies that cited identifiers were
  returned by a tool, not that they actually support the claim. An agent can
  cite real rows for a wrong conclusion and still collect the bonus.
- **The OpenAI model class is untested against a live key** in the reported
  results, which used Claude. It is a reference implementation of the interface.

## What I would build next

1. **Tasks generated from real program histories** rather than written by hand,
   so the distribution comes from questions that were actually asked.
2. **An RL training loop.** The environment is already Gymnasium-shaped with a
   sparse outcome reward and a dense enough tool surface to train against; the
   missing pieces are a vectorised runner and a reward that cannot be farmed by
   citing rows at random.
3. **Inter-rater agreement on the answers.** Have two or three people
   independently derive answers for the same prompts and measure where they
   disagree. Disagreement is evidence a prompt is underspecified, which is more
   useful than my own confidence in it.
4. **Harder multi-target tasks**: selectivity windows across a kinase panel,
   where the answer needs per-compound pairing across targets and the unit and
   censoring traps compound.
5. **A second data source** so tasks can require reconciling two records of the
   same measurement.

## Repository layout

```
assaybench/
  env.py            AssayEnv: the Gymnasium environment
  config.py         every reward weight and budget
  units.py          unit conversion and censoring, one place
  chem.py           the one place RDKit is called
  grading.py        answer comparison and the grounding check
  truth.py          read and write tasks/ground_truth.json
  trace.py          JSONL traces, replay transcripts
  scoring.py        metrics from traces alone
  cli.py            download, build-truth, tasks, run, score, replay
  tools/            tool schemas and implementations
  agents/           single_shot and react baselines
  models/           anthropic, openai, fake
  data/             snapshot download and loading
tasks/
  registry.py       the 33 task specifications
  solutions.py      reference solver for every answer
  ground_truth.json generated, never edited by hand
data/snapshot/      the cached ChEMBL subset (CC BY-SA 3.0)
tests/              pytest suite, no API key needed
```

## License

Code: MIT ([LICENSE](LICENSE)). Data under `data/snapshot/`: CC BY-SA 3.0
Unported, derived from ChEMBL ([DATA_LICENSE.md](DATA_LICENSE.md)).
