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

## Worked example

Task `quality_src_median_ic50_nm`, the flagship unit trap: *the median IC50 for
CHEMBL267 (SRC) in nM, over rows whose type is exactly IC50 and whose relation is
an equality.* 650 of those rows are in uM, 211 in nM and 55 in mM. The ReAct
agent got this one **wrong**, which makes it the more useful example.

Reproduce it with:

```bash
assaybench replay runs/react-haiku55-seed0/traces/quality_src_median_ic50_nm.jsonl
```

The agent's first move is a filter that already handles censoring correctly:

```
step 1: query_table
  filter: target_chembl_id == 'CHEMBL267' and type == 'IC50' and relation in ['=', '~']
  -> 937 row(s) match; showing page 1 of 38 (25 rows per page)
     40692 | 0.04  | uM | = | CHEMBL419082
     41985 | 0.048 | uM | = | CHEMBL307982
     ...
```

Note what it cannot do next: `summarize_column` computes `median(value)` over the
**raw** column, which mixes nM with uM, so asking for the median directly would
return a meaningless number. The agent works that out and instead counts rows by
unit, then binary-searches for the median by counting rows below converted
thresholds:

```
step 2: summarize_column count value, units == 'nM'   -> 211
step 3: summarize_column count value, units == 'uM'   -> 650
step 4: summarize_column count value, units not in ['nM','uM'] -> 76
step 5: query_table      (inspects those 76: ug ml-1, mM)
step 6: count (nM <= 100)   or (uM <= 0.1)   or (mM <= 0.0001)   -> 241
step 7: count (nM <= 1000)  or (uM <= 1)     or (mM <= 0.001)    -> 441
step 8: count (nM <= 500)   or (uM <= 0.5)   or (mM <= 0.0005)   -> 381
step 9: count (nM <= 700)   or (uM <= 0.7)   or (mM <= 0.0007)   -> 408
step 10: count (nM <= 900)  or (uM <= 0.9)   or (mM <= 0.0009)   -> 430
step 11: count (nM <= 1000 and units == 'nM')                    -> 180
step 12: query_table rows in the 900 to 1000 nM band             -> 11 rows
step 13: answer value=1000 units=nM
```

The approach is right and the unit handling is right: it converted uM and mM,
excluded the 76 non-convertible rows, and never touched a censored row. It still
missed. There are 916 convertible equality rows, so the median sits at the 458th
value, but the agent counted 441 rows at or below 1000 nM, concluded the median
was 1000 nM, and stopped searching. The true median is 1300 nM. Its own support
text shows the miscount: it says "the 433rd value (median of 865)", having
dropped 51 rows somewhere in the bookkeeping.

**How the reward was computed.** 13 steps at `step_penalty` 0.01 each is -0.13.
No malformed actions, so no malformed penalty. The answer is graded against a
tolerance of `max(abs_tolerance, 1300 x 0.02)` = 26 nM; `|1000 - 1300| = 300`, so
`answer` contributes 0.0 rather than 1.0. The grounding check failed, so no
bonus. Total: **-0.130**.

Had it answered 1300, the same trajectory would have scored
`1.0 - 0.13 = +0.87`, or `+0.97` with a passing citation. The spread between
-0.13 and +0.97 on an identical tool sequence is deliberate: the outcome term
dominates, and the shaping terms cannot rescue a wrong answer.

## Results

Both baselines, **claude-haiku-5-5**, all 33 tasks, seed 0, one run per
configuration, **2026-12-17**, snapshot ChEMBL_37, default config
(`max_steps=30`, 25 rows per page, 6,000-character observation budget). Both
agents ran on the same model, so the only variable is tool access. Every number
below was recomputed from the traces with `assaybench score`, and the traces are
in `runs/` in this repository.

### Success rate by task family

| family | n | single-shot (no tools) | ReAct (tools) |
|---|---|---|---|
| `lookup_filter` | 6 | 0.000 | **1.000** |
| `compare_targets` | 6 | 0.000 | **0.833** |
| `property_reasoning` | 7 | 0.000 | **0.857** |
| `data_quality` | 9 | 0.000 | **0.667** |
| `dead_end` | 5 | **1.000** | **1.000** |
| **all** | **33** | **0.152** | **0.848** |

### Everything else

| metric | single-shot | ReAct |
|---|---|---|
| mean reward | 0.141 | 0.794 |
| mean steps to answer | 1.00 | 9.21 |
| malformed-action rate | 0.000 | 0.010 |
| grounding-check pass rate | 0.000 | 0.438 |
| mean input tokens per task | 900 | 46,596 |
| mean output tokens per task | 201 | 3,737 |
| mean cost per task | $0.0002 | $0.0065 |
| total cost for 33 tasks | $0.0063 | $0.2154 |
| wall clock for 33 tasks | 44 s | 557 s |
| episodes ending in an API or harness error | 0 | 0 |

### Observations

1. **The no-tools baseline scores exactly the refuse-everything floor.** Its
   15.2% is 5/5 dead ends and 0/28 of everything else, which is precisely what an
   agent that answers "unsupported" to all 33 tasks would score. Without tool
   access the model got no lookup, comparison, property or data-quality task
   right. That is the control working: the tasks are not answerable from the
   prompt, so the benchmark measures tool use rather than recall.

2. **Data quality is the hardest family, as intended.** ReAct scores 1.000 on
   lookups and 0.667 on data quality, its worst family, and three of its five
   failures are data-quality tasks. But the failures are not the naive error the
   traps were built to catch: on the SRC median it answered 1000 nM, not the 1.3
   that a median over the raw `value` column gives. It converted units correctly
   and then miscounted its way to the wrong percentile. The trap caught it one
   level deeper than expected, which is a more interesting result than "it forgot
   the units."

3. **One task failed on budget, not reasoning.** `compare_egfr_vs_her2_median_gap`
   consumed all 30 steps without submitting an answer; the eight-target
   comparison took 24 steps and the SRC/VEGFR2 ratio 28. Comparison tasks average
   16.7 steps against 6.4 for property reasoning, so the step budget binds on
   exactly the tasks that need the most paging. Context management is a real
   component of the score here, not a formality.

4. **Dead ends are answered correctly by both agents, which makes them weak
   discriminators.** 5/5 for both. They still earn their place, since an agent
   that guesses would lose those points, but on this model they separate nothing.
   Worth noting that the single-shot agent gets them right for the wrong reason:
   it refuses everything.

5. **The grounding check measures compliance more than grounding.** ReAct passed
   43.8% overall and 100% on property reasoning, where answers are compound ids
   it cites naturally, but 11.1% on data quality, where answers are aggregates.
   The SRC trace is the clean illustration: its support text does name real
   activity ids (125802, 213397, 476895), but as prose rather than a list, and
   the check does not credit prose, so it failed. That is a limitation of the
   check, described in the next section, not evidence the agent invented its
   evidence.

6. **Two bugs in the harness were found by running it, not by testing it.** The
   first ReAct run died on 26 of 33 episodes because the agent returned one
   `tool_result` for a turn carrying several parallel `tool_use` blocks. The
   first grounding implementation read bare integers in prose as activity ids, so
   row counts parsed as citations and a few matched real ids by coincidence; that
   run's grounding numbers were noise. Both are fixed, both now have regression
   tests naming the failure, and both invalid runs were discarded rather than
   reported. The numbers above come only from the runs made after those fixes.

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
- **The grounding check is shallow, and stricter than it should be.** It
  verifies that cited identifiers were returned by a tool, not that they actually
  support the claim, so an agent can cite real rows for a wrong conclusion and
  still collect the bonus. In the other direction it credits only ChEMBL ids
  found in a prose `support` string, or any id in a `support` list, because
  reading bare integers out of prose turned row counts into citations and made
  the metric noise. The consequence is visible in the SRC trace above: genuine
  activity-id citations written as prose scored zero. The right fix is to make
  `support` a required array in the tool schema rather than to parse English,
  which would change the environment and invalidate the runs above, so it is
  listed under what I would build next instead of being quietly patched in.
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
6. **Make `support` a required array of identifiers** in the `answer` schema, so
   the grounding check reads a structured citation list instead of parsing prose,
   and then re-measure the grounding rate. On the evidence above, the current
   rate understates how often agents cite real rows.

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
