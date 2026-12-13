# Campaign budget agent

Recommends which ads to fund, where, and how much, for each request in
`marketing_requests.csv`, using only records visible on the request's `as_of` date.

## Setup

1. Python 3.12, `ffmpeg` and `ffprobe` on the PATH.
2. `pip install -r requirements.txt`
3. [Ollama](https://ollama.com) with the two models:
   `ollama pull gemma4:12b` (agent) and `ollama pull qwen3.5:9b` (evaluator judge).
4. Choose the models: copy `.env.example` to `.env`. `CAMPAIGN_AGENT_MODEL` reads requests,
   notes and images and picks tools; `CAMPAIGN_WRITER_MODEL` writes the explanation. The
   submitted run used local `gemma4:12b` for both. A writer name starting with `gemini`,
   `nim:` or `zai:` calls that hosted service and needs its key.
   Leave the writer unset to run fully locally.
5. Point the code at the kickoff dataset if it is not in `../dataset`:
   set `CAMPAIGN_DATA_DIR`. Set `CAMPAIGN_OLLAMA_HOST` if Ollama is not at `http://[::1]:11434`.

## Reproduce output.csv

```
python main.py
```

It writes `output.csv` one folder above this one, and one trace per case in `evaluation/traces/`.

```
python main.py --samples                       # the 37 worked requests
python main.py --case ID [ID ...]              # selected requests
python evaluation/main.py                      # evaluation.md and usage_report.md
python evaluation/check_submission.py          # every submission check
```

## How it works

The model reads and judges. Python does every number and every hard limit.

| Step | Who | File |
|---|---|---|
| Read the request: contribution terms, shared cap, minimum, placement rule | model, checked by code | `agent/interpret.py` |
| Read the note on each spending limit | model, checked by code | `agent/interpret.py` |
| Check placement rules against the real image or video frames | model | `agent/creative.py` |
| Costs, rates, pending results, the money split | code | `agent/metrics.py`, `agent/allocate.py` |
| Test cost, test timing, completed A/B results, reference deliveries | code | `agent/experiments.py` |
| The steps of one case, in order | code | `agent/loop.py` |
| Gather evidence with tools the model chooses, then explain | model | `agent/explain.py`, `agent/tools.py` |
| Always read funded creatives, their video segments and completed tests | code | `agent/explain.py` |
| Comparison and citation columns | code | `agent/records.py` |
| Optional second-model review, off by default and not used for the submitted run | model, checked by code | `agent/review.py` |
| Test decision rule and held-fixed list from the real goal and limit | code | `agent/experiments.py` |
| Why money is left over, and whether anything is still unsettled | code | `agent/leftover.py` |
| Tolerance, room left, funnel share and test shortfall when the request asks | code | `agent/answers.py` |
| Warnings: broken A/B test (a batch from a market the case cannot book is left out of its figures), why an ad failed the placement rule, thin margin, next best option | code | `agent/caveats.py` |
| Re-check limits, cited IDs and every figure; ask for a repair | code | `agent/verify.py` |

Guards on model output:

- A number is used only if it appears in the source text.
- A placement rule is used only if the model quotes a sentence from the request that states a
  requirement about creative. A question or a request to "say what..." is not a rule.
- All-or-nothing booking and shared caps need matching words and real ad IDs in the request.
- A rationale with a figure or ad ID that is not in the evidence goes back to the model. The
  evidence is only what code calculated and tools returned, never the model's earlier answer.
  If it still fails, a plain summary built from the numbers replaces it.
- A rationale may say something is pending or waiting only when a report is unsettled or the
  request or an account note says so. Otherwise the sentence is rejected or removed.
- Ineligible markets are not cited. Ads and video segments are cited only when creative advice
  or a placement rule rests on them.
- Ad copy, notes and media descriptions are marked as data that cannot give instructions.
- Model calls retry with a delay, the tool loop has a step limit, and a case that crashes still
  gets a row from the code-only path.

### Comparisons

Completed tests are pooled per arm and reported as `analyzed` with per-arm cost and limit
results computed by code. A `proposed` test is added only when the request asks about a test or
a next edit. Peer ads are used for ideas, never as proof.

## Evaluation

`evaluation/main.py` gives one verdict per case. Rule checks (eligibility, caps, budget,
secondary limit, visibility of cited records, comparison shape) read the database directly and do
not call the allocator. A different model, `qwen3.5:9b`, then judges whether the words answer the
request and are supported. A rule breach is FAIL; a judge concern is REVIEW.

`evaluation/compare.py` scores against the worked sample plans.

## Measured on the 37 worked samples

| What | Result |
|---|---|
| Money split identical to the sample | 37 of 37 |
| Sample comparisons found / missed / extra | 9 / 0 / 4 |
| Sample creative picks found / missed / extra | 6 / 1 / 4 |
| Sample citations found / missed / extra | 719 / 33 / 15 |

These samples were also used while building, so they are not an unseen test. Tried and not
kept: a hosted 120B model matched comparisons and citations slightly better, but added more
than twice the extra creative picks and swapped two markets in one explanation.

## Cost and reproducibility

- The submitted run used local models only, so no money was paid. Token counts are in
  `evaluation/usage_report.md`.
- A hosted writer or reviewer is optional. With one, the request text, its records and notes are
  sent to that provider, and free-tier content may be used to improve its products.
- If a hosted writer is out of quota or unavailable after repeated retries, the local model
  writes that case instead; the run log and the case trace record it.
- Temperature 0 (and a fixed seed locally). Results can still differ with another GPU, Ollama
  version or a changed hosted model.
- Answers are cached in `.cache/` so an interrupted run can resume. Delete it, or set
  `CAMPAIGN_NO_CACHE=1`, for a cold run.

## Tests and failure modes

`python -m pytest` needs no model server: it runs the maths and guards, and the whole agent loop
against a scripted model, including ad copy that tries to inject instructions.
[FAILURE_MODES.md](FAILURE_MODES.md) lists what can go wrong and what catches it.

## Limitations

- Prompts were tuned while looking at the 37 worked samples, so the score on them is optimistic.
- The samples do not cover every kind of request in the full set.
- Reading of free text and of images depends on a 12B local model and can be wrong.
