# Campaign budget agent

Recommends which ads to fund, where, and how much, for each request in
`marketing_requests.csv`, using only records visible on the request's `as_of` date.

## Setup

1. Python 3.12, `ffmpeg` and `ffprobe` on the PATH.
2. `pip install -r requirements.txt`
3. [Ollama](https://ollama.com) with the two models:
   `ollama pull gemma4:12b` (agent) and `ollama pull qwen3.5:9b` (evaluator judge).
4. Point the code at the kickoff dataset if it is not in `../dataset`:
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
| Gather evidence with tools the model chooses, then explain | model | `agent/loop.py`, `agent/tools.py` |
| Re-check limits, cited IDs and figures; ask for a repair | code | `agent/verify.py` |

Guards on model output:

- A number is used only if it appears in the source text.
- A placement rule is used only if the model quotes a sentence from the request that mentions creative.
- A rationale with a figure or ad ID that is not in the evidence goes back to the model. If it
  still fails, a plain summary built from the numbers replaces it.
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

## Cost and reproducibility

- Both models run locally, so API cost is $0. Token counts are in `evaluation/usage_report.md`.
- Temperature 0 and a fixed seed. Results can still differ with another GPU, Ollama version or
  model build.
- Answers are cached in `.cache/` so an interrupted run can resume. Delete it, or set
  `CAMPAIGN_NO_CACHE=1`, for a cold run.

## Limitations

- Prompts were tuned while looking at the 37 worked samples, so the score on them is optimistic.
- The samples do not cover every kind of request in the full set.
- Reading of free text and of images depends on a 12B local model and can be wrong.
