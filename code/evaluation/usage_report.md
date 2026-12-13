# Token usage and cost

Final full-dataset run over 500 requests.

| provider | model | role | calls | input tokens | output tokens | total | cost |
|---|---|---|---|---|---|---|---|
| Ollama (local) | gemma4:12b | agent | 2241 | 2568756 | 502255 | 3071011 | $0.00 (own GPU) |
| NVIDIA API | nim:nvidia/nemotron-3.5-super-vl-120b-a12b | evaluator judge | 500 | 698713 | 16055 | 714768 | $0.00 (free tier) |
| all | - | total | 2741 | 3267469 | 518310 | 3785779 | $0.00 |

| measure | value |
|---|---|
| Agent run tokens per request | 6142 |
| All tokens per request | 7572 |
| Agent run model time | 115 minutes |
| Money paid | $0.00 |
| Money paid per request | $0.00 |

Local models ran on the participant's own GPU; electricity and hardware are not
priced. Hosted calls used the free tier. Token counts are those reported by each
provider. An identical prompt repeated within the run is answered from the run's own
cache; it is counted here as a call with the original token counts.
