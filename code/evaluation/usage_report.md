# Token usage and cost

Final full-dataset run over 500 requests.

| provider | model | role | calls | input tokens | output tokens | total | cost |
|---|---|---|---|---|---|---|---|
| Ollama (local) | gemma4:12b | agent | 2167 | 2489353 | 486340 | 2975693 | $0.00 (own GPU) |
| Ollama (local) | qwen3.5:9b | evaluator judge | 508 | 691401 | 32918 | 724319 | $0.00 (own GPU) |
| all | - | total | 2675 | 3180754 | 519258 | 3700012 | $0.00 |

| measure | value |
|---|---|
| Agent run tokens per request | 5951 |
| All tokens per request | 7400 |
| Agent run model time | 111 minutes |
| Money paid | $0.00 |
| Money paid per request | $0.00 |

Local models ran on the participant's own GPU; electricity and hardware are not
priced. Hosted calls used the free tier. Token counts are those reported by each
provider. An identical prompt repeated within the run is answered from the run's own
cache; it is counted here as a call with the original token counts.
