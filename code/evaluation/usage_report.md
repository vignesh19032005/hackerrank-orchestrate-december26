# Token usage and cost

Final full-dataset run over 500 requests.

| provider | model | role | calls | input tokens | output tokens | total | cost |
|---|---|---|---|---|---|---|---|
| Ollama (local) | gemma4:12b | agent | 2166 | 2465332 | 492946 | 2958278 | $0.00 (own GPU) |
| Google Gemini API | gemini-3.1-flash-lite | writer | 1 | 1455 | 315 | 1770 | $0.00 (free tier) |
| Ollama (local) | qwen3.5:9b | evaluator judge | 509 | 682730 | 32016 | 714746 | $0.00 (own GPU) |
| all | - | total | 2676 | 3149517 | 525277 | 3674794 | $0.00 |

| measure | value |
|---|---|
| Agent run tokens per request | 5920 |
| All tokens per request | 7350 |
| Agent run model time | 113 minutes |
| Money paid | $0.00 |
| Money paid per request | $0.00 |

Local models ran on the participant's own GPU; electricity and hardware are not
priced. Hosted calls used the free tier. Token counts are those reported by each
provider. An identical prompt repeated within the run is answered from the run's own
cache; it is counted here as a call with the original token counts.
