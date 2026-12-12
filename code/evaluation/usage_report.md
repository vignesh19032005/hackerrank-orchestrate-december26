# Token usage and cost

Final full-dataset run over 500 requests.

| provider | model | role | calls | input tokens | output tokens | total | cost |
|---|---|---|---|---|---|---|---|
| Ollama (local) | gemma4:12b | agent | 1662 | 1557760 | 365532 | 1923292 | $0.00 (own GPU) |
| Google Gemini API | gemini-3.5-flash-lite | writer | 354 | 589988 | 74118 | 664106 | $0.00 (free tier) |
| Google Gemini API | gemini-3.1-flash-lite | writer | 259 | 437091 | 189947 | 627038 | $0.00 (free tier) |
| Ollama (local) | qwen3.5:9b | evaluator judge | 510 | 698929 | 32755 | 731684 | $0.00 (own GPU) |
| all | - | total | 2785 | 3283768 | 662352 | 3946120 | $0.00 |

| measure | value |
|---|---|
| Agent run tokens per request | 6429 |
| All tokens per request | 7892 |
| Agent run model time | 106 minutes |
| Money paid | $0.00 |
| Money paid per request | $0.00 |

Local models ran on the participant's own GPU; electricity and hardware are not
priced. Hosted calls used the free tier. Token counts are those reported by each
provider. An identical prompt repeated within the run is answered from the run's own
cache; it is counted here as a call with the original token counts.
