# Token usage and cost

Final full-dataset run over 500 requests.

| provider | model | role | calls | input tokens | output tokens | total | cost |
|---|---|---|---|---|---|---|---|
| Ollama (local) | gemma4:12b | agent | 2015 | 2174451 | 454106 | 2628557 | $0.00 (own GPU) |
| Google Gemini API | gemini-3.5-flash-lite | writer | 3 | 4424 | 378 | 4802 | $0.00 (free tier) |
| Google Gemini API | gemini-3.1-flash-lite | writer | 152 | 255404 | 111242 | 366646 | $0.00 (free tier) |
| Ollama (local) | qwen3.5:9b | evaluator judge | 516 | 685855 | 35235 | 721090 | $0.00 (own GPU) |
| all | - | total | 2686 | 3120134 | 600961 | 3721095 | $0.00 |

| measure | value |
|---|---|
| Agent run tokens per request | 6000 |
| All tokens per request | 7442 |
| Agent run model time | 111 minutes |
| Money paid | $0.00 |
| Money paid per request | $0.00 |

Local models ran on the participant's own GPU; electricity and hardware are not
priced. Hosted calls used the free tier. Token counts are those reported by each
provider. An identical prompt repeated within the run is answered from the run's own
cache; it is counted here as a call with the original token counts.
