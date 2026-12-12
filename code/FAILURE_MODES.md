# Failure modes

What can go wrong, what the code does about it, and what is still open.

| Failure | What catches it | Still open |
|---|---|---|
| Ad copy, a note or an image tells the model what to do | Money is split by `agent/allocate.py`, which never reads ad copy. Prompts mark that text as data. Tested in `tests/test_agent_loop.py`. | Injected text could still colour the wording. |
| Model invents a figure or an ad | `agent/verify.py` compares money, percentages and large numbers with calculated facts and tool results, asks for a repair, then falls back to a plain summary. | Counts of 12 or less are not checked. A true figure attached to the wrong ad passes. |
| Model invents a reason for unspent money | Reasons are calculated in `agent/leftover.py`; unsupported "pending" wording is rejected or removed. | Other wrong reasons in free text can pass. |
| Model reads a rule that the request does not state | `agent/interpret.py` requires the quoted sentence or matching words and real ad IDs. | A rule phrased unusually can be missed. |
| Image or video judged wrongly | The verdict and its reason are stored in the trace. | A 12B model sampling at most 8 frames can miss a detail. |
| Report not settled at the cutoff | Records after `as_of` are hidden; a missing part makes the total pending, and pending never counts as a pass. | None known. |
| Hosted writer out of quota or slow | Retries with delays, next writer, then the local model. | Wording differs between writers. |
| A case crashes | `CampaignAgent.fallback` writes a code-only row and the trace records why. | That row has a plainer explanation. |
| The judge is wrong | Rule checks are separate and decide FAIL. The judge can only raise REVIEW. | REVIEW rows need a person to read them. |
