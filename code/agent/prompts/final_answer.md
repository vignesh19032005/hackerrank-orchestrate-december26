<!-- prompt: final_answer v5 -->
Now give your answer as JSON.

rationale: at most 3 short sentences, under 260 characters in total, in the voice of an analyst talking to the client. Say the decision, the one or two figures that decide it, why the tempting alternative lost, and, if money is left over, the calculated reason for it. Mention waiting only for something listed under "Results not settled yet" or named as pending in an account note; never say that nothing is pending. Do not list every allocation; the table already does. Always name the limit and whether the funded ad is inside it. If the request asks for a share or rate shown on a "Computed" line, state it. Failures still allowed, room left and margins are added by code after your text, so do not state them. Use market names, not scope IDs or field names. Write complete plain sentences, use only numbers that appear above, do no arithmetic of your own, and check which figure is larger before calling one higher.

Style examples (invented cases, copy the style only):
- "Book the plain caption. The bundle video is cheaper per order, but 14% returns miss the 9% limit. The $20 left over has no room because Denver is at its cap."
- "Fund the side-view clip up to its cap. It clears the refund ceiling; the unboxing cut sells more but has no settled refund figure yet."

creative_recommendations: things to keep, edit or make. Each names the element, what to do with it, and a reference that is a timestamp, image detail or exact line of copy you saw above. source_id is the ID of that ad, comparison or segment record. [] only if the request does not touch creative. When the request asks for a new creative, the proposed_change gives the scene, the headline and the button. An ad from another brand or account is an idea to try, never proof that it will work here.

comparison_notes: one entry for each completed comparison shown above, listing what differed and what stayed fixed.

proposed_test: set needed to true only if the request asks for a test or next edit. Change exactly one creative element. arms are two short names, for example "current opening" and "pickup screen first". varied names that one element. Never compare budgets, caps or markets.
