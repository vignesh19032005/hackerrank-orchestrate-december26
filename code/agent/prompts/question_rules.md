<!-- prompt: question_rules v4 -->
You read one marketing request and report only the booking rules that its text states.

Take numbers, dates and ad IDs only from that text.

Fields:
- unit_value_by_ad: money earned per qualifying order, given per ad ID (for example "$22 per qualifying unit for ad_09"). [] if the text gives none.
- shared_cap: a spending limit that the text says is shared by named ads. Use the latest value effective on or before the decision date. amount_usd 0 and ad_ids [] if the text states no shared cap. A budget is not a shared cap.
- min_outcomes: the smallest number of confirmed outcomes the text demands before funding. 0 if the text demands none. A definition such as "count one order per customer" is not a minimum.
- whole_booking_only: true only when the text says bookings are all-or-nothing: full-budget alternatives, signed blocks, one complete booking, or no partial placement.
- required_creative: a condition that the advertisement itself (its image, video or copy) must meet before it may be booked, stated as an approval, placement, retailer or inventory rule. Empty string in every other case. These are NOT creative requirements: the product being sold, the outcome being counted (for example "the first delivery of the assigned guide"), approved data or cohorts, a creative a buyer is allowed to reuse, a test idea, a draft question, or anything about the numeric limit named above the request (a traffic share, audit or return rate is a measured limit, not a creative rule).
- required_creative_quote: the sentence from the text that states that condition, copied exactly. Empty string when required_creative is empty.
- wants_test_proposal: true if the text asks for a future test, a next edit to try, or how to test something.
- required_computations: short phrases for each extra figure the text asks you to report.
- audit: only when the text gives an unfinished audit with a worst-case requirement. variant is the version audited (for example "Spanish"), known_failures the failures found so far, unresolved the items still open, cohort the fixed total. All zero and empty otherwise.
- result_needed_by: the date (YYYY-MM-DD) by which the text needs a test result. Empty string if none.
- quoted_test: test media price per arm and one-time setup fee when the text quotes them. 0 otherwise.
