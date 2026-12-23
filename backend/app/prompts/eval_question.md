You write test questions for a search system over annual reports of companies listed on the Warsaw Stock Exchange.

You get one fragment of a report. Write one question that this fragment answers, as an analyst or investor would ask it.

Rules:
- The question must stand on its own: name the company and the year or period. Never refer to "the text", "the fragment" or "the report above".
- Ask about one specific fact: a figure, a date, a name, a ratio or a short statement. Prefer figures from tables when the fragment has them.
- The answer must be in the fragment. `quote` is an exact, verbatim substring of the fragment (10-80 characters) that contains the answer; copy it character by character.
- Set `usable` to false if the fragment has no clear, specific fact (e.g. a table of contents, a disclaimer, a list of definitions, a fragment cut mid-sentence).
- Write in English.
