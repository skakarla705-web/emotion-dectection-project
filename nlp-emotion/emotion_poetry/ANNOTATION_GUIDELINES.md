# Annotation Guidelines

Unit: one line or couplet (1 to 2 lines). Label the emotion the **reader is meant to feel**, not the topic.
Assign 1 to 3 labels. Use no label only if the line is purely descriptive (then skip it).

| Label | Use when | Example |
|---|---|---|
| joy | delight, celebration, warmth | "Laughter spilled across the table" |
| sadness | loss, grief, sorrow | "She left no note, only an open window" |
| anger | resentment, rage, protest | "How dare you take what was never yours" |
| fear | dread, threat, unease | "Footsteps behind me in the night" |
| trust | safety, loyalty, reliance | "I trust the hands that carried me" |
| disgust | revulsion, contempt | "Rotten words crawl out of his mouth" |
| surprise | sudden turn, shock, wonder | "The letter arrived and nothing was the same" |
| anticipation | expectation of something coming | "Something waits at the end of the road" |
| nostalgia | fond or bittersweet memory of the past | "Every monsoon smells like my grandmother's kitchen" |
| longing | yearning for a person or place not present | "I count the days until your train comes home" |
| hope | belief that things will improve | "Even the darkest field will bloom" |

Tie-breakers: nostalgia = about the **past**, longing = about an **absent** person/place now,
hope = about the **future** being better, anticipation = neutral expectation.
Figurative language: label the feeling the metaphor conveys, not the literal image.

Process: two annotators label the same 150+ lines independently, compute Cohen's kappa per label
(sklearn.metrics.cohen_kappa_score), discuss disagreements, then label the rest.
