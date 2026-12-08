# makes makes a pepr ai detectable

Avoid this work:arm


What seems to make a paper detectable. This is inference from 16 papers, plus the span-level highlights on the Herding paper, which is the only one whose highlighting I could inspect:

Type of paper matters most. The papers that score high are mostly argument: a vision paper, a workshop position paper, a registered report with no results yet, and a lessons-learned essay. The papers that score low are full of tables, numbers, datasets and named tools.
Big opening framing sentences. In Herding, the Introduction is flagged but the abstract, title and keywords are not. Examples are "Testing remains the dominant economic bottleneck…" and "proving the absence of errors across all states—is computationally intractable".
Em-dash asides and "X, not Y" turns. For example, "a shift from verification … to herding", and "Instead of verifying correctness…".
Coined terms in quotes or bold. For example, "master key", "Heaven state", Sparsity of Influence, and the "bureaucratic anomaly" in SE2036.
Contribution bullets that open with a bold label. For example, "The Anti-Modeling Argument: We critique the 'Model-First'…".
Abstract words with no numbers nearby. For example, "fundamental physical property", "existential crisis of scalability", "draconian".
Little dense specific detail. Wherever a paragraph sits on a figure, a dataset name or a citation-heavy comparison, it scores human.

So to lower a score, rewrite the Introduction and positioning sections: drop the bold labels and dashes, and put a concrete number or example into each paragraph. This matches your STE-100 rule.

One problem: on alphaXiv, ID 2605.09658 shows a different paper (EET), not your "Zoom, Don't Wander", so I swapped in Shaky Structures. You may want to report that mismatch to alphaXiv.

no other advice? oter LLM marers

Yes, there are more. The seven above came from your own papers. Below are other common markers of LLM-written prose. They are general patterns, not taken from Pangram's model, which is a trained classifier rather than a word list. So treat them as heuristics that usually move the score, not guarantees.

Words

Words LLMs overuse: delve, crucial, pivotal, robust, seamless, leverage, landscape, realm, tapestry, underscore, showcase, foster, notably, furthermore, moreover, comprehensive, intricate, nuanced, paradigm, holistic.
Inflated verbs: "plays a pivotal role in", "serves as a testament to", "highlights the importance of". Write "matters", "shows" or "is" instead.
Stacked hedges: "can potentially", "may help to", "it is worth noting that".
Sign-posting phrases: "In this section, we…", "It is important to note", "Let us now turn to".

Sentences

Triplets everywhere: "faster, cheaper, and more reliable". LLMs reach for groups of three by reflex.
Even sentence length. People write in bursts: a long sentence, then "It failed." Detectors measure this variation ("burstiness"), so flat rhythm reads as machine-made.
Mirrored contrasts: "It's not just X — it's Y", "not merely X but Y".
Rhetorical question followed straight away by its answer: "Why does this matter? Because…"
Sentences that open with a participle: "Building on this insight, …", "Leveraging X, we …".
A summary sentence at the end of every paragraph: "Overall, these results demonstrate…"

Structure

Every paragraph the same size, and every section the same shape.
Bullet lists where prose would do, especially with a bold lead-in and a colon.
Balanced "on one hand / on the other" passages that never commit to a side.
Generic future work and limitations: "Future work could explore additional datasets…"
A conclusion that repeats the abstract almost word for word.

Content

Claims with no number, citation or example attached.
Confident, smooth transitions between ideas that do not really connect.
Too few odd, specific details: a dataset quirk, a failed run, a "we tried X first and it broke".
No first-person judgment ("we think", "we were surprised").

Fixes in order of payoff

In the Intro and Discussion, put a number, a citation or a named artifact into every paragraph.
Remove em-dashes and the bold lead-ins on bullets. Turn lists of 3–5 bullets back into prose.
Vary sentence length on purpose, and add some short declarative sentences.
Swap the overused words above for plain ones. STE 100 already does most of this.
Keep your own oddities: the asides, the jokes, the blunt verdicts. On these numbers, your 2020 voice scored 0% AI.
After editing, re-run alphaXiv's Analyze on the revised version and check which spans are still pink.

One caveat: detectors also flag fluent non-native and heavily copy-edited prose. A co-author's draft or a grammar tool can raise the score as well, even with no LLM involved.


ASD-STE100 removes most of the word-level markers, but it can make the rhythm problem worse.

Retired by STE 100

Overused LLM words (delve, leverage, pivotal, robust, landscape, foster…). These are not in the STE dictionary, so they have to go.
Inflated verbs ("serves as a testament to"). STE requires simple verbs with one meaning each, so this becomes "shows".
Stacked hedges and sign-posting ("it is worth noting that"). STE's "one instruction or idea per sentence" removes this filler.
Sentences that open with a participle ("Leveraging X, we…"). STE limits -ing forms.
Passive, abstract phrasing. STE requires active voice, which pushes you toward a concrete subject.
Long padded sentences. STE caps them at 20 words for procedures and 25 for descriptive text.

Not retired by STE 100

Em-dashes, bold lead-ins, coined terms in quotes, bullet overuse. These are formatting and argument choices, and STE says nothing about them.
Triplets, "not X but Y" contrasts, and the rhetorical question answered at once. These still work fine with simple words.
Claims with no number or example. STE governs how you phrase a claim, not whether it has evidence behind it. This was the strongest marker in your set.
Wrap-up sentences and generic future work.

Made worse by STE 100

Uniform sentence length. Strict length caps plus one idea per sentence produce the flat, even rhythm that detectors read as machine text. STE manuals and LLM output are both low-variance.
Same-size paragraphs. STE's six-sentence paragraph limit pushes all paragraphs toward one shape.

In practice: apply STE for vocabulary and voice. Then break its rhythm on purpose: mix 4-word sentences with sentences near the cap, and keep the occasional flourish your writing preference already allows. You also still need the evidence pass, meaning a number, citation or artifact in every paragraph, because STE won't give you that.
