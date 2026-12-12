# Tacoma right to repair assistant

A retrieval augmented generation system that answers questions about repairing
and modifying a 3rd generation Toyota Tacoma (2016 to 2023), covering the legal
side and the engineering side in one place.

Built for Sprint 16 of the TripleTen AI and Machine Learning program.

**12 of 16 test questions answered confidently. All 3 out of scope questions
correctly refused.**

## Why this topic

The information an owner needs exists, but it is split across three source
families that never talk to each other:

- **Legal.** The Magnuson-Moss Warranty Act, 15 U.S.C. 2302(c), which makes tie
  in provisions unlawful unless the manufacturer supplies the part free. The
  FTC's April 2018 warning letters over "void if removed" language.
- **Manufacturer.** Toyota's warranty periods, maintenance intervals, special
  operating condition schedules, recalls and service bulletins.
- **Community.** TacomaWorld, the subreddits, installer writeups. This is where
  the engineering tradeoffs live: CV axle angle at lift height, backspacing and
  rubbing, what a 3 inch lift actually costs once upper control arms and an
  alignment are in the total.

Someone asking "can I lift it without voiding my warranty" needs all three at
once, and no single existing source answers it. That gap is the retrieval
problem this assistant solves.

## Results

| question type | confident | mean confidence | mean retrieval distance |
| --- | --- | --- | --- |
| simple facts | 5/5 | 80.2% | 0.42 |
| detailed explanations | 4/5 | 24.3% | 0.37 |
| comparison or complex | 3/3 | 68.3% | 0.38 |
| edge cases (out of scope) | 0/3 | refused | 0.86 |
| **total** | **12/16 (75%)** | | |

![Confident answers and mean confidence by question type](figures/performance_by_category.png)

The four non answers are either correct refusals or questions the extractive
head structurally cannot handle. None are wrong answers, which was the design
goal.

## The finding that matters

**The first full evaluation scored 0 out of 6 on the probe set, at every
retrieval depth.**

Retrieval was not broken. The vocabulary was.

"What engine oil viscosity does Toyota specify?" returned a passage about
**differential** oil at 75 percent confidence. The word "viscosity" appeared
**nowhere** in the knowledge base. The document said "0W-20 full synthetic" and
never used the word an owner would actually type.

![Original corpus versus revised corpus](figures/vocabulary_experiment.png)

Rewriting five passages to carry the user's term alongside the manufacturer's
value took the probe set from 0/6 to 4/6, and the oil question from a wrong
answer to "0W-20" at 96.9 percent.

The generalizable lesson: **embedding similarity is not semantic magic.** A bi
encoder trained on general text will not reliably bridge a term the corpus
never uses to the paraphrase the corpus does use, and the gap is widest for
exactly the technical vocabulary where it matters most. In embedding space the
distance between "viscosity" and "0W-20" is larger than the distance between
"oil" and "oil".

**Write the knowledge base in the user's vocabulary, not the manufacturer's.**
No amount of chunking or threshold tuning recovers a word that is not in the
text.

Reproduce it with `python vocabulary_experiment.py`.

## The two gate design

The assistant refuses to answer unless **both** gates pass:

```python
RETRIEVAL_FLOOR = 0.90        # cosine distance; above this nothing relevant exists
CONFIDENCE_THRESHOLD = 0.15   # extractive QA span score
```

They catch different failures, which is the entire point:

- **The retrieval floor** catches out of scope questions. Nothing in the
  collection is near "what is the capital of France", so the distance exceeds
  the floor and the system refuses **before the reader model ever runs**.
- **The confidence threshold** catches in scope questions the corpus cannot
  answer. Retrieval returned a plausible chunk, but no span in it answers the
  question.

![The two gates](figures/two_gate_scatter.png)

One gate alone misses half the failure modes. A confidence only system
hallucinates on off topic questions, because the extractive head will always
find *some* span in whatever text you hand it. A distance only system answers
Tacoma questions the corpus never covered.

The floor is **measured, not guessed**. In domain queries land between 0.22 and
0.60. Out of domain queries land between 0.69 and 0.96.

![Retrieval distance per question](figures/retrieval_distance_per_question.png)

0.90 is deliberately conservative, near the top of the out of domain band
rather than in the middle of the gap, because a false refusal costs less than a
confident wrong answer about whether a modification voids someone's warranty.

Worth stating plainly: this threshold is specific to this collection and this
embedding model. On any new corpus it should be measured the same way.

## Chunking

500 characters, 75 character overlap, split on sentence boundaries.

The size is not arbitrary. `all-MiniLM-L6-v2` truncates at **256 tokens**,
roughly 1000 characters of English prose, so 500 sits well inside the window
with headroom for the title prefix. Overlap at 15 percent keeps a fact that
lands on a boundary from being cut in half.

The sentence rule matters more than the size. A sentence that would overflow
the target starts a new chunk instead of being split, so no specification is
ever severed from its qualifier. "A 3 inch lift requires upper control arms" is
useless without the clause that follows it.

Every chunk is prefixed with its document title, so the embedding carries
topical context even when the chunk body is a bare list of figures.

![Chunk length and chunks per document](figures/chunking.png)

11 documents become 52 chunks, mean length 449 characters.

## Knowledge base

Eleven documents, 232 to 317 words each, written from research across the three
source families above.

| document | covers |
| --- | --- |
| `right_to_repair_law` | Magnuson-Moss, the FTC letters, burden of proof on the dealer |
| `toyota_warranty_coverage_periods` | Basic, powertrain, emissions, corrosion terms |
| `warranty_and_modifications` | What a modification can and cannot void |
| `maintenance_schedule` | Intervals, 0W-20, fluids, timing |
| `special_operating_conditions` | Towing, dust, short trips, the severe schedule |
| `known_issues_powertrain` | Transmission behavior, rear main, 3.5L traits |
| `known_issues_chassis_recalls` | Frame, leaf springs, recall campaigns |
| `suspension_lift_geometry` | CV angle, upper control arms, droop, ball joint limits |
| `wheels_tires_fitment` | Offset, backspacing, rub points, load rating |
| `lift_tradeoffs_and_cost` | Real all in cost at each lift height |
| `diagnostics_and_data_access` | OBD-II, SAE J2534, Techstream, the CARB history |

Each document states its provenance tier in the prose. **Where sources disagree,
the disagreement is recorded rather than resolved.** Lift cost is the clearest
case: forum consensus and shop quotes differ by hundreds of dollars for the same
nominal 3 inch lift, because one figure includes alignment and control arms and
the other does not. Picking a winner would have hidden the useful part.

## Architecture

```
knowledge_base.py       The 11 documents
knowledge_base_v1.py    The pre rewrite corpus, kept for the vocabulary experiment
rag_assistant.py        Chunker, indexer, RAGAssistant with both gates
build_index.py          Chunk and index, report the distribution
run_evaluation.py       The 16 question battery
vocabulary_experiment.py  Original vs revised corpus at four retrieval depths
make_figures.py         Figures from the saved results
notebook/               The graded submission notebook
results/                JSON, CSV and the run log
figures/                PNG output
```

Pipeline: question -> embed -> Chroma cosine search -> distance gate -> join top
chunks into one context -> DistilBERT extractive QA -> confidence gate ->
answer with sources, or a refusal.

- **Embedding:** `all-MiniLM-L6-v2`, 384 dimensions
- **Vector store:** ChromaDB, in memory, cosine distance
- **Reader:** `distilbert-base-cased-distilled-squad`

## Running it

```bash
git clone https://github.com/N4D3RI/tacoma-rag-assistant.git
cd tacoma-rag-assistant

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python build_index.py            # chunking stats
python run_evaluation.py         # the 16 question battery
python vocabulary_experiment.py  # 0/6 to 4/6
python make_figures.py           # figures from the saved results
```

First run downloads both models, roughly 350 MB.

## What I would change

1. **Swap the extractive head for a generative one.** Every weak result traces
   back to extraction. The detailed explanation category averages 24.3 percent
   confidence against 80.2 for simple facts, and that is architectural rather
   than a tuning failure: extractive QA returns one contiguous span from the
   context. "Explain the tradeoffs of a 3 inch lift" has an answer that spans
   several chunks and requires synthesis, so there is no single span that is
   the answer. The same limit kills yes/no and list questions. **Confidence
   measures span salience, not answerability**, and the two come apart exactly
   where generation would be needed.
2. **Hybrid retrieval.** Add BM25 and fuse the rankings. The vocabulary failure
   above is precisely what lexical search is good at: "0W-20" is a rare exact
   token that BM25 would have matched while the dense retriever drifted toward
   the wrong kind of oil.
3. **Metadata filtering by provenance tier.** A question about warranty law
   should be able to restrict retrieval to the legal documents instead of
   competing with community opinion. The metadata is already indexed and
   `source_filter` is already wired through `ask()`; the gap is a classifier
   that picks the tier.
4. **Measure the floor per corpus.** 0.90 is correct for this collection and
   this embedding model and nothing else.

## Environment note

`transformers` **version 5 removed the `question-answering` pipeline**. It
fails with a `KeyError` pointing at the v5 migration guide. This project pins
`transformers==4.57.6` and `sentence-transformers==3.4.1`.

ChromaDB also rejects collection names shorter than three characters, with a
validation error that does not say so clearly.
