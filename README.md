# Tacoma RAG Assistant

[![checks](https://github.com/N4D3RI/tacoma-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/N4D3RI/tacoma-rag-assistant/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)

Ask a repair or modification question about a 2016 to 2023 Toyota Tacoma. It answers from its sources, or tells you it does not know.

![Overview](docs/overview.png)

"Can I lift it without voiding my warranty?" needs warranty law, Toyota's own terms and real installer experience, and those live in three different places. This puts them in one.

## How it works

Your question is matched against 52 passages from 11 documents. Then it has to clear two gates before you get an answer:

1. **Is anything here about this?** If the closest passage is too far away, it stops before the reader model runs.
2. **Does the passage actually answer it?** If the reader is not confident, it says so and points you to the sources.

One gate alone is not enough. A reader model will always find something to quote, even for a question about coffee.

## Results

| Question type | Answered |
| --- | --- |
| Simple facts | 5 of 5 |
| Comparisons | 3 of 3 |
| Detailed explanations | 4 of 5 |
| Off topic | 0 of 3, which is the goal |

The best lesson came from failure. The first test scored 0 out of 6. Retrieval was fine; the vocabulary was not. The documents said "0W-20" and never used the word "viscosity", so a question about viscosity found the wrong oil. Rewriting five passages in the words an owner would use took it to 4 out of 6.

## Run it

```bash
git clone https://github.com/N4D3RI/tacoma-rag-assistant.git
cd tacoma-rag-assistant
pip install -r requirements.txt

python run_evaluation.py          # all 16 questions
python vocabulary_experiment.py   # reproduce the 0 to 4 jump
```

First run downloads about 350 MB of models.

## Limits

It quotes, it does not write. Questions that need several passages stitched together are its weak spot, and a generative reader is the next step. It is general information, not legal advice.

[Full writeup](docs/WRITEUP.md) covers chunking, thresholds and every test question.

**Stack:** ChromaDB, sentence-transformers, DistilBERT. Code is [MIT](LICENSE). Not affiliated with Toyota.
