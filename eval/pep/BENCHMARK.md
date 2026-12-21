# 100-document Python PEP retrieval benchmark

This is a retrieval experiment, not a production upgrade or a claim about the correctness of generated answers.

## Frozen inputs

- 100 distinct Python Enhancement Proposal documents from the official [Python PEP repository](https://github.com/python/peps/tree/28335deee7de38c3aca2e76054e42355fc751917), source commit `28335deee7de38c3aca2e76054e42355fc751917`. The builder checks for explicit public-domain/CC0 language in each selected PEP's copyright section and excludes contributor metadata. No full source corpus or model weights are bundled.
- 94 AI-authored questions: 78 answerable, 12 out-of-domain controls, 4 near-domain unsupported controls. Every answerable question has one expected PEP. The labels and document list were frozen before inspecting the measured run. These are not independent human questions.
- 2,823 chunks, using the repository's default 900-character chunking with 150-character overlap. Alternate valid PEPs may exist for a given query; the score checks the designated document.
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41), revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, Apache-2.0. The quantized AVX2 ONNX model runs locally with 384-dimensional embeddings, attention-mask mean pooling and unit normalization. No questions or documents are sent to a hosted model.
- App code inspected at commit `364436d252ad3d78c7396801ffb1c1e424be9da4`. Evaluation-only code leaves runtime unchanged.

## Methods

1. Word TF-IDF: cosine similarity on unigrams and bigrams.
2. Dense: pretrained MiniLM with cosine similarity.
3. RRF hybrid: equally weighted reciprocal-rank fusion of the first two document rankings, using fixed constant 60, not tuned on this set.
4. Existing repository hybrid: BM25, word/character TF-IDF, and reranking, measured unchanged.

All methods deduplicate chunks by source before measuring the ranking of the expected PEP on the 78 answerable prompts. Hit@1 and Hit@5 measure retrieval; MRR@10 rewards higher correct ranks. Refusal and citation counts refer only to the existing answerer, not to the other retrievers.

## Reproduce

From the document-search repository root on Python 3.12 with an x86-64 AVX2 CPU:

```bash
python -m pip install -r eval/pep/requirements.txt
git clone --filter=blob:none --no-checkout https://github.com/python/peps.git /tmp/python-peps
git -C /tmp/python-peps fetch origin 28335deee7de38c3aca2e76054e42355fc751917
python eval/pep/build_corpus.py --source-checkout /tmp/python-peps --output /tmp/pep-corpus.jsonl
PYTHONPATH=src python eval/pep/run.py --corpus /tmp/pep-corpus.jsonl --output /tmp/pep-results.json
```

The first scoring run downloads about 23 MB of public model and tokenizer data. The result records source fixture, question, model and tokenizer hashes and dependency versions. The results do not depend on an API key.

## Limitations

English-language PEPs are one public documentation domain, not enterprise or end-user documentation. AI-developed questions may favor recognizable wording, and public PEP text may overlap the pretrained model's training data. No fine-tuning or prompt-based parameter optimization was done on this set. Source hits and citations are not evidence of correct answers or safe refusals on unseen human questions.


## Results

Results from one fixed run, with [per-case data](results.json). The checked-in snapshot keeps each expected source's rank, the top-five source IDs, and the existing answerer's diagnostics. A rerun writes the full source URLs and scores.

| Method | Hit@1 | Hit@5 | MRR@10 |
|---|---:|---:|---:|
| Lexical word TF-IDF | 50/78 (64.1%) | 70/78 (89.7%) | 0.7672 |
| Pretrained MiniLM | 68/78 (87.2%) | 78/78 (100.0%) | 0.9171 |
| Lexical + dense RRF | 63/78 (80.8%) | 76/78 (97.4%) | 0.8834 |
| Existing repository hybrid | 63/78 (80.8%) | 77/78 (98.7%) | 0.8716 |

MiniLM put the expected PEP first in five more cases than the existing repository ranking and in 18 more than word TF-IDF. It still missed at rank 1 on 10/78. The fixed fusion did not improve on MiniLM alone, so this run does not justify choosing fusion. It also does not establish that swapping retrievers automatically improves answer quality.

The **unchanged** answerer cited its expected source in **69/78** and incorrectly declined **2/78** answerable requests. It declined **12/12** out-of-domain but only **2/4** near-domain unsupported controls. Citation accuracy requires human inspection of actual claimed answers; these counts only check whether the expected document was cited.

### Where it fails

| Case | Measured failure | Why it matters |
|---|---|---|
| q03: principles contrasting explicit and implicit code | MiniLM ranked PEP 20 fourth; fixed fusion put it first. | Semantic retrieval can confuse overlapping wording across proposals. |
| q04: whether a one-line docstring repeats the signature | Both MiniLM and lexical ranked the signature-object PEP first; the unchanged answerer did not cite PEP 257. | Similar terms about signatures do not make a source answer the style question. |
| q11: binding some arguments of a callable now and the rest later | MiniLM ranked PEP 309 fourth; the existing ranking put it 16th and the answerer refused. | Modern phrasing can omit the exact topic words that the lexical ranking rewards. |
| q18: cleanup after a context-managed block | Both MiniLM and the existing ranking put PEP 343 first; the current answerer still refused. | The evidence gate, not document retrieval, controls this particular miss. |
| q92: private GitHub Actions run status | The answerer did not refuse; a PEP ranked first but cannot verify a private run. | Near-domain words can pass the evidence gate even when the requested fact is absent. |
| q94: PyPI traffic during the last five minutes | The answerer did not refuse even though none of the PEPs provides live traffic. | Static policy documents cannot support current operating measurements. |

