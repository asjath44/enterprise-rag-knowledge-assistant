# Public-document search pilot

This is a small pilot outside the bundled synthetic dataset, not a human review or a test of legal advice. It used 52 sections and amendments from the U.S. National Archives: [Constitution](https://www.archives.gov/founding-docs/constitution-transcript), [Bill of Rights](https://www.archives.gov/founding-docs/bill-of-rights-transcript), and [Amendments 11–27](https://www.archives.gov/founding-docs/amendments-11-27). These three related transcripts produced 82 chunks; they are not 52 independent documents.

An AI reviewer wrote 50 new questions for this pilot: 40 answerable from the transcripts, 10 unsupported by them. No human review or external endorsement is claimed. A source hit means the expected section appeared in the ranked results, not that the answer was correct.

| Retrieval method | Expected section at rank 1 | Expected section in top 5 |
|---|---:|---:|
| Word TF-IDF | 31/40 | 39/40 |
| Local latent semantic baseline (TF-IDF + SVD) | 30/40 | 39/40 |
| Existing lexical hybrid and reranker | 32/40 | 39/40 |

The existing assistant cited the expected section in **31/40** answerable cases, falsely refused **7/40**, and correctly refused **9/10** unsupported questions. The remaining errors include wrong-section answers. The retrieval result is close across all three methods, so this pilot does not establish a winner. The SVD baseline is fit only on these documents and is not a pretrained embedding model.

## Where it broke

| Question | What happened |
|---|---|
| Minimum age to sit in the House | It missed the expected section and refused. |
| Where a revenue bill must originate | The correct section was ranked second, but it still refused. |
| How many votes override a veto | The correct section was ranked first, but it still refused. |
| Who succeeds a president who resigns | It returned term-limit text instead of the succession provision. |
| Current number of Supreme Court judges | It returned judges’ tenure language instead of refusing a question the corpus does not answer. |

The last four examples separate retrieval problems from answer-selection and refusal problems. Next, freeze this pilot, collect human-written questions without showing the original prompts, and compare a pretrained embedding baseline before tuning. Hold a final set back to avoid tuning to the evaluation.

## Reproduce

From the repository root, install the versions in [requirements.txt](requirements.txt). Network access is needed to retrieve the official transcripts.

```bash
python -m pip install -r eval/requirements.txt
PYTHONPATH=src python eval/run_public_documents.py
```

The source URLs, prompts and expected sections are embedded in the script. The [saved results](public_documents_results.json) include the corpus hash, per-question rows and failures. The source pages can change; compare hashes before comparing scores.

## Refusal follow-up

Rerunning the formatted script reproduced every result, including **7 false refusals in 40 answerable cases**. The expected source was somewhere in the top five for all seven, but no individual candidate passed every existing evidence check. Term or weighted-term coverage was usually the blocker. Finding the right section is not the same as having enough specific evidence to emit an answer.

I tested an [alternate candidate fallback](evidence_fallback_experiment.py) that can use a lower-ranked candidate only if it independently passes the same checks. Four targeted unit tests passed, but the fallback changed **zero** refusals and **zero** answers on the 50-question pilot. It was not merged into the assistant. See the [per-candidate diagnostics](evidence_fallback_diagnostics.json). The next comparison should use human-written paraphrases and test better matching rather than loosen the refusal gate just to improve this benchmark.
