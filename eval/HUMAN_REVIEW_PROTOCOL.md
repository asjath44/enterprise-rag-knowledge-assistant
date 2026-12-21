# Independent evaluation: instructions for question authors and reviewers

This protocol is for a future evaluation by people. **No responses have been collected yet.** The AI-authored pilot and its questions should not be shared with authors before their submissions.

1. Two or more reviewers each pick source documents from the public corpus. Ask for 50 distinct questions in total: about 40 whose answer appears in the corpus and 10 plausible questions it cannot answer. Use your own wording rather than copying a heading.
2. For each answerable question, privately record the expected source URL or ID, section, and a short reference answer. For an unsupported question, record why it is not answered by the corpus and leave the expected source blank.
3. Before testing, flag obvious duplicates and disagreements in the labels, and freeze the question set. Keep 20 questions untouched if the remaining 30 will be used to make improvements.
4. Run the same frozen corpus and questions through the same retrieval settings. Separately judge top-five source hit, citation/answer correctness, false refusals, and correct refusals. Do not treat a source hit as a correct answer.
5. Record at least five informative failures if available. Distinguish the wrong document being retrieved from the right document being retrieved but not used. Assign one person to review correctness without knowing which method produced the answer.
6. Share aggregate results and anonymized failures only. Do not put personal information, participant names or private messages in GitHub without permission. If fewer than five failures or 50 usable questions are collected, report the actual count.

```text
Question:
Answerable from the corpus? Yes / No
Expected document ID or source URL:
Section / reference answer (if answerable):
Reason it is unsupported (if not answerable):
```
