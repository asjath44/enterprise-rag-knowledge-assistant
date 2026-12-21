"""Reproduce the public-documents pilot against National Archives text.

The 50 questions were authored for this benchmark by an AI reviewer.
The latent-semantic baseline is corpus-fit TF-IDF + SVD, not a pretrained model.
Run from repository root with PYTHONPATH=src.
"""

from urllib.request import urlopen
from html.parser import HTMLParser
from concurrent.futures import ThreadPoolExecutor
import re
from enterprise_rag import (
    Document,
    Section,
    RAGAssistant,
    HybridRetriever,
    Settings,
    chunk_documents,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
import json
import hashlib


class P(HTMLParser):
    def __init__(self):
        super().__init__()
        self.data = []
        self.stage = None

    def handle_starttag(self, t, a):
        if t in ("h2", "h3", "p"):
            self.stage = [t, ""]

    def handle_data(self, s):
        if self.stage:
            self.stage[1] += s

    def handle_endtag(self, t):
        if self.stage and t == self.stage[0]:
            self.data.append((t, self.stage[1].strip()))
            self.stage = None


def get(s):
    p = P()
    p.feed(urlopen(s, timeout=30).read().decode())
    return p.data


slugs = ["constitution-transcript", "bill-of-rights-transcript", "amendments-11-27"]

BASE = "https://www.archives.gov/founding-docs/"


def as_documents():
    documents = []

    def flush():
        if key and paragraphs:
            documents.append(
                Document(
                    title=key,
                    source=url,
                    doc_type="text",
                    sections=[Section(heading=key, text=" ".join(paragraphs))],
                )
            )

    with ThreadPoolExecutor() as ex:
        for i, (slug, tokens) in enumerate(
            zip(slugs, ex.map(get, [BASE + s for s in slugs]))
        ):
            url = BASE + slug
            key = None
            article = None
            paragraphs = []
            for tag, value in tokens:
                if i == 0 and tag == "p" and value.startswith("We the People"):
                    key = "Preamble"
                    paragraphs = [value]
                    continue
                if (
                    i == 0
                    and tag == "p"
                    and key == "Article VII"
                    and value.startswith("The Word,")
                ):
                    flush()
                    key = None
                    break
                if i == 0 and re.fullmatch(r"Article\. [IVX]+\.", value):
                    flush()
                    article = value.split()[1].strip(".")
                    key = "Article " + article
                    paragraphs = []
                    continue
                if i == 0 and article and re.fullmatch(r"Section\. \d+\.", value):
                    flush()
                    key = (
                        "Article " + article + " Section " + value.split()[1].strip(".")
                    )
                    paragraphs = []
                    continue
                if (
                    i > 0
                    and tag in ("h2", "h3")
                    and re.fullmatch(r"AMENDMENT [IVX]+", value.upper())
                ):
                    flush()
                    key = "Amendment " + value.split()[-1]
                    paragraphs = []
                    continue
                if (
                    i == 1
                    and key == "Amendment X"
                    and (tag == "h2" or value.startswith("Note:"))
                ):
                    flush()
                    key = None
                    break
                if i == 2 and key == "Amendment XXVII" and tag == "h3":
                    flush()
                    key = None
                    break
                if (
                    key
                    and tag == "p"
                    and value
                    and not value.startswith(
                        ("Note:", "Passed by Congress", "AMENDMENT")
                    )
                ):
                    paragraphs.append(value)
            flush()
    return documents


prompts = [
    (
        "How frequently are members of the House of Representatives elected?",
        "Article I Section 2",
    ),
    ("What minimum age is required to sit in the House?", "Article I Section 2"),
    (
        "Who is constitutionally the President of the Senate, normally unable to vote?",
        "Article I Section 3",
    ),
    ("How many years is one term for a United States senator?", "Article I Section 3"),
    (
        "May the Senate or House adjourn for more than three days without the other chamber "
        "agreeing?",
        "Article I Section 5",
    ),
    ("Where must a measure to raise revenue start?", "Article I Section 7"),
    ("What fraction of both houses can override a veto?", "Article I Section 7"),
    (
        "Which legislature can establish post offices and post roads?",
        "Article I Section 8",
    ),
    ("Can Congress pass an ex post facto law?", "Article I Section 9"),
    ("When can the privilege of habeas corpus be suspended?", "Article I Section 9"),
    ("Can an individual state coin money?", "Article I Section 10"),
    (
        "What age threshold must someone meet to be eligible for the presidency?",
        "Article II Section 1",
    ),
    (
        "Who presides over the armed forces as Commander in Chief?",
        "Article II Section 2",
    ),
    (
        "Does the president have authority to grant pardons for federal crimes except impeachment?",
        "Article II Section 2",
    ),
    (
        "Who provides Congress with information about the State of the Union?",
        "Article II Section 3",
    ),
    (
        "How many witnesses to the same overt act are required for a treason conviction unless "
        "there is a confession in open court?",
        "Article III Section 3",
    ),
    (
        "Which article says one state's public acts and judicial proceedings deserve recognition "
        "in the others?",
        "Article IV Section 1",
    ),
    ("Are new states admitted into the Union by Congress?", "Article IV Section 3"),
    (
        "What form of government does the Constitution guarantee to each state?",
        "Article IV Section 4",
    ),
    (
        "What fraction of state legislatures must apply for Congress to call a convention to "
        "propose amendments?",
        "Article V",
    ),
    (
        "Is a religious test allowed as a qualification for federal public office?",
        "Article VI",
    ),
    (
        "How many states had to ratify to establish the Constitution among the ratifying states?",
        "Article VII",
    ),
    ("What amendment protects petitioning the government for redress?", "Amendment I"),
    (
        "What amendment bars quartering a soldier in a house in peacetime without consent?",
        "Amendment III",
    ),
    (
        "What constitutional standard limits the issuance of search warrants?",
        "Amendment IV",
    ),
    (
        "What amendment says private property cannot be taken for public use without just "
        "compensation?",
        "Amendment V",
    ),
    (
        "Where is the defendant's right to confront opposing witnesses stated?",
        "Amendment VI",
    ),
    (
        "What amendment prohibits excessive bail and cruel and unusual punishment?",
        "Amendment VIII",
    ),
    (
        "Where does the text reserve undelegated powers to the states or the people?",
        "Amendment X",
    ),
    (
        "Which amendment abolished slavery except as punishment for a crime?",
        "Amendment XIII",
    ),
    (
        "Which amendment forbids a state to deny any person the equal protection of the laws?",
        "Amendment XIV",
    ),
    (
        "Where may Congress tax income without apportionment among the states?",
        "Amendment XVI",
    ),
    ("Which amendment bars denying voting rights on account of sex?", "Amendment XIX"),
    (
        "At what time and date do presidential terms end under the Twentieth Amendment?",
        "Amendment XX",
    ),
    ("Which amendment repealed the prohibition amendment?", "Amendment XXI"),
    (
        "How many times may a person ordinarily be elected president under the Twenty-Second "
        "Amendment?",
        "Amendment XXII",
    ),
    (
        "Which amendment prohibits conditioning the right to vote in federal elections on paying a "
        "poll tax?",
        "Amendment XXIV",
    ),
    (
        "Who becomes President if the President resigns according to the relevant amendment?",
        "Amendment XXV",
    ),
    (
        "Which amendment prohibits voting discrimination against citizens eighteen or older on "
        "account of age?",
        "Amendment XXVI",
    ),
    (
        "When can a law changing congressional compensation take effect?",
        "Amendment XXVII",
    ),
    ("What is the federal minimum hourly wage for part-time staff?", None),
    ("What model smartphone must be issued to each new senator?", None),
    (
        "What ZIP code should I use to mail paperwork to my elected representative?",
        None,
    ),
    ("What parking permit does a visitor to the National Archives need?", None),
    (
        "What grades are necessary to graduate from an American university under the Constitution?",
        None,
    ),
    ("What is the exact current yearly salary of each senator?", None),
    ("How many judges currently serve on the Supreme Court?", None),
    (
        "What is the online registration deadline for my upcoming municipal elections?",
        None,
    ),
    ("What menu items are available in the congressional dining room today?", None),
    (
        "What is the current price in dollars to request a digital copy of the Constitution?",
        None,
    ),
]


def main():
    docs = as_documents()
    assert len(docs) == 52, (len(docs), [d.title for d in docs])
    chunks = chunk_documents(docs, max_chars=900, overlap_chars=150)
    hybrid = HybridRetriever(chunks)
    assistant = RAGAssistant(hybrid, settings=Settings())
    terms = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    matrix = terms.fit_transform([ch.text for ch in chunks])
    svd = TruncatedSVD(n_components=32, random_state=11)
    semantic = normalize(svd.fit_transform(matrix))
    known = {d.title for d in docs}
    assert all(target is None or target in known for _, target in prompts)
    stats = {k: [0, 0] for k in ("word", "latent", "repo_hybrid")}
    refusal = 0
    false_refusal = 0
    citation = 0
    failures = []
    rows = []
    for q, target in prompts:
        ans = assistant.ask(q)
        if target:
            query = terms.transform([q])
            lexical = (matrix @ query.T).toarray().ravel()
            latent = (semantic @ normalize(svd.transform(query)).T).ravel()
            order = {
                "word": [
                    chunks[int(i)].title
                    for i in lexical.argsort(kind="stable")[::-1][:5]
                    if lexical[i] > 0
                ],
                "latent": [
                    chunks[int(i)].title
                    for i in latent.argsort(kind="stable")[::-1][:5]
                    if latent[i] > 0
                ],
                "repo_hybrid": [v["title"] for v in ans.retrieved[:5]],
            }
            for k, ids in order.items():
                stats[k][0] += bool(ids and ids[0] == target)
                stats[k][1] += target in ids
            false_refusal += ans.refused
            cited = any(c.get("title") == target for c in ans.citations)
            citation += cited
            if not cited:
                failures.append(
                    (q, target, ans.refused, order["repo_hybrid"][:2], ans.text[:160])
                )
            rows.append(
                {
                    "question": q,
                    "gold": target,
                    "top": {k: (ids[0] if ids else None) for k, ids in order.items()},
                    "hit5": {k: target in ids for k, ids in order.items()},
                    "refused": ans.refused,
                    "expected_source_cited": cited,
                }
            )
        else:
            refusal += ans.refused
            if not ans.refused:
                failures.append(
                    (
                        q,
                        None,
                        False,
                        [v["title"] for v in ans.retrieved[:2]],
                        ans.text[:160],
                    )
                )
            rows.append({"question": q, "gold": None, "refused": ans.refused})
    corpus_sha256 = hashlib.sha256(
        json.dumps(
            [[d.title, d.source, d.sections[0].text] for d in docs],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    return {
        "corpus_sha256": corpus_sha256,
        "documents": len(docs),
        "chunks": len(chunks),
        "prompts": len(prompts),
        "retrieval_hit_counts_at1_at5": stats,
        "expected_source_cited": citation,
        "correct_refusals": refusal,
        "false_refusals": false_refusal,
        "failures": failures,
        "rows": rows,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
