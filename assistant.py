"""Core logic of the Product Support Assistant (retrieval-augmented answering).

1. Load the product manuals and split them into sections ("chunks").
2. Turn each section and each question into TF-IDF vectors.
3. Rank sections by cosine similarity to the question (retrieval).
4. Answer:
   - Local mode (default, offline): pick the most relevant sentences from the top section.
   - Claude mode (optional, needs ANTHROPIC_API_KEY): Claude writes an answer
     using ONLY the retrieved sections. If Claude fails, fall back to local mode.
"""
import os
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).parent / "data"
MANUALS_DIR = DATA_DIR / "manuals"
MIN_SCORE = 0.08  # below this, the assistant says it does not know

# Query expansion: everyday words customers use -> words the manuals use.
SYNONYMS = {
    "build": "assemble assembly", "put together": "assemble assembly",
    "wobbly": "wobble wobbling", "loose": "wobble tighten bolts",
    "delivery": "shipping", "deliver": "shipping", "arrive": "shipping delivery",
    "wet": "water", "rain": "water leaks", "drip": "leaks water",
    "fade": "fading sun", "lock": "locking padlock", "sit": "bench seat",
    "weight": "supports lb", "refund": "returns", "return": "returns",
    "drag": "moving", "wind": "wind anchor", "broken": "damaged replacement",
}


def expand_query(question: str) -> str:
    q = question.lower()
    return question + " " + " ".join(v for k, v in SYNONYMS.items() if k in q)


def load_chunks() -> pd.DataFrame:
    """Split every manual into one chunk per '## Section'."""
    rows = []
    for path in sorted(MANUALS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = re.search(r"^# (.+)$", text, re.M).group(1).strip()
        title = title.replace(",", "")
        for block in re.split(r"^## ", text, flags=re.M)[1:]:
            heading, _, body = block.partition("\n")
            rows.append({
                "manual": title,
                "section": heading.strip(),
                "source": f"{title} > {heading.strip()}",
                "text": body.strip(),
            })
    return pd.DataFrame(rows)


class SupportAssistant:
    def __init__(self, chunks: pd.DataFrame):
        self.chunks = chunks.reset_index(drop=True)
        # Search text = manual title + section heading + body.
        docs = self.chunks["manual"] + " " + self.chunks["section"] + " " + self.chunks["text"]
        # Word matching + character matching (so "wobbly" also matches "wobbling").
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                          sublinear_tf=True)
        self.char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                               sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(docs)
        self.char_matrix = self.char_vectorizer.fit_transform(docs)

    def search(self, question: str, k: int = 3) -> pd.DataFrame:
        q = expand_query(question)
        word = cosine_similarity(self.vectorizer.transform([q]), self.matrix)[0]
        char = cosine_similarity(self.char_vectorizer.transform([q]), self.char_matrix)[0]
        # Require at least some real word overlap, otherwise char-matching alone
        # would "find" something for any question.
        scores = (word + char) / 2 * (word.max() > 0)
        top = scores.argsort()[::-1][:k]
        res = self.chunks.iloc[top].copy()
        res["score"] = scores[top].round(3)
        return res.reset_index(drop=True)

    def answer_local(self, question: str, hits: pd.DataFrame) -> str:
        """Extractive answer from the best section: all of it if short,
        otherwise its 3 sentences most similar to the question, in original order."""
        sentences = re.split(r"(?<=[.!?])\s+", hits.iloc[0]["text"])
        if len(sentences) <= 4:
            return " ".join(sentences)
        sims = cosine_similarity(self.vectorizer.transform([question]),
                                 self.vectorizer.transform(sentences))[0]
        keep = sorted(sims.argsort()[::-1][:3])  # keep original order
        return " ".join(sentences[i] for i in keep)

    def answer_claude(self, question: str, hits: pd.DataFrame) -> str:
        import anthropic

        context = "\n\n".join(f"[{r.source}]\n{r.text}" for r in hits.itertuples())
        msg = anthropic.Anthropic().messages.create(
            model=os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5"),
            max_tokens=400,
            system=("You are a friendly customer support assistant for outdoor products. "
                    "Answer ONLY from the manual sections provided. If they do not contain "
                    "the answer, say you don't know and suggest contacting support. "
                    "Keep answers to 2-4 sentences."),
            messages=[{"role": "user",
                       "content": f"Manual sections:\n{context}\n\nQuestion: {question}"}],
        )
        return msg.content[0].text

    def ask(self, question: str, use_claude: bool = False) -> dict:
        hits = self.search(question)
        if hits.iloc[0]["score"] < MIN_SCORE:
            return {"answer": "I couldn't find this in the product manuals. "
                              "Please contact customer support.",
                    "engine": "None (no match)", "hits": hits, "found": False}
        if use_claude:
            try:
                return {"answer": self.answer_claude(question, hits), "engine": "Claude",
                        "hits": hits, "found": True}
            except Exception as e:  # never break the demo
                note = f" (Claude unavailable: {type(e).__name__}, used local mode)"
                return {"answer": self.answer_local(question, hits),
                        "engine": "Local" + note, "hits": hits, "found": True}
        return {"answer": self.answer_local(question, hits), "engine": "Local",
                "hits": hits, "found": True}


def evaluate(assistant: SupportAssistant, filename: str = "test_questions.csv") -> dict:
    """For each test question, is the correct manual section ranked 1st, or in the top 3?"""
    tests = pd.read_csv(DATA_DIR / filename)
    rows = []
    for t in tests.itertuples():
        hits = assistant.search(t.question, k=3)
        sources = list(hits["source"])
        rows.append({
            "question": t.question,
            "expected": t.expected_source,
            "retrieved_1st": sources[0],
            "top1_correct": sources[0] == t.expected_source,
            "top3_correct": t.expected_source in sources,
        })
    d = pd.DataFrame(rows)
    return {"top1": d["top1_correct"].mean(), "top3": d["top3_correct"].mean(), "details": d}
