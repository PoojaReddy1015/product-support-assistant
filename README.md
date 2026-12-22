# Product Support Assistant

An AI assistant that answers customer questions about outdoor products (a storage shed, a deck box, patio chairs, and the warranty and returns policy). It finds the relevant section of the product manuals and answers from it, **always showing the source**. If the manuals don't contain the answer, it says so instead of guessing.

All products, manuals and questions are made up for this demo.

## How it works (Retrieval-Augmented Generation, "RAG")
1. **Split:** each manual in `data/manuals/` is split into sections, giving 27 in total.
2. **Search:** the question and every section are turned into TF-IDF vectors, using both word matching and character matching (so "wobbly" also matches "wobbling"). A small synonym list maps customer words to manual words, such as "build" to "assembly". Sections are ranked by cosine similarity.
3. **Answer:**
   - **Local mode (default, offline):** returns the most relevant sentences from the best section.
   - **Claude mode (optional):** with `ANTHROPIC_API_KEY` set, Claude writes a friendly answer using only the retrieved sections. If Claude fails, the app falls back to local mode.
4. **Safety:** if nothing matches well enough, it replies "I couldn't find this in the product manuals" rather than inventing an answer.

## How it was checked
Each test question has a known correct manual section:
- **Development set (30 questions):** used while improving the search. 100% correct.
- **Held-out set (15 questions):** written after tuning and never used for tuning. The correct section was ranked 1st **87%** of the time and was in the top 3 **100%** of the time.

## Project structure
```
support-assistant/
├── app.py                     # Streamlit web app (3 tabs)
├── assistant.py               # search, answering, evaluation
├── requirements.txt
├── .streamlit/config.toml     # hides the Streamlit developer menu
└── data/
    ├── manuals/               # 4 made-up product manuals (Markdown)
    ├── test_questions.csv     # 30 development questions + answers
    └── holdout_questions.csv  # 15 held-out questions + answers
```

## Run it
Requires Python 3.9 or later.

Windows:
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Mac/Linux:
```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
The app opens at http://localhost:8501. Press Ctrl+C in the terminal to stop it.
"# product-support-assistant" 
"# product-support-assistant" 
