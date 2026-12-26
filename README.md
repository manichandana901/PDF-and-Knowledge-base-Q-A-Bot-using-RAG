# LibraMind – PDF and Knowledge-base Q&A Bot

## Run
Python 3.10+: `pip install -r requirements.txt` then `python build.py` and `streamlit run app.py`.

## Architecture
Ingestion: TXT/PDF → extraction → 40-word chunks (10 overlap) → TF-IDF embeddings → vectors.json with source, page, offset and text.
Query: question → embedding → cosine similarity → matching excerpt and source. TF-IDF is a local sparse embedding baseline; no LLM is called. The UI returns extractive evidence, not generated prose.

## Leave comparison
General (illustrative, not executed): Leave is usually requested from a supervisor; allowances vary.
Grounded (executed retrieval): see outputs/query_record.json; fictional policy states 12 annual leave days and 5 working days advance notice. General answers cannot establish organization-specific rules.

## PDF inspection
The two-page PDF was generated for this project; all audiences may use it. Page 1 visually contains the Library Handbook heading and three lines; page 2 contains the Examination Handbook heading and three lines. Compare outputs/pdf_extracted.txt with documents/handbook.pdf: headings and lines present, no malformed content observed; PDF created as text, not scanned. This visual comparison was recorded from the authored layout; manual viewer inspection is still recommended.

## Chunking
100 synthetic tokens, 40-word windows, 10-word overlap; offsets in outputs/chunk_offsets.txt (zero-based). Example boundary: a sentence beginning at word 35 continues through word 45; overlap retains it in the next window. Actual 100-token test uses numbered words.

## Evaluation and limitations
See outputs/evaluation.csv for executed results. Six tests include empty, unknown and duplicate queries. Regression is a repeat of the same suite, not a separate post-fix run. Independent synthetic development and test queries are not fully separated. Check source metadata and sparse vectors in outputs/vectors.json; at least three chunks are stored. This is a lexical baseline, not semantic dense embedding or generative RAG. No hosted demo or screenshots are included.
