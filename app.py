import streamlit as st
from build import main, R
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
main(); docs=json.loads((R/'outputs/vectors.json').read_text()); v=TfidfVectorizer(); X=v.fit_transform([d['text'] for d in docs]); st.title('LibraMind – Knowledge Base Q&A')
q=st.text_input('Ask about library, exams or leave')
if q:
 scores=cosine_similarity(v.transform([q]),X)[0]; i=int(scores.argmax()); d=docs[i]
 if scores[i]<=0: st.write('No relevant information found.')
 else:
  st.write('Grounded handbook excerpt:',d['text']);st.caption(f"Source: {d['source']} | Page: {d['page']} | Score: {scores[i]:.3f}")
