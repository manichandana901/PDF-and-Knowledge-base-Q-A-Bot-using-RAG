from pathlib import Path
import json,csv,re
import fitz
from reportlab.pdfgen import canvas
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
R=Path(__file__).parent; D=R/'documents'; O=R/'outputs'
def tokens(s): return re.findall(r"[A-Za-z0-9']+",s.lower())
def chunks(t):
 w=t.split(); return [(i,' '.join(w[i:i+40])) for i in range(0,len(w),30) if i==0 or i<len(w) and i+10<len(w)]
def main():
 O.mkdir(exist_ok=True)
 docs=[]; manifest=[]
 for f in sorted(D.iterdir()):
  if f.suffix=='.txt': pages=[f.read_text()]
  elif f.suffix=='.pdf':
   with fitz.open(f) as p: pages=[x.get_text() for x in p]
   (O/'pdf_extracted.txt').write_text('\n'.join(pages))
  else: continue
  manifest.append(dict(filename=f.name,source_id=f.stem,publication_date='2026-12-01',allowed_audience='Public',extraction_status='extracted' if all(x.strip() for x in pages) else 'empty page'))
  for page,t in enumerate(pages,1):
   for offset,c in chunks(t): docs.append(dict(text=c,source=f.stem,page=page,offset=offset))
 (O/'manifest.json').write_text(json.dumps(manifest,indent=2))
 v=TfidfVectorizer(); X=v.fit_transform([d['text'] for d in docs]); (O/'vectors.json').write_text(json.dumps([dict(d,vector=X[i].toarray()[0].tolist()) for i,d in enumerate(docs)],indent=2))
 def query(q):
  if not tokens(q): return None
  scores=cosine_similarity(v.transform([q]),X)[0]; i=int(scores.argmax()); return dict(docs[i],score=float(scores[i])) if scores[i]>0 else None
 (O/'query_record.json').write_text(json.dumps(query('How many days annual leave can staff request?'),indent=2))
 rows=[]
 for name,q,expected in [('leave','annual leave','leave'),('exam','exam identification','exam'),('library','library books','library'),('empty','','none'),('unknown','xyzzyq','none'),('duplicate','library books','library')]:
  r=query(q); actual=r['source'].split('_')[0] if r else 'none'; rows.append([name,expected,actual,'PASS' if actual==expected else 'FAIL'])
 with (O/'evaluation.csv').open('w') as f:
  w=csv.writer(f); w.writerow(['test','expected','actual','result']);w.writerows(rows)
 sample=' '.join('word'+str(i) for i in range(100)); (O/'chunk_offsets.txt').write_text(str([(i,len(t.split())) for i,t in chunks(sample)]))
if __name__=='__main__':main()
