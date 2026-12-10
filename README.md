# FIA 2027 Formula 1 Szabályzat-asszisztens (RAG Rendszer)

Ez a projekt a *Mesterséges Intelligencia Alkalmazási Területei* tantárgy féléves feladataként készült. A rendszer egy visszakereséssel bővített generáló (*RAG - Retrieval-Augmented Generation*) architektúrát valósít meg, amely a hivatalos *2027-es FIA Formula 1 Sporting (Section B) és Technical (Section C) Regulations* PDF-dokumentumok alapján válaszol szabályzati kérdésekre pontos cikkelyhivatkozásokkal.

## Architektúra és Alkalmazott Technológiák
* *Adatforrás:* FIA 2027 Formula 1 Regulations - Section B [Sporting] (Issue 02) & Section C [Technical] (Issue 05)
* *Szövegdarabolás (Chunking):* Cikkely-tudatos RecursiveCharacterTextSplitter (chunk_size=1100, chunk_overlap=220)
* *Embedding modell:* sentence-transformers/all-MiniLM-L6-v2 (Apple Silicon MPS gyorsítással)
* *Vektortár:* FAISS (k=5 visszakeresés)
* *Generatív nyelvi modell:* Lokálisan futtatott Llama-3.1-8B (Ollama keretrendszerben, temperature=0.1)
* *Kiértékelés:* Összehasonlítás BM25 kulcsszavas visszakeresési alapvonallal (Recall@5), valamint RAG nélküli (Zero-shot) Llama-3.1-8B alapvonallal.

## Telepítés és Futtatás (macOS / Apple Silicon)
1. Ollama modell letöltése: ollama pull llama3.1:8b
2. Virtuális környezet és csomagok: python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt
3. Hivatalos FIA 2027 PDF-ek elhelyezése a data/ mappában. (FIA 2027 F1 Regulations - Section C [Technical] - Iss 05 -  2026-12-10, FIA 2027 F1 Regulations - Section B [Sporting] - Iss 02 - 2026-12-10) --» https://www.fia.com/regulation/category/110
4. Futtatás: python f1_rag_pipeline.py
