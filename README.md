# FIA 2027 Formula 1 Szabalyzat-asszisztens (RAG Rendszer)

Ez a projekt a *Mesterséges Intelligencia Alkalmazási Területei* tantárgy féléves feladataként készült. A rendszer egy visszakereséssel bővített generáló (*RAG - Retrieval-Augmented Generation*) architektúrát valósít meg, amely a hivatalos *2027-es FIA Formula 1 Sporting (Section B) és Technical (Section C) Regulations* PDF-dokumentumok alapján válaszol szabályzati kérdésekre pontos cikkelyhivatkozásokkal.

## Architektúra és Alkalmazott Technológiák
* *Adatforrás:* FIA 2027 Formula 1 Regulations - Section B [Sporting] (Issue 02) & Section C [Technical] (Issue 05)
* *Szövegdarabolás (Chunking):* Cikkely-tudatos RecursiveCharacterTextSplitter (chunk_size=1100, chunk_overlap=220)
* *Embedding modell:* sentence-transformers/all-MiniLM-L6-v2
* *Vektortár:* FAISS (k=5 visszakeresés)
* *Generatív nyelvi modell:* Lokálisan futtatott Llama-3.1-8B (Ollama keretrendszerben, temperature=0.1)
* *Kiértékelés:* Összehasonlítás *BM25* kulcsszavas visszakeresési alapvonallal (Recall@5), valamint *RAG nélküli (Zero-shot) Llama-3.1-8B* alapvonallal.

---

## Telepítés és Futtatás

### 1. Előfeltételek (Mindkét platformon)
1. Telepítsd az [Ollama](https://ollama.com/) keretrendszert, és töltsd le a nyelvi modellt: ollama pull llama3.1:8b
2. Helyezd el a hivatalos FIA 2027-es Section B [Sporting](https://www.fia.com/regulation/category/110) és Section C [Technical](https://www.fia.com/regulation/category/110) PDF dokumentumokat a projekt data/ mappájában.

### 2. macOS (Apple Silicon - M1/M2/M3/M4)
A kód alapértelmezetten az Apple Silicon hardveres gyorsítását (device="mps") használja az embedding modellhez.

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    python f1_rag_pipeline.py

### 3. Windows (PowerShell / Command Prompt)
1. Virtuális környezet létrehozása, aktiválása és csomagok telepítése:

    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

2. Nyisd meg a f1_rag_pipeline.py fájlt, és a build_retrievers függvényben írd át az mps eszközt cpu`-ra (vagy NVIDIA GPU esetén cuda`-ra):

    model_kwargs={"device": "cpu"}

3. Futtatás:

    python f1_rag_pipeline.py

---

## Kimenet
A futás során a program lefuttat egy élő demó lekérdezést a terminálban, majd kiértékeli a rendszert 12 hitelesített szabályzati kérdésen, és a részletes eredményeket elmenti a f1_2027_evaluation_results.csv fájlba.
