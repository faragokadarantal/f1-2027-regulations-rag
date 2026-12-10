import os
import time
import pandas as pd
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. KONFIGURÁCIÓ
DATA_DIR = "./data" 
FAISS_INDEX_PATH = "./faiss_f1_2027_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "llama3.1:8b"  #llama3.2:3b

# 2. ADATBETÖLTÉS ÉS CHUNKING
def load_and_chunk_documents():
    print("2027-es FIA F1 PDF dokumentumok betöltése...")
    loader = PyPDFDirectoryLoader(DATA_DIR)
    docs = loader.load()
    print(f"Betöltött oldalak száma összesen: {len(docs)}")

    # A PDFek cikkelystruktúrájához (ARTICLE B1, B1.1, C4.1 stb.) igazított darabolás
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1100,
        chunk_overlap=220,
        separators=[
            "\nARTICLE B", "\nARTICLE C",
            "\nArticle B", "\nArticle C",
            "\nB1.", "\nB2.", "\nB3.", "\nB4.", "\nB5.", "\nB6.", "\nB7.", "\nB8.", "\nB9.", "\nB10.", "\nB11.",
            "\nC1.", "\nC2.", "\nC3.", "\nC4.", "\nC5.", "\nC6.", "\nC7.", "\nC8.", "\nC9.", "\nC10.", "\nC11.", "\nC12.", "\nC13.", "\nC14.", "\nC15.", "\nC16.", "\nC17.", "\nC18.",
            "\nAPPENDIX ",
            "\n\n", "\n", " ", ""
        ]
    )
    chunks = text_splitter.split_documents(docs)
    
    # Metaadatok tisztítása
    for chunk in chunks:
        source_file = os.path.basename(chunk.metadata.get("source", "Ismeretlen"))
        page_num = chunk.metadata.get("page", 0) + 1
        
        if "Section B" in source_file or "Sporting" in source_file:
            doc_label = "FIA 2027 Sporting Regulations (Section B)"
        elif "Section C" in source_file or "Technical" in source_file:
            doc_label = "FIA 2027 Technical Regulations (Section C)"
        else:
            doc_label = source_file
            
        chunk.metadata["citation"] = f"{doc_label}, PDF oldal: {page_num}"
        
    print(f"Létrehozott szövegrészletek (chunks) száma: {len(chunks)}")
    return chunks

# 3. VEKTORTÁR ÉS BM25 ALAPVONAL ÉPÍTÉSE
def build_retrievers(chunks):
    print("Embedding modell betöltése (all-MiniLM-L6-v2) Apple Silicon MPS gyorsítással...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "mps"}
    )

    if os.path.exists(FAISS_INDEX_PATH):
        print("Meglévő FAISS index betöltése...")
        vectorstore = FAISS.load_local(
            FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True
        )
    else:
        print("FAISS vektortár építése (ez eltarthat ~15-30 másodpercig)...")
        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(FAISS_INDEX_PATH)

    # Top-5 találatot adunk át a kontextusba a nagyobb pontosságért
    faiss_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    
    print("BM25 kulcsszavas alapvonal építése...")
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 5

    return faiss_retriever, bm25_retriever

# 4. RAG ÉS BASELINE LÁNCOK DEFINIÁLÁSA
def setup_chains(faiss_retriever):
    llm = ChatOllama(model=LLM_MODEL, temperature=0.1)

    # A) RAG nélküli (Zero-shot) alapvonal
    no_rag_prompt = ChatPromptTemplate.from_template(
        "You are a Formula 1 rules expert. Answer the following question about the 2027 FIA F1 regulations "
        "(Section B Sporting and Section C Technical) and cite the exact Article number (e.g., B8.2.2 or C4.1) "
        "if you know it. If unsure, state so.\n\nQuestion: {question}"
    )
    no_rag_chain = no_rag_prompt | llm | StrOutputParser()

    # B) Teljes RAG lánc szigorú forráshivatkozással
    rag_prompt = ChatPromptTemplate.from_template(
        "You are an official FIA Formula 1 Steward and Technical Delegate assistant. "
        "Answer the question STRICTLY based on the provided context from the 2027 FIA F1 Regulations. "
        "You MUST cite the exact Article number (e.g., Article B8.2.2, Article C4.1) and the source section/page "
        "from the context. If the answer is not in the context, say 'I cannot find this in the provided regulations.' "
        "Do not guess or use outdated rules from previous seasons.\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer with exact Article citations:"
    )

    def format_docs(docs):
        formatted = []
        for doc in docs:
            formatted.append(f"[Forrás: {doc.metadata['citation']}]\n{doc.page_content}")
        return "\n\n---\n\n".join(formatted)

    rag_chain = (
        {"context": faiss_retriever | format_docs, "question": RunnablePassthrough()}
        | rag_prompt
        | llm
        | StrOutputParser()
    )

    return no_rag_chain, rag_chain

# 5. KIÉRTÉKELŐ MODUL (A KÉT LETÖLTÖTT 2027-ES PDF VALÓDI CIKKELYSZÁMAIVAL!)
def evaluate_systems(faiss_retriever, bm25_retriever, no_rag_chain, rag_chain):
    test_set = [
        # --- SECTION C (TECHNICAL REGULATIONS) ---
        {
            "question": "What is the minimum mass of a Formula 1 car during Qualifying and Sprint Qualifying sessions?",
            "expected_article": "C4.1",
            "expected_fact": "726kg"
        },
        {
            "question": "What is the minimum combined mass of the driver and Driver Ballast?",
            "expected_article": "C4.5.2",
            "expected_fact": "82kg"
        },
        {
            "question": "What is the maximum cubic capacity and cylinder configuration of the F1 internal combustion engine?",
            "expected_article": "C5.1",
            "expected_fact": "1600cc"
        },
        {
            "question": "What is the maximum electrical DC power of the ERS-K when Overtake is active during a Race?",
            "expected_article": "C5.2.8",
            "expected_fact": "350kW"
        },
        {
            "question": "What is the maximum rotational speed limit of the Turbo Charger in rpm?",
            "expected_article": "C5.3.6",
            "expected_fact": "150,000"
        },
        {
            "question": "What is the minimum overall mass of the complete Power Unit?",
            "expected_article": "C5.5.2",
            "expected_fact": "185"
        },
        # --- SECTION B (SPORTING REGULATIONS) ---
        {
            "question": "What is the Pit Lane speed limit and the fine per km/h for exceeding it in Free Practice?",
            "expected_article": "B1.6.3",
            "expected_fact": "80km/h"
        },
        {
            "question": "How many reprimands in a Championship result in a 10 grid place penalty for a driver?",
            "expected_article": "B1.9.5",
            "expected_fact": "five"
        },
        {
            "question": "What is the scheduled minimum race distance in kilometers for a standard Race and for Monaco?",
            "expected_article": "B2.5.2",
            "expected_fact": "290km"
        },
        {
            "question": "What is the maximum number of dry-weather tyre sets allocated to each driver in a Standard Format Competition?",
            "expected_article": "B6.2.4",
            "expected_fact": "13"
        },
        {
            "question": "When is only partial activation of Driver Adjustable Bodywork allowed?",
            "expected_article": "B7.1.2",
            "expected_fact": "Low Grip"
        },
        {
            "question": "How many engines (ICE), turbochargers (TC), and MGU-K units are allocated per driver in the base Championship limit?",
            "expected_article": "B8.2.2",
            "expected_fact": "3 engines"
        }
    ]

    results = []
    print("\n--- KIÉRTÉKELÉS INDÍTÁSA (12 tesztkérdésen) ---")

    for i, item in enumerate(test_set, 1):
        q = item["question"]
        exp_art = item["expected_article"]
        exp_fact = item["expected_fact"].lower()
        print(f"[{i}/{len(test_set)}] Kérdés vizsgálata: {exp_art}...")

        # 1. Retrieval összehasonlítás (Hit Rate @ 5)
        bm25_docs = bm25_retriever.invoke(q)
        faiss_docs = faiss_retriever.invoke(q)

        bm25_hit = any(exp_art in d.page_content for d in bm25_docs)
        faiss_hit = any(exp_art in d.page_content for d in faiss_docs)

        # 2. Generálás összehasonlítás (No-RAG vs RAG)
        t0 = time.time()
        ans_no_rag = no_rag_chain.invoke({"question": q})
        t_no_rag = round(time.time() - t0, 2)

        t0 = time.time()
        ans_rag = rag_chain.invoke(q)
        t_rag = round(time.time() - t0, 2)

        # Ellenőrizzük a cikkelyszám és a konkrét tényadat egyezését
        no_rag_art_ok = exp_art in ans_no_rag
        rag_art_ok = exp_art in ans_rag
        no_rag_fact_ok = exp_fact in ans_no_rag.lower()
        rag_fact_ok = exp_fact in ans_rag.lower()

        results.append({
            "Question": q,
            "Expected_Art": exp_art,
            "Expected_Fact": item["expected_fact"],
            "BM25_Hit@5": bm25_hit,
            "FAISS_Hit@5": faiss_hit,
            "NoRAG_Art_Match": no_rag_art_ok,
            "NoRAG_Fact_Match": no_rag_fact_ok,
            "RAG_Art_Match": rag_art_ok,
            "RAG_Fact_Match": rag_fact_ok,
            "NoRAG_Time_s": t_no_rag,
            "RAG_Time_s": t_rag,
            "NoRAG_Answer": ans_no_rag.replace("\n", " "),
            "RAG_Answer": ans_rag.replace("\n", " ")
        })

    df = pd.DataFrame(results)
    df.to_csv("f1_2027_evaluation_results.csv", index=False)
    
    print("\n================ ÖSSZESÍTETT EREDMÉNYEK ================")
    print(f"BM25 Retrieval Recall@5:   {df['BM25_Hit@5'].mean()*100:.1f}%")
    print(f"FAISS Retrieval Recall@5:  {df['FAISS_Hit@5'].mean()*100:.1f}%")
    print("-" * 55)
    print(f"No-RAG Cikkely Pontosság:  {df['NoRAG_Art_Match'].mean()*100:.1f}%")
    print(f"RAG Cikkely Pontosság:     {df['RAG_Art_Match'].mean()*100:.1f}%")
    print("-" * 55)
    print(f"No-RAG Tényadat Pontosság: {df['NoRAG_Fact_Match'].mean()*100:.1f}%")
    print(f"RAG Tényadat Pontosság:    {df['RAG_Fact_Match'].mean()*100:.1f}%")
    print("-" * 55)
    print(f"Átlagos válaszidő (RAG):   {df['RAG_Time_s'].mean():.2f} mp")
    print("Részletes táblázat mentve: f1_2027_evaluation_results.csv")

if __name__ == "__main__":
    chunks = load_and_chunk_documents()
    faiss_ret, bm25_ret = build_retrievers(chunks)
    no_rag, rag = setup_chains(faiss_ret)
    
    # Interaktív bemutató kérdés (tökéletes a videóhoz!)
    demo_q = "What is the minimum mass of the car in Qualifying versus other sessions, and what happens if a Heat Hazard is declared?"
    print(f"\n--- ÉLŐ DEMÓ KÉRDÉS ---\nKérdés: {demo_q}\n")
    print("RAG Válasz:\n", rag.invoke(demo_q))
    
    # Teljes kiértékelés futtatása
    evaluate_systems(faiss_ret, bm25_ret, no_rag, rag)