# debug_rag_test.py
import os, traceback, sys
sys.path.append('.')   # ensure project root on path

# try to import rag module
try:
    import importlib
    import src.rag as rag
    importlib.reload(rag)
except Exception as e:
    print("ERROR importing src.rag:", e)
    traceback.print_exc()
    rag = None

print("=== Debug run for RAG ===")
print("Current dir:", os.getcwd())
print("Python:", sys.version.splitlines()[0])
print("GROQ_API_KEY set?:", bool(os.environ.get("GROQ_API_KEY")))
if rag:
    print("GROQ_API_URL in rag:", getattr(rag, "GROQ_API_URL", "MISSING"))

q = "What is the leave policy?"

# call tiny and short if rag imported
if rag:
    try:
        print("\nCalling answer_query(mode='tiny') ...")
        res = rag.answer_query(q, mode="tiny")
        print("RESULT (tiny):", res)
    except Exception as e:
        print("EXCEPTION during tiny mode:", e)
        traceback.print_exc()

    try:
        print("\nCalling answer_query(mode='short') ...")
        res2 = rag.answer_query(q, mode="short")
        print("RESULT (short):", res2)
    except Exception as e:
        print("EXCEPTION during short mode:", e)
        traceback.print_exc()

# Local retrieval fallback test
try:
    from src.retriever import retrieve
    from src.reranker import rerank
    print("\nTesting local retrieval + rerank (no API)...")
    cand = retrieve(q, k=5)
    ranked = rerank(q, cand)
    print("Top retrieved chunk id:", ranked[0]["id"])
    print("Top retrieved chunk (first 400 chars):")
    print(ranked[0]["text"][:400].replace("\n", " "))
except Exception as e:
    print("EXCEPTION retrieving locally:", e)
    traceback.print_exc()
