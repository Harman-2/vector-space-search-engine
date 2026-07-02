from P1 import ToySearchEngine

def run_demo():
    print("Initializing Search Engine Pipeline...")
    engine = ToySearchEngine(corpus_root='./US_Inaugural_Addresses')
    print(f"Successfully indexed {engine.N} documents.\n")

    sample_queries = [
        "pleasing people",
        "foreign government",
        "public rights",
        "texas government",
        "states laws"
    ]

    print("--- Running Test Evaluation Queries ---")
    for q in sample_queries:
        doc, score = engine.query(q)
        print(f"Query: '{q}'")
        print(f"  └─ Best Match: {doc} (Cosine Similarity: {score:.12f})\n")

if __name__ == "__main__":
    run_demo()
