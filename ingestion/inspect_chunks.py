import os
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_HOST = os.getenv("PINECONE_HOST")
INDEX_NAME = os.getenv("PINECONE_INDEX")

# Init Pinecone (Serverless)
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(host=PINECONE_HOST)

# User input
namespace = input("Enter namespace to inspect: ").strip()
limit = int(input("How many chunks to preview? (default 5): ") or 5)

print(f"\n🔍 Inspecting {limit} chunks from namespace: '{namespace}' in index '{INDEX_NAME}'")

# Query with dummy vector
results = index.query(
    namespace=namespace,
    vector=[0] * 1024,   # serverless requires correct dimension
    top_k=limit,
    include_metadata=True,
    include_values=False
)

matches = results.get("matches", [])

if not matches:
    print(f"⚠️ No chunks found in namespace '{namespace}'.")
else:
    for idx, match in enumerate(matches, start=1):
        meta = match.get("metadata", {})
        text = meta.get("text", "")

        print(f"\n--- 🧩 Chunk {idx}/{limit} ---")
        print(f"📜 Text:\n{text[:500]}{'...' if len(text) > 500 else ''}")
        print(f"🏷️ Metadata:\n{meta}")
        print("-" * 80)

