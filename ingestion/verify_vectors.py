import os
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_HOST = os.getenv("PINECONE_HOST")
INDEX_NAME = os.getenv("PINECONE_INDEX")

# Initialize Pinecone (serverless)
pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(host=PINECONE_HOST)

# Show index statistics
print("📊 Current index stats:")
stats = index.describe_index_stats()
print(stats)

# --- Fetch example chunk ---
NAMESPACE = "Grab_A_Bite___Comprehensive_Faq__rag-ready_"

print(f"\n🔍 Fetching 1 vector from namespace '{NAMESPACE}'...")
result = index.query(
    namespace=NAMESPACE,
    vector=[0.1] * 1024,   # dummy vector
    top_k=1,
    include_metadata=True,
    include_values=False
)

print(result)
