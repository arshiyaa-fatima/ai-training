import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# --- TASK 1: Setup & Embedding Generation ---
knowledge_base = [
    "To reset your password, click 'Forgot Password' on the login page and check your email.",
    "You can download your monthly billing invoices from the Billing & Plans section in account settings.",
    "If your account is locked after multiple failed login attempts, wait 15 minutes or contact support.",
    "To update your credit card or payment method, navigate to Settings > Billing > Payment Methods.",
    "Two-factor authentication (2FA) can be enabled under Security Settings using an authenticator app.",
    "To permanently delete your account and personal data, submit a request via the Privacy tab.",
    "Refund requests must be submitted within 14 days of your subscription renewal date.",
    "If you are not receiving verification emails, check your spam folder and whitelist our domain.",
    "You can upgrade or downgrade your subscription tier anytime from the Manage Plan dashboard.",
    "Single Sign-On (SSO) login issues usually occur when your organization's SAML certificate expires."
]

print("Loading model 'all-MiniLM-L6-v2'...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings and ensure float32 dtype for FAISS compatibility
embeddings = model.encode(knowledge_base)
embeddings = np.array(embeddings, dtype="float32")

print(f"Task 1 - Embedding matrix shape: {embeddings.shape}")  # Expected: (10, 384)

# --- TASK 2: Build a FAISS Index ---
dimension = embeddings.shape[1]  # 384
index = faiss.IndexFlatL2(dimension)

# Normalise embeddings in-place before adding
faiss.normalize_L2(embeddings)

# Add normalised vectors to the FAISS index
index.add(embeddings)
print(f"Task 2 - Total vectors stored in index: {index.ntotal}\n")

# --- TASK 3: Semantic Search with FAISS ---
def search_knowledge_base(query: str, k: int = 3):
    # 1. Embed query and cast to 2D float32 array of shape (1, 384)
    query_vector = model.encode([query])
    query_vector = np.array(query_vector, dtype="float32")
    
    # 2. Normalise query vector
    faiss.normalize_L2(query_vector)
    
    # 3. Search Top-k results
    distances, indices = index.search(query_vector, k=k)
    
    # 4. Display formatted results
    print(f"\nQuery: '{query}'")
    print("-" * 85)
    print(f"{'Rank':<6} | {'Score (L2 Dist)':<16} | {'Matched Sentence'}")
    print("-" * 85)
    for rank, (score, idx) in enumerate(zip(distances[0], indices[0]), start=1):
        print(f"{rank:<6} | {score:<16.4f} | {knowledge_base[idx]}")
    print("-" * 85)

# Run at least 3 test queries and show outputs
print("=== Task 3: Running 3 Test Queries ===")
test_queries = [
    "I forgot my credentials and cannot sign in",
    "Where can I find my payment receipts and change my card?",
    "How do I cancel my plan and get my money back?"
]

for q in test_queries:
    search_knowledge_base(q, k=3)

# --- TASK 4: Interactive CLI ---
def run_cli():
    print("\n=== Task 4: Interactive Semantic Search CLI ===")
    print("Type your support question below (or type 'exit' to quit).")
    
    while True:
        user_query = input("\nEnter query: ").strip()
        
        if user_query.lower() == "exit":
            print("Exiting semantic search engine. Goodbye!")
            break
        if not user_query:
            print("Please enter a non-empty query.")
            continue
            
        search_knowledge_base(user_query, k=3)

if __name__ == "__main__":
    run_cli()
