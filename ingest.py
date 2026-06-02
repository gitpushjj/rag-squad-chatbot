import os
import time
from datasets import load_dataset
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from tqdm.auto import tqdm


load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = "ai-agent"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
VECTOR_DIMENSION = 384


def load_squad_data():
    data = load_dataset("squad", split="train")
    df = data.to_pandas()

    # Keep only one row per unique context
    df.drop_duplicates(subset="context", keep="first", inplace=True)

    return df


def create_index_if_not_exists(pc):
    existing_indexes = pc.list_indexes().names()

    if INDEX_NAME not in existing_indexes:
        pc.create_index(
            name=INDEX_NAME,
            dimension=VECTOR_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )

        # Give Pinecone a short time to initialize the index
        time.sleep(10)


def upsert_documents(index, df, model, sample_size=1000, batch_size=100):
    df_sample = df.sample(sample_size, random_state=45)

    for i in tqdm(range(0, len(df_sample), batch_size)):
        i_end = min(i + batch_size, len(df_sample))
        batch = df_sample.iloc[i:i_end]

        metadata = [
            {
                "title": row["title"],
                "context": row["context"]
            }
            for _, row in batch.iterrows()
        ]

        docs = batch["context"].tolist()
        embeddings = model.encode(docs, show_progress_bar=False).tolist()
        ids = batch["id"].tolist()

        vectors = list(zip(ids, embeddings, metadata))

        index.upsert(vectors=vectors)


def main():
    if not PINECONE_API_KEY:
        raise ValueError("PINECONE_API_KEY is missing. Add it to your .env file.")

    print("Loading SQuAD dataset...")
    df = load_squad_data()
    print(f"Dataset shape after removing duplicate contexts: {df.shape}")

    print("Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

    test_vector = model.encode("Testing vector dimension")
    print(f"Embedding dimension: {len(test_vector)}")

    print("Connecting to Pinecone...")
    pc = Pinecone(api_key=PINECONE_API_KEY)

    print("Creating index if it does not exist...")
    create_index_if_not_exists(pc)

    index = pc.Index(INDEX_NAME)

    print("Uploading documents to Pinecone...")
    upsert_documents(index, df, model)

    print("Indexing complete.")


if __name__ == "__main__":
    main()