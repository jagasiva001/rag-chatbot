from langchain_community.embeddings import SentenceTransformerEmbeddings
from config import EMBEDDING_MODEL_NAME


def get_embedding_model():
    return SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL_NAME)
