from langchain_community.vectorstores import Chroma
from config import CHROMA_DIR


def get_vectorstore(embedding_function):
    return Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embedding_function)


def add_documents_to_store(texts, metadatas, embedding_function):
    vs = Chroma.from_texts(
        texts=texts,
        embedding=embedding_function,
        metadatas=metadatas,
        persist_directory=str(CHROMA_DIR),
    )
    vs.persist()
    return vs
