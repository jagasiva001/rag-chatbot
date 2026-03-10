from transformers import AutoTokenizer, T5ForConditionalGeneration, pipeline
from retriever.retriever import get_retriever
from config import GENERATION_MODEL_NAME


class SimpleRAGChain:
    def __init__(self):
        self.retriever = get_retriever()
        self.tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL_NAME)
        self.model = T5ForConditionalGeneration.from_pretrained(GENERATION_MODEL_NAME)
        
    def invoke(self, inputs):
        query = inputs["input"]
        
        # Retrieve relevant documents
        docs = self.retriever.invoke(query)
        
        # Combine context
        context = "\n\n".join([doc.page_content for doc in docs])
        
        # Create prompt
        prompt = f"""you have a resume you have to answer questions only related to the resume you have given dont halucinate be precises in what you are answering if you dont know the answer just say no.

Context:
{context}

Question: {query}

Answer:"""
        
        # Generate answer
        inputs_encoded = self.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        outputs = self.model.generate(
            inputs_encoded["input_ids"],
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id
        )
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return {
            "answer": answer,
            "context": docs
        }


def get_rag_chain():
    return SimpleRAGChain()
