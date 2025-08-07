import logging
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS # For type hinting

logger = logging.getLogger(__name__)

# Groq LLM model name
GROQ_MODEL_NAME = "llama3-8b-8192" # A good balance of speed and capability for many tasks

def initialize_llm_chain(groq_api_key: str):
    """Initializes and returns the Groq LLM instance."""
    if not groq_api_key:
        logger.error("GROQ_API_KEY is not provided. Groq LLM will not be initialized.")
        return None # Or raise an error
    
    llm = ChatGroq(temperature=0, groq_api_key=groq_api_key, model_name=GROQ_MODEL_NAME)
    logger.info(f"Groq LLM initialized with model: {GROQ_MODEL_NAME}")
    return llm

def get_qa_chain(llm_instance: ChatGroq, docsearch: FAISS):
    """
    Creates and returns a RetrievalQA chain for question answering.

    Args:
        llm_instance: The initialized Groq LLM instance.
        docsearch: The FAISS vector store for retrieval.

    Returns:
        A Langchain RetrievalQA chain.
    """
    if llm_instance is None:
        raise ValueError("LLM instance is not initialized. Cannot create QA chain.")

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant that answers questions based on the provided video transcript snippets. If the answer is not in the snippets, state that you don't have enough information."),
        ("human", "Context: {context}\n\nQuestion: {question}")
    ])

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm_instance,
        chain_type="stuff", # 'stuff' chain type sends all retrieved documents to the LLM at once.
        retriever=docsearch.as_retriever(),
        return_source_documents=True, # To show which part of the transcript was used
        chain_type_kwargs={"prompt": qa_prompt}
    )
    logger.info("RetrievalQA chain created.")
    return qa_chain
