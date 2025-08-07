import os
import logging
import tempfile
import shutil
from google.cloud import storage

from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

logger = logging.getLogger(__name__)

# Initialize GCS client (moved here for modularity, but still needs to be instantiated once)
gcs_client = None # Will be initialized on first use or by main.py
def _get_gcs_client():
    global gcs_client
    if gcs_client is None:
        try:
            gcs_client = storage.Client()
            logger.info("GCS client initialized in vector_store_manager.")
        except Exception as e:
            logger.error(f"Failed to initialize GCS client in vector_store_manager: {e}.")
            raise
    return gcs_client

def initialize_embeddings():
    """Initializes and returns the HuggingFaceEmbeddings model."""
    EMBEDDINGS_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL_NAME)
    logger.info(f"HuggingFaceEmbeddings model initialized: {EMBEDDINGS_MODEL_NAME}")
    return embeddings

def save_faiss_index_to_gcs(video_id: str, full_transcript: str, gcs_bucket_name: str, embeddings_model: HuggingFaceEmbeddings) -> FAISS:
    """
    Chunks the text, creates a FAISS index, and saves it to Google Cloud Storage.

    Args:
        video_id: The ID of the video.
        full_transcript: The complete transcribed text.
        gcs_bucket_name: The name of the GCS bucket.
        embeddings_model: The initialized HuggingFaceEmbeddings model.

    Returns:
        The created FAISS vector store.
    """
    logger.info(f"Chunking text and creating FAISS index for video {video_id}.")
    text_splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    texts = text_splitter.create_documents([full_transcript])
    logger.info(f"Transcript split into {len(texts)} chunks.")

    docsearch = FAISS.from_documents(texts, embeddings_model)
    logger.info(f"FAISS index created for video {video_id}.")

    # Save to GCS
    blob_prefix = f"faiss_indexes/{video_id}/"
    gcs_bucket = _get_gcs_client().bucket(gcs_bucket_name)
    
    with tempfile.TemporaryDirectory() as temp_dir:
        docsearch.save_local(temp_dir, index_name="temp_faiss_index")
        
        for filename in os.listdir(temp_dir):
            local_file_path = os.path.join(temp_dir, filename)
            gcs_blob_path = f"{blob_prefix}{filename}" # Store in a subfolder in GCS
            blob = gcs_bucket.blob(gcs_blob_path)
            blob.upload_from_filename(local_file_path)
            logger.info(f"Uploaded {local_file_path} to gs://{gcs_bucket_name}/{gcs_blob_path}")
    logger.info(f"FAISS index for video {video_id} saved to GCS.")
    return docsearch

def load_faiss_index_from_gcs(video_id: str, gcs_bucket_name: str, embeddings_model: HuggingFaceEmbeddings) -> FAISS:
    """
    Loads a FAISS index from Google Cloud Storage.

    Args:
        video_id: The ID of the video.
        gcs_bucket_name: The name of the GCS bucket.
        embeddings_model: The initialized HuggingFaceEmbeddings model.

    Returns:
        The loaded FAISS vector store.

    Raises:
        FileNotFoundError: If the index is not found in GCS.
        Exception: For other loading errors.
    """
    blob_prefix = f"faiss_indexes/{video_id}/"
    gcs_bucket = _get_gcs_client().bucket(gcs_bucket_name)
    
    temp_dir = tempfile.mkdtemp()
    logger.info(f"Created temporary directory for FAISS download: {temp_dir}")

    try:
        blobs = gcs_client.list_blobs(gcs_bucket_name, prefix=blob_prefix)
        found_files = []
        for blob in blobs:
            # Construct local file path, ensuring directory structure is maintained if any
            relative_path = os.path.relpath(blob.name, blob_prefix)
            local_file_path = os.path.join(temp_dir, relative_path)
            os.makedirs(os.path.dirname(local_file_path), exist_ok=True)
            
            blob.download_to_filename(local_file_path)
            found_files.append(local_file_path)
            logger.info(f"Downloaded gs://{gcs_bucket_name}/{blob.name} to {local_file_path}")

        if not found_files:
            raise FileNotFoundError(f"No FAISS index files found for video {video_id} in GCS at {blob_prefix}.")
        
        docsearch = FAISS.load_local(temp_dir, embeddings_model, allow_dangerous_deserialization=True)
        logger.info(f"FAISS index for video {video_id} loaded from GCS.")
        return docsearch
    finally:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
            logger.info(f"Cleaned up temporary directory: {temp_dir}")

