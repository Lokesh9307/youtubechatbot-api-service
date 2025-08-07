import os
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl
from typing import Dict, Any

# Import modules for different functionalities
from utils import get_youtube_video_id, retry
from audio_processor import download_youtube_audio
from transcriber import transcribe_audio_gcs
from vector_store import save_faiss_index_to_gcs, load_faiss_index_from_gcs, initialize_embeddings
from llm_qa import initialize_llm_chain, get_qa_chain

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Initialize FastAPI app
app = FastAPI(
    title="YouTube Chat Bot Backend (Modularized)",
    description="A FastAPI service to download YouTube video audio, transcribe it with Google Cloud Speech-to-Text, process with Langchain, store in GCS-backed FAISS, and chat using Groq LLM.",
    version="3.0.0"
)

# --- Environment Variables ---
# IMPORTANT: Replace 'your-youtube-chat-bot-bucket' with your actual GCS bucket name.
# Set this in your Cloud Run service environment variables.
GCS_BUCKET_NAME = os.getenv("GCS_BUCKET_NAME", "your-youtube-chat-bot-bucket")

# IMPORTANT: Get your Groq API Key from console.groq.com.
# Set this in your Cloud Run service environment variables.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    logging.error("GROQ_API_KEY environment variable not set. Groq LLM will not function.")
    # In a production app, you might raise an exception or handle this more gracefully.

# --- Global/Cached Objects ---
# In-memory cache for processed video data (FAISS indexes)
processed_videos: Dict[str, Any] = {}

# Initialize embeddings and LLM chain once at startup
embeddings_model = initialize_embeddings()
llm_chain = initialize_llm_chain(GROQ_API_KEY)

# --- Pydantic Models for Request and Response ---
class ProcessVideoRequest(BaseModel):
    youtube_url: HttpUrl

class ProcessVideoResponse(BaseModel):
    video_id: str
    status: str
    message: str

class ChatRequest(BaseModel):
    video_id: str
    question: str

class ChatResponse(BaseModel):
    answer: str
    source_content_preview: str = None

# --- API Endpoints ---

@app.post("/process_video", response_model=ProcessVideoResponse, summary="Process a YouTube video (download, transcribe, vectorize)")
async def process_youtube_video(request: ProcessVideoRequest):
    """
    Accepts a YouTube URL, downloads its audio, transcribes it using Google Cloud Speech-to-Text,
    chunks the text, creates vector embeddings, and stores the FAISS index in GCS.
    """
    temp_audio_file_path = None
    try:
        video_id = get_youtube_video_id(str(request.youtube_url))
        logging.info(f"Processing request for video ID: {video_id}")

        # Check if video is already processed and cached in memory or GCS
        if video_id in processed_videos:
            logging.info(f"Video {video_id} found in in-memory cache.")
            return ProcessVideoResponse(
                video_id=video_id,
                status="already_processed",
                message="Video has already been processed and is cached."
            )
        
        try:
            docsearch = load_faiss_index_from_gcs(video_id, GCS_BUCKET_NAME, embeddings_model)
            processed_videos[video_id] = docsearch # Cache it in memory
            logging.info(f"Video {video_id} loaded from GCS.")
            return ProcessVideoResponse(
                video_id=video_id,
                status="already_processed",
                message="Video has already been processed and loaded from GCS."
            )
        except FileNotFoundError:
            logging.info(f"FAISS index for video {video_id} not found in GCS. Proceeding with new processing.")
        except Exception as e:
            logging.error(f"Error loading FAISS index from GCS for {video_id}: {e}")
            # Continue to process if GCS load fails for other reasons

        # --- 1. Download YouTube Audio ---
        logging.info(f"Starting audio download for video ID: {video_id}")
        temp_audio_file_path = download_youtube_audio(str(request.youtube_url), video_id)
        logging.info(f"Audio downloaded to {temp_audio_file_path}")

        # --- 2. Transcribe Audio to Text using Google Cloud Speech-to-Text ---
        logging.info(f"Starting audio transcription for video ID: {video_id}")
        full_transcript = transcribe_audio_gcs(temp_audio_file_path)
        logging.info(f"Audio transcribed for video {video_id}. Length: {len(full_transcript)} characters.")

        if not full_transcript.strip():
            logging.warning(f"Transcribed text for video {video_id} is empty.")
            raise HTTPException(status_code=404, detail="Transcribed text is empty.")

        # --- 3. Chunk the text & Store chunks in Vector Database (FAISS + GCS) ---
        docsearch = save_faiss_index_to_gcs(video_id, full_transcript, GCS_BUCKET_NAME, embeddings_model)
        
        # Store the vector store in memory cache
        processed_videos[video_id] = docsearch

        return ProcessVideoResponse(
            video_id=video_id,
            status="processed",
            message="Video audio downloaded, transcribed, processed, and saved to GCS successfully."
        )

    except HTTPException:
        # Re-raise HTTPExceptions that were already caught and logged
        raise
    except Exception as e:
        logging.exception(f"An unexpected error occurred during video processing for {video_id}.")
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred during video processing: {e}")
    finally:
        # --- Clean up temporary audio file ---
        if temp_audio_file_path and os.path.exists(temp_audio_file_path):
            os.remove(temp_audio_file_path)
            logging.info(f"Cleaned up temporary audio file: {temp_audio_file_path}")


@app.post("/chat", response_model=ChatResponse, summary="Chat with a processed YouTube video")
async def chat_with_video(request: ChatRequest):
    """
    Allows users to ask questions about a previously processed YouTube video.
    Loads the vector store from GCS if not in cache.
    """
    video_id = request.video_id
    question = request.question
    logging.info(f"Chat request for video ID: {video_id}, Question: '{question}'")

    docsearch = None
    if video_id in processed_videos:
        docsearch = processed_videos[video_id]
        logging.info(f"Video {video_id} found in in-memory cache for chat.")
    else:
        try:
            docsearch = load_faiss_index_from_gcs(video_id, GCS_BUCKET_NAME, embeddings_model)
            processed_videos[video_id] = docsearch # Cache it in memory
            logging.info(f"Video {video_id} loaded from GCS for chat.")
        except FileNotFoundError:
            logging.warning(f"FAISS index for video {video_id} not found in GCS for chat.")
            raise HTTPException(status_code=404, detail="Video data not found. Please process the video first.")
        except Exception as e:
            logging.exception(f"Error loading FAISS index from GCS for video {video_id} during chat.")
            raise HTTPException(status_code=500, detail=f"Failed to load video data for chat: {e}")

    # Get the configured QA chain
    qa_chain = get_qa_chain(llm_chain, docsearch)

    try:
        result = qa_chain.invoke({"query": question})
        answer = result.get("result", "Could not find an answer based on the video content.")
        source_documents = result.get("source_documents", [])

        source_content_preview = None
        if source_documents:
            # Concatenate relevant source content for preview
            source_content_preview = "\n\n--- Source Snippets ---\n" + "\n-\n".join([doc.page_content[:200] + "..." for doc in source_documents])
        
        logging.info(f"Chat response generated for video {video_id}.")
        return ChatResponse(answer=answer, source_content_preview=source_content_preview)

    except Exception as e:
        logging.exception(f"An error occurred during chat for video {video_id}.")
        raise HTTPException(status_code=500, detail=f"An error occurred during chat: {e}")

# --- Health Check Endpoint ---
@app.get("/health")
async def health_check():
    """Simple health check endpoint."""
    return {"status": "ok", "message": "YouTube Chat Bot Backend is running."}