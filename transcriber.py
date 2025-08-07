import os
import logging
import io
from google.cloud import speech_v1p1beta1 as speech
from google.cloud.speech_v1p1beta1 import types
from google.api_core.exceptions import GoogleAPIError, ClientError
from utils import retry # Import retry decorator from utils

logger = logging.getLogger(__name__)

# Initialize Google Cloud Speech-to-Text client
# This client will automatically use GOOGLE_APPLICATION_CREDENTIALS
# or the default service account on GCP environments like Cloud Run.
try:
    gc_speech_client = speech.SpeechClient()
    logger.info("Google Cloud Speech-to-Text client initialized.")
except Exception as e:
    logger.error(f"Failed to initialize Google Cloud Speech-to-Text client: {e}. "
                 "Ensure GOOGLE_APPLICATION_CREDENTIALS is set or running in a GCP environment.")
    # In a real app, you might want to exit or disable transcription features if this fails.

def transcribe_audio_gcs(audio_file_path: str) -> str:
    """
    Transcribes an audio file using Google Cloud Speech-to-Text.

    Args:
        audio_file_path: The local path to the audio file (e.g., MP3).

    Returns:
        The full transcribed text.

    Raises:
        Exception: If transcription fails.
    """
    logger.info(f"Starting transcription for audio file: {audio_file_path}")
    
    # Read the audio file into memory
    with io.open(audio_file_path, "rb") as audio_file:
        content = audio_file.read()

    audio = types.RecognitionAudio(content=content)
    
    # Configure recognition
    config = types.RecognitionConfig(
        encoding=types.RecognitionConfig.AudioEncoding.MP3, # Assuming MP3 from yt-dlp
        sample_rate_hertz=44100, # Common sample rate for MP3, adjust if needed
        language_code="en-US", # Or "en-GB", "en-IN", etc.
        enable_automatic_punctuation=True,
        model="video", # Optimized for video content
    )

    @retry(exceptions=(GoogleAPIError, ClientError, Exception), tries=3, delay=10, backoff=2)
    def _recognize_audio_with_retry(config_param, audio_param):
        # Use long_running_recognize for files longer than 60 seconds
        # For shorter files, you could use recognize (synchronous)
        # However, for robustness and consistency, long_running is often better.
        # This example uses `recognize` for simplicity, assuming shorter segments or
        # that the audio processing pipeline will handle segments.
        # For full video transcription, `long_running_recognize` is more appropriate.
        # If using long_running_recognize, you'd need to poll the operation.
        # For this example, let's assume `recognize` is sufficient for typical short video segments.
        # If full video transcription is needed, the logic here will need to be expanded
        # to upload to GCS first, then use `long_running_recognize` with a GCS URI.

        # For simplicity and direct file input, using `recognize` for now.
        # If audio is very long (>1 min), this will fail and require GCS URI + long_running_recognize
        logger.info("Sending audio to Google Cloud Speech-to-Text for synchronous recognition...")
        response = gc_speech_client.recognize(config=config_param, audio=audio_param)
        return response

    try:
        response = _recognize_audio_with_retry(config, audio)
        
        full_transcript_parts = []
        for result in response.results:
            if result.alternatives:
                full_transcript_parts.append(result.alternatives[0].transcript)
        
        full_transcript = " ".join(full_transcript_parts)
        logger.info(f"Transcription successful. Transcribed length: {len(full_transcript)} characters.")
        return full_transcript

    except GoogleAPIError as e:
        logger.error(f"Google Cloud Speech-to-Text API error: {e}")
        raise Exception(f"Google Cloud Speech-to-Text API error: {e}")
    except ClientError as e:
        logger.error(f"Google Cloud Speech-to-Text client error: {e}")
        raise Exception(f"Google Cloud Speech-to-Text client error: {e}")
    except Exception as e:
        logger.error(f"An unexpected error occurred during transcription: {e}")
        raise Exception(f"An unexpected error occurred during transcription: {e}")

