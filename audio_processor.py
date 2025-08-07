import os
import tempfile
import logging
import yt_dlp
from utils import retry # Import retry decorator from utils

logger = logging.getLogger(__name__)

def download_youtube_audio(youtube_url: str, video_id: str) -> str:
    """
    Downloads the audio from a YouTube video to a temporary MP3 file.

    Args:
        youtube_url: The URL of the YouTube video.
        video_id: The extracted ID of the YouTube video.

    Returns:
        The file path to the downloaded MP3 audio.

    Raises:
        Exception: If the audio download fails after retries.
    """
    temp_audio_file_path = os.path.join(tempfile.gettempdir(), f"{video_id}.mp3")
    
    ydl_opts = {
        'format': 'bestaudio/best',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'mp3',
            'preferredquality': '192', # You can adjust quality
        }],
        'outtmpl': temp_audio_file_path,
        'quiet': True,
        'no_warnings': True,
    }

    @retry(exceptions=(yt_dlp.utils.DownloadError, Exception), tries=3, delay=5, backoff=2)
    def _download_audio_with_retry(url, options):
        with yt_dlp.YoutubeDL(options) as ydl:
            ydl.download([url])

    try:
        _download_audio_with_retry(youtube_url, ydl_opts)
        logger.info(f"Audio downloaded to {temp_audio_file_path}")
        return temp_audio_file_path
    except yt_dlp.utils.DownloadError as e:
        logger.error(f"Failed to download audio for {video_id}: {e}")
        raise Exception(f"Could not download video audio: {e}")
    except Exception as e:
        logger.error(f"Unexpected error during audio download for {video_id}: {e}")
        raise Exception(f"An unexpected error occurred during audio download: {e}")

