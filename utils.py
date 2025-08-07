import time
import logging
from functools import wraps
from urllib.parse import urlparse, parse_qs

# Configure logging for this module
logger = logging.getLogger(__name__)

def get_youtube_video_id(url: str) -> str:
    """Extracts the video ID from a YouTube URL."""
    parsed_url = urlparse(url)
    if parsed_url.hostname in ['www.youtube.com', 'youtube.com']:
        if parsed_url.path == '/watch':
            query_params = parse_qs(parsed_url.query)
            if 'v' in query_params:
                return query_params['v'][0]
        elif parsed_url.path.startswith('/embed/') or parsed_url.path.startswith('/v/'):
            return parsed_url.path.split('/')[2]
    elif parsed_url.hostname in ['youtu.be']:
        return parsed_url.path[1:]
    raise ValueError("Invalid YouTube URL")

def retry(exceptions, tries=4, delay=3, backoff=2):
    """
    Retry calling the decorated function using an exponential backoff.

    Args:
        exceptions: The exception(s) to catch. Can be a single exception or a tuple.
        tries: Number of times to try (not including the first attempt).
        delay: Initial delay between retries in seconds.
        backoff: Multiplier for the delay between retries.
    """
    def deco_retry(f):
        @wraps(f)
        def f_retry(*args, **kwargs):
            mdelay = delay
            for i in range(tries):
                try:
                    return f(*args, **kwargs)
                except exceptions as e:
                    logger.warning(f"Attempt {i+1}/{tries} failed for {f.__name__}: {e}. Retrying in {mdelay} seconds...")
                    time.sleep(mdelay)
                    mdelay *= backoff
            # If all retries fail, re-raise the last exception
            raise
        return f_retry
    return deco_retry
