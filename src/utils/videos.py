"""One name per video, whatever the site: it names the mp4, the frame folder and the states folder."""

from urllib.parse import parse_qs, urlparse


def is_twitch(url: str) -> bool:
    return (urlparse(url).hostname or "").endswith("twitch.tv")


def video_id(url: str) -> str:
    """YouTube: the id. Twitch: "v" + the recording's number, as yt-dlp and Twitch's own lists write it."""
    parts = urlparse(url)
    last = parts.path.rstrip("/").split("/")[-1]
    if is_twitch(url):
        return "v" + last.removeprefix("v")
    return parse_qs(parts.query).get("v", [last])[0]
