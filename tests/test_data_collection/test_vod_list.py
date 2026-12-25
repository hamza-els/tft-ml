"""Which of his recordings to collect (src/data_collection/vod_list.py)."""
from src.data_collection.vod_list import Video, same_stream, still_running, to_collect


def V(id, sec, title="TFT", **k):
    return Video(id=id, url=f"https://www.twitch.tv/videos/{id[1:]}", seconds=sec, title=title, **k)


def test_the_same_stream_on_both_sites():
    """YouTube's copy is a second longer (checked on 14 streams, 2026-12-25)."""
    assert same_stream(30440, 30441) and same_stream(30440, 30440)
    assert not same_stream(30440, 30460)


def test_streams_we_have_are_left_out_whatever_the_site():
    got = to_collect([V("v3", 9000), V("v2", 8000), V("v1", 7000)], have={"v2": 8000.0, "YouTubeName": 7001.0}, running=lambda v: False)
    assert [v.id for v in got] == ["v3"]


def test_a_stream_still_running_waits():
    got = to_collect([V("v9", 13783), V("v8", 9000)], have={}, running=lambda v: v.id == "v9")
    assert [v.id for v in got] == ["v8"]


def test_how_a_running_stream_is_told():
    """
    Twitch calls it finished ("was_live") while it grows, in steps of minutes. v2968286197: "processing" picture and
    13783 s while live; 14834 s and a real picture 11 minutes after its end.
    """
    start, real = 1798183325, "https://static-cdn.jtvnw.net/cf_vods/x/thumb0-320x180.jpg"
    live = V("v9", 13783, thumbnail="https://vod-secure.twitch.tv/_404/404_processing_320x180.png")
    assert still_running(live, start, now=start + 99999)
    ended = V("v9", 14834, thumbnail=real)
    assert still_running(ended, start, now=start + 14834 + 5 * 60)        # its length may still be behind
    assert not still_running(ended, start, now=start + 14834 + 30 * 60)


def test_short_pieces_and_other_titles_are_left_out():
    videos = [V("v1", 25), V("v2", 9000, "DEADLOCK day 4"), V("v3", 9000, "TFT -> Deadlock"), V("v4", 9000, "CONVERGENCE FEST DAY 1")]
    got = to_collect(videos, have={}, running=lambda v: False, leave_out=("convergence fest", "^deadlock"))
    assert [v.id for v in got] == ["v3"]
