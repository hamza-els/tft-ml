"""Frame names and numbers: numbers count half seconds, so 4 fps frames fall on whole and half numbers."""
import random
from pathlib import Path

from src.data_collection import stream_extract as se
from src.utils.frames import frame_name, frame_number, frame_tag


def test_whole_numbers_keep_the_old_names():
    assert frame_name(41556) == "frame_041556.jpg"
    assert frame_name(41556.0) == "frame_041556.jpg"
    assert frame_number(Path("x/frame_041556.jpg")) == 41556
    assert isinstance(frame_number("frame_041556.jpg"), int)


def test_in_between_frames_have_their_own_name_and_come_back_as_half():
    assert frame_name(41556.5) == "frame_041556_5.jpg"
    assert frame_number("game_00/frame_041556_5.jpg") == 41556.5
    assert frame_tag(7.5) == "000007_5"


def test_names_sort_in_time_order():
    ns = [n / 2 for n in range(1, 400)]
    names = [frame_name(n) for n in ns]
    shuffled = names[:]
    random.Random(1).shuffle(shuffled)
    assert sorted(shuffled) == names
    assert [frame_number(n) for n in sorted(shuffled)] == ns


def test_the_stream_extractor_takes_four_frames_a_second():
    assert se.EXTRACT_FPS == 4.0
    # numbers still count half seconds: a frame's time doesn't depend on the rate
    assert [se.frame_no(t) for t in (0, 0.25, 0.5, 0.75, 10)] == [1, 1.5, 2, 2.5, 21]
    assert se.frame_time(21) == 10 and se.frame_time(1.5) == 0.25
