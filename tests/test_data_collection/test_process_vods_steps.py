"""Which step scripts process_vods.py runs for a VOD."""
from scripts import process_vods


def _names(**opts):
    return [name for name, _ in process_vods.steps_after("VOD", opts.pop("read", False), dict(process_vods.OPTS, **opts))]


def test_the_item_step_runs_only_to_collect_new_pictures():
    # the states step names the item column with the same templates (1,600 of 1,600 frames the same, 2026-12-24)
    assert "item icons" not in _names()
    assert "item icons" in _names(harvest_items=True)


def test_games_read_while_streaming_are_not_read_again():
    left = _names(read=True)
    assert not {"read states", "augment overlay", "read units"} & set(left)
    assert left[:2] == ["clean states", "encode dataset"]
    assert {"read states", "augment overlay", "read units"} <= set(_names())
