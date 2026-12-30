"""
The state of the game being played, from the frames read so far: cleaned and given its history by the same code as the
stored games, over the newest rows only.

Nothing after the newest frame exists here, so the very last changes can still be misread until a second frame agrees.
"""

from __future__ import annotations

from src.models.next_action.inputs import PAST_ROUNDS, with_history
from src.models.next_action.replay import his_rounds
from src.models.next_action.windows import key
from src.state.actions import derive_actions
from src.state.sequence import clean_game

WINDOW = 300                            # raw rows cleaned again each time: ~3 rounds at 4 fps
NEW_GAME = 3                            # frames of stage 1 in a row, after a later stage, that start a new game


class LiveGame:
    def __init__(self, game, window: int = WINDOW):
        self.game, self.window = game, window
        self.clear()

    def clear(self) -> None:
        self.rows: list[dict] = []
        self.past: dict[tuple, dict] = {}                       # finished rounds: with_history's entry
        self.stage, self.low = 0, 0

    def add(self, row: dict) -> None:
        """One frame as the readers give it (frame, state fields, units_raw, bench_slots, ...)."""
        if not row.get("in_game"):
            return
        stage = row.get("stage")
        if stage is not None:
            self.low = self.low + 1 if stage == 1 and self.stage > 1 else 0
            if self.low >= NEW_GAME:
                fresh = self.rows[-(NEW_GAME - 1):]
                self.clear()
                self.rows, self.stage = fresh, 1
            elif not self.low:
                self.stage = max(self.stage, stage)
        self.rows = (self.rows + [row])[-self.window:]

    def now(self) -> tuple[dict, list[tuple]] | None:
        """(the newest frame's state with its history, what he did in this round so far), None before a round is known."""
        if not self.rows:
            return None
        rows = clean_game(self.rows)
        newest = rows[-1]
        if not newest.get("stage") or not newest.get("round_num"):
            return None
        rd = int(newest["stage"]), int(newest["round_num"])
        actions, _ = derive_actions(rows, self.game)
        at = with_history(rows, actions, his_rounds(rows, actions, self.game))
        of, now = {}, None
        for r in rows:
            if r.get("stage") and r.get("round_num"):
                now = int(r["stage"]), int(r["round_num"])
            of[r["frame"]] = now
        sure = sorted((a for a in actions if a.get("confirmed") and key(a)), key=lambda a: a["state_frame"])
        before = [key(a) for a in sure if of.get(a["state_frame"]) == rd]
        state = at({"round": rd, "frame": newest["frame"], "before": before})
        seen = list(dict.fromkeys(v for v in of.values() if v))
        for i, (p, entry) in enumerate(zip([x for x in seen if x != rd][::-1], state["past_rounds"])):
            if p != seen[0] or p not in self.past:              # the window's first round is cut off: what was kept is better
                self.past[p] = entry
        state["past_rounds"] = [self.past[p] for p in sorted(self.past, reverse=True) if p < rd][:PAST_ROUNDS]
        return state, before
