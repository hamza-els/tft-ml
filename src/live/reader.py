"""One picture of the game -> one raw row, as extract_states.py and read_units.py write them, knowing only the frames before."""

from __future__ import annotations

import numpy as np

from scripts.read_units import read_freed_units, read_row_slots, read_row_units
from src.vision.arena import home_board_rows, planning_rows
from src.vision.bench import BenchSlots, fit_bench

FIT_FRAMES = 15                         # planning frames the bench is measured on, once a game


class LiveReader:
    def __init__(self, from_starts: bool = False):
        """from_starts: fed only each round's first seconds (arena.planning_rows)."""
        from src.vision.state_extractor import StateExtractor
        from src.vision.unit_reader import UnitReader
        self.state, self.units = StateExtractor.from_config(), UnitReader()
        self.usual, self.from_starts = self.units.bench, from_starts
        self.clear()

    def clear(self) -> None:
        """Before another game."""
        self.state.start_sequence()
        self.units.bench, self.for_fit = self.usual, []

    def read(self, frame: np.ndarray, number: float, before: list[dict]) -> dict:
        """frame: 1080p (screen.as_stream); number: half seconds; before: the game's rows so far (LiveGame.rows)."""
        row = {"frame": number, "time_sec": number / 2, **self.state.extract(frame).to_dict()}
        if not row["in_game"] or row.get("stage") is None:
            return row
        rows = before + [row]
        home, planned = home_board_rows(rows)[-1], planning_rows(rows, pve_candidates=True, from_starts=self.from_starts)[-1]
        if not home and (planned or row["stage"] == 1):
            return row                                      # looking at someone else's board
        read_row_units(row, frame, self.units, home and planned, away=not home)
        if home and row.get("units_raw") is None and planning_rows(rows, from_starts=self.from_starts)[-1]:
            read_freed_units(row, frame, self.units)        # his tall front row reached into the far half
        if home:
            if self.units.slot_classifier is not None:
                read_row_slots(row, frame, self.units)
            if row.get("units_raw") and row["stage"] >= 2 and self.for_fit is not None:
                self.for_fit.append(frame)
                if len(self.for_fit) == FIT_FRAMES:
                    self.units.bench, self.for_fit = BenchSlots.fitted(fit_bench(self.for_fit)), None
        return row
