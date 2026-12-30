"""One line of text on top of the game. Clicks go through it and it never takes the keyboard; it is an ordinary window, hidden from nothing."""

from __future__ import annotations

import ctypes
import tkinter as tk

CLICKS_THROUGH, NO_FOCUS, LAYERED, NO_TASKBAR = 0x20, 0x08000000, 0x80000, 0x80
BACK = "#101418"


class LineWindow:
    def __init__(self, at: tuple[int, int] = (56, 6), size: int = 13):
        """at: left and top in screen pixels: the free strip left of the round's timer."""
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True, "-alpha", 0.85)
        self.root.geometry(f"+{at[0]}+{at[1]}")
        self.label = tk.Label(self.root, text="", font=("Segoe UI Semibold", size), fg="#f4f4f4", bg=BACK, padx=8, pady=3)
        self.label.pack()
        self.root.update_idletasks()
        user = ctypes.windll.user32
        self.handle = user.GetParent(self.root.winfo_id())
        user.SetWindowLongW(self.handle, -20, user.GetWindowLongW(self.handle, -20) | CLICKS_THROUGH | NO_FOCUS | LAYERED | NO_TASKBAR)

    def show(self, text: str) -> None:
        self.label.config(text=text)
        if text:
            self.root.deiconify()
            self.root.attributes("-topmost", True)
        else:
            self.root.withdraw()
