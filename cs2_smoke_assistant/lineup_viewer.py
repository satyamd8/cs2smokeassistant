"""Small Tkinter viewer for lineup images."""

from __future__ import annotations

from typing import Sequence

from .lineups import Lineup


class LineupViewer:
    """Display lineup images and metadata with previous/next navigation."""

    def __init__(self) -> None:
        import tkinter as tk
        from tkinter import ttk

        from PIL import Image, ImageTk

        self._tk = tk
        self._image_module = Image
        self._image_tk_module = ImageTk
        self.root = tk.Tk()
        self.root.title("CS2 Smoke Assistant - Lineups")
        self.root.geometry("1100x760")
        self.root.minsize(520, 400)

        self._lineups: tuple[Lineup, ...] = ()
        self._map_name: str | None = None
        self._spawn_id: str | None = None
        self._index = 0
        self._source_image = None
        self._photo = None

        self.heading = ttk.Label(self.root, text="Waiting for a recognized spawn", font=("", 16, "bold"))
        self.heading.pack(padx=12, pady=(12, 4))
        self.details = ttk.Label(self.root, text="", justify="center")
        self.details.pack(padx=12, pady=4)

        self.image_area = ttk.Frame(self.root)
        self.image_area.pack(fill="both", expand=True, padx=12, pady=8)
        self.image_label = ttk.Label(self.image_area, text="", anchor="center")
        self.image_label.pack(fill="both", expand=True)
        self.image_area.bind("<Configure>", self._render_current_image)

        self.instructions = ttk.Label(
            self.root,
            text="",
            wraplength=1000,
            justify="center",
        )
        self.instructions.pack(padx=12, pady=8)

        controls = ttk.Frame(self.root)
        controls.pack(pady=(0, 14))
        self.previous_button = ttk.Button(
            controls,
            text="Previous",
            command=self.previous_lineup,
        )
        self.previous_button.pack(side="left", padx=8)
        self.counter = ttk.Label(controls, text="0 / 0")
        self.counter.pack(side="left", padx=8)
        self.next_button = ttk.Button(
            controls,
            text="Next",
            command=self.next_lineup,
        )
        self.next_button.pack(side="left", padx=8)
        self.root.bind(
            "<Left>",
            lambda event: self.previous_lineup() if event.keysym == "Left" else None,
        )
        self.root.bind(
            "<Right>",
            lambda event: self.next_lineup() if event.keysym == "Right" else None,
        )

    def show_spawn(
        self,
        map_name: str,
        spawn_id: str,
        lineups: Sequence[Lineup],
    ) -> None:
        """Display all lineups for a newly recognized map and spawn."""
        self._map_name = map_name
        self._spawn_id = spawn_id
        self._lineups = tuple(lineups)
        self._index = 0
        if not self._lineups:
            self._source_image = None
            self.heading.configure(text=f"No lineups available: {map_name} / {spawn_id}")
            self.details.configure(text="Add lineup images with the import-lineup command.")
            self.instructions.configure(text="")
            self._display_message("No lineup images are registered for this spawn.")
            self._update_controls()
            return
        self._render_lineup()

    def show_status(self, message: str) -> None:
        """Clear any old lineup and display a status or recognition message."""
        self._map_name = None
        self._spawn_id = None
        self._lineups = ()
        self._index = 0
        self._source_image = None
        self.heading.configure(text=message)
        self.details.configure(text="")
        self.instructions.configure(text="")
        self._display_message("")
        self._update_controls()

    def mainloop(self) -> None:
        self.root.mainloop()

    def previous_lineup(self) -> None:
        """Show the previous lineup in the current spawn."""
        self._move(-1)

    def next_lineup(self) -> None:
        """Show the next lineup in the current spawn."""
        self._move(1)

    def _render_lineup(self) -> None:
        lineup = self._lineups[self._index]
        self.heading.configure(text=lineup.name)
        self.details.configure(text=f"Map: {lineup.map_name}    Spawn: {lineup.spawn_id}")
        self.instructions.configure(text=lineup.instructions or "No throwing instructions provided.")
        self.counter.configure(text=f"{self._index + 1} / {len(self._lineups)}")
        try:
            with self._image_module.open(lineup.image_path) as image:
                self._source_image = image.convert("RGB")
        except (OSError, SyntaxError, ValueError) as exc:
            self._source_image = None
            self._display_message(f"Image unavailable or corrupted:\n{lineup.image_path}\n{exc}")
            self._update_controls()
            return
        self._render_current_image()
        self._update_controls()

    def _render_current_image(self, event: object = None) -> None:
        if self._source_image is None:
            return
        width = max(int(getattr(event, "width", self.image_area.winfo_width())) - 24, 1)
        height = max(int(getattr(event, "height", self.image_area.winfo_height())) - 24, 1)
        preview = self._source_image.copy()
        resampling = getattr(self._image_module, "Resampling", self._image_module)
        preview.thumbnail((width, height), resampling.LANCZOS)
        self._photo = self._image_tk_module.PhotoImage(preview)
        self.image_label.configure(image=self._photo, text="")

    def _display_message(self, message: str) -> None:
        self._photo = None
        self.image_label.configure(image="", text=message)

    def _move(self, offset: int) -> None:
        if not self._lineups:
            return
        self._index = (self._index + offset) % len(self._lineups)
        self._render_lineup()

    def _update_controls(self) -> None:
        state = "normal" if len(self._lineups) > 1 else "disabled"
        self.previous_button.configure(state=state)
        self.next_button.configure(state=state)
        if not self._lineups:
            self.counter.configure(text="0 / 0")
