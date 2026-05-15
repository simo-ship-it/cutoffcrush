#!/usr/bin/env python3
from __future__ import annotations

import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk

from ai_person_segment import (
    DamageOptions,
    compose_with_mask,
    extract_person_mask,
)


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "python_outputs"
DEFAULT_PERSON = ROOT / "touchdesigner_outputs" / "td_ai_foreground.png"
DEFAULT_BACKGROUND = ROOT / "touchdesigner_outputs" / "td_ai_background.png"


class NaifCutoutApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Naif AI Cutout")
        self.geometry("1240x840")
        self.minsize(1060, 740)

        self.person_path: Path | None = None
        self.background_path: Path | None = None
        self.person_image: Image.Image | None = None
        self.background_image: Image.Image | None = None
        self.raw_mask = None
        self.result_image: Image.Image | None = None
        self.alpha_image: Image.Image | None = None
        self.preview_photo = None
        self.render_after_id = None
        self.ai_running = False

        self.amount = tk.DoubleVar(value=0.85)
        self.edge_amount = tk.DoubleVar(value=1.15)
        self.source_amount = tk.DoubleVar(value=0.95)
        self.random_amount = tk.DoubleVar(value=0.55)
        self.shape_mix = tk.DoubleVar(value=0.45)
        self.hole_scale = tk.DoubleVar(value=1.0)
        self.roughness = tk.DoubleVar(value=1.0)
        self.pixelation = tk.DoubleVar(value=0.35)
        self.softness = tk.DoubleVar(value=0.0)
        self.seed = tk.DoubleVar(value=0.0)

        self._build_ui()
        self._load_defaults()

    def _build_ui(self) -> None:
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        controls = ttk.Frame(self, padding=16)
        controls.grid(row=0, column=0, sticky="ns")
        controls.columnconfigure(0, weight=1)

        title = ttk.Label(controls, text="Naif AI Cutout", font=("Helvetica", 18, "bold"))
        title.grid(row=0, column=0, sticky="w", pady=(0, 14))

        ttk.Button(controls, text="Carica persona", command=self.load_person).grid(
            row=1, column=0, sticky="ew", pady=4
        )
        self.person_label = ttk.Label(controls, text="Nessuna persona", width=34)
        self.person_label.grid(row=2, column=0, sticky="ew", pady=(0, 10))

        ttk.Button(controls, text="Carica sfondo", command=self.load_background).grid(
            row=3, column=0, sticky="ew", pady=4
        )
        self.background_label = ttk.Label(controls, text="Nessuno sfondo", width=34)
        self.background_label.grid(row=4, column=0, sticky="ew", pady=(0, 16))

        self.generate_button = ttk.Button(controls, text="Genera / rigenera AI", command=self.generate_mask)
        self.generate_button.grid(row=5, column=0, sticky="ew", pady=(0, 8))

        ttk.Button(controls, text="Salva risultato", command=self.save_result).grid(
            row=6, column=0, sticky="ew", pady=(0, 18)
        )

        preset_frame = ttk.Frame(controls)
        preset_frame.grid(row=7, column=0, sticky="ew", pady=(0, 10))
        preset_frame.columnconfigure((0, 1, 2), weight=1)
        ttk.Button(preset_frame, text="2000 sporco", command=lambda: self.set_preset("dirty")).grid(
            row=0, column=0, sticky="ew", padx=(0, 4)
        )
        ttk.Button(preset_frame, text="Organico", command=lambda: self.set_preset("organic")).grid(
            row=0, column=1, sticky="ew", padx=4
        )
        ttk.Button(preset_frame, text="Bordi rotti", command=lambda: self.set_preset("edges")).grid(
            row=0, column=2, sticky="ew", padx=(4, 0)
        )

        self._slider(controls, 8, "Quantita buchi", self.amount, 0.0, 1.6)
        self._slider(controls, 9, "Bordi rovinati", self.edge_amount, 0.0, 1.8)
        self._slider(controls, 10, "Zone chiare/difficili", self.source_amount, 0.0, 1.8)
        self._slider(controls, 11, "Casuale", self.random_amount, 0.0, 1.8)
        self._slider(controls, 12, "Forma: organica / digitale", self.shape_mix, 0.0, 1.0)
        self._slider(controls, 13, "Dimensione forme", self.hole_scale, 0.35, 2.5)
        self._slider(controls, 14, "Frastagliatura", self.roughness, 0.0, 2.0)
        self._slider(controls, 15, "Pixel anni 2000", self.pixelation, 0.0, 1.6)
        self._slider(controls, 16, "Morbidezza bordo", self.softness, 0.0, 1.5)
        self._slider(controls, 17, "Seed", self.seed, 0.0, 20.0)

        self.status = ttk.Label(controls, text="Carica due immagini e premi Genera.", wraplength=280)
        self.status.grid(row=18, column=0, sticky="ew", pady=(14, 0))

        preview_frame = ttk.Frame(self, padding=(0, 16, 16, 16))
        preview_frame.grid(row=0, column=1, sticky="nsew")
        preview_frame.columnconfigure(0, weight=1)
        preview_frame.rowconfigure(0, weight=1)

        self.preview_label = ttk.Label(preview_frame, anchor="center", background="#191919")
        self.preview_label.grid(row=0, column=0, sticky="nsew")

    def _slider(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        variable: tk.DoubleVar,
        from_: float,
        to: float,
    ) -> None:
        frame = ttk.Frame(parent)
        frame.grid(row=row, column=0, sticky="ew", pady=4)
        frame.columnconfigure(0, weight=1)
        ttk.Label(frame, text=label).grid(row=0, column=0, sticky="w")
        value = ttk.Label(frame, textvariable=variable, width=5)
        value.grid(row=0, column=1, sticky="e")
        scale = ttk.Scale(frame, from_=from_, to=to, orient="horizontal", variable=variable)
        scale.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        variable.trace_add("write", lambda *_: self.schedule_render())

    def set_preset(self, name: str) -> None:
        presets = {
            "dirty": {
                "amount": 0.90,
                "edge_amount": 1.25,
                "source_amount": 0.95,
                "random_amount": 0.55,
                "shape_mix": 0.58,
                "hole_scale": 0.95,
                "roughness": 1.25,
                "pixelation": 0.45,
                "softness": 0.05,
            },
            "organic": {
                "amount": 0.88,
                "edge_amount": 0.95,
                "source_amount": 1.15,
                "random_amount": 0.45,
                "shape_mix": 0.12,
                "hole_scale": 1.45,
                "roughness": 0.75,
                "pixelation": 0.0,
                "softness": 0.28,
            },
            "edges": {
                "amount": 0.75,
                "edge_amount": 1.65,
                "source_amount": 0.65,
                "random_amount": 0.35,
                "shape_mix": 0.50,
                "hole_scale": 0.75,
                "roughness": 1.70,
                "pixelation": 0.30,
                "softness": 0.0,
            },
        }
        values = presets[name]
        self.amount.set(values["amount"])
        self.edge_amount.set(values["edge_amount"])
        self.source_amount.set(values["source_amount"])
        self.random_amount.set(values["random_amount"])
        self.shape_mix.set(values["shape_mix"])
        self.hole_scale.set(values["hole_scale"])
        self.roughness.set(values["roughness"])
        self.pixelation.set(values["pixelation"])
        self.softness.set(values["softness"])

    def _load_defaults(self) -> None:
        if DEFAULT_PERSON.exists():
            self._set_person(DEFAULT_PERSON)
        if DEFAULT_BACKGROUND.exists():
            self._set_background(DEFAULT_BACKGROUND)
        if self.person_image and self.background_image:
            self.status.config(text="Ho caricato gli ultimi input. Premi Genera / rigenera AI.")

    def load_person(self) -> None:
        path = filedialog.askopenfilename(
            title="Scegli immagine persona",
            filetypes=[("Immagini", "*.png *.jpg *.jpeg *.webp *.tif *.tiff"), ("Tutti i file", "*.*")],
        )
        if path:
            self._set_person(Path(path))

    def load_background(self) -> None:
        path = filedialog.askopenfilename(
            title="Scegli sfondo",
            filetypes=[("Immagini", "*.png *.jpg *.jpeg *.webp *.tif *.tiff"), ("Tutti i file", "*.*")],
        )
        if path:
            self._set_background(Path(path))

    def _set_person(self, path: Path) -> None:
        try:
            self.person_image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception as exc:
            messagebox.showerror("Errore", f"Non riesco ad aprire la persona:\n{exc}")
            return
        self.person_path = path
        self.raw_mask = None
        self.result_image = None
        self.person_label.config(text=path.name)
        self.status.config(text="Persona caricata. Premi Genera / rigenera AI.")
        self._show_image(self.person_image)

    def _set_background(self, path: Path) -> None:
        try:
            self.background_image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception as exc:
            messagebox.showerror("Errore", f"Non riesco ad aprire lo sfondo:\n{exc}")
            return
        self.background_path = path
        self.background_label.config(text=path.name)
        if self.raw_mask is not None:
            self.render_current()
        else:
            self.status.config(text="Sfondo caricato.")

    def generate_mask(self) -> None:
        if not self.person_image or not self.background_image:
            messagebox.showinfo("Manca input", "Carica una persona e uno sfondo prima di generare.")
            return
        if self.ai_running:
            return

        self.ai_running = True
        self.generate_button.config(state="disabled")
        self.status.config(text="Sto eseguendo il modello AI sulla persona...")

        person = self.person_image.copy()

        def worker() -> None:
            try:
                mask = extract_person_mask(person)
            except Exception as exc:
                self.after(0, lambda: self._mask_failed(exc))
                return
            self.after(0, lambda: self._mask_ready(mask))

        threading.Thread(target=worker, daemon=True).start()

    def _mask_ready(self, mask) -> None:
        self.raw_mask = mask
        self.ai_running = False
        self.generate_button.config(state="normal")
        self.status.config(text="Maschera AI pronta. Gli slider ora aggiornano la preview.")
        self.render_current()

    def _mask_failed(self, exc: Exception) -> None:
        self.ai_running = False
        self.generate_button.config(state="normal")
        messagebox.showerror("Errore AI", str(exc))
        self.status.config(text="Errore durante il modello AI.")

    def schedule_render(self) -> None:
        if self.render_after_id is not None:
            self.after_cancel(self.render_after_id)
        self.render_after_id = self.after(180, self.render_current)

    def current_options(self) -> DamageOptions:
        return DamageOptions(
            amount=self.amount.get(),
            edge_amount=self.edge_amount.get(),
            source_amount=self.source_amount.get(),
            random_amount=self.random_amount.get(),
            shape_mix=self.shape_mix.get(),
            hole_scale=self.hole_scale.get(),
            roughness=self.roughness.get(),
            pixelation=self.pixelation.get(),
            softness=self.softness.get(),
            seed=self.seed.get(),
        )

    def render_current(self) -> None:
        self.render_after_id = None
        if self.raw_mask is None or not self.person_image or not self.background_image:
            return
        self.status.config(text="Aggiorno la preview...")
        self.update_idletasks()
        self.result_image, self.alpha_image = compose_with_mask(
            self.person_image,
            self.background_image,
            self.raw_mask,
            self.current_options(),
        )
        self._show_image(self.result_image)
        self.status.config(text="Preview aggiornata.")

    def _show_image(self, image: Image.Image) -> None:
        width = max(420, self.preview_label.winfo_width())
        height = max(420, self.preview_label.winfo_height())
        preview = image.copy()
        preview.thumbnail((width - 28, height - 28), Image.Resampling.LANCZOS)
        self.preview_photo = ImageTk.PhotoImage(preview)
        self.preview_label.config(image=self.preview_photo)

    def save_result(self) -> None:
        if self.result_image is None:
            messagebox.showinfo("Nessun risultato", "Genera prima un risultato.")
            return

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        default_name = "naif_cutout_result.png"
        path = filedialog.asksaveasfilename(
            title="Salva risultato",
            defaultextension=".png",
            initialdir=str(OUTPUT_DIR),
            initialfile=default_name,
            filetypes=[("PNG", "*.png"), ("Tutti i file", "*.*")],
        )
        if not path:
            return

        out = Path(path)
        self.result_image.save(out)
        if self.alpha_image is not None:
            self.alpha_image.save(out.with_name(out.stem + "_alpha.png"))
        self.status.config(text=f"Salvato: {out.name}")


if __name__ == "__main__":
    app = NaifCutoutApp()
    app.mainloop()
