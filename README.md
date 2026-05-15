# Naif AI Cutout

Small Python app for AI person cutouts with intentionally imperfect, early-2000s style segmentation damage.

## Run

On this Mac, double click:

```text
Apri Naif Cutout.command
```

Or run from terminal:

```bash
./run_naif_cutout_app.sh
```

The launcher uses:

```bash
/opt/anaconda3/bin/pythonw
```

because the current dependencies are installed in that Anaconda environment and `pythonw` opens Tkinter windows more reliably on macOS.

## Controls

- `Carica persona`: load the foreground person image.
- `Carica sfondo`: load the background image.
- `Genera / rigenera AI`: run the AI segmentation model.
- `Modifica maschera`: shows the segmentation as a transparent red overlay on the foreground image.
- `Aggiungi` / `Togli`: brush modes for manually adding or removing foreground mask areas.
- `Dimensione pennello`: controls the manual retouch brush size.
- Sliders update the damaged cutout style after the AI mask is ready.
- `Export`: choose `Tutto insieme`, `Solo foreground`, `Solo background`, or `Tutti i livelli`.
- `Salva`: writes the selected export as PNG.

## Install on another Python environment

```bash
python -m pip install -r requirements.txt
python naif_cutout_app.py
```

The first AI run may download the `u2netp` model used by `rembg`.
