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
- Sliders update the damaged cutout style after the AI mask is ready.
- `Salva risultato`: saves the composite PNG and a transparent alpha PNG.

## Install on another Python environment

```bash
python -m pip install -r requirements.txt
python naif_cutout_app.py
```

The first AI run may download the `u2netp` model used by `rembg`.
