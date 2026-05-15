# Cutoff Crush

Cutoff Crush is a small Python desktop app for making intentionally imperfect AI cutouts. It removes a person from an image, places the foreground over a chosen background, and then lets you damage the segmentation so it feels naive, rough, and early-2000s rather than polished.

The app is built for visual experimentation: bad masks, broken edges, manual retouching, and exportable layers.

## What It Does

- Loads a foreground image with a person.
- Loads a separate background image.
- Uses `rembg` / `u2netp` to estimate the person mask.
- Turns the AI mask into an intentionally damaged cutout.
- Lets you tune the artifact style with sliders.
- Lets you manually paint the segmentation mask with an overlay.
- Exports the final composite, the foreground layer, the background layer, or all layers.

## Main Features

- AI person segmentation.
- Transparent red mask overlay for manual retouching.
- Add/subtract brush modes for fixing the foreground mask.
- Adjustable brush size.
- Naive cutout controls:
  - hole amount
  - damaged borders
  - source-sensitive difficult zones
  - random holes
  - organic/digital shape mix
  - shape size
  - roughness
  - early-2000s pixelation
  - edge softness
  - seed
- Presets:
  - `2000 sporco`
  - `Organico`
  - `Bordi rotti`
- Export modes:
  - `Tutto insieme`
  - `Solo foreground`
  - `Solo background`
  - `Tutti i livelli`

## Run On This Mac

Double click:

```text
Apri Cutoff Crush.command
```

Or run from terminal:

```bash
./run_cutoffcrush.sh
```

The launcher uses:

```bash
/opt/anaconda3/bin/pythonw
```

because the current dependencies are installed in that Anaconda environment and `pythonw` opens Tkinter windows reliably on macOS.

## Install In Another Python Environment

```bash
python -m pip install -r requirements.txt
python cutoffcrush_app.py
```

The first AI run may download the `u2netp` model used by `rembg`.

## Workflow

1. Click `Carica persona`.
2. Click `Carica sfondo`.
3. Click `Genera / rigenera AI`.
4. Use the style sliders or presets.
5. Click `Modifica maschera` to show the red transparent mask.
6. Use `Aggiungi` or `Togli` to paint the mask manually.
7. Choose an export mode.
8. Click `Salva`.

## Project Structure

```text
cutoffcrush_app.py        # Tkinter desktop UI
ai_person_segment.py      # AI mask extraction, damage generation, compositing
requirements.txt          # Python dependencies
run_cutoffcrush.sh        # macOS launcher script
Apri Cutoff Crush.command # Double-click launcher for macOS
```

## Notes

Cutoff Crush is not designed to make clean professional cutouts. The goal is the opposite: broken segmentation, visible edge mistakes, and artistic artifacts that feel like old software, rough web graphics, or naive collage tools.
