# Build Your Own ISP

[![tests](https://github.com/Mergawy666/isp-demo/actions/workflows/tests.yml/badge.svg)](https://github.com/Mergawy666/isp-demo/actions/workflows/tests.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mergawy666/isp-demo/blob/main/notebooks/isp_demo_colab.ipynb)

A camera sensor does not record a photo. It records one colour per pixel, in linear
brightness, with an offset added. An **image signal processor (ISP)** turns that into the
picture you see. This project is a small ISP written with NumPy and OpenCV, plus a Gradio web
app where you upload an image, move the sliders and watch every stage change.

*Project #11, Computer Vision portfolio (CSE381 / CSE5635).*

![The web app](results/app_screenshot.jpg)

## The pipeline, stage by stage

```
ordinary image ─► simulate sensor ─┐
camera RAW / Bayer mosaic ─────────┴─► black level ─► demosaic ─► white balance ─► gamma ─► output
```

![All stages on a simulated frame](results/pipeline_stages.jpg)

### 1. Bayer mosaic
Each sensor pixel sits under a red, green or blue filter arranged in a repeating 2x2 tile
(RGGB here). Half of the pixels are green.

A RAW file already contains this mosaic. For an ordinary image, `bayer.simulate_sensor` runs
the ISP in reverse: undo the sRGB curve, undo the white balance, keep one colour per pixel, add
a black level of 256, then add shot and read noise and round to 12 bits.

### 2. Black-level subtraction
Sensors add a constant offset so that noise around zero is not cut off. If it stays in, shadows
look hazy and the colour gains later amplify it.

`signal = clip((raw - black) / (white - black), 0, 1)`

### 3. Demosaicing
Two of the three colours are missing at each pixel and must be estimated.

- **bilinear** (written from scratch) averages the nearest samples of the missing colour.
  Measured samples are kept exactly. It is simple, but blurs and adds false colour at edges.
- **edge-aware** (OpenCV) interpolates along edges instead of across them.

### 4. White balance
The sensor responds differently to each colour, and light sources have their own tint. Each
channel is multiplied by a gain to correct for both.

The **Gray-World** button assumes that the scene averages to gray:
`gain_c = mean(green) / mean(c)`, ignoring clipped pixels. It fails when one colour really does
dominate the scene. The **As-shot WB** button uses the gains stored by the camera instead, or the
true ones for a simulated frame.

### 5. Gamma correction
Sensor data is proportional to light, but displays and human vision are not linear, so linear
data looks too dark: `out = in ^ (1 / gamma)`, with 2.2 as the default.

### The same stages on real camera data
The linear stages look almost black because this is a night exposure. Gamma reveals the scene.

![All stages on a real RAW frame](results/pipeline_stages_real.jpg)

## Comparison with the camera JPEG

![Custom ISP next to the reference JPEG](results/jpeg_comparison.jpg)

| Scene | White balance | PSNR | SSIM |
|---|---|---|---|
| Landscape (simulated) | Gray-World | 26.5 dB | 0.963 |
| Landscape (simulated) | As-shot | 30.2 dB | 0.963 |
| Aurora (real Nikon RAW) | Gray-World | 23.2 dB | 0.699 |
| Aurora (real Nikon RAW) | As-shot | 23.2 dB | 0.701 |

- **Simulated scene.** The reference is the image that the mosaic was made from. Gray-World loses
  about 4 dB because the landscape is mostly blue, so its average is not gray and the result
  comes out too warm.
- **Real scene.** The reference is the camera's own JPEG of the same exposure. Our result is
  flatter and less colourful whichever white balance is used, so white balance is not the main
  difference. Camera ISPs also apply a colour-correction matrix, a contrast curve, noise
  reduction and sharpening, and this pipeline has none of them.
- PSNR and SSIM measure similarity to the reference, not which picture looks better.

## Run it locally

Needs Python 3.10 or newer.

```bash
git clone https://github.com/Mergawy666/isp-demo.git
cd isp-demo
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m minisp                 # or: python app.py
```

Open the address it prints, normally <http://127.0.0.1:7860>. Options: `--port 8000`,
`--host 0.0.0.0` and `--share` (temporary public link).

## Run it on Colab

Click the **Open In Colab** badge above and run the cells in order, or paste this into a cell:

```python
!git clone https://github.com/Mergawy666/isp-demo.git
%cd isp-demo
!pip install -q -r requirements.txt

from minisp.app import build_app
build_app().launch(share=True)
```

## Using the app

| Control | Effect |
|---|---|
| Sample image / upload | Three drawn scenes, one real RAW capture, or your own file |
| Black Level | Offset to subtract, on a 12-bit scale (0-1024) |
| Red, Green, Blue gain | White balance, 0.1x to 4x |
| Gray-World auto, As-shot WB, Reset gains | Set the three gains at once |
| Gamma | 1.0 (none) to 4.0 |
| Pipeline stage | Which stage fills the large view |
| Compare with camera JPEG | Side-by-side view, wipe slider, PSNR and SSIM |
| Advanced | Demosaic method, how to treat the upload, Bayer pattern |

**What you can upload**

- **Ordinary images** (JPEG, PNG, TIFF, ...). A Bayer mosaic is simulated from them.
- **Camera RAW** from Bayer sensors (NEF, CR2, CR3, ARW, DNG, ...). The black level, pattern, as-shot
  gains and embedded JPEG are read from the file. X-Trans and Foveon sensors are not supported.
- **Bayer mosaics** saved as 16-bit grayscale, such as `data/samples/landscape_bayer12.png`. For
  8-bit mosaics, choose *Advanced > Treat upload as > bayer mosaic*.

Inputs are reduced to 1280 pixels on the long side to keep the sliders responsive. Mosaics are
reduced one filter position at a time so that colours never mix.

## Figures and tests

```bash
python scripts/make_demo.py                      # data/samples/ and the figures in results/
python scripts/make_demo.py --image photo.NEF    # also build figures for your own photo
python -m pytest
```

The app screenshot is the only image in `results/` that the script does not generate.

## Project layout

```
minisp/
  config.py      all constants, slider ranges and paths
  bayer.py       Bayer patterns and the sensor simulator
  stages.py      the ISP stages as pure functions
  pipeline.py    runs the stages and keeps each intermediate image
  io.py          RAW, mosaic and ordinary image loading
  metrics.py     PSNR and SSIM
  scenes.py      drawn sample images
  figures.py     image grids for this README
  app.py         Gradio interface
scripts/make_demo.py
tests/
notebooks/isp_demo_colab.ipynb
data/samples/    generated by make_demo.py
data/real/       real RAW mosaic and camera JPEG
```

## Limitations

- No colour-correction matrix, tone curve, denoising, sharpening or lens correction.
- The simulator starts from a finished 8-bit image, so it cannot restore clipped highlights.
- A pure power curve of 2.2 is close to the sRGB curve but not equal to it, so a simulated frame
  never returns exactly to its original.

## Credits

The aurora photo is NASA image ISS030-E-122639, taken from the International Space Station. The RAW
file comes from the [rawpy test suite](https://github.com/letmaik/rawpy/tree/main/test). It is
stored here as a reduced 12-bit mosaic with the camera's JPEG at the same size.

Built with NumPy, OpenCV, rawpy (LibRaw), Pillow and Gradio. Code is under the [MIT License](LICENSE).
