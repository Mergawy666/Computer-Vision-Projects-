# Your real photos go here

1. Copy `.jpg` or `.png` photos into this folder. iPhone HEIC files must be converted to JPG first.
2. For accuracy numbers, add the true text next to each photo, one printed line per line:
   `tag1.jpg` + `tag1.txt` (UTF-8). Photos without a `.txt` still work, but get OCR confidence only.
3. From the project root run:

```bash
python scripts/make_demo.py data/real --rotate auto
python scripts/evaluate.py --data data/real --rotate auto
```

Figures and the report go to `results/real/`. Add `--lang ara+eng` for Arabic text.

**Privacy:** git ignores everything in this folder except this file, and it ignores `results/real/`.
Use expired, dummy or masked cards. Add `--publish` to the commands to write `results/real_*` files that git does commit. Only do that
for photos you took yourself or may show publicly.

**Shooting tips:** put the card on a plain surface of a different brightness, keep all four corners in
the frame, let the card fill about half of it, take any strap out of the way, and tap to focus on the text.
