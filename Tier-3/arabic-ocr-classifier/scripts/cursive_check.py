"""How far does --cursive get on real joined script?

Renders printed words (Pillow with libraqm shapes Arabic) and compares the
number of segments with the number of letters. Needs: pip install pillow
"""

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

from arabicocr.segment import segment_image

# lam-alef is avoided because it is a single ligature glyph
WORDS = (
    "كتاب قلم مدرسة بيت شمس قمر بحر جبل سيارة باب نهر شجرة مكتب جامعة طالب "
    "علم خبز ورد صديق مدينة حليب سمك تفاح عصير طريق مطر ربيع صيف خريف شتاء"
).split()


def main() -> None:
    if not features.check("raqm"):
        raise SystemExit("this Pillow build has no libraqm, so Arabic letters would not be joined")
    path = matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans.ttf"
    font = ImageFont.truetype(path, 120, layout_engine=ImageFont.Layout.RAQM)
    counts = {False: [], True: []}
    for word in WORDS:
        page = Image.new("L", (1100, 320), 240)
        ImageDraw.Draw(page).text((1000, 60), word, font=font, fill=25, anchor="ra", direction="rtl")
        image = cv2.GaussianBlur(np.array(page), (3, 3), 0)
        for cursive in counts:
            counts[cursive].append(len(segment_image(image, cursive=cursive).glyphs) - len(word))
    for cursive, diffs in counts.items():
        d = np.array(diffs)
        print(
            f"cursive={cursive}: correct letter count in {np.sum(d == 0)}/{len(d)} words, "
            f"too few in {np.sum(d < 0)}, too many in {np.sum(d > 0)}"
        )


if __name__ == "__main__":
    main()
