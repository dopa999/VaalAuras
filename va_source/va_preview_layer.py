"""Composite translucent HUD modules into the Edit Mode canvas."""

import os
import subprocess
import sys
import tkinter as tk
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from weakref import WeakKeyDictionary

from PIL import Image, ImageDraw, ImageFont

try:
    from PIL import ImageTk
except ImportError:
    ImageTk = None


@lru_cache(maxsize=1)
def _windows_fonts():
    import winreg

    fonts = {}
    for hive, directory in (
        (winreg.HKEY_LOCAL_MACHINE, Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"),
        (winreg.HKEY_CURRENT_USER, Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/Windows/Fonts"),
    ):
        try:
            with winreg.OpenKey(hive, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts") as key:
                for index in range(winreg.QueryInfoKey(key)[1]):
                    name, filename, _ = winreg.EnumValue(key, index)
                    if isinstance(filename, str):
                        fonts[name.rsplit(" (", 1)[0].casefold()] = directory / filename
        except OSError:
            continue
    return fonts


@lru_cache(maxsize=48)
def _font_path(family, bold):
    if sys.platform == "win32":
        names = _windows_fonts()
        family = family.casefold()
        return names.get(f"{family} bold" if bold else family) or names.get(family)
    try:
        result = subprocess.run(
            ["fc-match", "-f", "%{file}", f"{family}:weight={'bold' if bold else 'regular'}"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=0.5, check=True,
        )
        return result.stdout or None
    except (OSError, subprocess.SubprocessError):
        return None


@lru_cache(maxsize=128)
def _picture_font(family, pixels, bold):
    path = _font_path(family, bold)
    if path:
        try:
            return ImageFont.truetype(path, pixels)
        except (OSError, ValueError):
            pass
    return ImageFont.load_default(size=pixels)


class PreviewOpacityLayer(tk.Canvas):
    """An unmounted canvas that paints a HUD module once before applying its alpha."""

    def __init__(self, preview, opacity):
        super().__init__(preview)
        self.opacity = opacity
        self._preview = preview
        self._item = preview.create_image(0, 0, anchor="nw", state="hidden")
        self._photo = None
        self._images = {}
        self._pixels = WeakKeyDictionary()
        self._fonts = {}
        self._dirty = True

    def _create(self, kind, args, options):
        item = super()._create(kind, args, options)
        if kind == "image" and options.get("image"):
            self._images[item] = options["image"]
        self._dirty = True
        return item

    def itemconfigure(self, item, **options):
        result = super().itemconfigure(item, **options)
        if options:
            self._dirty = True
        if "image" in options:
            if options["image"]:
                self._images[item] = options["image"]
            else:
                self._images.pop(item, None)
        return result

    def coords(self, item, *position):
        if position:
            self._dirty = True
        return super().coords(item, *position)

    def delete(self, *args):
        result = super().delete(*args)
        if args:
            if "all" in args:
                self._images.clear()
            else:
                for target in args:
                    self._images.pop(target, None)
            self._dirty = True
        return result

    def destroy(self):
        self._photo = None
        self._images.clear()
        self._pixels.clear()
        self._fonts.clear()
        super().destroy()

    def invalidate_photo(self, photo):
        self._pixels.pop(photo, None)
        self._dirty = True

    def _draw_text(self, draw, item, box, left, top):
        value = self.itemcget(item, "text")
        if not value:
            return
        spec = self.itemcget(item, "font") or "TkDefaultFont"
        font = self._fonts.get(spec)
        if font is None:
            fields = self.tk.call("font", "actual", spec)
            actual = dict(zip(fields[::2], fields[1::2]))
            pixels = max(1, round(int(actual["-size"]) * float(self.tk.call("tk", "scaling"))))
            picture = _picture_font(actual["-family"], pixels, actual["-weight"] == "bold")
            ascent = int(self.tk.call("font", "metrics", spec, "-ascent"))
            if len(self._fonts) >= 64:
                self._fonts.pop(next(iter(self._fonts)))
            font = self._fonts[spec] = picture, ascent
        picture, ascent = font
        draw.text((box[0] - left + 1, box[1] - top + ascent), value,
                  font=picture, anchor="ls", fill=self.itemcget(item, "fill"))

    def paint(self, width, height):
        if not self._dirty:
            return
        self._dirty = False
        bounds = self.bbox("all")
        if bounds is None:
            self._preview.itemconfigure(self._item, state="hidden")
            return
        x0, y0, x1, y1 = bounds
        left, top = max(0, x0), max(0, y0)
        right, bottom = min(width, x1), min(height, y1)
        if left >= right or top >= bottom:
            self._preview.itemconfigure(self._item, state="hidden")
            return
        image = Image.new("RGBA", (right - left, bottom - top))
        draw = ImageDraw.Draw(image)
        for item in self.find_all():
            box = self.bbox(item)
            if box is None:
                continue
            kind = self.type(item)
            if kind == "image":
                photo = self._images.get(item)
                if photo is not None:
                    if photo not in self._pixels:
                        self._pixels[photo] = ImageTk.getimage(photo)
                    image.alpha_composite(self._pixels[photo], (box[0] - left, box[1] - top))
            elif kind == "text":
                self._draw_text(draw, item, box, left, top)
            else:
                coords = self.coords(item)
                points = [(x - left, y - top) for x, y in zip(coords[::2], coords[1::2])]
                fill = self.itemcget(item, "fill") or None
                if kind == "line":
                    draw.line(points, fill=fill, width=max(1, round(float(self.itemcget(item, "width")))))
                    continue
                outline = self.itemcget(item, "outline") or None
                stroke = max(1, round(float(self.itemcget(item, "width"))))
                if kind == "rectangle":
                    draw.rectangle(points, fill=fill, outline=outline, width=stroke)
                elif kind == "polygon":
                    xs, ys = zip(*points)
                    smooth = self.itemcget(item, "smooth") in ("1", "true")
                    box_fill = not outline and len(points) == 4 and len(set(xs)) == len(set(ys)) == 2
                    if smooth or box_fill:
                        # Tk fills up to the far edge. Pillow includes it, which
                        # otherwise paints over a one-pixel seam in the preview.
                        x0, y0, x1, y1 = min(xs), min(ys), max(xs) - 1, max(ys) - 1
                        if x1 >= x0 and y1 >= y0:
                            radius = max(0, points[0][0] - x0) if smooth else 0
                            draw.rounded_rectangle((x0, y0, x1, y1), radius=radius,
                                                   fill=fill, outline=outline, width=stroke)
                    else:
                        draw.polygon(points, fill=fill, outline=outline, width=stroke)
        image.putalpha(image.getchannel("A").point([round(value * self.opacity / 100) for value in range(256)]))
        if ImageTk is None:
            data = BytesIO()
            image.save(data, format="PNG")
            self._photo = tk.PhotoImage(master=self._preview, data=data.getvalue(), format="png")
        else:
            self._photo = ImageTk.PhotoImage(image, master=self._preview)
        self._preview.coords(self._item, left, top)
        self._preview.itemconfigure(self._item, image=self._photo, state="normal")
