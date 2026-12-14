from __future__ import annotations

import io
import logging
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Callable, Sequence

import pymupdf

from app.ingestion.pdf_extractor import PageContent

logger = logging.getLogger(__name__)

OCRBackendFn = Callable[[bytes, str], str]


class OCRProcessor:
    """Runs OCR on PDF pages flagged with needs_ocr=True."""

    def __init__(
        self,
        dpi: int = 300,
        lang: str = "eng",
        ocr_fn: OCRBackendFn | None = None,
    ) -> None:
        if dpi <= 0:
            raise ValueError("dpi must be positive")
        self.dpi = dpi
        self.lang = lang
        self._ocr_fn = ocr_fn
        self._rapidocr: object | None = None

    def _tesseract_available(self) -> bool:
        if shutil.which("tesseract") is None:
            return False
        try:
            import PIL.Image  # noqa: F401
            import pytesseract  # noqa: F401
            return True
        except ImportError:
            return False

    def _rapidocr_available(self) -> bool:
        try:
            import rapidocr_onnxruntime  # noqa: F401
            return True
        except ImportError:
            return False

    def is_available(self) -> bool:
        """Return True if a custom OCR callback, tesseract, or rapidocr-onnxruntime is available."""
        if self._ocr_fn is not None:
            return True
        return self._tesseract_available() or self._rapidocr_available()

    def process_page(self, pdf_path: str | Path, page_number: int) -> str:
        """Render a 1-indexed PDF page to PNG and extract text via OCR."""
        if page_number < 1:
            raise ValueError("page_number must be >= 1")

        path = Path(pdf_path)
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {path}")

        with pymupdf.open(path) as doc:
            if page_number > len(doc):
                raise IndexError(
                    f"page_number {page_number} out of range for {path.name} ({len(doc)} pages)"
                )
            pixmap = doc[page_number - 1].get_pixmap(dpi=self.dpi)
            png_bytes = pixmap.tobytes("png")

        return self._run_ocr(png_bytes).strip()

    def process_pages(
        self,
        pdf_path: str | Path,
        pages: Sequence[PageContent],
        *,
        skip_if_unavailable: bool = True,
    ) -> list[PageContent]:
        """Run OCR on pages where needs_ocr is True, returning updated PageContent list."""
        if not any(page.needs_ocr for page in pages):
            return list(pages)

        if not self.is_available():
            if skip_if_unavailable:
                logger.warning("OCR backend unavailable; skipping OCR for %s", pdf_path)
                return list(pages)
            raise RuntimeError(
                "OCR backend unavailable: install tesseract + pytesseract/Pillow or pass ocr_fn."
            )

        updated: list[PageContent] = []
        for page in pages:
            if not page.needs_ocr:
                updated.append(page)
                continue

            ocr_text = self.process_page(pdf_path, page.page_number)
            if ocr_text:
                updated.append(
                    replace(
                        page,
                        text=ocr_text,
                        char_count=len(ocr_text),
                        needs_ocr=False,
                    )
                )
            else:
                updated.append(page)

        return updated

    def _run_ocr(self, png_bytes: bytes) -> str:
        if self._ocr_fn is not None:
            return self._ocr_fn(png_bytes, self.lang)

        if self._tesseract_available():
            from PIL import Image
            import pytesseract

            with Image.open(io.BytesIO(png_bytes)) as img:
                return pytesseract.image_to_string(img, lang=self.lang)

        if self._rapidocr_available():
            if self._rapidocr is None:
                from rapidocr_onnxruntime import RapidOCR

                self._rapidocr = RapidOCR()
            preprocessed = self._preprocess_png(png_bytes)
            result, _ = self._rapidocr(preprocessed)
            if not result:
                return ""
            return self._format_rapidocr_lines(result)

        raise RuntimeError(
            "OCR backend unavailable: install rapidocr-onnxruntime or tesseract + pytesseract/Pillow."
        )

    @staticmethod
    def _preprocess_png(png_bytes: bytes) -> bytes:
        """Convert rendered page to grayscale with autocontrast and sharpening for cleaner OCR."""
        try:
            from PIL import Image, ImageFilter, ImageOps
        except ImportError:
            return png_bytes

        with Image.open(io.BytesIO(png_bytes)) as img:
            gray = img.convert("L")
            enhanced = ImageOps.autocontrast(gray, cutoff=2).filter(ImageFilter.SHARPEN)
            buf = io.BytesIO()
            enhanced.save(buf, format="PNG")
            return buf.getvalue()

    @staticmethod
    def _format_rapidocr_lines(result: Sequence[Sequence[object]]) -> str:
        """Sort RapidOCR detections into top-to-bottom, left-to-right reading order."""
        items: list[tuple[float, float, float, str]] = []
        for entry in result:
            if len(entry) < 2 or not entry[1]:
                continue
            text = str(entry[1]).strip()
            if not text:
                continue
            box = entry[0]
            if isinstance(box, (list, tuple)) and len(box) >= 4:
                ys = [float(pt[1]) for pt in box]
                xs = [float(pt[0]) for pt in box]
                y_center = (min(ys) + max(ys)) / 2.0
                height = max(1.0, max(ys) - min(ys))
                x_left = min(xs)
            else:
                y_center, height, x_left = float(len(items)), 20.0, 0.0
            items.append((y_center, x_left, height, text))

        if not items:
            return ""

        items.sort(key=lambda item: (item[0], item[1]))
        lines: list[list[tuple[float, float, str]]] = []
        for y_center, x_left, height, text in items:
            if not lines:
                lines.append([(y_center, x_left, text)])
                continue
            prev_line = lines[-1]
            prev_y = sum(p[0] for p in prev_line) / len(prev_line)
            if abs(y_center - prev_y) <= max(10.0, height * 0.5):
                prev_line.append((y_center, x_left, text))
            else:
                lines.append([(y_center, x_left, text)])

        formatted_lines = [
            " ".join(text for _, _, text in sorted(line, key=lambda p: p[1]))
            for line in lines
        ]
        return "\n".join(formatted_lines)
