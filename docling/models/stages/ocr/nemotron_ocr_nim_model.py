"""NVIDIA Nemotron OCR NIM (container API) backend."""

import base64
import logging
from collections.abc import Iterable
from io import BytesIO
from pathlib import Path
from typing import Optional, Type

import requests
from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.page import BoundingRectangle, TextCell

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import Page
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import NemotronOcrNimOptions, OcrOptions
from docling.datamodel.settings import settings
from docling.exceptions import OperationNotAllowed
from docling.models.base_ocr_model import BaseOcrModel
from docling.utils.profiling import TimeRecorder

_log = logging.getLogger(__name__)


class NemotronOcrNimModel(BaseOcrModel):
    """OCR backend that forwards requests to a Nemotron OCR NIM container.

    The NIM exposes a ``POST /v1/infer`` endpoint that accepts base-64-encoded
    images and returns polygon bounding boxes for each detected text span.
    No local GPU or ``nemotron-ocr`` package is required.

    Requires ``pipeline_options.enable_remote_services = True``.
    """

    def __init__(
        self,
        enabled: bool,
        artifacts_path: Optional[Path],
        options: NemotronOcrNimOptions,
        accelerator_options: AcceleratorOptions,
        enable_remote_services: bool = False,
        **_kwargs,
    ):
        super().__init__(
            enabled=enabled,
            artifacts_path=artifacts_path,
            options=options,
            accelerator_options=accelerator_options,
        )
        self.options: NemotronOcrNimOptions
        self.scale = 3  # 72 dpi × 3 = 216 dpi, same scale as local model

        if self.enabled and not enable_remote_services:
            raise OperationNotAllowed(
                "NemotronOcrNimModel requires remote service access. "
                "Set pipeline_options.enable_remote_services = True."
            )

    @staticmethod
    def _encode_image(image) -> str:
        """Return a ``data:image/png;base64,…`` data URL for *image*."""
        buf = BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{b64}"

    def _call_nim(self, image) -> list[dict]:
        """POST one image to the NIM ``/v1/infer`` endpoint.

        Returns the ``text_detections`` list for that image, or an empty list
        on a non-2xx response.
        """
        url = str(self.options.url).rstrip("/") + "/v1/infer"
        payload = {
            "input": [{"type": "image_url", "url": self._encode_image(image)}],
            "merge_levels": [self.options.merge_level],
        }
        response = requests.post(
            url,
            json=payload,
            headers=dict(self.options.headers),
            timeout=self.options.timeout,
        )
        response.raise_for_status()
        items = response.json().get("data", [])
        if not items:
            return []
        return items[0].get("text_detections", [])

    @staticmethod
    def _detection_to_cell(
        detection: dict,
        index: int,
        ocr_rect: BoundingBox,
        image_width: int,
        image_height: int,
        scale: int,
    ) -> TextCell:
        """Convert a NIM ``TextDetection`` dict to a ``TextCell``.

        The NIM returns polygon ``points`` as normalised [0, 1] coordinates
        relative to the submitted image, matching the convention of the local
        ``nemotron_ocr`` package. We multiply by the image dimensions to get
        pixel coordinates, divide by *scale* to recover page-space coordinates,
        then offset by the OCR rectangle origin.
        """
        text_pred = detection["text_prediction"]
        text = text_pred["text"]
        confidence = float(text_pred.get("confidence") or 0.0)

        points = detection["bounding_box"]["points"]
        xs = [p["x"] for p in points]
        ys = [p["y"] for p in points]

        left = (min(xs) * image_width) / scale + ocr_rect.l
        top = (min(ys) * image_height) / scale + ocr_rect.t
        right = (max(xs) * image_width) / scale + ocr_rect.l
        bottom = (max(ys) * image_height) / scale + ocr_rect.t

        return TextCell(
            index=index,
            text=text,
            orig=text,
            from_ocr=True,
            confidence=confidence,
            rect=BoundingRectangle.from_bounding_box(
                BoundingBox(
                    l=left,
                    t=top,
                    r=right,
                    b=bottom,
                    coord_origin=CoordOrigin.TOPLEFT,
                )
            ),
        )

    def __call__(
        self, conv_res: ConversionResult, page_batch: Iterable[Page]
    ) -> Iterable[Page]:
        if not self.enabled:
            yield from page_batch
            return

        for page in page_batch:
            assert page._backend is not None
            if not page._backend.is_valid():
                yield page
            else:
                with TimeRecorder(conv_res, "ocr"):
                    ocr_rects = self.get_ocr_rects(page)

                    all_ocr_cells = []
                    for ocr_rect in ocr_rects:
                        if ocr_rect.area() == 0:
                            continue

                        high_res_image = page._backend.get_page_image(
                            scale=self.scale, cropbox=ocr_rect
                        )
                        image_width, image_height = high_res_image.size
                        try:
                            detections = self._call_nim(high_res_image)
                        except Exception as exc:
                            _log.error(
                                "Nemotron OCR NIM request failed for page %s: %s",
                                page.page_no,
                                exc,
                            )
                            detections = []
                        finally:
                            del high_res_image

                        cells = [
                            self._detection_to_cell(
                                detection=det,
                                index=idx,
                                ocr_rect=ocr_rect,
                                image_width=image_width,
                                image_height=image_height,
                                scale=self.scale,
                            )
                            for idx, det in enumerate(detections)
                        ]
                        all_ocr_cells.extend(cells)

                    self.post_process_cells(all_ocr_cells, page)

                if settings.debug.visualize_ocr:
                    self.draw_ocr_rects_and_cells(conv_res, page, ocr_rects)

                yield page

    @classmethod
    def get_options_type(cls) -> Type[OcrOptions]:
        return NemotronOcrNimOptions
