"""NVIDIA Nemotron OCR – Triton gRPC backend.

Runs the detector (``scene_text_det``) and recognizer (``scene_text_rec``)
models via Triton gRPC inference against a running Nemotron OCR NIM container.
All pre/post-processing (image padding, NMS, quad rectification, grid sampling,
relational model, text decoding) is executed on the local host using the
``nemotron_ocr`` package, so a CUDA GPU is still required.

Triton model I/O (from the NIM model repository):
  scene_text_det:
    input  IMAGES              FP16  [B, 3, 1024, 1024]
    output DET_CONFIDENCE      FP16  [B, 256, 256]
    output DET_RBOXES          FP16  [B, 256, 256, 5]
    output DET_FEATURE_3       FP16  [B, 128, 256, 256]

  scene_text_rec:
    input  REC_RECTIFIED_QUADS FP16  [N, 128, 8, 32]
    output REC_OUTPUT          FP16  [N, 32, 858]
    output REC_FEATURES        FP16  [N, 32, 256]
"""

import logging
import platform
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Optional, Type

import numpy as np
import torch
import torch.nn.functional as F
from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.page import BoundingRectangle, TextCell

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import Page
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import NemotronOcrTritonOptions, OcrOptions
from docling.datamodel.settings import settings
from docling.exceptions import OperationNotAllowed
from docling.models.base_ocr_model import BaseOcrModel
from docling.utils.accelerator_utils import decide_device
from docling.utils.profiling import TimeRecorder

_log = logging.getLogger(__name__)

# Constants matching the NIM / local nemotron_ocr pipeline
_INFER_LENGTH = 1024
_DETECTOR_DOWNSAMPLE = 4
_NMS_PROB_THRESHOLD = 0.5
_NMS_IOU_THRESHOLD = 0.5
_NMS_MAX_REGIONS = 0
_PAD_COLOR = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float16)


class NemotronOcrTritonModel(BaseOcrModel):
    """OCR backend that calls Triton detector/recognizer inside a NIM container.

    All pre/post-processing runs locally using ``nemotron_ocr``; only the two
    heavy neural-network forward passes are offloaded to Triton via gRPC.
    """

    def __init__(
        self,
        enabled: bool,
        artifacts_path: Optional[Path],
        options: NemotronOcrTritonOptions,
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
        self.options: NemotronOcrTritonOptions
        self.scale = 3  # 72 dpi × 3 = 216 dpi

        if self.enabled:
            if not enable_remote_services:
                raise OperationNotAllowed(
                    "NemotronOcrTritonModel requires remote service access. "
                    "Set pipeline_options.enable_remote_services = True."
                )

            self._validate_runtime(accelerator_options=accelerator_options)
            self._import_and_init(artifacts_path=artifacts_path)

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _fail_runtime(message: str) -> None:
        _log.warning(message)
        raise RuntimeError(message)

    @classmethod
    def _validate_runtime(cls, accelerator_options: AcceleratorOptions) -> None:
        if sys.platform != "linux":
            cls._fail_runtime(
                "NemotronOcrTritonModel requires Linux (nemotron_ocr restriction)."
            )
        if platform.machine() != "x86_64":
            cls._fail_runtime(
                "NemotronOcrTritonModel requires an x86_64 machine."
            )
        if sys.version_info[:2] != (3, 12):
            cls._fail_runtime(
                "NemotronOcrTritonModel requires Python 3.12 (nemotron_ocr restriction)."
            )

        requested_device = decide_device(accelerator_options.device)
        if not requested_device.startswith("cuda"):
            cls._fail_runtime(
                "NemotronOcrTritonModel requires a CUDA device for local "
                "pre/post-processing."
            )

        import torch as _torch

        if not _torch.cuda.is_available():
            cls._fail_runtime(
                "NemotronOcrTritonModel requires CUDA, but torch.cuda.is_available() "
                "is False."
            )

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _import_and_init(self, artifacts_path: Optional[Path]) -> None:
        """Import heavy dependencies and initialise all local processors."""
        try:
            import tritonclient.grpc as _grpc  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "tritonclient[grpc] is not installed. "
                "Install it with: pip install tritonclient[grpc]"
            ) from exc

        try:
            from nemotron_ocr.inference.models.relational import GlobalRelationalModel
            from nemotron_ocr.inference.post_processing.indirect_grid_sample import (
                IndirectGridSample,
            )
            from nemotron_ocr.inference.post_processing.quad_rectify import QuadRectify
            from nemotron_ocr.inference.encoders.recognizer_encoder import (
                RecognitionTargetEncoder,
            )
            from nemotron_ocr.inference.encoders.relational_encoder import (
                RelationalTargetEncoder,
            )
            from nemotron_ocr.inference.post_processing.research_ops import (
                parse_relational_results,
                reorder_boxes,
            )
            from nemotron_ocr.inference.pre_processing import (
                interpolate_and_pad,
                pad_to_square,
            )
            from nemotron_ocr_cpp import (
                quad_non_maximal_suppression,
                region_counts_to_indices,
                rrect_to_quads,
            )
        except ImportError as exc:
            raise ImportError(
                "nemotron_ocr is not installed. Install the optional dependency "
                'via `pip install "docling[nemotron-ocr]"` on Linux x86_64 with '
                "Python 3.12 and CUDA 13.x."
            ) from exc

        import json

        # Store imported callables as instance attributes
        self._GlobalRelationalModel = GlobalRelationalModel
        self._IndirectGridSample = IndirectGridSample
        self._QuadRectify = QuadRectify
        self._RecognitionTargetEncoder = RecognitionTargetEncoder
        self._RelationalTargetEncoder = RelationalTargetEncoder
        self._parse_relational_results = parse_relational_results
        self._reorder_boxes = reorder_boxes
        self._interpolate_and_pad = interpolate_and_pad
        self._pad_to_square = pad_to_square
        self._quad_nms = quad_non_maximal_suppression
        self._region_counts_to_indices = region_counts_to_indices
        self._rrect_to_quads = rrect_to_quads

        # Resolve model dir and load relational model + charset
        model_dir = self._resolve_model_dir(artifacts_path)

        with open(model_dir / "charset.txt", "r", encoding="utf-8") as fh:
            charset = json.load(fh)

        self._device = torch.device("cuda:0")

        self._relational: GlobalRelationalModel = GlobalRelationalModel(
            num_input_channels=(2016, 512, 256, 128),
            recog_feature_depth=256,
            dropout=0.1,
            k=16,
            num_layers=4,
        )
        self._relational.load_state_dict(
            torch.load(model_dir / "relational.pth", weights_only=True), strict=True
        )
        self._relational = self._relational.to(self._device)
        self._relational.eval()
        self._relational.inference_mode = True

        self._recognizer_qr: QuadRectify = QuadRectify(8, 32)
        self._relational_qr: QuadRectify = QuadRectify(2, 3, isotropic=False)
        self._grid_sampler: IndirectGridSample = IndirectGridSample()

        self._recog_encoder: RecognitionTargetEncoder = RecognitionTargetEncoder(
            charset=charset,
            input_size=[1024, 1920],
            sequence_length=32,
            amp_opt=2,
            combine_duplicates=False,
            is_train=False,
        )
        self._relation_encoder: RelationalTargetEncoder = RelationalTargetEncoder(
            input_size=[1024, 1920], amp_opt=2, is_train=False
        )

        # Build Triton client (lazy connection – errors surface at first infer call)
        import tritonclient.grpc as grpcclient

        self._triton = grpcclient.InferenceServerClient(
            url=self.options.triton_url,
            verbose=False,
        )

    @staticmethod
    def _resolve_model_dir(artifacts_path: Optional[Path]) -> Path:
        """Return the directory containing relational.pth and charset.txt.

        Uses the same layout as the local Nemotron OCR model:
        ``<artifacts_path>/nvidia--nemotron-ocr-v1/checkpoints/``.
        Falls back to downloading from Hugging Face Hub if not found.
        """
        repo_cache_folder = "nvidia--nemotron-ocr-v1"

        if artifacts_path is not None:
            candidate = artifacts_path / repo_cache_folder / "checkpoints"
            if candidate.exists():
                return candidate

        # Auto-download from HF (detector.pth and recognizer.pth are not
        # needed, but the HF repo bundles all four files together)
        from huggingface_hub import hf_hub_download

        _log.info(
            "nemotron_ocr checkpoints not found locally; downloading relational "
            "model and charset from nvidia/nemotron-ocr-v1 on Hugging Face Hub."
        )
        downloaded: Optional[Path] = None
        for fname in ("relational.pth", "charset.txt"):
            path = hf_hub_download(
                repo_id="nvidia/nemotron-ocr-v1",
                filename=f"checkpoints/{fname}",
            )
            downloaded = Path(path).parent

        assert downloaded is not None
        return downloaded

    # ------------------------------------------------------------------
    # Triton inference helpers
    # ------------------------------------------------------------------

    def _run_detector(self, image_batch: torch.Tensor):
        """Call scene_text_det via Triton gRPC.

        Args:
            image_batch: FP16 tensor [B, 3, 1024, 1024] on CPU or GPU.

        Returns:
            (det_conf, det_rboxes, det_feature_3) all as FP16 CUDA tensors.
        """
        import tritonclient.grpc as grpcclient

        arr = image_batch.cpu().to(torch.float16).numpy()
        inpt = grpcclient.InferInput("IMAGES", list(arr.shape), "FP16")
        inpt.set_data_from_numpy(arr)

        outputs = [
            grpcclient.InferRequestedOutput("DET_CONFIDENCE"),
            grpcclient.InferRequestedOutput("DET_RBOXES"),
            grpcclient.InferRequestedOutput("DET_FEATURE_3"),
        ]
        result = self._triton.infer("scene_text_det", inputs=[inpt], outputs=outputs)

        det_conf = torch.from_numpy(result.as_numpy("DET_CONFIDENCE")).to(self._device)
        det_rboxes = torch.from_numpy(result.as_numpy("DET_RBOXES")).to(self._device)
        det_feat3 = torch.from_numpy(result.as_numpy("DET_FEATURE_3")).to(self._device)
        return det_conf, det_rboxes, det_feat3

    def _run_recognizer(self, rec_quads: torch.Tensor, batch_size: int = 128):
        """Call scene_text_rec via Triton gRPC.

        Args:
            rec_quads: FP16 tensor [N, 128, 8, 32] on GPU.
            batch_size: Maximum chunk size per Triton request.

        Returns:
            (rec_output, rec_features) as FP16 CUDA tensors.
        """
        import tritonclient.grpc as grpcclient

        rec_outputs_list = []
        rec_features_list = []
        n = rec_quads.shape[0]

        for start in range(0, n, batch_size):
            chunk = rec_quads[start : start + batch_size].half().cpu().numpy()
            inpt = grpcclient.InferInput(
                "REC_RECTIFIED_QUADS", list(chunk.shape), "FP16"
            )
            inpt.set_data_from_numpy(chunk)

            outputs = [
                grpcclient.InferRequestedOutput("REC_OUTPUT"),
                grpcclient.InferRequestedOutput("REC_FEATURES"),
            ]
            result = self._triton.infer(
                "scene_text_rec", inputs=[inpt], outputs=outputs
            )
            rec_outputs_list.append(
                torch.from_numpy(result.as_numpy("REC_OUTPUT")).to(self._device)
            )
            rec_features_list.append(
                torch.from_numpy(result.as_numpy("REC_FEATURES")).to(self._device)
            )

        rec_output = torch.cat(rec_outputs_list, dim=0)
        rec_features = torch.cat(rec_features_list, dim=0)
        return rec_output, rec_features

    # ------------------------------------------------------------------
    # Core inference pipeline (mirrors nemotron_ocr.inference.pipeline)
    # ------------------------------------------------------------------

    def _ocr_image(self, image_tensor: torch.Tensor, merge_level: str) -> list[dict]:
        """Run the full OCR pipeline on a single CHW FP16 image tensor."""
        original_shape = image_tensor.shape[1:]
        padded_length = int(max(original_shape))

        # Pre-process: pad to square, resize to 1024×1024
        padded = self._interpolate_and_pad(
            self._pad_to_square(image_tensor, padded_length, how="bottom_right").unsqueeze(0),
            _PAD_COLOR,
            _INFER_LENGTH,
        )  # [1, 3, 1024, 1024]

        # ── Detector (Triton) ─────────────────────────────────────────
        det_conf, det_rboxes, det_feature_3 = self._run_detector(padded)

        # ── NMS ───────────────────────────────────────────────────────
        with torch.no_grad():
            e2e_det_conf = torch.sigmoid(det_conf)
            e2e_det_coords = self._rrect_to_quads(
                det_rboxes.float(), _DETECTOR_DOWNSAMPLE
            )

            quads, confidence, region_counts = self._quad_nms(
                e2e_det_coords,
                e2e_det_conf,
                prob_threshold=_NMS_PROB_THRESHOLD,
                iou_threshold=_NMS_IOU_THRESHOLD,
                kernel_height=2,
                kernel_width=3,
                max_regions=_NMS_MAX_REGIONS,
                verbose=False,
            )[:3]

        del e2e_det_coords

        if quads.shape[0] == 0:
            return []

        # ── Quad rectification + grid sampling ───────────────────────
        with torch.no_grad():
            rec_rectified = self._recognizer_qr(
                quads.detach(), padded.shape[2], padded.shape[3]
            )
            rel_rectified = self._relational_qr(
                quads.detach().to(self._device), padded.shape[2], padded.shape[3]
            )
            input_indices = self._region_counts_to_indices(
                region_counts, quads.shape[0]
            )

            det_feat_fp32 = det_feature_3.float()
            rec_quads = self._grid_sampler(
                det_feat_fp32, rec_rectified.float(), input_indices
            )
            rel_quads = self._grid_sampler(
                det_feat_fp32,
                rel_rectified,
                input_indices.to(self._device),
            )
            del det_feat_fp32, det_feature_3, rec_rectified, rel_rectified

        # ── Recognizer (Triton) ───────────────────────────────────────
        rec_output, rec_features = self._run_recognizer(rec_quads)
        del rec_quads

        # ── Relational model (local PyTorch) ──────────────────────────
        if region_counts.sum() == 0:
            return []

        rel_output = self._relational(
            rel_quads.half().to(self._device),
            quads.to(self._device),
            region_counts.cpu(),
            rec_features.to(self._device),
        )
        del rel_quads

        words = rel_output["words"]
        lines = rel_output["lines"]
        line_var = rel_output["line_log_var_unc"]

        with torch.no_grad():
            words = [F.softmax(r, dim=1, dtype=torch.float32)[:, 1:] for r in words]

            scale_factor = padded_length / _INFER_LENGTH
            quads_scaled = quads * scale_factor

            output = {
                "sequences": F.softmax(rec_output.half(), dim=2, dtype=torch.float32),
                "region_counts": region_counts,
                "quads": quads_scaled,
                "raw_detector_confidence": e2e_det_conf,
                "confidence": confidence,
                "relations": words,
                "line_relations": lines,
                "line_rel_var": line_var,
                "fg_colors": None,
                "fonts": None,
                "tt_log_var_uncertainty": None,
                "e2e_recog_features": rec_features,
            }

        # ── Decode text ───────────────────────────────────────────────
        from nemotron_ocr.inference.post_processing.data.text_region import TextBlock

        batch = self._recog_encoder.convert_targets_to_labels(
            output, image_size=None, is_gt=False
        )
        relation_batch = self._relation_encoder.convert_targets_to_labels(
            output, image_size=None, is_gt=False
        )

        for example, rel_example in zip(batch, relation_batch):
            example.relation_graph = rel_example.relation_graph
            example.prune_invalid_relations()

        for example in batch:
            if example.relation_graph is None:
                continue
            for paragraph in example.relation_graph:
                block = []
                for line in paragraph:
                    for idx in line:
                        block.append(example[idx])
                if block:
                    example.blocks.append(TextBlock(block))

        for example in batch:
            for text_region in example:
                text_region.region = text_region.region.vertices

        orig_h, orig_w = int(original_shape[0]), int(original_shape[1])
        predictions = []
        for example in batch:
            boxes, texts, scores = self._parse_relational_results(
                example, level=merge_level
            )
            boxes, texts, scores = self._reorder_boxes(
                boxes, texts, scores, mode="top_left", dbscan_eps=10
            )

            if len(boxes) == 0:
                continue

            import numpy as _np

            boxes_array = _np.array(boxes, dtype=_np.float32).reshape(-1, 4, 2)
            boxes_array[:, :, 0] /= orig_w
            boxes_array[:, :, 1] /= orig_h

            for box, text, conf in zip(boxes_array.tolist(), texts, scores):
                predictions.append(
                    {
                        "text": str(text),
                        "confidence": float(conf),
                        # Same left/upper/right/lower convention as local nemotron_ocr:
                        # lower=topY, upper=bottomY (inverted), left/right are X
                        "left": min(p[0] for p in box),
                        "upper": max(p[1] for p in box),
                        "right": max(p[0] for p in box),
                        "lower": min(p[1] for p in box),
                    }
                )

        return predictions

    # ------------------------------------------------------------------
    # BaseOcrModel interface
    # ------------------------------------------------------------------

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

                    all_ocr_cells: list[TextCell] = []
                    for ocr_rect in ocr_rects:
                        if ocr_rect.area() == 0:
                            continue

                        high_res_image = page._backend.get_page_image(
                            scale=self.scale, cropbox=ocr_rect
                        )
                        image_width, image_height = high_res_image.size

                        # Convert PIL RGB image to CHW FP16 tensor
                        import numpy as _np

                        img_array = _np.array(high_res_image)
                        del high_res_image
                        from torchvision.transforms.functional import convert_image_dtype

                        img_tensor = convert_image_dtype(
                            torch.from_numpy(img_array).permute(2, 0, 1),
                            dtype=torch.float16,
                        )
                        del img_array

                        try:
                            raw_predictions = self._ocr_image(
                                img_tensor, self.options.merge_level
                            )
                        except Exception as exc:
                            _log.error(
                                "Nemotron Triton OCR failed for page %s: %s",
                                page.page_no,
                                exc,
                            )
                            raw_predictions = []
                        finally:
                            del img_tensor

                        for idx, pred in enumerate(raw_predictions):
                            # Coords from _ocr_image are normalised [0,1] with the
                            # same inverted-Y convention as local nemotron_ocr:
                            # lower=topY, upper=bottomY.
                            left = pred["left"] * image_width / self.scale + ocr_rect.l
                            top = pred["lower"] * image_height / self.scale + ocr_rect.t
                            right = pred["right"] * image_width / self.scale + ocr_rect.l
                            bottom = pred["upper"] * image_height / self.scale + ocr_rect.t
                            text = pred["text"]

                            all_ocr_cells.append(
                                TextCell(
                                    index=idx,
                                    text=text,
                                    orig=text,
                                    from_ocr=True,
                                    confidence=float(pred["confidence"]),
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
                            )

                    self.post_process_cells(all_ocr_cells, page)

                if settings.debug.visualize_ocr:
                    self.draw_ocr_rects_and_cells(conv_res, page, ocr_rects)

                yield page

    @classmethod
    def get_options_type(cls) -> Type[OcrOptions]:
        return NemotronOcrTritonOptions
