"""Compare local Nemotron OCR vs NIM container OCR on the same PDF."""

import difflib
import time
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    NemotronOcrNimOptions,
    NemotronOcrOptions,
    NemotronOcrTritonOptions,
    PdfPipelineOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption

PDF = Path("/raid/charlesb/datasets/DocLayNet.pdf")
NIM_URL = "http://localhost:8000"
TRITON_URL = "localhost:8001"


def make_converter(ocr_options, enable_remote_services=False):
    opts = PdfPipelineOptions()
    opts.do_ocr = True
    opts.enable_remote_services = enable_remote_services
    opts.ocr_options = ocr_options
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def run(label, converter):
    print(f"\n{'='*60}\nRunning: {label}\n{'='*60}")
    t0 = time.perf_counter()
    result = converter.convert(str(PDF))
    elapsed = time.perf_counter() - t0
    md = result.document.export_to_markdown()
    out = Path(f"nemotron_out_{label}.md")
    out.write_text(md)
    words = len(md.split())
    print(f"  time : {elapsed:.1f}s")
    print(f"  words: {words}")
    print(f"  size : {out.stat().st_size // 1024} KB  →  {out}")
    return md


local_md = run(
    "local",
    make_converter(NemotronOcrOptions(force_full_page_ocr=True, merge_level="sentence")),
)

nim_md = run(
    "nim",
    make_converter(
        NemotronOcrNimOptions(
            url=NIM_URL,
            force_full_page_ocr=True,
            merge_level="sentence",
        ),
        enable_remote_services=True,
    ),
)

triton_md = run(
    "triton",
    make_converter(
        NemotronOcrTritonOptions(
            triton_url=TRITON_URL,
            force_full_page_ocr=True,
            merge_level="sentence",
        ),
        enable_remote_services=True,
    ),
)

def show_diff(label_a, md_a, label_b, md_b, diff_path: Path):
    lines_a = md_a.splitlines(keepends=True)
    lines_b = md_b.splitlines(keepends=True)
    diff = list(
        difflib.unified_diff(lines_a, lines_b, fromfile=label_a, tofile=label_b, n=2)
    )
    diff_path.write_text("".join(diff))
    print(f"\n{'='*60}\nDiff ({label_a} vs {label_b})\n{'='*60}")
    if not diff:
        print("  outputs are identical")
    else:
        added = sum(1 for l in diff if l.startswith("+") and not l.startswith("+++"))
        removed = sum(1 for l in diff if l.startswith("-") and not l.startswith("---"))
        print(f"  +{added} / -{removed} lines changed  →  {diff_path}")
        for line in diff[:60]:
            print(line, end="")
        if len(diff) > 60:
            print(f"\n  ... ({len(diff) - 60} more diff lines in {diff_path})")


show_diff("local", local_md, "nim", nim_md, Path("nemotron_diff_local_vs_nim.txt"))
show_diff("local", local_md, "triton", triton_md, Path("nemotron_diff_local_vs_triton.txt"))
show_diff("nim", nim_md, "triton", triton_md, Path("nemotron_diff_nim_vs_triton.txt"))
