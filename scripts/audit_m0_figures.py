"""Python-only export QA; visual signoff requires actual rendered-image review."""
import argparse
import hashlib
import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report/figures/m0_anchored_mamba2"


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--visual-reviewed", action="store_true")
    args = parser.parse_args(); checks = []
    for name in ("fold_gain", "horizon_mape", "time_memory"):
        svg = ET.parse(FIG / f"{name}.svg")
        text_nodes = list(svg.iter("{http://www.w3.org/2000/svg}text")); assert len(text_nodes) >= 10
        with pymupdf.open(FIG / f"{name}.pdf") as pdf:
            assert len(pdf) == 1; text = pdf[0].get_text(); assert len(text) > 100
            assert "MAPE" in text or "latency" in text
            if shutil.which("pdftoppm"):
                subprocess.run(["pdftoppm", "-r", "150", "-singlefile", "-png", str(FIG / f"{name}.pdf"), str(FIG / f"{name}_pdf_preview")], check=True)
                renderer = "Poppler pdftoppm"
            else:
                pdf[0].get_pixmap(dpi=150).save(FIG / f"{name}_pdf_preview.png")
                renderer = "existing Python PyMuPDF; no new system installation"
        with Image.open(FIG / f"{name}.png") as png:
            width, height = png.size; dpi = png.info.get("dpi")
            assert width > 2000 and height > 1000 and min(dpi) > 299
        checks.append({"figure": name, "svg_editable_text_nodes": len(text_nodes), "pdf_selectable_text_characters": len(text),
            "png_pixels": [width, height], "png_dpi": dpi, "pdf_renderer": renderer})
    result = {"status": "VERIFIED_AFTER_VISUAL_REVIEW" if args.visual_reviewed else "EXPORTS_PASS_PENDING_VISUAL_REVIEW",
        "backend": "Python/matplotlib", "checks": checks, "target_test_content": False,
        "source_csv": ["fold_gain_source_data.csv", "horizon_source_data.csv", "resource_source_data.csv"],
        "visual_review": "all three final PDF preview PNGs inspected: no clipping, text/legend overlap or broken glyphs" if args.visual_reviewed else "PENDING",
        "statistics": "seed2024 four overlapping source-validation configurations; no inferential intervals; resource median profiles with 30 technical repeats",
        "artifact_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(FIG.iterdir()) if p.is_file() and p.name != "QA.json"}}
    (FIG / "QA.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["status"])


if __name__ == "__main__": main()
