"""Regression checks for the visible-figure and published-table comparisons."""
import importlib.util
import json
from pathlib import Path

import pytest


def test_valid_artifacts_with_changed_contents_are_rejected(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    image = pytest.importorskip("PIL.Image")
    module_path = Path(__file__).resolve().parents[1] / "scripts/verify_reproduction.py"
    spec = importlib.util.spec_from_file_location("paper_verify", module_path)
    verify = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verify)
    monkeypatch.setattr(verify, "ROOT", tmp_path)
    figures = tmp_path / "figures"
    figures.mkdir()
    pdf, png = figures / "Fig1.pdf", figures / "Fig1.png"
    table = tmp_path / "table.tex"

    def draw_pdf(width):
        with pymupdf.open() as doc:
            page = doc.new_page(width=100, height=60)
            page.draw_rect((5, 5, width, 20), fill=(0, 0, 0))
            page.insert_text((8, 42), "A fixed label")
            doc.save(pdf)

    draw_pdf(55)
    image.new("RGBA", (40, 20), "white").save(png)
    table.write_text("Group & 15 " + r"\\" + "\n")
    (tmp_path / "reproduce").mkdir()
    ref = {"figures": {"Fig1": {"pdf": verify.figure_signature(pdf),
                               "png": verify.figure_signature(png)}},
           "tables": [{"paper": "table.tex", "generated": "table.tex",
                       "signature": verify.table_signature(table)}]}
    (tmp_path / "reproduce/display_validation.json").write_text(json.dumps(ref))
    results, tables = verify.verify_displays(tmp_path, ["Fig1"])
    assert all(item["passed"] for item in results + tables)
    draw_pdf(65)
    image.new("RGBA", (40, 20), "black").save(png)
    table.write_text("Group & 16 " + r"\\" + "\n")
    results, tables = verify.verify_displays(tmp_path, ["Fig1"])
    assert not any(item["passed"] for item in results + tables)
    assert "rgb_72dpi" in results[0]["reason"]
    assert "rgba_sha256" in results[1]["reason"]
