#!/usr/bin/env python3
"""
Render a markdown table to PNG using pandoc.

Requires: pandoc, wkhtmltoimage (from wkhtmltopdf package), Pillow.
Install: apt-get install pandoc wkhtmltopdf  (or equivalent); pip install Pillow.
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image


# Emoji commonly used in LLM-generated tables -> symbols (wkhtmltoimage does not render emoji)
_EMOJI_TO_SYMBOL = {
    "\u2705": "[OK]",         # ✅ white check mark
    "\u274c": "[X]",          # ❌ cross mark
    "\u2714\ufe0f": "[OK]",   # ✔️ check mark
    "\u2714": "[OK]",         # ✔ heavy check
    "\u2716\ufe0f": "[X]",    # ✖️ cross mark
    "\u2716": "[X]",          # ✖ heavy ballot X
    "\u2b50": "*",            # ⭐ star
    "\u2b50\ufe0f": "*",      # ⭐ star (variant)
    "\U0001f3c6": "#1",       # 🏆 trophy
    "\U0001f947": "1st",      # 🥇 1st place
    "\U0001f948": "2nd",      # 🥈 2nd place
    "\U0001f949": "3rd",      # 🥉 3rd place
    "\U0001f4c8": "^",        # 📈 chart increasing
    "\U0001f4c9": "v",        # 📉 chart decreasing
    "\U0001f4ca": "",         # 📊 bar chart (remove)
    "\u26a0\ufe0f": "!",      # ⚠️ warning
    "\u26a0": "!",            # ⚠ warning
    "\u27a1\ufe0f": "->",     # ➡️ right arrow
    "\u2b05\ufe0f": "<-",     # ⬅️ left arrow
    "\u2b06\ufe0f": "^",      # ⬆️ up arrow
    "\u2b07\ufe0f": "v",      # ⬇️ down arrow
    "\u2795": "+",            # ➕ plus
    "\u2796": "-",            # ➖ minus
    "\U0001f534": "(*)",      # 🔴 red circle
    "\U0001f7e2": "(*)",      # 🟢 green circle
    "\U0001f7e1": "(-)",      # 🟡 yellow circle
    "\U0001f4a1": "(!)",      # 💡 light bulb
    "\U0001f525": "(!)",      # 🔥 fire
    "\u2728": "*",            # ✨ sparkles
    "\U0001f3af": "(*)",      # 🎯 direct hit
}


def _replace_emoji_with_symbols(text: str) -> str:
    """Replace common table emoji with ASCII/symbols for wkhtmltoimage compatibility."""
    result = text
    for emoji, symbol in _EMOJI_TO_SYMBOL.items():
        result = result.replace(emoji, symbol)
    return result


TABLE = """
| experiment                              | model                                                | arc   | hellaswag | mmlu  | mmlu_pro |
|-----------------------------------------|------------------------------------------------------|------:|----------:|------:|---------:|
| ✅linear-projection-embeddings-poc        | Llama-3.2-1B_ft_emb_a16e753d                         | 49.17 |     30.23 | 40.32 |     9.72 |
| ✅linear-projection-embeddings-poc        | Llama-3.2-1B_ft_linear_projection_emb_905f1f90       | 23.56 |      0.07 |  0.00 |     0.07 |
| ✅linear-projection-embeddings-scaled     | Llama-3.2-1B_ft_emb_79810702                         | 50.45 |     29.09 | 37.46 |    10.09 |
| ✅linear-projection-embeddings-scaled     | Llama-3.2-1B_ft_linear_projection_emb_b72c6372       | 44.87 |     22.55 | 26.41 |     7.13 |
| ✅linear-projection-embeddings-scaled-3b  | Llama-3.2-3B_ft_emb_5ce12b88                         | 60.69 |     42.83 | 54.09 |    11.95 |
| ✅linear-projection-embeddings-scaled-3b  | Llama-3.2-3B_ft_linear_projection_emb_5f25cc92       | 36.48 |      4.75 |  0.00 |     4.45 |
| ✅original_models                         | Llama-3.2-1B                                         | 48.78 |     30.13 | 40.80 |     9.49 |
| ✅original_models                         | Llama-3.2-3B                                         | 58.77 |     44.40 | 56.96 |    11.80 |
"""


_STYLE_BLOCK = """
<style>
  body {
    font-family: system-ui, -apple-system, 'Segoe UI', sans-serif;
    margin: 16px;
    width: fit-content;
    max-width: 100%;
    box-sizing: border-box;
  }
  table {
    border-collapse: collapse;
    width: 100%;
    max-width: 100%;
    font-size: 14px;
    table-layout: auto;
    box-sizing: border-box;
  }
  th, td {
    border: 1px solid #cbd5e1;
    padding: 10px 12px;
    text-align: left;
    box-sizing: border-box;
    white-space: nowrap;
  }
  th { background: #94a3b8; color: #1e293b; font-weight: 600; }
  th:nth-child(n+3), td:nth-child(n+3) { text-align: right; }
  tbody tr:nth-child(even) { background: #f1f5f9; }
  tbody tr:hover { background: #e2e8f0; }
  td.best { background: #bbf7d0; font-weight: 600; }
</style>
"""

_SCRIPT_BLOCK = """
<script>
(function() {
  var table = document.querySelector('table');
  if (!table || !table.tBodies.length) return;
  var rows = table.tBodies[0].rows;
  var numCols = rows[0].cells.length;

  function isNumericalColumn(col) {
    var hasNumber = false;
    for (var r = 0; r < rows.length; r++) {
      var text = (rows[r].cells[col].textContent || '').trim().replace(/,/g, '');
      if (text === '') continue;
      var n = parseFloat(text);
      if (isNaN(n)) return false;
      hasNumber = true;
    }
    return hasNumber;
  }

  for (var col = 0; col < numCols; col++) {
    if (!isNumericalColumn(col)) continue;
    var values = [];
    for (var r = 0; r < rows.length; r++) {
      var text = (rows[r].cells[col].textContent || '').trim().replace(/,/g, '');
      var n = parseFloat(text);
      values.push(isNaN(n) ? -Infinity : n);
    }
    var maxVal = Math.max.apply(null, values);
    for (var r = 0; r < rows.length; r++) {
      if (values[r] === maxVal) rows[r].cells[col].classList.add('best');
    }
  }

  if (table) {
    var body = document.body;
    var tableWidth = table.scrollWidth;
    var margin = 2 * 16;
    var adaptiveWidth = tableWidth + margin;
    body.style.width = adaptiveWidth + 'px';
    body.style.maxWidth = '100%';
  }
})();
</script>
"""


def _is_white(pixel: tuple[int, int, int], white_threshold: int) -> bool:
    r, g, b = pixel
    return r >= white_threshold and g >= white_threshold and b >= white_threshold


def _crop_right_white_padding(
    path: Path,
    white_threshold: int = 250,
    margin: int = 1,
) -> None:
    """Crop image in-place so right white padding equals left white padding."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    pixels = img.load()

    left_padding = 0
    for x in range(w):
        for y in range(h):
            if not _is_white(pixels[x, y], white_threshold):
                break
        else:
            left_padding = x + 1
            continue
        break

    right_content = -1
    for x in range(w - 1, -1, -1):
        for y in range(h):
            if not _is_white(pixels[x, y], white_threshold):
                right_content = x
                break
        else:
            continue
        break

    if right_content < 0:
        return
    new_width = right_content + margin + left_padding
    if new_width < w:
        img.crop((0, 0, new_width, h)).save(path)


def md_table_to_png(
    md_content: str,
    output_path: Path | None = None,
    width: int = 2100,
) -> Path:
    """
    Convert a markdown table string to a PNG image file.

    Requires: pandoc, wkhtmltoimage (from wkhtmltopdf package).

    Args:
        md_content: Markdown table source (e.g. "| a | b |\\n|---|---|\\n| 1 | 2 |").
        output_path: Where to write the PNG. If None, a temporary file is used.
        width: Output image width in pixels.

    Returns:
        Path to the created PNG file. Caller may read bytes or move/delete the file.
    """
    md_content = _replace_emoji_with_symbols(md_content)
    md_path: Path
    own_md = False
    if output_path is None:
        output_path = Path(tempfile.mktemp(suffix=".png"))
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".md", delete=False
    ) as f:
        f.write(md_content)
        md_path = Path(f.name)
        own_md = True

    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".html", delete=False
        ) as f:
            html_path = Path(f.name)

        try:
            result = subprocess.run(
                [
                    "pandoc",
                    str(md_path),
                    "-f", "markdown",
                    "-t", "html",
                    "--standalone",
                    "-o", str(html_path),
                ],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(f"pandoc error: {result.stderr}")

            html_content = html_path.read_text(encoding="utf-8")
            if "</head>" in html_content:
                html_content = html_content.replace("</head>", _STYLE_BLOCK + "</head>")
            if "</body>" in html_content:
                html_content = html_content.replace("</body>", _SCRIPT_BLOCK + "</body>")
            html_path.write_text(html_content, encoding="utf-8")

            result = subprocess.run(
                [
                    "wkhtmltoimage",
                    "--width", str(width),
                    "--enable-local-file-access",
                    "--quiet",
                    str(html_path),
                    str(output_path),
                ],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(f"wkhtmltoimage error: {result.stderr}")

            _crop_right_white_padding(output_path)
            return output_path
        finally:
            if html_path.exists():
                html_path.unlink()
    finally:
        if own_md and md_path.exists():
            md_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Render markdown table to PNG via pandoc.")
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=None,
        help="Input markdown file (default: use built-in TABLE or stdin)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output PNG path (default: random temp file)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1200,
        help="Output image width in pixels (default: 1200)",
    )
    args = parser.parse_args()

    if args.input is not None:
        if not args.input.exists():
            print(f"Error: input file not found: {args.input}", file=sys.stderr)
            sys.exit(1)
        md_content = args.input.read_text(encoding="utf-8")
    else:
        md_content = sys.stdin.read() if not sys.stdin.isatty() else TABLE.strip()

    try:
        png_path = md_table_to_png(md_content, output_path=args.output, width=args.width)
        print(f"Saved: {png_path}")
    except RuntimeError as e:
        print(e, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
