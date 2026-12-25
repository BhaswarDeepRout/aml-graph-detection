"""Make docs/preview.png, the picture shown when somebody shares a link to the site.

Usage: python -m src.cases.preview --browser PATH_TO_CHROME_OR_EDGE

It uses the site's own style sheet, so its colours and font always match. Run it again
after changing the colours, the headline or the largest case.
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

from src.cases import pages
from src.cases.flow import draw
from src.cases.site import DOCS, read
from src.config import ROOT

SIZE = (1200, 630)
STYLE = """
body { width: 1200px; height: 630px; display: grid; overflow: hidden;
  grid-template-columns: 610px 1fr; align-items: center; padding: 0 20px 0 64px; }
.brand { font-size: 30px; margin: 0; max-width: none; }
h1 { font-size: 66px; margin: 26px 0 30px; }
p { font-size: 27px; margin: 0; }
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--browser", required=True)
    browser = parser.parse_args().browser
    cases = read(ROOT / "demo/data/cases.json")["cases"]
    case, _ = pages.hero_graph(cases)
    html = f"""<!DOCTYPE html><meta charset=utf-8>
<link rel=stylesheet href="{(DOCS / "site.css").as_uri()}"><style>{STYLE}</style>
<body class=blue><div><p class=brand>{pages.NAME}</p><h1>{pages.HEADLINE}</h1>
<p>Synthetic data. Decide, then see the answer.</p></div>{draw(case, pages.HERO)}"""
    with tempfile.TemporaryDirectory() as folder:
        page, picture = Path(folder) / "preview.html", Path(folder) / "preview.png"
        page.write_text(html, encoding="utf-8")
        options = [
            "--headless=new",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
        ]
        options += [
            f"--user-data-dir={folder}/profile",
            "--allow-file-access-from-files",
        ]
        options += [f"--window-size={SIZE[0]},{SIZE[1]}", f"--screenshot={picture}"]
        options += ["--virtual-time-budget=3000", page.as_uri()]
        subprocess.run([browser, *options], check=True, capture_output=True, timeout=60)
        (DOCS / "preview.png").write_bytes(picture.read_bytes())
    print("Wrote docs/preview.png")


if __name__ == "__main__":
    main()
