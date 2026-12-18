"""Render the reviewed extension report with embedded charts (Python-Markdown)."""
import base64
import re
from pathlib import Path

import markdown

DOC = Path(__file__).resolve().parents[1] / "02_docs" / "四项拓展实验.md"
STYLE = """
* {box-sizing:border-box}
body {background:#eef3f6;color:#233e51;font:16px/1.85 "Microsoft YaHei",sans-serif;margin:0}
main {max-width:1150px;margin:28px auto;padding:35px min(5vw,62px) 64px;background:white;
      border-top:6px solid #147873;box-shadow:0 3px 19px #17445a12}
h1,h2,h3 {color:#173c57;line-height:1.45}
h1 {font-size:2em;margin:0 0 16px}
h2 {font-size:1.42em;border-bottom:1px solid #cfdae3;padding-bottom:9px;margin:2em 0 .8em}
h3 {font-size:1.1em;margin-top:1.6em}
strong {color:#0a6560}
img {display:block;width:100%;height:auto;margin:20px auto;max-width:980px}
img[alt^="种子"] {max-width:790px}
table {width:100%;white-space:nowrap;font-size:.9em;border-collapse:collapse;font-variant-numeric:tabular-nums}
.scroll {overflow-x:auto;margin:20px 0}
td,th {padding:10px 12px;text-align:left;border-bottom:1px solid #dde6eb}
th {background:#183f5b;color:white}
tr:nth-child(even) {background:#f1f6f9}
main>p:first-of-type {background:#eef8f6;border-left:4px solid #17807c;padding:12px 18px}
a {color:#165d83} li {margin:6px 0}
@media(max-width:660px) {main {margin:0;padding:20px 4%}h1{font-size:1.55em}body{font-size:15px}}
@media print {body,main{background:white;margin:0;box-shadow:none;padding:0;font-size:10pt}
h2,h3{break-after:avoid}img,table,tr{break-inside:avoid}.scroll{overflow:visible}
table{white-space:normal}th{background:#e6eef2;color:#173c57}td,th{padding:4px}}
"""


def embed(match):
    f = DOC.parent / match.group(1)
    return 'src="data:image/png;base64,' + base64.b64encode(f.read_bytes()).decode("ascii") + '"'


if __name__ == "__main__":
    source = DOC.read_text(encoding="utf-8")
    for link in re.findall(r"\]\(([^)]+)\)", source):
        assert (DOC.parent / link).exists(), link
    body = markdown.markdown(source, extensions=["tables"])
    body = re.sub(r'src="([^"]+\.png)"', embed, body)
    body = body.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")
    assert body.count("data:image/png;base64,") == 5
    page = ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>交通标志分类的四项拓展实验</title><style>' + STYLE +
            '</style></head><body><main>' + body + '</main></body></html>')
    DOC.with_suffix(".html").write_text(page,encoding="utf-8")
    print("Rendered",body.count("<table>"),"tables and",body.count("data:image/png;base64,"),"charts")
