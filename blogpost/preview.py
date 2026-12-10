"""Local preview of the blog post, roughly in the style of the course site (Cayman theme).

    uv run --no-project --with markdown python preview.py      # writes preview.html, open it in a browser

Not part of the submission: the zip only needs _posts/ and assets/.
"""
import re
from pathlib import Path

import markdown

HERE = Path(__file__).parent
POST = next((HERE / "_posts" / "2026").glob("*-group35.md"))

text = POST.read_text()
_, front, body = text.split("---\n", 2)
meta = dict(line.split(": ", 1) for line in front.strip().splitlines())
title = meta.get("title", "").strip('"')
tldr = meta.get("tldr", "")

# Jekyll's {{ '/assets/...' | relative_url }} becomes a plain relative path
body = re.sub(r"\{\{\s*'/(assets/[^']+)'\s*\|\s*relative_url\s*\}\}", r"\1", body)
html_body = markdown.markdown(body, extensions=["extra", "sane_lists"])
words = len(re.sub(r"(?s)(## Use of AI assistants|## References).*", "", body).split())

page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  body {{ margin: 0; font-family: "Open Sans", "Helvetica Neue", Helvetica, Arial, sans-serif;
         font-size: 16px; line-height: 1.6; color: #606c71; }}
  header {{ color: #fff; text-align: center; padding: 3rem 2rem;
           background: linear-gradient(120deg, #155799, #159957); }}
  header h1 {{ margin: 0 0 .5rem; font-size: 2.4rem; }}
  header p {{ margin: 0 auto; max-width: 48rem; opacity: .85; }}
  main {{ max-width: 52rem; margin: 0 auto; padding: 2rem 1.5rem 4rem; }}
  h2 {{ color: #159957; margin-top: 2.2rem; }}
  a {{ color: #1e6bb8; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  img {{ max-width: 100%; display: block; margin: 1.5rem auto .3rem; }}
  p > em:only-child {{ display: block; text-align: center; font-size: .9rem; }}
  .meta {{ font-size: .8rem; color: #999; border-top: 1px solid #eee; margin-top: 3rem; padding-top: 1rem; }}
</style>
</head>
<body>
<header><h1>{title}</h1><p>{tldr}</p></header>
<main>
{html_body}
<p class="meta">Local preview of {POST.name}. Approximate word count before the AI section and references: {words}.</p>
</main>
</body>
</html>
"""
out = HERE / "preview.html"
out.write_text(page)
print("written", out)
