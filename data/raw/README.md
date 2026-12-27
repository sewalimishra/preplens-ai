# Source material

Put the documents PrepLens should learn from in this folder (`.md`, `.txt` or `.pdf`), then run:

```bash
python -m preplens.ingest data/raw --reset
```

## Metadata

For `.md` and `.txt` files, add a header at the top so every chunk carries its subject, source and exam tags:

```
---
subject: Polity
source: Constitution of India (official text)
exam: UPSC,UPPCS
date: 2026-12-19
---
```

For PDFs, pass the same values on the command line: `--subject`, `--source`, `--exam`.

## What to use

Use only material you have the right to use and share:

- Official and public: NCERT textbooks, the Constitution of India, PIB releases, Economic Survey, India Year Book, previous year question papers
- Your own original notes

Do **not** commit coaching-institute notes, paid PDFs or scraped websites to a public repository. This folder's `.gitignore` rule keeps everything except this file and the sample note out of Git.
