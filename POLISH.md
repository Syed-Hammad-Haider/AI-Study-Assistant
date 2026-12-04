# POLISH.md: UI/UX finishing tasks for Claude Code

Goal: the app should feel finished, consistent and hand-crafted, like a real product, not AI-generated.
Read `CLAUDE.md` first. Work through the tasks in order, with one small commit per task.

## Protected: do NOT change
- `study/` (retrieval, citations, Pydantic schemas, LLM calls), `evals/`, `evals/golden_set.jsonl`, `results.csv`.
- Page citations and the "I couldn't find this in your notes." behaviour.
- No new frameworks or heavy dependencies. Bootstrap and the existing Flask/Jinja stay.
- `pytest -q` must stay green. Add a test for every route or helper you add or change.

## 1. Automatic document titles (no more "Untitled")
When the user leaves the title empty, pick the first that works:
1. The PDF's metadata title (`pdf.metadata["Title"]`), if it's real text (not empty, not "untitled", not a file path, 3–80 characters).
2. A heading-like line from the first page: one of the first ~10 non-empty lines, 3–80 characters, not a page number, URL or date.
3. A short AI-generated title (at most 8 words) from the first ~1,500 characters, using `study.llm.call_json` with a tiny Pydantic model `{"title": str}`. If the AI call fails, skip this step silently.
4. The filename, cleaned: no extension, `_` and `-` become spaces, Title Case.

Put this in a new file, `title_utils.py`, at the repo root (not in `study/`), and call it from the upload route. Also let users **rename** a document on the dashboard (an inline edit with a small "Rename" button). Tests: one per step above, with the AI call faked.

## 2. Quiz experience
- Show one question at a time, or all questions with clear numbering, and a progress indicator ("Question 3 of 8").
- On submit:
  - a **score card** at the end: "7 / 10 · 70%" with a short message by score band
  - each question marked ✓/✗
  - the correct answer highlighted
  - the explanation, plus "See page X"
- Buttons: **Retry same quiz**, **New quiz**, **Back to document**.
- The quiz history table on the dashboard shows the date, difficulty, score and a small trend (best and last score).

## 3. Feedback and states
- Loading spinners and disabled buttons while the AI works. No double submits.
- Friendly error messages, such as "The AI is busy, please try again in a minute" for rate limits. Never show raw tracebacks.
- Empty states: no documents yet, no quiz history yet.
- Confirm before deleting a document.
- Enter submits the Ask box.
- Ask answer box: answer text, page badges (hover shows the passage), a small "Copy" button.

## 4. Visual consistency
- One colour palette, one font scale, consistent spacing and card styles across every page.
- Responsive layout that works on a phone.
- Page titles and breadcrumbs show the document title everywhere.
- No emojis in the UI or code. Use Bootstrap icons only.

## 5. Code hygiene (no "vibe-coded" look)
- Remove decorative banner comments (`# ─────`), emoji comments, filler like "Robustly…" or "Magic happens here", and commented-out code.
- Short docstrings that explain *why*, not *what*. Natural variable names.
- Remove unused imports and files. Use the `logging` module instead of `print`, except for the startup message in `app.py`.
- Replace `Model.query.get_or_404` with `db.get_or_404(Model, id)`, and replace `datetime.utcnow` with timezone-aware `datetime.now(timezone.utc)`.

## 6. README demo
- Add a "Screenshots" section. Leave placeholders `docs/screenshot-ask.png`, `docs/screenshot-quiz.png` and `docs/demo.gif`, which the owner will capture.
- Keep the results table and all the measured numbers exactly as they are.

## Done means
- All the tasks above are done, `pytest -q` is green, and the app runs with `python app.py`.
- Finish with a 5–8 bullet summary of what changed, and anything you skipped and why.
