"""Automatic document titles and renaming."""
import io
from pathlib import Path

import title_utils
from models import Document, db
from tests.fakes import fake_llm

BENCH = Path(__file__).resolve().parent.parent / "evals" / "benchmark_docs"


def failing_llm():
    def boom(kwargs):
        raise RuntimeError("rate limited")
    return fake_llm(boom)


# step 1: PDF metadata
def test_metadata_title_is_used_when_it_is_real_text():
    assert title_utils.title_from_metadata("  TCP   Congestion Control ") == "TCP Congestion Control"


def test_metadata_title_rejects_placeholders_paths_and_bad_lengths():
    for junk in [None, "", "Untitled", "untitled-3", "C:\\Users\\me\\notes.docx", "/tmp/lecture.pdf",
                 "lecture4.pptx", "ab", "x" * 81, "Microsoft Word - notes"]:
        assert title_utils.title_from_metadata(junk) is None, junk


# step 2: heading from the first page
def test_first_page_heading_skips_page_numbers_urls_and_dates():
    page = "\n".join(["", "3", "Page 1 of 12", "https://book.systemsapproach.org",
                      "December 5, 2026", "12/05/2026", "Chapter 3: The Transport Layer", "Body text"])
    assert title_utils.title_from_first_page(page) == "Chapter 3: The Transport Layer"


def test_first_page_heading_gives_up_after_ten_lines():
    page = "\n".join(["42"] * 10 + ["A Heading Too Far Down"])
    assert title_utils.title_from_first_page(page) is None


# step 3: AI title
def test_ai_title_is_trimmed_to_eight_words():
    client = fake_llm({"title": "\"Notes On The Many Layers Of The Internet Protocol Suite.\""})
    assert title_utils.title_from_ai("some text", client=client) == "Notes On The Many Layers Of The Internet"


def test_ai_title_failure_is_skipped_silently():
    assert title_utils.title_from_ai("some text", client=failing_llm()) is None
    assert title_utils.title_from_ai("some text", client=fake_llm("not json")) is None


# step 4: filename
def test_filename_is_cleaned_into_title_case():
    assert title_utils.title_from_filename("lecture_03-tcp__basics.pdf") == "Lecture 03 Tcp Basics"
    assert title_utils.title_from_filename("CS301_TCP-notes.txt") == "CS301 TCP Notes"


# the order of the steps
def test_pick_title_tries_each_step_in_order():
    heading_page = "Week 4: Routing\nmore text"
    no_heading = "1\n2\n"
    ai = fake_llm({"title": "Routing Basics"})
    assert title_utils.pick_title("w4.pdf", heading_page, "t", meta_title="Routing Lecture", client=ai) == "Routing Lecture"
    assert title_utils.pick_title("w4.pdf", heading_page, "t", meta_title="Untitled", client=ai) == "Week 4: Routing"
    assert title_utils.pick_title("w4.pdf", no_heading, "t", client=ai) == "Routing Basics"
    assert title_utils.pick_title("week_4-routing.pdf", no_heading, "t", client=failing_llm()) == "Week 4 Routing"


# routes
def upload_pdf(client, title=""):
    pdf = (BENCH / "CN_TCP_Congestion_Control.pdf").read_bytes()
    r = client.post("/upload", data={"title": title, "file": (io.BytesIO(pdf), "cn_tcp.pdf")},
                    content_type="multipart/form-data")
    assert r.status_code == 302
    return int(r.headers["Location"].rstrip("/").split("/")[-1])


def test_upload_without_title_gets_an_automatic_one(client):
    doc_id = upload_pdf(client)
    with client.application.app_context():
        assert db.session.get(Document, doc_id).title == "TCP Congestion Control"


def test_upload_keeps_the_title_the_user_typed(client):
    doc_id = upload_pdf(client, title="My TCP notes")
    with client.application.app_context():
        assert db.session.get(Document, doc_id).title == "My TCP notes"


def test_rename_changes_the_title_and_ignores_blank_names(client):
    doc_id = upload_pdf(client)
    r = client.post(f"/document/{doc_id}/rename", data={"title": "  Week 7   congestion  "})
    assert r.status_code == 302
    client.post(f"/document/{doc_id}/rename", data={"title": "   "})
    with client.application.app_context():
        assert db.session.get(Document, doc_id).title == "Week 7 congestion"
    assert b"Week 7 congestion" in client.get(f"/document/{doc_id}").data
    assert client.post("/document/999/rename", data={"title": "x"}).status_code == 404
