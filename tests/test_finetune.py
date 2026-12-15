"""Training pairs, the no-leakage rules, and the PyTorch training loop (on a tiny model, offline)."""
import json
import re

import pytest
import torch

from tests.fakes import fake_llm
from train import finetune_embeddings as ft
from train import pairs as tp

UDP = "UDP is a simple demultiplexer that adds ports and a checksum but no reliability or flow control."
TCP = "TCP opens a connection with a three-way handshake using SYN and ACK segments before data flows."
IP = "A router reads the destination address of each datagram and forwards it using its forwarding table."
WINDOW = "The advertised window tells the sender how much data the receiver can buffer right now."


def reply(*per_passage):
    return {"passages": [{"passage": i, "questions": qs} for i, qs in enumerate(per_passage, start=1)]}


# ---------- generating pairs ----------
def test_generate_for_chunks_returns_one_list_per_chunk_and_cleans_questions():
    client = fake_llm(reply(
        ["What does UDP add to IP?", "What does UDP add to IP?", "UDP adds ports", "According to the book, what is UDP?",
         "How does UDP detect ‑damaged data with its checksum?"],
        ["How does TCP open a connection with SYN and ACK?"]))
    out, stats = tp.generate_for_chunks([UDP, TCP], "m", client=client)
    assert out[0] == ["What does UDP add to IP?", "How does UDP detect -damaged data with its checksum?"]
    assert out[1] == ["How does TCP open a connection with SYN and ACK?"]
    assert stats.attempts == 1


def test_missing_out_of_range_and_malformed_answers_leave_empty_lists():
    client = fake_llm({"passages": [{"passage": 2, "questions": ["How does TCP open a connection?"]},
                                    {"passage": 9, "questions": ["What is out of range?"]}]})
    out, _ = tp.generate_for_chunks([UDP, TCP], "m", client=client)
    assert out == [[], ["How does TCP open a connection?"]]
    out, stats = tp.generate_for_chunks([UDP, TCP], "m", client=fake_llm("not json"))
    assert out == [[], []] and stats.attempts == 2          # one retry, then give up


def test_a_question_that_fits_another_passage_better_is_dropped():
    client = fake_llm(reply(["How does a router use its forwarding table for each datagram?"],
                            ["How does a router use its forwarding table for each datagram?"]))
    out, _ = tp.generate_for_chunks([UDP, IP], "m", client=client)
    assert out == [[], ["How does a router use its forwarding table for each datagram?"]]


def test_distant_batches_cover_every_item_once_and_keep_neighbours_apart():
    batches = tp.distant_batches(list(range(10)), size=4)
    assert sorted(x for b in batches for x in b) == list(range(10)) and len(batches) == 3
    assert all(len(b) <= 4 for b in batches)
    assert all(b[i + 1] - b[i] >= 3 for b in batches for i in range(len(b) - 1))


# ---------- leakage rules ----------
GOLDEN = ["Why is UDP described as just a demultiplexer?", "How does TCP open a connection between client and server?"]


def make_pair(question, doc="a.pdf", page=1, idx=0, text=UDP):
    return {"doc": doc, "page": page, "idx": idx, "chunk_sha": tp.chunk_sha(text), "question": question}


def test_leakage_check_flags_exact_and_near_copies_but_not_new_questions(capsys):
    pairs = [make_pair("why is udp described as just a demultiplexer"),                      # same words, no ?
             make_pair("How does TCP open a connection between a client and a server?"),      # near copy
             make_pair("What does the UDP checksum cover?")]                                  # genuinely new
    report = tp.check_no_leakage(pairs, GOLDEN)
    assert report["exact"] == 1 and report["near"] == 1 and len(report["leaky"]) == 2
    clean, _ = tp.drop_leaky(pairs, GOLDEN)
    assert [p["question"] for p in clean] == ["What does the UDP checksum cover?"]
    printed = capsys.readouterr().out
    assert "Leakage check: 3 training questions vs 2 golden questions" in printed and "Removed 2, kept 1" in printed


def test_generated_questions_have_no_leakage_into_the_real_golden_set():
    from evals.benchmark import load_golden
    pairs = tp.load_pairs()
    if not pairs:
        pytest.skip("evals/train_pairs.jsonl has not been generated yet")
    clean, report = tp.drop_leaky(pairs, [c["question"] for c in load_golden()])
    assert tp.check_no_leakage(clean, [c["question"] for c in load_golden()])["leaky"] == []
    assert len(clean) >= 0.95 * len(pairs), "more than 5% of the questions copy a golden question"


def test_split_is_by_chunk_deterministic_and_complete():
    pairs = [make_pair(f"Question {i} about chunk {c}?", page=c, idx=0) for c in range(20) for i in range(3)]
    train, val = tp.split_train_val(pairs, 0.1, seed=7)
    assert len(train) + len(val) == len(pairs) and len(val) == 6                      # 2 of 20 chunks, 3 questions each
    assert not {tp.pair_key(p) for p in train} & {tp.pair_key(p) for p in val}       # no chunk on both sides
    assert tp.split_train_val(pairs, 0.1, seed=7) == (train, val)
    assert tp.split_train_val(pairs, 0.1, seed=8)[1] != val


def test_the_held_out_document_is_removed_from_training_and_stale_pairs_are_refused(capsys):
    docs = {name: {"doc_id": i, "chunks": [{"page": 1, "idx": 0, "text": text}]}
            for i, (name, text) in enumerate([("a.pdf", UDP), ("b.pdf", TCP), ("c.pdf", IP)], start=1)}
    pairs = [make_pair("What does UDP add?", "a.pdf", text=UDP), make_pair("How do SYN segments work?", "b.pdf", text=TCP),
             make_pair("How are datagrams forwarded?", "c.pdf", text=IP),
             make_pair("Why is UDP described as just a demultiplexer?", "b.pdf", text=TCP)]       # copies a golden question
    golden = [{"id": "q1", "doc": "a.pdf", "question": GOLDEN[0], "gold_pages": [1]}]
    train, val, texts = ft.prepare_fold("a.pdf", pairs, docs, golden, val_fraction=0.5)
    assert {p["doc"] for p in train + val} == {"b.pdf", "c.pdf"} and len(train + val) == 2
    assert "Gold passages used: 0" in capsys.readouterr().out
    stale = [{**pairs[0], "chunk_sha": "deadbeef0000"}]
    with pytest.raises(SystemExit, match="no longer match"):
        ft.prepare_fold("b.pdf", stale, docs, golden)


# ---------- the PyTorch pieces ----------
def test_contrastive_loss_rewards_matching_pairs_and_ignores_repeated_chunks():
    eye = torch.eye(3)
    ids = torch.tensor([0, 1, 2])
    assert ft.contrastive_loss(eye, eye, ids).item() < 1e-3                     # each question matches its own chunk
    assert ft.contrastive_loss(eye, eye.roll(1, 0), ids).item() > 5             # every question matches the wrong chunk
    same = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    twice = torch.tensor([0, 0])                                                # two questions about ONE chunk
    assert ft.contrastive_loss(same, same, torch.tensor([0, 1])).item() == pytest.approx(0.6931, abs=1e-3)
    assert ft.contrastive_loss(same, same, twice).item() == pytest.approx(0.0, abs=1e-6)


def tiny_model_dir(tmp_path, texts):
    """A 1-layer random BERT with a vocabulary built from the test texts: trains in milliseconds, needs no download."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
    words = sorted({w for t in texts for w in re.findall(r"[a-z0-9]+", t.lower())})
    vocab = {w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
                                  cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
    path = tmp_path / "tiny-base"
    torch.manual_seed(0)
    BertModel(BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=32, max_position_embeddings=64)).save_pretrained(path)
    tok.save_pretrained(path)
    return str(path)


def tiny_training_data():
    chunks = [UDP, TCP, IP, WINDOW, UDP + " Ports.", TCP + " Ports.", IP + " Table.", WINDOW + " Buffer."]
    texts = {tp.chunk_key("a.pdf", 1, i): t for i, t in enumerate(chunks)}
    questions = ["what does udp add", "how does tcp open", "how are datagrams forwarded", "what is the window"]
    pairs = [make_pair(f"{questions[i % 4]} {i}", page=1, idx=i, text=t) for i, t in enumerate(chunks)] * 2
    return pairs[:12], pairs[12:] or pairs[:4], texts


def test_training_loop_logs_each_epoch_saves_the_model_and_is_repeatable(tmp_path):
    train, val, texts = tiny_training_data()
    base = tiny_model_dir(tmp_path, list(texts.values()) + [p["question"] for p in train])
    logged = []
    _, first = ft.finetune(base, train, val, texts, out_dir=tmp_path / "out", epochs=2, batch_size=4, lr=1e-2,
                           seed=3, prefix="", log=logged.append)
    assert [h["epoch"] for h in first] == [0, 1, 2] and first[0]["train_loss"] is None
    assert all(torch.isfinite(torch.tensor(h["val_loss"])) for h in first)
    assert all(h["train_loss"] > 0 for h in first[1:])
    assert len(logged) == 4 and "epoch 1" in logged[1] and "kept epoch" in logged[-1]   # one log line per epoch
    meta = json.loads((tmp_path / "out" / "training_log.json").read_text())
    best = min(first[1:], key=lambda h: h["val_loss"])["epoch"]
    assert meta["kept_epoch"] == best and meta["n_train"] == 12 and meta["seed"] == 3

    _, second = ft.finetune(base, train, val, texts, epochs=2, batch_size=4, lr=1e-2, seed=3, prefix="", log=lambda _: None)
    assert second == first                                                              # same seed, same numbers


def test_training_changes_the_weights_and_the_saved_model_reloads(tmp_path):
    from sentence_transformers import SentenceTransformer
    train, val, texts = tiny_training_data()
    base = tiny_model_dir(tmp_path, list(texts.values()) + [p["question"] for p in train])
    before = SentenceTransformer(base).encode(["what does udp add"])
    ft.finetune(base, train, val, texts, out_dir=tmp_path / "out", epochs=1, batch_size=4, lr=1e-2, seed=1,
                prefix="", log=lambda _: None)
    after = SentenceTransformer(str(tmp_path / "out")).encode(["what does udp add"])
    assert not torch.allclose(torch.tensor(before), torch.tensor(after), atol=1e-4)


@pytest.mark.slow
def test_real_bge_small_trains_for_a_few_steps_and_loads_as_an_embedding_model(tmp_path):
    from study.retrieval import Embedder
    train, val, texts = tiny_training_data()
    ft.finetune("BAAI/bge-small-en-v1.5", train[:8], val[:4], texts, out_dir=tmp_path / "bge", epochs=1,
                batch_size=4, log=lambda _: None)
    vectors = Embedder(str(tmp_path / "bge")).embed_docs([UDP])
    assert len(vectors[0]) == 384


def test_pacer_sleeps_only_when_the_last_minute_of_tokens_would_exceed_the_budget():
    from train.make_pairs import Pacer
    now, slept = [0.0], []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    pacer = Pacer(budget=1000, clock=lambda: now[0], sleep=sleep)
    pacer.wait(600)
    pacer.record(600)
    pacer.wait(300)
    assert slept == []                       # 600 + 300 fits in the budget
    pacer.record(300)
    now[0] = 10.0
    pacer.wait(500)                          # 900 used + 500 would not fit: wait for the oldest call to age out
    assert slept and now[0] > 60.0
