import copy
import numpy as np
import pytest
from salunblo.training.prepare import split_corpus, build_histories, audit_corpus


def corpus(source="ueyes", count=80):
    rng = np.random.default_rng(992)
    images = []
    records = []
    for i in range(count):
        key = f"{source}/{i}.png"
        images.append(
            dict(
                id=key,
                source=source,
                category="desktop" if i % 2 else "webpage",
                official_split=("test" if i >= 72 else "train")
                if source == "ueyes"
                else None,
                group=key,
                width=800,
                height=600,
                rgb_sha256=str(i),
                dhash=int.from_bytes(rng.bytes(8), "big"),
                manufacturer=["apple", "hw", "vivo", "oppo"][i % 4]
                if source == "mobile_ui"
                else None,
            )
        )
        for person in range(3):
            records.append(
                dict(
                    image_id=key,
                    subject=f"{source}:{person}",
                    identity_verified=True,
                    xy=[[50.0, 60.0]],
                )
            )
    return images, records


def test_official_targets_preserved_and_near_duplicate_train_quarantined():
    ims, rs = corpus()
    ims[0]["rgb_sha256"] = ims[-1]["rgb_sha256"]
    split_corpus(ims, rs)
    hs, _ = build_histories(ims, rs)
    report = audit_corpus(ims, rs, hs)
    assert ims[0]["split"] == "excluded_overlap"
    assert len(report["official_test_images"]["ueyes"]) == 8
    assert sum(im["split"] == "test" for im in ims) == 8
    assert not report["errors"]


def test_history_same_category_and_no_heldout_targets():
    ims, rs = corpus()
    split_corpus(ims, rs)
    hs, _ = build_histories(ims, rs)
    assert not audit_corpus(ims, rs, hs)["errors"]
    q = next(r for r in rs if r["split"] == "test")
    hs[q["history_key"]]["full"].append(q["id"])
    with pytest.raises(ValueError, match="Query in history"):
        audit_corpus(ims, rs, hs)


def test_mobile_global_screens_and_70_10_20():
    ims, rs = corpus("mobile_ui", 100)
    split_corpus(ims, rs)
    assert {
        s: sum(i["split"] == s for i in ims) for s in ("train", "validation", "test")
    } == dict(train=70, validation=10, test=20)
    for person in range(3):
        assert {r["split"] for r in rs if r["subject"] == f"mobile_ui:{person}"} == {
            "train",
            "validation",
            "test",
        }


def test_official_validation_is_not_resampled():
    ims, rs = corpus()
    for im in ims[60:72]:
        im["official_split"] = "validation"
    split_corpus(ims, rs)
    assert {i["id"] for i in ims if i["split"] == "validation"} == {
        i["id"] for i in ims[60:72]
    }


def test_external_support_not_query_and_no_gradients():
    ims, rs = corpus("fiwi", 30)
    split_corpus(ims, rs)
    hs, _ = build_histories(ims, rs)
    for person in range(3):
        part = [r for r in rs if r["subject"] == f"fiwi:{person}"]
        assert sum(r["split"] == "external_support" for r in part) == 10
        assert sum(r["split"] == "external_validation" for r in part) == 20
    assert not any(r["split"] in ("train", "validation") for r in rs)
    assert not audit_corpus(ims, rs, hs)["errors"]


def test_split_is_deterministic():
    ims, rs = corpus()
    a, b = copy.deepcopy(ims), copy.deepcopy(rs)
    split_corpus(ims, rs)
    split_corpus(a, b)
    assert ims == a and rs == b


def test_conditional_gradient_reaches_population_and_no_history_fallback():
    import torch
    from salunblo.training.conditional import ConditionalSaliency, conditional_loss

    torch.set_num_threads(2)
    model = ConditionalSaliency(channels=8, dim=8)
    q = torch.randn(2, 8, 6, 6)
    s = torch.randn(2, 5, 80)
    mask = torch.zeros(2, 5, dtype=torch.bool)
    out = model(q, s, mask)
    assert torch.equal(out["logits"], out["population_logits"])
    points = torch.zeros(2, 24, 24)
    points[:, 6, 9] = 1
    loss, _ = conditional_loss(
        out, points, points, torch.ones_like(points, dtype=torch.bool)
    )
    loss.backward()
    assert model.population.weight.grad.abs().sum() > 0
    assert model.query_encoder[0].weight.grad.abs().sum() > 0


def test_preparation_works_without_parent_repository(tmp_path):
    from salunblo.training.io import save, write_rows
    from salunblo.training.engine import TrainingCorpus

    ims, rs = corpus()
    split_corpus(ims, rs)
    hs, _ = build_histories(ims, rs)
    audit = audit_corpus(ims, rs, hs)
    write_rows(tmp_path / "images.jsonl", ims)
    write_rows(tmp_path / "observations.jsonl", rs)
    save(tmp_path / "histories.json", hs)
    from salunblo.training.io import digest

    audit["files"] = {
        n: digest(tmp_path / n)
        for n in ("images.jsonl", "observations.jsonl", "histories.json")
    }
    save(tmp_path / "audit.json", audit)
    c = TrainingCorpus(tmp_path, tmp_path / "work")
    assert len(c.by_split["test"]) == 24
    for i in c.by_split["test"]:
        assert all(c.records[j]["split"] == "train" for j in c.support(i))
