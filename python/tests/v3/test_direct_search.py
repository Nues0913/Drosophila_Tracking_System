"""Paired training uses only score ledgers, with the historical gates intact."""

import numpy as np
import pytest
import torch
from flytrack_v3 import direct_search as search

from scripts.v3.direct_rollout import first_episode


def fixture():
    facts = np.zeros((search.POP, search.N, 5), dtype=np.int64)
    facts[:] = [1200, 900, 0, 0, 1200]
    facts[:, 40:] = [1200, 1101, 0, 1, 1200]
    return np.arange(search.N) % 2, facts


def test_success_rule_masks_after_auto_reset():
    records = torch.zeros(5, 1200, 7)
    for data, n, hits, code in zip(
        records, [1200, 1200, 33, 1200, 42], [960, 959, 33, 1200, 10], [0, 0, 1, 2, 3], strict=True
    ):
        data[:hits, 2] = 1
        data[:n, 5] = 1
        data[n - 1, :2] = torch.tensor([1.0, code])
        data[n - 1, 3] = float(hits >= 960 and not code)
        data[n - 1, 4] = hits / n
        data[n:] = 1
    assert first_episode(records).tolist() == [
        [1200, 960, 0, 1, 1200],
        [1200, 959, 0, 0, 1200],
        [33, 33, 1, 0, 33],
        [1200, 1200, 2, 0, 1200],
        [42, 10, 3, 0, 42],
    ]
    records[1, -1, 3] = 1
    with pytest.raises(ValueError):
        first_episode(records)
    records[1, -1, 3] = 0
    records[2, 23, -1] = 1
    with pytest.raises(ValueError):
        first_episode(records)


def test_invalid_contact_or_late_truncation_is_not_a_success():
    m, r = fixture()
    for x in (
        [1200, 965, 1, 1, 1000],
        [1200, 959, 0, 1, 1000],
        [700, 410, 0, 0, 700],
        [1200, 900, 0, 0, 899],
        [1200, -1, 0, 0, 1],
        [1200, 950, 4, 0, 1200],
    ):
        r[2, 0] = x
        with pytest.raises(ValueError):
            search.score(m, r)
    with pytest.raises(ValueError):
        search.validate_rows(m[:-1], r)
    with pytest.raises(ValueError):
        search.validate_rows(m, r.astype(float))


def test_cue_mixture_and_common_random_numbers():
    seeds = []
    for t in range(1, search.STEPS + 1):
        world, offset = search.plan(t)
        assert world == ("v1compat" if t % 4 == 0 else "wind")
        seeds += list(range(offset, offset + search.N))
    assert len(set(seeds)) == len(seeds) == 6144 and 0 < min(seeds) < max(seeds) < 100000
    with pytest.raises(ValueError):
        search.plan(0)
    with pytest.raises(ValueError):
        search.plan(search.STEPS + 1)


def test_orthogonal_mirrored_probes_include_incumbent():
    s = search.Search()
    m, r = fixture()
    for _ in range(12):
        probes = []
        for _ in range(4):
            z = s.ask()
            np.testing.assert_allclose(z[2::2], -z[3::2], atol=1e-10)
            probes.extend(z[2::2])
            assert not np.any(s.tell(m, r))
        gram = np.asarray(probes) @ np.asarray(probes).T
        np.testing.assert_allclose(gram, np.eye(search.DIM) * gram[0, 0], atol=1e-9)
        finalists = s.ask()
        for _ in range(4):
            np.testing.assert_array_equal(s.ask(), finalists)
            assert not np.any(s.tell(m, r))
        assert not np.any(s.center) and s.decisions[-1]["winner"] == 1
    with pytest.raises(ValueError):
        s.ask()


def test_adding_success_while_losing_one_is_penalized():
    m, r = fixture()
    yes = [1200, 1000, 0, 1, 1200]
    r[:, 0] = yes
    r[2, 2] = yes
    r[2, 0] = r[2, 4]
    r[3, 2] = yes
    r[4, 2] = [1199, 1000, 1, 0, 1199]
    scores = search.score(m, r)
    assert scores[2] < scores[0] == 0 < scores[3] and scores[4] < scores[0]


def test_acceptance_cannot_replace_safety_by_hidden_gains():
    m, r = fixture()
    r[2, :34] = [1200, 1100, 0, 1, 1200]
    r[2, 34:36] = [1100, 1050, 1, 0, 1100]
    r[3, :34] = [1200, 1100, 0, 1, 1200]
    r[3, 60] = [1200, 1100, 2, 0, 1200]
    r[4, :34] = [1200, 1100, 0, 1, 1200]
    r[4, 48] = [1200, 800, 0, 0, 900]
    r[5, :6] = [1200, 1100, 0, 1, 1200]
    k, record = search.compare_proposals([(m, r)] * 4)
    assert k == 5 and record["eligible"] == [5]
    with pytest.raises(ValueError):
        search.compare_proposals([(m, r)] * 3)


def test_checkpoint_boundary_replays_every_probe():
    s = search.Search()
    m, r = fixture()
    r[3, :7] = [1200, 1100, 0, 1, 1200]
    for _ in range(20):
        s.tell(m, r)
    assert np.any(s.center) and len(s.probes) == 4
    other = search.Search()
    for _ in range(20):
        other.tell(m, r.copy())
    for _ in range(20, 96):
        np.testing.assert_array_equal(other.ask(), s.ask())
        assert np.all(np.abs(other.ask()) <= 2.5)
        other.tell(m.copy(), r.copy())
        s.tell(m, r)
    assert s.decisions == other.decisions


def test_receipt_and_embedded_hashes_both_required(tmp_path):
    import hashlib
    import json
    import zipfile

    from scripts.v3.direct_report import extract

    packets = tmp_path / "raw"
    receipts = tmp_path / "receipts/raw"
    receipts.mkdir(parents=True)
    packets.mkdir()
    contents = {"vectors.pt": b"vectors", "checkpoint.pt": b"checkpoint", "model_card.json": b"{}"}
    manifest = {k: hashlib.sha256(v).hexdigest() for k, v in contents.items()}
    path = packets / "direct-20.zip"
    for suffix in ("", "broken"):
        out = tmp_path / ("out" + suffix)
        out.mkdir()
        with zipfile.ZipFile(path, "w") as z:
            for k, v in contents.items():
                z.writestr(k, v)
            z.writestr(
                "HASHES.sha256", "".join(f"{v}  {k}\n" for k, v in manifest.items()) + suffix
            )
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        (receipts / (path.name + ".json")).write_text(
            json.dumps(
                dict(sha256=sha, remote_sha256=sha, bytes=path.stat().st_size, inner=manifest)
            )
        )
        if suffix:
            with pytest.raises(ValueError):
                extract(tmp_path, 20, out)
        else:
            extract(tmp_path, 20, out)
            assert {p.name: p.read_bytes() for p in out.iterdir()} == contents


def test_duplicate_check_checks_sign_and_drops_dead_rows():
    from scripts.v3.direct_rollout import verify_replicas

    x = torch.ones(4, 2)
    x[3] = 0
    active = torch.tensor([True, False])
    verify_replicas(x, 2, 2, active, "visible", 1)
    with pytest.raises(ValueError, match="t=4"):
        verify_replicas(x, 2, 2, ~active, "visible", 4)
    x[0] = 0.0
    x[2] = -0.0
    with pytest.raises(ValueError):
        verify_replicas(x, 2, 2, active, "signed zeros", 1)


def test_locked_pool_is_a_cache_only(monkeypatch):
    from flytrack_v3 import deterministic

    from scripts.v3.direct_rollout import LockedSums

    matrix = torch.sparse_coo_tensor(torch.tensor([[0, 0], [0, 1]]), [0.3, 0.7], (1, 2)).coalesce()
    unchanged = matrix.values().clone()
    mode = LockedSums(matrix)
    seen = []

    def cached(a, b):
        seen.append(a is mode.cache)
        return a.to_dense() @ b

    monkeypatch.setattr(deterministic, "multiply", cached)
    with torch.no_grad(), mode:
        result = torch.sparse.mm(matrix, torch.ones(2, 4))
    torch.testing.assert_close(result, torch.ones(1, 4))
    assert mode.pool_calls == mode.calls == 1 and seen == [True]
    assert matrix.layout == torch.sparse_coo and torch.equal(matrix.values(), unchanged)


@pytest.mark.parametrize("corrupt", [None, "signed_zero", "nan"])
def test_privilege_replay_orders_reset_and_checks_action_bits(monkeypatch, corrupt):
    from types import SimpleNamespace

    from flytrack_v3.ordered import OrderedInference

    from scripts.v3 import direct_train

    monkeypatch.setattr(direct_train, "MatchedInference", OrderedInference)
    matrix = torch.eye(4).to_sparse_csr()

    class Sim:
        def step(self, action):
            # Reuse both buffers to catch audit code retaining mutable references.
            ob["odor"].add_(1)
            action.zero_()
            return SimpleNamespace(obs=ob)

    class Actor:
        runs = 0

        def reset(self, n, device):
            self.runs += 1
            self.state = torch.sparse.mm(matrix, torch.zeros((n, 2), device=device))

        def act(self, packet, mask):
            self.state = torch.sparse.mm(matrix, self.state + packet["odor"])
            command = self.state.clone()
            if corrupt == "signed_zero" and self.runs == 2 and self.state[0, 0] == 0:
                command[0, 0] = -0.0
            if corrupt == "nan":
                command[0, 0] = float("nan")
            return command

    ob = {"odor": torch.zeros(4, 2)}
    if corrupt:
        with pytest.raises(ValueError, match="action mismatch"):
            direct_train.raw_replay(Actor(), ob, Sim(), "cpu")
    else:
        evidence = direct_train.raw_replay(Actor(), ob, Sim(), "cpu")
        assert evidence["bitwise"] and evidence["matched_products"] == 33
