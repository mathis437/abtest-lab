"""The committed lock must match the committed code, and the log must show one confirmatory look."""
import json
from pathlib import Path

from abtest import data, protocol, stats

ROOT = Path(__file__).resolve().parents[1]


def test_lock_matches_committed_files():
    lock = json.loads((ROOT / "frozen" / "lock.json").read_text())
    assert lock["plan_sha"] == protocol._sha(ROOT / "plan.json")
    assert lock["stats_sha"] == protocol._sha(Path(stats.__file__))
    assert lock["protocol_sha"] == protocol._sha(Path(protocol.__file__))
    assert lock["data_sha256"] == json.loads((ROOT / "data" / "UPSTREAM.json").read_text())["sha256"]


def test_access_log_shows_one_confirmatory_look_in_order():
    events = [json.loads(x) for x in (ROOT / "frozen" / "access_log.jsonl").read_text().splitlines() if x.strip()]
    names = [e["event"] for e in events]
    assert names.count("freeze") == 1
    assert names.count("confirmatory") == 1
    assert names.index("freeze") < names.index("confirmatory")
    i, j = names.index("freeze"), names.index("confirmatory")
    assert all(e["event"] != "explore" for e in events[i:j]), "exploration between the freeze and the confirmatory look"
    assert not events[names.index("confirmatory")]["repeat"]


def test_committed_reports_exist_and_agree_with_the_log():
    cf = json.loads((ROOT / "reports" / "confirmatory.json").read_text())
    ev = [json.loads(x) for x in (ROOT / "frozen" / "access_log.jsonl").read_text().splitlines() if x.strip() and '"confirmatory"' in x][0]
    assert cf["decision"]["effect_claimed"] == ev["effect_claimed"]


def test_no_raw_data_is_committed():
    assert not list((ROOT / "data").glob("*.csv*")), "raw data must not be committed"
