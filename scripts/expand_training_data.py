"""Add PTD II training profiles while freezing validation and both known test groups."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dataset import load
from pilot import connect_readonly
from prepare import extract_profile

BASE = Path("data/processed/v1")
OUT = Path("data/processed/v2")
DB = Path("data/raw/Pulsar_fits_database_v1.db")
SEED = 20261223
NEW_GROUPS = 20
MAX_ATTEMPTS = 450


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    old_x, old_split, old_ids = load(BASE / "profiles.npz")
    original = json.loads((BASE / "manifest.json").read_text())
    alternate = json.loads(Path("results/extension/alternate/split.json").read_text())
    reserved = set(alternate["pulsars"]["test"])
    validation_test = set(old_ids[old_split != "train"])
    additions_forbidden = reserved | validation_test
    train_ids = set(old_ids[old_split == "train"])
    # The alternate holdout overlaps the original training cohort. Keep all legacy
    # training observations for the fixed-original-split comparison, but add none
    # for those eight pulsars and do not use them as a holdout for this model.
    previously_sampled = {r["seg_id"] for r in original["entries"] + original["failures"]}
    entries = list(original["entries"])
    failures, new_x = [], []
    rng = np.random.default_rng(SEED)
    candidates = defaultdict(list)
    with connect_readonly(DB) as conn:
        rows = conn.execute("""SELECT s.segID,s.pulsarID,p.jname,p.dm,s.filesegName,
                   s.snr_max,f.timeStartMJD FROM fileSegment s
                   JOIN pulsar p ON s.pulsarID=p.pulsarID
                   JOIN file f ON s.pfLinkID=f.pfLinkID
                   WHERE s.pulseNumber=1 AND p.dm IS NOT NULL ORDER BY s.segID""")
        for row in rows:
            if row[1] not in additions_forbidden and row[0] not in previously_sampled:
                candidates[row[1]].append(row)
        eligible = sorted(pid for pid, rows in candidates.items()
                          if pid not in train_ids and len(rows) >= 180)
        chosen = rng.choice(eligible, NEW_GROUPS, replace=False).tolist()
        for pid in sorted(train_ids - reserved) + chosen:
            limit = 150 if pid in chosen else 180
            records = candidates[pid]
            selected = rng.permutation(len(records))[:MAX_ATTEMPTS]
            accepted = 0
            for j in selected:
                seg_id, _, name, dm, filename, snr, mjd = records[j]
                entry = dict(seg_id=seg_id, pulsar_id=int(pid), pulsar=name, dm=dm,
                             segment=filename, catalog_snr=snr, mjd=mjd, split="train")
                try:
                    profile, metadata = extract_profile(conn, seg_id, dm)
                except (ValueError, KeyError, OSError, TypeError) as exc:
                    failures.append(dict(entry, error=str(exc)))
                    continue
                entries.append(dict(entry, index=len(entries), **metadata))
                new_x.append(profile)
                accepted += 1
                if accepted == limit:
                    break
            print(f"{pid}: {accepted} accepted; total added {len(new_x)}", flush=True)

    profiles = np.concatenate([old_x, np.stack(new_x)])
    split = np.array([e["split"] for e in entries])
    ids = np.array([e["pulsar_id"] for e in entries])
    assert len(set(e["seg_id"] for e in entries)) == len(profiles)
    assert not any(e["pulsar_id"] in additions_forbidden for e in entries[len(old_x):])
    np.testing.assert_array_equal(split[:len(old_x)], old_split)
    for name in ("validation", "test"):
        np.testing.assert_array_equal(profiles[split == name], old_x[old_split == name])
    OUT.mkdir(parents=True)
    np.savez_compressed(OUT / "profiles.npz", profiles=profiles, split=split, pulsar_id=ids)
    summary = dict(seed=SEED, samples=len(entries), added=len(new_x), rejected_additions=len(failures),
                   splits=dict(Counter(split.tolist())),
                   pulsars={s: len(set(ids[split == s])) for s in ("train", "validation", "test")},
                   selected_new_pulsars=chosen, unchanged_splits=["validation", "test"],
                   alternate_test_excluded_from_additions=sorted(reserved))
    (OUT / "manifest.json").write_text(json.dumps(
        dict(summary=summary, entries=entries, failed_additions=failures), indent=2) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
