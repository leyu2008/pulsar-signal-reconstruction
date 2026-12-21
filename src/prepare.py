"""Build a reproducible group-disjoint dataset of observed, uncalibrated profiles."""
import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np
from pilot import connect_readonly, decode_psrfits, dedisperse_and_integrate


def channel_mask(power):
    """Iterative 3-sigma spectrum/std clipping; constant channels always excluded."""
    spec, std = power.mean(axis=1), power.std(axis=1)
    good = std > 0
    for _ in range(len(good)):
        if good.sum() < 8:
            raise ValueError('fewer than 8 usable channels')
        updated = good.copy()
        for statistic in (spec, std):
            center, spread = statistic[good].mean(), statistic[good].std()
            if spread > 0:
                updated &= abs(statistic-center) <= 3*spread
        if np.array_equal(updated, good):
            break
        good = updated
    if good.mean() < .5:
        raise ValueError('more than half of channels rejected')
    return good


def extract_profile(conn, segment_id, dm):
    """Decode and screen a segment identically for original and expanded datasets."""
    blob = conn.execute("SELECT data FROM fileSegment WHERE segID=?", (segment_id,)).fetchone()[0]
    power, freq, dt, _ = decode_psrfits(blob)
    good = channel_mask(power)
    power[~good] = 0
    # Preserve the original frequency reference and valid interval.
    profile, _, delay = dedisperse_and_integrate(power, freq, dt, dm)
    if len(profile) < 64 or not np.isfinite(profile).all() or profile.std() < 1e-6:
        raise ValueError("short or degenerate profile")
    # Map the full valid interval onto normalized time without peak alignment.
    resampled = np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(profile)),
                          profile).astype("float32")
    return resampled, dict(native_samples=len(profile), dt_s=dt,
                           valid_duration_s=(len(profile)-1)*dt,
                           good_channels=int(good.sum()), total_channels=len(good),
                           max_delay_samples=delay)


def build(db, out, seed=20261221, groups=50, per_group=120):
    if out.exists():
        raise FileExistsError(f'{out} exists; choose a new output directory')
    out.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    profiles, entries, failures = [], [], []
    with connect_readonly(db) as conn:
        # One metadata pass. Never sort or materialize the BLOB column.
        rows = conn.execute('''SELECT s.segID,s.pulsarID,p.jname,p.dm,s.filesegName,
                   s.snr_max,f.timeStartMJD FROM fileSegment s
                   JOIN pulsar p ON s.pulsarID=p.pulsarID
                   JOIN file f ON s.pfLinkID=f.pfLinkID
                   WHERE s.pulseNumber=1 AND p.dm IS NOT NULL ORDER BY s.segID''').fetchall()
        by_group = {}
        for r in rows:
            by_group.setdefault(r[1], []).append(r)
        eligible = sorted(k for k,v in by_group.items() if len(v)>=per_group)
        if len(eligible)<groups:
            raise ValueError('insufficient eligible pulsars')
        chosen = rng.choice(eligible, groups, replace=False).tolist()
        n_train, n_val = int(groups*.7), max(1,int(groups*.15))
        assignment = {pid: ('train' if i<n_train else 'validation' if i<n_train+n_val else 'test')
                      for i,pid in enumerate(chosen)}
        for pid in chosen:
            candidates=by_group[pid]
            for j in rng.choice(len(candidates),per_group,replace=False):
                segid,_,name,dm,filename,snr,mjd=candidates[j]
                entry=dict(seg_id=segid,pulsar_id=pid,pulsar=name,dm=dm,segment=filename,
                           catalog_snr=snr,mjd=mjd,split=assignment[pid])
                try:
                    y, metadata = extract_profile(conn, segid, dm)
                    entry.update(index=len(profiles), **metadata)
                    profiles.append(y); entries.append(entry)
                except (ValueError,KeyError,OSError,TypeError) as exc:
                    failures.append(dict(entry,error=str(exc)))
            print(pid,by_group[pid][0][2],len(profiles),flush=True)
    for split in ('train','validation','test'):
        if not any(e['split']==split for e in entries):
            raise ValueError(f'empty {split}')
    np.savez_compressed(out/'profiles.npz', profiles=np.stack(profiles),
                        split=np.array([e['split'] for e in entries]),
                        pulsar_id=np.array([e['pulsar_id'] for e in entries]))
    manifest=dict(seed=seed,groups=assignment,per_group=per_group,entries=entries,failures=failures,
                  policy='random eligible pulsars; random catalog single-pulse windows; fixed full valid window; linear resampling to 256; no peak alignment; no amplitude normalization')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    summary=dict(samples=len(entries),rejected=len(failures),splits=dict(Counter(e['split'] for e in entries)),
                 pulsars={s:len({e['pulsar_id'] for e in entries if e['split']==s}) for s in ('train','validation','test')},
                 rejection_reasons=dict(Counter(e['error'] for e in failures)))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n'); print(summary)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--db',type=Path,default=Path('data/raw/Pulsar_fits_database_v1.db')); p.add_argument('--out',type=Path,default=Path('data/processed/v1'))
    a=p.parse_args(); build(a.db,a.out)
