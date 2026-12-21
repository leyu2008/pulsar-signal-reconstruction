"""Read-only PTD II pilot: inspect SQLite, decode 1-bit PSRFITS, plot profiles.

This is a data-format diagnostic, not the final scientific preprocessing.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import io
import json
import sqlite3
import numpy as np
from astropy.io import fits

def connect_readonly(path: Path):
    path = path.resolve(strict=True)
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)

def quote(s):
    return '"' + s.replace('"', '""') + '"'

def schema(conn):
    tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    return {name: [r[1] for r in conn.execute(f"PRAGMA table_info({quote(name)})")]
            for (name,) in tables}

def find_table(mapping, required, preferred=()):
    required = {s.lower() for s in required}
    matches = [name for name, cols in mapping.items()
               if required <= {c.lower() for c in cols}]
    for pref in preferred:
        for name in matches:
            if name.lower() == pref.lower():
                return name
    if len(matches) != 1:
        raise ValueError(f"Could not resolve table with columns {sorted(required)}: {matches}")
    return matches[0]

def sample_rows(conn, mapping, count=12):
    pulsar = quote(find_table(mapping, ("pulsarID","jname","dm"), ("pulsar",)))
    obs = quote(find_table(mapping, ("pulsarID","pfLinkID","timeStartMJD"), ("file",)))
    seg = quote(find_table(mapping, ("pfLinkID","data","filesegName","pulseNumber","snr_max"),
                           ("fileSegment","seg_file")))
    # Select already-detected single-pulse windows from several distinct pulsars.
    # Pilot-only selection (brightest events per pulsar). Do not use this as final sampling.
    groups = conn.execute(f"""
        SELECT p.pulsarID, p.jname, COUNT(*) AS n
        FROM {seg} s JOIN {obs} f ON s.pfLinkID=f.pfLinkID
        JOIN {pulsar} p ON f.pulsarID=p.pulsarID
        WHERE s.pulseNumber=1 AND p.dm IS NOT NULL AND length(s.data)>0
        GROUP BY p.pulsarID,p.jname ORDER BY n DESC,p.jname LIMIT 6
    """).fetchall()
    if not groups:
        raise ValueError("No single-pulse segments found using the expected schema.")
    per_group = (count+len(groups)-1)//len(groups)
    emitted = 0
    for group_id, _, _ in groups:
        query = f"""
        SELECT p.jname,p.dm,s.filesegName,s.snr_max,f.timeStartMJD,s.rowid
        FROM {seg} s JOIN {obs} f ON s.pfLinkID=f.pfLinkID
        JOIN {pulsar} p ON f.pulsarID=p.pulsarID
        WHERE p.pulsarID=? AND s.pulseNumber=1 AND length(s.data)>0
        ORDER BY s.snr_max DESC,s.filesegName LIMIT ?
        """
        for row in conn.execute(query, (group_id, per_group)):
            if emitted >= count:
                return
            blob = conn.execute(f"SELECT data FROM {seg} WHERE rowid=?", (row[-1],)).fetchone()[0]
            yield (*row[:-1], blob)
            emitted += 1

def decode_psrfits(blob: bytes):
    with fits.open(io.BytesIO(blob), memmap=False) as hdus:
        sub = hdus["SUBINT"]
        h = sub.header
        nbits, nchan, npol, nsblk = (int(h[k]) for k in ("NBITS","NCHAN","NPOL","NSBLK"))
        dt = float(h["TBIN"])
        rows = len(sub.data)
        if nbits != 1 or nchan % 8 or npol not in (1, 2) or rows != 1:
            raise ValueError(f"Unsupported pilot format: NBITS={nbits}, NCHAN={nchan}, "
                             f"NPOL={npol}, rows={rows}; inspect before extending.")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError(f"Invalid TBIN: {dt}")
        packed = np.asarray(sub.data["DATA"], dtype=np.uint8)
        expected = nsblk * npol * (nchan // 8)
        if packed.size != expected:
            raise ValueError(f"DATA has {packed.size} bytes, expected {expected}")
        packed = packed.reshape(nsblk, npol, nchan // 8)
        # Search-mode 1-bit packed channel samples; most significant bit first.
        bits = np.unpackbits(packed, axis=-1, bitorder="big")
        power = bits.mean(axis=1, dtype=np.float32).T
        freq = np.asarray(sub.data["DAT_FREQ"][0], dtype=np.float64).reshape(-1).copy()
        if freq.size != nchan or not np.all(np.isfinite(freq)) or np.any(freq <= 0):
            raise ValueError("Unexpected DAT_FREQ.")
        return power, freq, dt, {"nchan":nchan,"npol":npol,"nsblk":nsblk,"nbits":nbits}

def dedisperse_and_integrate(power, freq_mhz, dt_s, dm):
    # Cold-plasma delay relative to highest observed frequency; crop invalid edges,
    # rather than np.roll wrapping them back into the data.
    dm = float(dm)
    if not np.isfinite(dm) or dm < 0:
        raise ValueError(f"Invalid DM: {dm}")
    shifts = np.rint(4148.808 * dm * (freq_mhz**-2 - np.max(freq_mhz)**-2) / dt_s).astype(int)
    valid = power.shape[1] - int(shifts.max())
    if valid < 8:
        raise ValueError(f"Only {valid} common valid samples after dedispersion.")
    # Basic diagnostics only: discard constant channels; final RFI decisions deferred.
    good = np.std(power, axis=1) > 0
    if not good.any():
        raise ValueError("No nonconstant frequency channels.")
    aligned = np.stack([power[i, s:s+valid] for i,s in enumerate(shifts) if good[i]])
    return aligned.mean(axis=0, dtype=np.float32), int(good.sum()), int(shifts.max())

def run(db, out, count):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    results = []
    with connect_readonly(db) as conn:
        mapping = schema(conn)
        (out / "schema.json").write_text(json.dumps(mapping, indent=2)+"\n")
        print(json.dumps(mapping, indent=2))
        for i, (name, dm, filename, snr, mjd, blob) in enumerate(sample_rows(conn,mapping,count)):
            entry = {"pulsar":name,"dm":dm,"segment":filename,
                     "catalog_snr":snr,"observation_mjd":mjd}
            try:
                power,freq,dt,header = decode_psrfits(blob)
                profile,n_good,max_delay = dedisperse_and_integrate(power,freq,dt,dm)
                entry.update(header, dt_s=dt, valid_samples=len(profile),
                             nonconstant_channels=n_good, max_delay_samples=max_delay,
                             status="ok")
                stem = f"{i:03d}"
                np.savez_compressed(out / f"{stem}.npz", profile=profile,
                                    sample_interval_s=dt, freq_mhz=freq,
                                    pulsar=name, dm=dm)
                fig, axes = plt.subplots(2,1,figsize=(9,5),constrained_layout=True)
                axes[0].imshow(power,aspect="auto",origin="lower",interpolation="nearest")
                axes[0].set(title=f"{name}: raw digitized time–frequency window",
                            ylabel="Channel",xlabel="Sample")
                axes[1].plot(np.arange(len(profile))*dt*1000,profile,lw=1)
                axes[1].set(title="Dedispersed channel-average (pilot, uncalibrated)",
                            xlabel="Time (ms)",ylabel="Digitized mean")
                fig.savefig(out / f"{stem}.png",dpi=150)
                plt.close(fig)
            except Exception as exc:
                entry.update(status="error",error=f"{type(exc).__name__}: {exc}")
            results.append(entry)
            print(entry["pulsar"],entry["segment"],entry["status"],entry.get("error",""))
    (out/"summary.json").write_text(json.dumps(results,indent=2)+"\n")
    ok = sum(r["status"]=="ok" for r in results)
    print(f"Decoded {ok}/{len(results)}; results: {out}")
    return 0 if results and ok == len(results) else 1

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=Path("results/pilot"))
    parser.add_argument("--count",type=int,default=12)
    args=parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be positive")
    return run(args.db,args.out,args.count)

if __name__=="__main__":
    raise SystemExit(main())
