"""Compare the pilot against the published reader's bit ordering and delay units.

No execution of downloaded code. RFI and flux calibration are outside this audit.
"""
import io
import json
from pathlib import Path
import numpy as np
from astropy.io import fits
from pilot import connect_readonly, schema, sample_rows, decode_psrfits


def run(db, out, count=100):
    checks = []
    with connect_readonly(db) as conn:
        for name, dm, segment, _, _, blob in sample_rows(conn, schema(conn), count):
            power, freq, dt, h = decode_psrfits(blob)
            with fits.open(io.BytesIO(blob), memmap=False) as hdus:
                packed = np.asarray(hdus['SUBINT'].data['DATA'], dtype=np.uint8)
                packed = packed.reshape(h['nsblk'], h['npol'], -1)
                # Independent scalar unpacking: MSB first, as in official unpack_data.
                reference = np.empty((h['nsblk'], h['npol'], h['nchan']), dtype=np.uint8)
                for t in range(h['nsblk']):
                    for pol in range(h['npol']):
                        reference[t, pol] = np.packbits(
                            np.unpackbits(packed[t, pol]).reshape(h['nchan'], 1),
                            axis=1, bitorder='little').ravel()
                expected = reference.mean(axis=1, dtype=np.float32).T
            shifts = np.rint(4148.808 * float(dm) * (freq**-2 - freq.max()**-2) / dt).astype(int)
            # Official call converts MHz -> GHz and seconds -> ms.
            f = np.linspace(freq[0], freq[-1], len(freq)) / 1000
            official = np.rint(4.1488064239 * float(dm) * (f**-2 - f.max()**-2) / (dt*1000)).astype(int)
            checks.append(dict(pulsar=name, segment=segment,
                               exact_bits=bool(np.array_equal(power, expected)),
                               exact_delays=bool(np.array_equal(shifts, official)),
                               max_delay_difference=int(np.max(abs(shifts-official)))))
    result = dict(source='https://github.com/Astroyx/Pulsar_collection/blob/main/get_pulsar_pub.py',
                  scope='Bit unpacking, polarization mean and rounded delay indices only; not full reader equivalence',
                  count=len(checks), all_pass=bool(checks) and all(c['exact_bits'] and c['exact_delays'] for c in checks),
                  checks=checks)
    (out/'reader_audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print({k:v for k,v in result.items() if k != 'checks'})
    return result

if __name__ == '__main__':
    run(Path('data/raw/Pulsar_fits_database_v1.db'), Path('results/pilot'))
