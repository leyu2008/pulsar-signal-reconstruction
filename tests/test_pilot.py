"""Synthetic unit-test fixtures only. Not research data or model evaluation."""
import io
import sqlite3
import numpy as np
from astropy.io import fits
from src.pilot import decode_psrfits, dedisperse_and_integrate, schema, sample_rows

def fixture():
    # Two polarizations, eight channels and 16 time samples with known bit values.
    bits=np.zeros((16,2,8),dtype=np.uint8)
    bits[3:8,:,2]=1
    bits[6:12,:,5]=1
    packed=np.packbits(bits,axis=-1,bitorder="big").reshape(1,-1)
    table=fits.BinTableHDU.from_columns([
        fits.Column(name="DATA",format=f"{packed.size}B",array=packed),
        fits.Column(name="DAT_FREQ",format="8D",array=[np.linspace(1400,1420,8)])
    ],name="SUBINT")
    for k,v in {"NBITS":1,"NCHAN":8,"NPOL":2,"NSBLK":16,"TBIN":.001}.items():
        table.header[k]=v
    data=io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(),table]).writeto(data)
    return data.getvalue(),bits

def test_decode():
    blob,bits=fixture()
    decoded,freq,dt,header=decode_psrfits(blob)
    np.testing.assert_array_equal(decoded,bits.mean(axis=1).T)
    assert header["nsblk"]==16 and dt==.001 and freq.size==8

def test_dedispersion_without_wrap():
    freq=np.array([1000.,1500.])
    dm=10.
    dt=.001
    shift=int(np.rint(4148.808*dm*(1000.**-2-1500.**-2)/dt))
    power=np.zeros((2,100),dtype=np.float32)
    power[0,20+shift]=1
    power[1,20]=1
    profile,n,delay=dedisperse_and_integrate(power,freq,dt,dm)
    assert delay==shift and n==2 and len(profile)==100-shift
    assert profile.argmax()==20 and profile[20]==1.

def test_sql_schema():
    blob,_=fixture()
    db=sqlite3.connect(":memory:")
    db.executescript("""
    CREATE TABLE pulsar(pulsarID INT,jname TEXT,dm REAL);
    CREATE TABLE file(pulsarID INT,pfLinkID INT,timeStartMJD REAL);
    CREATE TABLE fileSegment(pfLinkID INT,filesegName TEXT,pulseNumber INT,snr_max REAL,data BLOB);
    INSERT INTO pulsar VALUES(1,'TEST',10);
    INSERT INTO file VALUES(1,2,50000);
    """)
    db.execute("INSERT INTO fileSegment VALUES(?,?,?,?,?)",(2,"test.sf",1,13,blob))
    rows=list(sample_rows(db,schema(db),1))
    assert len(rows)==1 and rows[0][0]=="TEST" and rows[0][-1]==blob
