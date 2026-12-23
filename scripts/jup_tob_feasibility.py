"""Offline feasibility smoke for the single approved OKX JUP spot book day.

Run from the checkout: python -B scripts/jup_tob_feasibility.py --input-root <dir>
Root must contain the already-held official 2025-12-01 archive in raw/,
and audited normalized output in native/{books,candles}, with manifests.
This script sends no network requests, creates no files, and computes no
returns, directional labels, forecasts, fitted models, or accuracy.

Use the existing bounded extractor with an isolated in-memory top-one view.
Compare readout price and time fields to the audited frozen top-five output;
never change that extractor or its published schema. The emitted book age
uses a five-second assumed historical lag, not measured subscriber receipt.
Also mark freshness conservatively from the last *change* in displayed best
bid/ask prices or quantities. A regular snapshot can confirm an unchanged
quote; a change-only feed cannot. Exact tape continuity/receipts remain
unverified even though the held gzip source and CRC match the audit.
"""
import argparse
import hashlib
import io
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd


def main(root: Path) -> None:
    raw=root/'raw'/'JUP-USDT-L2orderbook-400lv-2025-12-01.tar.gz'
    prior=root/'native'/'books'/'JUP-USDT-2025-12-01.csv'
    candle=root/'native'/'candles'/'JUP-USDT-2025-12-01.csv'
    audit_existing=json.loads(prior.with_suffix('.manifest.json').read_text(encoding='utf-8'))
    assert raw.stat().st_size==25094798 and audit_existing['gzip_integrity_verified']
    extractor=runpy.run_path('scripts/jup_orderbook_extract.py')
    glob=extractor['replay'].__globals__
    glob['TOP']=1  # in-memory only; never publish the dynamically retasked top-five header.
    before=glob['Book'].apply
    old_qty=glob['Side'].top_qty
    last_quote=last_changed_time=None
    last_quote_observed_times=[]

    def remember_change(self,event,*,snapshot):
        nonlocal last_quote,last_changed_time
        before(self,event,snapshot=snapshot)
        bid,ask=self.bids.best,self.asks.best
        quote=(bid,ask,self.bids.qty[bid],self.asks.qty[ask])
        if quote!=last_quote:
            last_quote=quote
            last_changed_time=int(event['ts'])

    def quote_qty(self):
        if self.descending:
            last_quote_observed_times.append(last_changed_time)
        return old_qty(self)

    glob['Book'].apply=remember_change
    glob['Side'].top_qty=quote_qty
    archive_csv,audit=extractor['extract'](raw,max_compressed_mib=25)
    assert audit['gzip_integrity_verified'] and audit['archive_sha256']==audit_existing['archive_sha256']
    assert audit['counts']['damaged']==0
    generated=pd.read_csv(io.BytesIO(archive_csv),dtype=str)
    keys=['instrument','decision_time','event_time','available_time','best_bid','best_ask']
    normalized=pd.read_csv(prior,dtype=str,usecols=keys)
    pd.testing.assert_frame_equal(generated[keys],normalized[keys])

    decision=pd.to_datetime(generated.decision_time,utc=True)
    event=pd.to_datetime(generated.event_time,utc=True)
    available=pd.to_datetime(generated.available_time,utc=True)
    changed=pd.to_datetime(last_quote_observed_times,unit='ms',utc=True)
    age=(decision-event).dt.total_seconds()
    change_age=(decision-changed).dt.total_seconds()
    assert (age.between(5,30)).all()
    assert ((available-event).dt.total_seconds()==5).all() and available.le(decision).all()
    assert (changed<=event).all()
    bid,ask,bid_q,ask_q,imbalance=(generated[k].astype(float) for k in
        ['best_bid','best_ask','bid_qty_top5','ask_qty_top5','imbalance_top5'])
    assert np.isfinite(np.column_stack([bid,ask,bid_q,ask_q,imbalance])).all()
    assert ((bid>0)&(ask>bid)&(bid_q>0)&(ask_q>0)).all()
    assert np.allclose((bid_q-ask_q)/(bid_q+ask_q),imbalance)
    microprice=(ask*bid_q+bid*ask_q)/(bid_q+ask_q)
    assert np.allclose(2*(microprice-(bid+ask)/2)/(ask-bid),imbalance,atol=1e-9)

    # Clock-only comparisons: don't read close columns, direction labels, or returns.
    candle_meta=json.loads(candle.with_suffix('.manifest.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(candle.read_bytes()).hexdigest()==candle_meta['csv_sha256']
    stamps=pd.read_csv(candle,usecols=['open_time'])['open_time']
    if pd.api.types.is_integer_dtype(stamps):
        stamps=pd.to_datetime(stamps,unit=('ms' if stamps.iloc[0]>10**11 else 's'),utc=True)
    else:
        stamps=pd.to_datetime(stamps,utc=True)
    dates=pd.date_range('2025-12-01',periods=1440,freq='min',tz='UTC')
    assert pd.DatetimeIndex(stamps).equals(dates)
    presence=pd.Series(True,index=dates)
    grid=pd.date_range(dates[0]+pd.Timedelta(minutes=35),dates[-1]-pd.Timedelta(minutes=5),freq='5min')
    past=presence.rolling(31).sum().shift(2).eq(31).reindex(grid)
    label_clock=presence.rolling(6).sum().shift(-4).eq(6).reindex(grid)
    book_eligible=pd.Series(True,index=pd.DatetimeIndex(decision)).reindex(grid,fill_value=False)
    ticker_eligible=pd.Series(change_age.between(5,30).to_numpy(),index=pd.DatetimeIndex(decision))
    ticker_grid=ticker_eligible.reindex(grid,fill_value=False)
    matched=past&label_clock&book_eligible
    only_updates=past&label_clock&ticker_grid
    print('Prepared top-one minute states:',len(generated),'calendar minute slots:',len(dates))
    print('Book state age seconds min/median/max:',[round(float(x),3) for x in (age.min(),age.median(),age.max())])
    print('Visible best quote last tuple-change age seconds min/median/max:',
          [round(float(x),3) for x in (change_age.min(),change_age.median(),change_age.max())])
    print('Scheduled 5m origins:',len(grid),'candles-only clocks:',int((past&label_clock).sum()),
          'top-one paired:',int(matched.sum()),'top-one change-only paired:',int(only_updates.sum()))
    print('Recorded best-quote tuples range, only feature not signs of returns:',
          [round(float(x),5) for x in (imbalance.min(),imbalance.median(),imbalance.max())])
    print('No candle values parsed; no fits, forecasts, outcomes or accuracy. No files written.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True)
    main(parser.parse_args().input_root)
