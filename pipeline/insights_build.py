"""Build the 'Inside the call' data: topic tone, looking ahead vs. back, guidance and FinBERT, for every benchmark call.

Run by the data update after run_pipeline.py, on the private transcripts (only numbers are written out):

    python pipeline/insights_build.py --transcripts ../transcripts-repo/transcripts --data data \
        [--call-dates ../transcripts-repo/call_dates.csv] [--finbert --finbert-cache ../transcripts-repo/cache/finbert.csv]

Reads data/call_sentiment.csv to know which calls are in the study (after sector balancing) and their sector.
Writes:
  data/call_insights.csv  one row per call: forward/backward share, tone and uncertainty, FinBERT tones, guidance counts
  data/topic_tone.csv     one row per call and topic: management sentences, share of talk, tone, share forward-looking,
                          analyst questions and their tone
  data/guidance.csv       one row per guided item: item, period, low, high, unit, what the company said about the change,
                          and the change against the same item on the company's previous call
FinBERT scores are cached by sentence hash in the private repository, so each sentence is scored once.
"""
import argparse
import glob
import hashlib
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import insights as ins  # noqa: E402
import sentiment_core as sc  # noqa: E402


def collect(root, data_dir, call_dates, keep_ids, sectors):
    """Same file choice as run_pipeline.score_all: first readable file per call_id, in sorted order."""
    lm = sc.load_lm(os.path.join(data_dir, 'LM_MasterDictionary.csv'))
    lexicon = sc.load_sector_lexicon(os.path.join(data_dir, 'sector_lexicon.csv'))
    topics = ins.load_topics(os.path.join(data_dir, 'topics.csv'))
    files = sorted(f for f in glob.glob(os.path.join(root, '**', '*'), recursive=True) if f.lower().endswith(('.pdf', '.txt')))
    seen, out = set(), {}
    for f in files:
        raw = sc.read_text(f, open(f, 'rb').read())
        meta = sc.get_meta(raw)
        if not meta['call_date'] and call_dates:
            meta['call_date'] = call_dates.get(os.path.basename(f), '')
        if not meta['ticker'] or not meta['call_date']:
            continue
        cid = meta['ticker'] + '_' + meta['call_date']
        if cid in seen:
            continue
        fmt, turns = sc.parse(raw)
        t = sc.score_turns(turns, lm)
        if t.empty or t['n_words'].sum() < 200:
            continue
        seen.add(cid)
        if cid not in keep_ids:
            continue
        sector = sectors[cid]
        year = int(meta['call_date'][:4])
        tp = ins.topics_for_sector(topics, sector)
        s = ins.sentences(turns, lm, sc.neutral_terms(lexicon, sector), tp, year)
        out[cid] = (s, tp, year)
        print(f'Read {cid:20s} {len(s):4d} sentences')
    return out


def finbert_tones(all_sents, cache_path):
    cache = pd.read_csv(cache_path) if cache_path and os.path.exists(cache_path) else pd.DataFrame(columns=['h', 'score'])
    known = dict(zip(cache['h'], cache['score']))
    todo = {}
    for s, _, _ in all_sents.values():
        for txt in s.loc[s['role'] == 'management', 'text']:
            h = hashlib.sha1(txt.encode('utf-8')).hexdigest()[:16]
            if h not in known:
                todo[h] = txt
    print(f'FinBERT: {len(known)} sentences cached, {len(todo)} to score.', flush=True)
    if todo:
        hs = list(todo)
        scores = ins.finbert_scores([todo[h] for h in hs])
        known.update(dict(zip(hs, scores)))
        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            pd.DataFrame({'h': list(known), 'score': list(known.values())}).to_csv(cache_path, index=False)
    return known


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--transcripts', required=True)
    ap.add_argument('--data', default='data')
    ap.add_argument('--call-dates')
    ap.add_argument('--finbert', action='store_true', help='Also score sentences with FinBERT (needs transformers and torch)')
    ap.add_argument('--finbert-cache', help='CSV cache of FinBERT scores by sentence hash (kept in the private repository)')
    a = ap.parse_args()
    calls = pd.read_csv(os.path.join(a.data, 'call_sentiment.csv'))
    calls = calls[calls['is_transcript'] == True]
    dates = {}
    if a.call_dates and os.path.exists(a.call_dates):
        cd = pd.read_csv(a.call_dates, dtype=str).dropna()
        dates = dict(zip(cd['file'].str.strip(), cd['call_date'].str.strip()))
    got = collect(a.transcripts, a.data, dates, set(calls['call_id']), dict(zip(calls['call_id'], calls['sector'])))
    missing = sorted(set(calls['call_id']) - set(got))
    if missing:
        print('Not found again (check file choice):', ', '.join(missing))

    fb = None
    if a.finbert:
        if ins.finbert_available():
            try:
                fb = finbert_tones(got, a.finbert_cache)
            except Exception as e:
                print('FinBERT step failed, continuing without it:', e)
        else:
            print('FinBERT not installed; skipping.')

    rows, trows, grows = [], [], []
    for cid, (s, tp, year) in got.items():
        f = {'call_id': cid, **ins.call_features(s, tp)}
        if fb is not None:
            m = s[s['role'] == 'management'].copy()
            m['fb'] = [fb.get(hashlib.sha1(x.encode('utf-8')).hexdigest()[:16], np.nan) for x in m['text']]
            f['finbert_tone'] = m['fb'].mean()
            for p in ['presentation', 'qa_management']:
                f[f'finbert_{p}'] = m.loc[m['part'] == p, 'fb'].mean()
            for o in ['forward', 'backward']:
                f[f'finbert_{o}'] = m.loc[m['orientation'] == o, 'fb'].mean()
            f['finbert_negative_share'] = (m['fb'] < -0.5).mean()
        g = ins.guidance(s, year)
        f['guided_items'] = len(g)
        rows.append(f)
        tt = ins.topic_table(s, tp)
        if len(tt):
            trows.append(tt.drop(columns=['meaning']).assign(call_id=cid))
        if len(g):
            grows.append(g.drop(columns=['text', 'part']).assign(call_id=cid))

    feats = pd.DataFrame(rows)
    topic = pd.concat(trows, ignore_index=True) if trows else pd.DataFrame()
    guide = pd.concat(grows, ignore_index=True) if grows else pd.DataFrame(columns=['call_id', 'item', 'period', 'low', 'high', 'mid', 'unit', 'stated_change'])

    # guidance against the company's previous call: same item, same period, same unit
    meta = calls[['call_id', 'ticker', 'call_date']]
    guide = guide.merge(meta, on='call_id').sort_values(['ticker', 'call_date'])
    guide['period'] = guide['period'].fillna('')
    prev_mid, prev_call = [], []
    for _, r in guide.iterrows():
        p = guide[(guide['ticker'] == r['ticker']) & (guide['call_date'] < r['call_date']) & (guide['item'] == r['item'])
                  & (guide['period'] == r['period']) & (guide['unit'] == r['unit'])]
        if not re.fullmatch(r'(FY|Q[1-4] )20\d\d', str(r['period'])):
            p = p.iloc[0:0]   # 'next quarter' or a bare 'Q4' means a different quarter on each call: not comparable
        if len(p):
            last = p.sort_values('call_date').iloc[-1]
            prev_mid.append(last['mid']); prev_call.append(last['call_id'])
        else:
            prev_mid.append(np.nan); prev_call.append('')
    guide['prev_mid'], guide['prev_call'] = prev_mid, prev_call
    rel = (guide['mid'] - guide['prev_mid']) / guide['prev_mid'].abs()
    guide['vs_previous_call'] = np.where(guide['prev_mid'].isna(), '', np.where(rel > 0.005, 'raised', np.where(rel < -0.005, 'lowered', 'kept')))
    guide['change_pct'] = (rel * 100).round(2)
    # one direction per item: what the company said, else what the numbers show
    guide['direction'] = np.where(guide['stated_change'].isin(['raised', 'lowered', 'kept']), guide['stated_change'], guide['vs_previous_call'])
    cnt = guide.groupby('call_id')['direction'].value_counts().unstack(fill_value=0)
    for d in ['raised', 'lowered', 'kept']:
        feats[f'guidance_{d}'] = feats['call_id'].map(cnt[d] if d in cnt else {}).fillna(0).astype(int)

    feats.round(4).to_csv(os.path.join(a.data, 'call_insights.csv'), index=False)
    topic.round(4).to_csv(os.path.join(a.data, 'topic_tone.csv'), index=False)
    guide.drop(columns=['ticker', 'call_date']).round(4).to_csv(os.path.join(a.data, 'guidance.csv'), index=False)
    print(f'Wrote {len(feats)} calls, {len(topic)} topic rows, {len(guide)} guided items '
          f"({(guide['direction'] == 'raised').sum()} raised, {(guide['direction'] == 'lowered').sum()} lowered, "
          f"{(guide['direction'] == 'kept').sum()} kept).")


if __name__ == '__main__':
    main()
