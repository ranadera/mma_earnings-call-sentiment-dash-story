"""Inside the call: topic-level sentiment, looking ahead vs. looking back, guidance, and FinBERT.

Shared by the data update (pipeline/insights_build.py) and the Analyze page, so an uploaded call is
measured exactly like the benchmark calls.

  1. Sentences. Each management and analyst turn is split into sentences (operator lines and the legal
     safe-harbour text are already gone). Each sentence gets the Loughran-McDonald counts, with the
     sector's routine jargon set aside.
  2. Topics. A sentence is tagged with every topic whose keywords it contains (data/topics.csv: editable,
     no code). Topic tone = (positive - negative) / words x 100 over management's sentences on that topic.
  3. Looking ahead vs. looking back. A sentence is "forward" when it has more forward-looking markers
     (expect, will, outlook, next quarter, a later year...) than backward-looking ones (was, grew,
     delivered, last quarter, an earlier year...), "backward" when the reverse, otherwise "other".
  4. Guidance. Forward sentences that give a figure for a known item (revenue, total expenses, capital
     expenditures, net interest income...) are read into item, period, low, high and unit. When the
     company says itself that it raised, lowered or kept a figure ("increased from our prior range of
     $30-37 billion"), that is recorded too. pipeline/insights_build.py then compares each guided item
     with the same item for the same period on the company's previous call.
  5. FinBERT (optional, data update only). A finance-trained language model (ProsusAI/finbert) reads each
     management sentence as a whole and gives P(positive) - P(negative). Too heavy for the app's server,
     so uploaded calls show the dictionary measures only.

Only numbers leave this module for the public repository; sentences are shown only for a file the user
uploads themselves.
"""
import os
import re

import numpy as np
import pandas as pd

import sentiment_core as sc

TOPICS_PATH = os.path.join(os.path.dirname(__file__), 'data', 'topics.csv')

FORWARD_RE = re.compile(
    r"\b(will|won't|expect\w*|anticipat\w*|outlook|guidance|guide|guiding|forecast\w*|project(?:ed|ing|ion|ions)?|"
    r"plan|plans|planning|intend\w*|aim to|target\w*|going forward|look(?:ing)? ahead|ahead of us|"
    r"next (?:quarter|year|few (?:quarters|years))|coming (?:quarter|quarters|year|years|months)|"
    r"in the future|future|over time|over the long term|longer term|long-term|should (?:be|see|continue|remain)|"
    r"remain (?:on track|committed|confident)|on track|we see .{0,40}(?:ahead|going forward)|expect to|"
    r"(?:first|second|third|fourth) quarter of (?:next|this) year)\b", re.I)
BACKWARD_RE = re.compile(
    r"\b(was|were|grew|declined|decreased|delivered|reported|achieved|ended|came in|closed|generated|"
    r"last (?:quarter|year)|prior (?:quarter|year)|previous (?:quarter|year)|this (?:past )?quarter|in the quarter|"
    r"during the quarter|year[- ]over[- ]year|versus last year|compared (?:to|with) (?:last|the prior|a year ago)|"
    r"a year ago|we had|we saw|we did|we finished|we completed|we returned|we repurchased|was up|was down|were up|were down)\b", re.I)
YEAR_RE = re.compile(r'\b(20[1-3]\d)\b')

MONEY = r'\$?\s?(\d{1,4}(?:[.,]\d+)?)'
UNIT_RE = r'\s?(billion|million|trillion|bn|%|percent|basis points|bps)?'
RANGE_RE = re.compile(MONEY + UNIT_RE + r'\s?(?:-|–|—|to)\s?' + MONEY + UNIT_RE, re.I)
POINT_RE = re.compile(r'(?:approximately|about|around|roughly|close to|near|~|of|at|be)\s' + MONEY + UNIT_RE, re.I)
PRIOR_RE = re.compile(r'\b(increased|raised|updated|unchanged|lowered|reduced|narrowed|revised|maintain\w*|reaffirm\w*|reiterat\w*|up|down)\b'
                      r'[^.]{0,40}?(?:from )?(?:our |the )?prior (?:range|outlook|guidance|expectation)s?(?: of ' + MONEY + UNIT_RE +
                      r'(?:\s?(?:-|–|to)\s?' + MONEY + UNIT_RE + r')?)?', re.I)
GUIDE_ITEMS = [   # most specific first
    ('Capital expenditures', r'capital expenditure|capex'),
    ('Total expenses', r'total expenses|total costs and expenses'),
    ('Operating expenses', r'operating expense|opex|adjusted expense|noninterest expense|non-interest expense|expenses'),
    ('Net interest income', r'net interest income|\bnii\b'),
    ('Net interest margin', r'net interest margin|\bnim\b'),
    ('Charge-off rate', r'charge-off rate|net charge-off|charge-offs|card nco'),
    ('Tax rate', r'tax rate'),
    ('Gross margin', r'gross margin'),
    ('Operating margin', r'operating margin'),
    ('Operating income', r'operating income'),
    ('Revenue', r'revenue|revenues|net sales|sales'),
    ('Earnings per share', r'earnings per share|\beps\b'),
    ('Fee income', r'fee income|noninterest income|non-interest income'),
]
PERIOD_PATTERNS = [
    (re.compile(r'(first|second|third|fourth) quarter (?:of )?(?:fiscal )?(?:year )?(20\d\d)', re.I), 'Q{}'),
    (re.compile(r'full[- ]year (?:of )?(?:fiscal )?(?:year )?(20\d\d)|(?:fiscal )?(?:year )?(20\d\d) full[- ]year', re.I), 'FY{}'),
    (re.compile(r'\bQ([1-4])\s?(?:of )?(?:fiscal )?(20\d\d)?', re.I), 'Q{}'),
    (re.compile(r'(?:for|in|of|during) (?:fiscal )?(?:year )?(20\d\d)\b', re.I), 'FY{}'),
    (re.compile(r'next quarter|(?:the )?(?:first|second|third|fourth) quarter\b(?! of)', re.I), 'next quarter'),
    (re.compile(r'(?:the )?full year|this year|for the year', re.I), 'this year'),
]
ORD = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4}
BOILER_RE = re.compile(r'forward[-\u2010\u2011 ]looking statement|non[-\u2010 ]gaap|undertake no obligation|safe harbor|risk factors|'
                       r'differ materially|press release|earnings release|investor relations website|10-k|10-q|webcast', re.I)
CHANGE_WORD_RE = re.compile(r'\b(increase|raise|raising|higher|reduction|decrease|lower|lowering|tighten\w*|narrow\w*)\b[^.]{0,80}?\bprior\b', re.I)


def load_topics(path=TOPICS_PATH):
    t = pd.read_csv(path)
    t['pattern'] = t['keywords'].apply(lambda k: re.compile(r'\b(?:' + k + r')\b', re.I))
    return t


def topics_for_sector(topics, sector):
    return topics[(topics['sector'] == 'All') | (topics['sector'] == sector)] if sector in ('Bank', 'Tech') else topics


def orientation(sentence, call_year=None):
    f = len(FORWARD_RE.findall(sentence))
    b = len(BACKWARD_RE.findall(sentence))
    if call_year:
        years = [int(y) for y in YEAR_RE.findall(sentence)]
        f += sum(y > call_year for y in years)
        b += sum(y < call_year for y in years)
    return 'forward' if f > b else 'backward' if b > f else 'other'


def sentences(turns, lm, neutral=None, topics=None, call_year=None):
    """One row per sentence of management and analysts, with LM counts, topics and orientation."""
    rows = []
    t = turns[turns['role'] != 'operator']
    for _, r in t.iterrows():
        part = 'presentation' if r['section'] == 'presentation' else ('qa_analyst' if r['role'] == 'analyst' else 'qa_management')
        for s in split_sentences(sc.drop_boilerplate(r['text'])):
            if BOILER_RE.search(s):
                continue
            c = sc.lm_counts(s, lm, neutral)
            if c['n_words'] < 4:
                continue
            tags = [row.topic for row in topics.itertuples() if row.pattern.search(s)] if topics is not None else []
            rows.append({'part': part, 'role': r['role'], 'speaker': r.get('speaker', ''), 'text': s, 'n_words': c['n_words'],
                         'pos': c['lm_pos'], 'neg': c['lm_neg'], 'unc': c['lm_unc'], 'topics': tags,
                         'orientation': orientation(s, call_year)})
    return pd.DataFrame(rows, columns=['part', 'role', 'speaker', 'text', 'n_words', 'pos', 'neg', 'unc', 'topics', 'orientation'])


ABBREV_RE = re.compile(r'\b(ex|vs|approx|incl|excl|est|e\.g|i\.e|U\.S|Inc|Corp|Co|No|Mr|Ms|Dr|St)\.', re.I)


def split_sentences(text):
    """Sentence split that does not break on abbreviations such as 'NII ex. Markets' or 'U.S.'."""
    protected = ABBREV_RE.sub(lambda m: m.group(0)[:-1] + '\u2024', text)
    return [x.replace('\u2024', '.') for x in sc.split_sentences(protected)]


def _tone(g):
    w = g['n_words'].sum()
    return (g['pos'].sum() - g['neg'].sum()) / w * 100 if w else np.nan


def topic_table(sents, topics, min_sentences=1):
    """Management's tone and share of attention per topic (management = script + live answers)."""
    m = sents[sents['role'] == 'management']
    total = len(m)
    out = []
    for row in topics.itertuples():
        g = m[m['topics'].apply(lambda ts: row.topic in ts)]
        a = sents[(sents['role'] == 'analyst') & sents['topics'].apply(lambda ts: row.topic in ts)]
        if len(g) < min_sentences and len(a) == 0:
            continue
        out.append({'topic': row.topic, 'sentences': len(g), 'share': len(g) / total if total else np.nan,
                    'tone': _tone(g) if len(g) else np.nan, 'forward_share': (g['orientation'] == 'forward').mean() if len(g) else np.nan,
                    'analyst_questions': len(a), 'analyst_tone': _tone(a) if len(a) else np.nan, 'meaning': row.meaning})
    return pd.DataFrame(out)


def orientation_table(sents):
    m = sents[sents['role'] == 'management']
    out = []
    for o in ['forward', 'backward', 'other']:
        g = m[m['orientation'] == o]
        out.append({'orientation': o, 'sentences': len(g), 'share': len(g) / len(m) if len(m) else np.nan, 'tone': _tone(g) if len(g) else np.nan,
                    'uncertainty': g['unc'].sum() / g['n_words'].sum() * 100 if len(g) and g['n_words'].sum() else np.nan})
    return pd.DataFrame(out)


def _num(x):
    return float(str(x).replace(',', '')) if x not in (None, '') else np.nan


def _unit(*us):
    for u in us:
        if u:
            u = u.lower()
            return {'bn': 'billion', 'percent': '%', 'bps': 'basis points'}.get(u, u)
    return ''


def _period(s, call_year):
    for pat, fmt in PERIOD_PATTERNS:
        m = pat.search(s)
        if not m:
            continue
        if fmt == 'FY{}':
            y = next(g for g in m.groups() if g) if any(m.groups()) else None
            return f'FY{y}' if y else 'this year'
        if fmt == 'Q{}':
            q, y = m.group(1), m.group(2) if m.lastindex and m.lastindex >= 2 else None
            q = ORD.get(str(q).lower(), q)
            return f'Q{q} {y}' if y else f'Q{q}'
        if fmt == 'this year':
            return f'FY{call_year}' if call_year else 'this year'
        return fmt
    y = [int(v) for v in YEAR_RE.findall(s)]
    if y and call_year and max(y) >= call_year:
        return f'FY{max(y)}'
    return ''


def guidance(sents, call_year=None):
    """Guided figures in management's forward-looking sentences. Returns one row per item found."""
    out = []
    m = sents[(sents['role'] == 'management') & (sents['orientation'] == 'forward')]
    for _, r in m.iterrows():
        s = r['text']
        rng = RANGE_RE.search(s)
        if rng:
            lo, u1, hi, u2 = rng.group(1), rng.group(2), rng.group(3), rng.group(4)
            low, high, unit = _num(lo), _num(hi), _unit(u1, u2)
            span = rng.span()
        else:
            pt = POINT_RE.search(s)
            if not pt:
                continue
            low = high = _num(pt.group(1))
            unit = _unit(pt.group(2))
            span = pt.span()
        if not unit or not np.isfinite(low) or high < low or low == 0:
            continue
        before = s[:span[0]]
        item = next((name for name, pat in GUIDE_ITEMS if re.search(pat, before, re.I)), None) or \
            next((name for name, pat in GUIDE_ITEMS if re.search(pat, s, re.I)), None)
        if not item:
            continue
        stated, p_lo, p_hi = '', np.nan, np.nan
        pr = PRIOR_RE.search(s)
        if pr:
            w = pr.group(1).lower()
            stated = ('raised' if w in ('increased', 'raised', 'up') else 'lowered' if w in ('lowered', 'reduced', 'down')
                      else 'kept' if w.startswith(('unchanged', 'maintain', 'reaffirm', 'reiterat')) else 'updated')
            if pr.group(2):
                p_lo = _num(pr.group(2))
                p_hi = _num(pr.group(4)) if pr.group(4) else p_lo
                mid, pmid = (low + high) / 2, (p_lo + p_hi) / 2   # the numbers decide when the prior range is given
                stated = 'raised' if mid > pmid else 'lowered' if mid < pmid else 'kept'
            elif stated in ('updated', 'narrowed', 'revised'):
                stated = ''   # changed, direction not stated: left to the comparison with the previous call
        if not stated:
            cw = CHANGE_WORD_RE.search(s)
            if cw:
                w = cw.group(1).lower()
                stated = 'raised' if w in ('increase', 'raise', 'raising', 'higher') else 'lowered' if w in ('reduction', 'decrease', 'lower', 'lowering') else 'kept'
        out.append({'item': item, 'period': _period(s, call_year), 'low': low, 'high': high, 'mid': (low + high) / 2, 'unit': unit,
                    'stated_change': stated, 'prior_low': p_lo, 'prior_high': p_hi, 'part': r['part'], 'text': s})
    g = pd.DataFrame(out)
    if len(g):   # the script states guidance; the Q&A often repeats it: keep the first mention of each item and period
        g = g.drop_duplicates(subset=['item', 'period', 'low', 'high', 'unit']).drop_duplicates(subset=['item', 'period'], keep='first')
    return g


def call_features(sents, topics):
    """Flat numbers per call for the benchmark (management only unless stated)."""
    m = sents[sents['role'] == 'management']
    f = {'sentences_mgmt': len(m)}
    for o in ['forward', 'backward']:
        g = m[m['orientation'] == o]
        f[f'{o}_share'] = len(g) / len(m) if len(m) else np.nan
        f[f'{o}_tone'] = _tone(g) if len(g) else np.nan
        f[f'{o}_unc'] = g['unc'].sum() / g['n_words'].sum() * 100 if len(g) and g['n_words'].sum() else np.nan
    f['ahead_minus_back'] = f['forward_tone'] - f['backward_tone'] if np.isfinite(f.get('forward_tone', np.nan)) and np.isfinite(f.get('backward_tone', np.nan)) else np.nan
    return f


# ------------------------------------------------------------------ FinBERT (data update only)
_FINBERT = None


def finbert_available():
    try:
        import transformers  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def finbert_scores(texts, model='ProsusAI/finbert', batch_size=32):
    """P(positive) - P(negative) for each text, from a finance-trained BERT model."""
    global _FINBERT
    if _FINBERT is None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import torch
        tok = AutoTokenizer.from_pretrained(model)
        mdl = AutoModelForSequenceClassification.from_pretrained(model).eval()
        labels = {i: l.lower() for i, l in mdl.config.id2label.items()}
        _FINBERT = (tok, mdl, labels, torch)
    tok, mdl, labels, torch = _FINBERT
    pos = next(i for i, l in labels.items() if l.startswith('pos'))
    neg = next(i for i, l in labels.items() if l.startswith('neg'))
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(list(texts[i:i + batch_size]), padding=True, truncation=True, max_length=96, return_tensors='pt')
            p = torch.softmax(mdl(**enc).logits, dim=-1).numpy()
            out.extend((p[:, pos] - p[:, neg]).tolist())
    return np.array(out)
