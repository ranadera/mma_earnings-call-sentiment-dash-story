"""Inside the call: what management talked about, looking ahead vs. back, guidance, and FinBERT.

Used by Story mode on the Analyze page (call_section) and by the 'Inside the call' page (page).
Benchmark numbers come from data/call_insights.csv, data/topic_tone.csv and data/guidance.csv
(pipeline/insights_build.py). Switch: SHOW_INSIDE_CALL in features.py.
"""
import os
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import insights as ins
import ui
from ui import esc

DATA = os.path.join(os.path.dirname(__file__), 'data')
DIR_COL = {'raised': ui.AZURE, 'lowered': ui.PUMPKIN, 'kept': ui.MUTED}


@st.cache_data(show_spinner=False)
def _load(version):
    f = {n: os.path.join(DATA, n) for n in ['call_insights.csv', 'topic_tone.csv', 'guidance.csv']}
    if not all(os.path.exists(p) for p in f.values()):
        return None
    return {k.split('.')[0]: pd.read_csv(p) for k, p in f.items()}


def load():
    import data_access
    return _load(data_access.data_version())


def _low(topic):
    """Topic name inside a sentence: lower case, but keep acronyms such as AI."""
    return ' '.join(w if w.isupper() else w.lower() for w in topic.split())


def _ok(x):
    return x is not None and isinstance(x, (int, float, np.floating)) and np.isfinite(x)


def _fmt_range(r):
    u = r['unit']
    lo, hi = r['low'], r['high']
    num = (f'{lo:g}' if lo == hi else f'{lo:g}–{hi:g}')
    return f'${num} {u}' if u in ('billion', 'million', 'trillion') else f'{num}{"%" if u == "%" else " " + u}'


# ------------------------------------------------------------------ Story mode, one uploaded call
def call_section(chapter, *, company, ticker, call_date, scored, sector, lm, neutral):
    topics = ins.topics_for_sector(ins.load_topics(), sector)
    year = call_date.year if call_date else None
    s = ins.sentences(scored, lm, neutral, topics, year)
    if s.empty or (s['role'] == 'management').sum() < 10:
        return
    bench = load()
    tt = ins.topic_table(s, topics)
    tt = tt[tt['sentences'] >= 2].sort_values('share', ascending=False)
    poss = "'" if company.endswith('s') else "'s"

    # ---- what they talked about
    if len(tt):
        top = tt.iloc[0]
        toned = tt[tt['sentences'] >= 4]
        best = toned.sort_values('tone', ascending=False).iloc[0] if len(toned) else None
        worst = toned.sort_values('tone').iloc[0] if len(toned) else None
        body = f'Management spent the most time on <b>{esc(_low(top["topic"]))}</b> ({top["share"]:.0%} of what they said).'
        if best is not None and worst is not None and best['topic'] != worst['topic']:
            body += (f' They sounded most upbeat about <b>{esc(_low(best["topic"]))}</b> and most cautious about '
                     f'<b>{esc(_low(worst["topic"]))}</b>.')
        chapter('WHAT THEY TALKED ABOUT', 'The topics, and the mood on each', body + ' Tone counts upbeat minus downbeat finance words '
                'per 100 words, using only management\'s sentences on that topic.')
        avg = None
        if bench is not None and sector:
            import data_access as da
            b = da.benchmark()
            ids = set(b.loc[b['sector'] == sector, 'call_id'])
            avg = bench['topic_tone'][bench['topic_tone']['call_id'].isin(ids)].groupby('topic')[['share', 'tone']].mean()
        d = tt.head(8).copy()
        d['mood'] = np.where(d['tone'] >= 1, 'Upbeat', np.where(d['tone'] <= 0, 'Cautious', 'Mixed'))
        d['usual'] = d['topic'].map(avg['share']) if avg is not None else np.nan
        bars = alt.Chart(d).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y('topic:N', sort=list(d['topic']), title=None, scale=alt.Scale(paddingInner=0.3),
                    axis=alt.Axis(labelLimit=220, labelFontSize=12, labelOverlap=False)),
            x=alt.X('share:Q', title='Share of what management said', axis=alt.Axis(format='%')),
            color=alt.Color('mood:N', scale=alt.Scale(domain=['Upbeat', 'Mixed', 'Cautious'], range=[ui.OLIVE, ui.SKY, ui.ROSE]),
                            legend=alt.Legend(title='Mood on the topic', orient='bottom')),
            tooltip=[alt.Tooltip('topic:N', title='Topic'), alt.Tooltip('share:Q', title='Share of talk', format='.0%'),
                     alt.Tooltip('tone:Q', title='Tone', format='+.2f'), alt.Tooltip('analyst_questions:Q', title='Analyst sentences on it')])
        layers = [bars]
        if avg is not None and d['usual'].notna().any():
            layers.append(alt.Chart(d.dropna(subset=['usual'])).mark_tick(color=ui.SMITH_BLUE, thickness=2, size=22).encode(
                y=alt.Y('topic:N', sort=list(d['topic'])), x='usual:Q',
                tooltip=[alt.Tooltip('usual:Q', title=f'Typical {sector.lower()} call', format='.0%')]))
        st.altair_chart(alt.layer(*layers).properties(height=alt.Step(32)), width='stretch')
        if avg is not None:
            st.caption(f'Dark tick: the typical share for {sector.lower()} calls in our study. A topic can appear in several bars, '
                       'because one sentence can touch more than one topic.')
        if best is not None:
            q = s[(s['role'] == 'management') & s['topics'].apply(lambda ts: worst['topic'] in ts)].copy()
            q['net'] = (q['neg'] - q['pos'])
            if len(q) and q['net'].max() > 0:
                line = q.sort_values(['net', 'n_words'], ascending=[False, True]).iloc[0]
                st.markdown(f'<div class="cs-quotes" style="grid-template-columns:1fr"><div class="cs-q" style="--c:{ui.ROSE}">'
                            f'<div class="k">MOST CAUTIOUS LINE ON {esc(worst["topic"].upper())}</div>'
                            f'<blockquote>“{esc(line["text"][:320])}”</blockquote><div class="who">{esc(line["speaker"] or "Management")}</div></div></div>',
                            unsafe_allow_html=True)

    # ---- looking ahead vs. looking back, and guidance
    ot = ins.orientation_table(s).set_index('orientation')
    fwd, back = ot.loc['forward'], ot.loc['backward']
    g = ins.guidance(s, year)
    prev = pd.DataFrame()
    if bench is not None and ticker and len(g):
        gb = bench['guidance']
        prev = gb[gb['call_id'].str.startswith(ticker.upper() + '_') & (gb['call_id'].str.split('_').str[1] < str(call_date))]
    ahead_word = ('more upbeat about the future than about the quarter just gone' if _ok(fwd['tone']) and _ok(back['tone']) and fwd['tone'] > back['tone'] + 0.25
                  else 'less upbeat about the future than about the quarter just gone' if _ok(fwd['tone']) and _ok(back['tone']) and fwd['tone'] < back['tone'] - 0.25
                  else 'about as upbeat about the future as about the quarter just gone')
    chapter('LOOKING AHEAD', 'Past results vs. the outlook',
            'Investors react to the future more than to the quarter just gone. We sort management\'s sentences into those '
            f'<b>looking back</b> (results, "grew", "last quarter") and those <b>looking ahead</b> (outlook, "we expect", next year). '
            f'On this call management sounded <b>{ahead_word}</b>.')
    c1, c2, c3 = st.columns(3)
    with c1:
        typ = bench['call_insights']['forward_share'].mean() if bench is not None else np.nan
        ui.kpi('Looking ahead', f'{fwd["share"]:.0%}', 'of management\'s sentences talk about the future.'
               + (f' Typical call in our study: {typ:.0%}.' if _ok(typ) else ''), color=ui.AZURE)
    with c2:
        ui.kpi('Tone ahead vs. back', f'{fwd["tone"]:+.1f} vs. {back["tone"]:+.1f}' if _ok(fwd['tone']) and _ok(back['tone']) else 'n/a',
               'Upbeat minus downbeat words per 100: about the future vs. about past results.', color=ui.OLIVE)
    with c3:
        ui.kpi('Hedging ahead vs. back', f'{fwd["uncertainty"]:.1f} vs. {back["uncertainty"]:.1f}' if _ok(fwd['uncertainty']) and _ok(back['uncertainty']) else 'n/a',
               'Uncertain words ("may", "approximately") per 100. Talk about the future is usually more hedged.', color=ui.PUMPKIN)

    if len(g):
        rows = []
        for _, r in g.iterrows():
            d = r['stated_change'] if r['stated_change'] in ('raised', 'lowered', 'kept') else ''
            how = 'as stated on the call' if d else ''
            if not d and len(prev) and re.fullmatch(r'(FY|Q[1-4] )20\d\d', str(r['period'])):
                p = prev[(prev['item'] == r['item']) & (prev['period'] == r['period']) & (prev['unit'] == r['unit'])]
                if len(p):
                    pm = p.sort_values('call_id').iloc[-1]['mid']
                    d = 'raised' if r['mid'] > pm * 1.005 else 'lowered' if r['mid'] < pm * 0.995 else 'kept'
                    how = 'vs. the previous call'
            rows.append({'Guided item': r['item'], 'Period': r['period'] or '—', 'Guidance': _fmt_range(r),
                         'Change': (d.capitalize() + (f' ({how})' if how else '')) if d else 'New or not comparable', 'What was said': r['text']})
        st.markdown(f'<h4 style="color:{ui.SMITH_BLUE};margin:18px 0 4px">Guidance on this call</h4>'
                    f'<p style="margin:0 0 8px">Figures management gave for the future, read from {esc(company)}{poss} own words. '
                    '<b>Raised</b> or <b>lowered</b> compares with the previous guidance for the same item and period. '
                    'A raised spending forecast can worry investors as much as a raised sales forecast pleases them.</p>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch',
                     column_config={'What was said': st.column_config.TextColumn(width='large')})
        st.caption('Read automatically from the transcript; check the quoted sentence. Analysts\' consensus for each item is not included: '
                   'whether the guidance beat expectations needs a data provider such as Bloomberg.')


# ------------------------------------------------------------------ the 'Inside the call' page (benchmark)
def page():
    import data_access as da
    from scipy import stats
    data = load()
    if data is None:
        ui.warn('<b>The "Inside the call" data is not available yet.</b> It is added by the next data update.')
        return
    b = da.benchmark()
    ci, tt, gd = data['call_insights'], data['topic_tone'], data['guidance']
    e = da.event_returns('SPY')
    d = b[['call_id', 'ticker', 'company', 'sector', 'call_date', 'composite', 'tone_vs_usual']].merge(ci, on='call_id').merge(
        e[['call_id', 'car_day', 'car_drift']], on='call_id', how='left')
    n = len(d)

    # 01 topics
    ui.section('01 · TOPICS', 'What banks and tech companies talk about, and how they sound on each',
               f'Across {n} calls, each management sentence is tagged with the topics it touches (keywords per topic in '
               '<code>data/topics.csv</code>). Tone on a topic counts upbeat minus downbeat finance words per 100 words.')
    t = tt.merge(b[['call_id', 'sector']], on='call_id')
    agg = t.groupby(['sector', 'topic']).agg(share=('share', 'mean'), tone=('tone', 'mean'), calls=('call_id', 'nunique')).reset_index()
    agg = agg[agg['calls'] >= 5]
    c1, c2 = st.columns(2)
    for col, sec in zip((c1, c2), ('Tech', 'Bank')):
        a = agg[agg['sector'] == sec].sort_values('share', ascending=False)
        if a.empty:
            continue
        a['mood'] = np.where(a['tone'] >= 1, 'Upbeat', np.where(a['tone'] <= 0, 'Cautious', 'Mixed'))
        ch = alt.Chart(a).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y('topic:N', sort=list(a['topic']), title=None, scale=alt.Scale(paddingInner=0.3),
                    axis=alt.Axis(labelLimit=200, labelOverlap=False)),
            x=alt.X('share:Q', title='Average share of management talk', axis=alt.Axis(format='%')),
            color=alt.Color('mood:N', scale=alt.Scale(domain=['Upbeat', 'Mixed', 'Cautious'], range=[ui.OLIVE, ui.SKY, ui.ROSE]),
                            legend=alt.Legend(title='Mood', orient='bottom')),
            tooltip=['topic:N', alt.Tooltip('share:Q', format='.0%', title='Share of talk'), alt.Tooltip('tone:Q', format='+.2f', title='Tone'),
                     alt.Tooltip('calls:Q', title='Calls')])
        col.altair_chart(ch.properties(height=alt.Step(30), title=f'{sec} calls'), width='stretch')

    # 02 looking ahead
    ui.section('02 · LOOKING AHEAD', 'Executives mostly talk about the past, and hedge the future',
               'Each management sentence is sorted as looking ahead (outlook, "we expect", next year), looking back (results, "grew", '
               '"last quarter") or neither.')
    c1, c2, c3 = st.columns(3)
    with c1:
        ui.kpi('Talk looking ahead', f'{d["forward_share"].mean():.0%}', f'of management sentences, vs. {d["backward_share"].mean():.0%} looking back. '
               'The rest is context and explanation.', color=ui.AZURE)
    with c2:
        ui.kpi('Hedging ahead vs. back', f'{d["forward_unc"].mean():.2f} vs. {d["backward_unc"].mean():.2f}',
               'Uncertain words per 100. Talk about the future carries nearly twice the hedging.', color=ui.PUMPKIN)
    with c3:
        sec = d.groupby('sector')[['forward_tone', 'backward_tone']].mean()
        if 'Tech' in sec.index:
            ui.kpi('Tech: tone ahead vs. back', f'{sec.loc["Tech", "forward_tone"]:+.2f} vs. {sec.loc["Tech", "backward_tone"]:+.2f}',
                   'Tech executives sound more upbeat about the future than about the quarter just gone.', color=ui.OLIVE)

    # 03 guidance
    ui.section('03 · GUIDANCE', 'Raised, lowered or kept: what companies said about the future',
               'Figures management gave for the future (revenue, expenses, capital spending, net interest income...) are read from the '
               'transcripts. Each is compared with the same item and period on the company\'s previous call, or with the change the company '
               'itself describes ("increased from our prior range of...").')
    gg = gd[gd['direction'].isin(['raised', 'lowered', 'kept'])].merge(b[['call_id', 'company', 'call_date']], on='call_id')
    gg = gg.merge(e[['call_id', 'car_day']], on='call_id', how='left')
    if len(gg):
        k1, k2, k3 = st.columns(3)
        with k1:
            ui.kpi('Guided figures read', f'{len(gd)}', f'from {gd["call_id"].nunique()} of {n} calls; {len(gg)} could be compared with earlier guidance.', color=ui.AZURE)
        with k2:
            ui.kpi('Raised · lowered · kept', f'{(gg["direction"] == "raised").sum()} · {(gg["direction"] == "lowered").sum()} · {(gg["direction"] == "kept").sum()}',
                   'Spending guidance rising is not always good news for the stock.', color=ui.SKY)
        meta = gg[(gg['call_id'] == 'META_2024-04-24') & (gg['item'] == 'Capital expenditures')]
        with k3:
            if len(meta):
                m = meta.iloc[0]
                ui.kpi('Meta, April 2024', f'${m["prev_mid"]:.1f}B → ${m["mid"]:.1f}B' if _ok(m['prev_mid']) else _fmt_range(m),
                       f'Capital spending guidance (midpoint) raised {m["change_pct"]:.0f}%. Stock: {m["car_day"]:+.1%} vs. the market over two days.',
                       color=ui.ROSE)
        show = gg.sort_values(['call_date', 'company'])
        show = pd.DataFrame({'Company': show['company'], 'Call': pd.to_datetime(show['call_date']).dt.strftime('%b %Y'), 'Item': show['item'],
                             'Period': show['period'], 'Guidance': show.apply(_fmt_range, axis=1), 'Change': show['direction'].str.capitalize(),
                             '2-day move vs. S&P 500': show['car_day']})
        st.dataframe(show, hide_index=True, width='stretch',
                     column_config={'2-day move vs. S&P 500': st.column_config.NumberColumn(format='percent')})
        st.caption('Read automatically from the transcripts. Analysts\' consensus for each guided item is not included, so this shows '
                   'whether guidance changed, not whether it beat expectations.')

    # 04 FinBERT
    if 'finbert_tone' in d and d['finbert_tone'].notna().sum() >= 20:
        ui.section('04 · FINBERT', 'A language model that reads whole sentences, next to the dictionary',
                   'FinBERT (Araci, 2019; ProsusAI/finbert) is a BERT model trained on financial news. It reads each management sentence '
                   'as a whole, so it sees context and negation the word counts miss. Score per sentence: P(positive) − P(negative), '
                   'averaged over the call.')
        x = d.dropna(subset=['finbert_tone'])
        rho, p = stats.spearmanr(x['finbert_tone'], x['composite'])
        c1, c2, c3 = st.columns(3)
        with c1:
            ui.kpi('Agreement with the dictionary', f'{rho:+.2f}', f'Rank correlation of FinBERT with our overall score (p-value {p:.3f}).', color=ui.AZURE)
        with c2:
            q = x.dropna(subset=['finbert_presentation', 'finbert_qa_management'])
            drop = int((q['finbert_qa_management'] < q['finbert_presentation']).sum())
            ui.kpi('Less positive in the live Q&A', f'{drop} of {len(q)}', 'calls, by FinBERT: management\'s answers read less positive than '
                   'the script. The dictionary finds the same drop, less often.', color=ui.ROSE)
        z = x.dropna(subset=['car_day'])
        r2, p2 = stats.spearmanr(z['finbert_tone'], z['car_day'])
        with c3:
            ui.kpi('FinBERT vs. the two-day move', f'{r2:+.2f}', f'Rank correlation with the stock\'s move against the S&P 500 (p-value {p2:.2f}). '
                   'Reading meaning instead of words does not make tone predictive.', color=ui.OLIVE if p2 < 0.05 else ui.MUTED)
        ch = alt.Chart(x).mark_circle(size=70, opacity=0.75).encode(
            x=alt.X('composite:Q', title='Dictionary overall score'), y=alt.Y('finbert_tone:Q', title='FinBERT tone (P pos − P neg)'),
            color=alt.Color('sector:N', scale=alt.Scale(domain=['Bank', 'Tech'], range=[ui.SMITH_BLUE, ui.GOLD]), legend=alt.Legend(orient='bottom')),
            tooltip=['company:N', alt.Tooltip('call_date:T', format='%b %Y'), alt.Tooltip('composite:Q', format='+.2f'),
                     alt.Tooltip('finbert_tone:Q', format='+.2f')])
        st.altair_chart(ch.properties(height=340, title='Each dot is a call: dictionary vs. FinBERT'), width='stretch')

    # 05 test
    d = d.sort_values(['ticker', 'call_date'])
    ui.section('05 · THE TEST', 'Do any of these predict the stock better than tone vs. the company\'s usual?',
               'Rank correlation of each measure with the stock\'s move against the S&P 500. Several measures are tested, so treat a single '
               'p-value near 0.05 with caution.')
    d['forward_vs_usual'] = d['forward_tone'] - d.groupby('ticker')['forward_tone'].transform(lambda s: s.shift().expanding().mean())
    meas = [('tone_vs_usual', 'Tone vs. the company\'s usual (our main signal)'), ('composite', 'Overall tone'),
            ('forward_tone', 'Tone looking ahead'), ('backward_tone', 'Tone looking back'), ('forward_vs_usual', 'Tone looking ahead vs. usual'),
            ('forward_unc', 'Hedging looking ahead'), ('guidance_raised', 'Guidance items raised'), ('guidance_lowered', 'Guidance items lowered')]
    if 'finbert_tone' in d and d['finbert_tone'].notna().sum() >= 20:
        meas.insert(2, ('finbert_tone', 'FinBERT tone'))
        d['finbert_vs_usual'] = d['finbert_tone'] - d.groupby('ticker')['finbert_tone'].transform(lambda s: s.shift().expanding().mean())
        meas.insert(3, ('finbert_vs_usual', 'FinBERT tone vs. the company\'s usual'))
    rows = []
    for c, lab in meas:
        r = {'Measure': lab}
        for y, yl in [('car_day', 'Two-day move'), ('car_drift', 'Month after')]:
            z = d[[c, y]].dropna()
            if len(z) >= 20:
                rho, p = stats.spearmanr(z[c], z[y])
                r[yl] = f'{rho:+.2f} (p {p:.2f})'
                r['Calls'] = len(z)
        rows.append(r)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    ui.note('<b>What it means:</b> the new measures describe a call much better: what was discussed, how the future was framed and which '
            'guidance moved. None of them predicts the stock better than <b>tone compared with the company\'s usual</b>, which remains our '
            'strongest signal. Guidance is the most promising addition once analysts\' consensus can be added to it.')


# ------------------------------------------------------------------ the call in brief (Story mode, top)
BRIEF_CSS = """<style>
.qb-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px;margin:6px 0 14px}
.qb-col{background:#fff;border:1px solid #E3E7EE;border-radius:10px;padding:12px 16px}
.qb-col h4{margin:0 0 8px;font-size:.95rem;letter-spacing:.06em;color:var(--c)}
.qb-col ul{margin:0;padding-left:18px}.qb-col li{margin:0 0 8px;line-height:1.45;font-size:.93rem}
.qb-col .who{color:#6B7486;font-size:.8rem}
</style>"""


def brief_section(chapter, *, company, call_date, scored, sector, lm, neutral):
    topics = ins.topics_for_sector(ins.load_topics(), sector)
    year = call_date.year if call_date else None
    s = ins.sentences(scored, lm, neutral, topics, year)
    if s.empty or (s['role'] == 'management').sum() < 10:
        return
    b = ins.brief(s, ins.guidance(s, year))
    if not (b['wins'] or b['cautions'] or b['outlook']):
        return
    chapter('THE CALL IN BRIEF', f'What {esc(company)} reported, where it was cautious, and what it expects',
            'Management\'s own sentences, quoted word for word and picked by fixed rules, not written by AI: <b>wins</b> are upbeat '
            'statements about results, <b>cautions</b> are downbeat or hedged ones (rising costs and losses count here), and the '
            '<b>outlook</b> is the guidance and other forward-looking statements. Check them against the full transcript.')
    import ai_summary
    ai_summary.render(company, call_date, scored, ui)

    def items(rows):
        if not rows:
            return '<li><span class="who">Nothing clear-cut found.</span></li>'
        return ''.join(f'<li>“{esc(r["text"])}”' + (f' <span class="who">{esc(r["speaker"])}</span>' if r.get('speaker') else '') + '</li>'
                       for r in rows)
    st.markdown(BRIEF_CSS + '<div class="qb-grid">'
                f'<div class="qb-col" style="--c:{ui.OLIVE}"><h4>WINS</h4><ul>{items(b["wins"])}</ul></div>'
                f'<div class="qb-col" style="--c:{ui.ROSE}"><h4>CAUTIONS</h4><ul>{items(b["cautions"])}</ul></div>'
                f'<div class="qb-col" style="--c:{ui.AZURE}"><h4>OUTLOOK</h4><ul>{items(b["outlook"])}</ul></div></div>',
                unsafe_allow_html=True)
    if b['areas']:
        st.dataframe(pd.DataFrame([{'Area': a['topic'], 'What management said': a['row']['text']} for a in b['areas']]),
                     hide_index=True, width='stretch', column_config={'What management said': st.column_config.TextColumn(width='large')})
        st.caption('By area: the most informative sentence on each of the topics management discussed most.')
