"""Optional AI-written summary of an uploaded call (next-level edition). Switch: AI_SUMMARY in features.py.

Who pays: the Anthropic API key stored in the app's Streamlit secrets as ANTHROPIC_API_KEY (a Claude Console
account, billed separately from any Claude.ai subscription). No key, no AI: the rest of the app is unchanged.

Cost guards, all in this file or features.py:
  * Model: Claude Haiku 5.5, the cheapest Claude model ($0.10 / $0.50 per million input / output tokens for
    prompts under 100K). A typical call (about 12K tokens in, 600 out) costs about $0.0015.
  * Only on request: the summary is written when someone presses the button, never automatically.
  * Input cap: at most AI_MAX_INPUT_WORDS words of the transcript are sent (management and analysts only;
    the operator and legal safe-harbour text are already removed). Output capped at 900 tokens.
  * Cache: each transcript is summarised once per app session lifetime (by file content), so repeat uploads of
    the same call, by anyone, cost nothing.
  * Limits: AI_DAILY_LIMIT summaries per day for the whole app and AI_SESSION_LIMIT per visitor. With the
    defaults (100 a day) the worst case is roughly $0.15 a day, about $5 a month.
  * Set a monthly spend limit in the Claude Console as a final backstop.

Numbers in the rest of the app are still calculated, not written by AI; the summary is labelled as AI-written.
"""
import datetime as dt
import hashlib
import threading

import streamlit as st

import features

MODEL = getattr(features, 'AI_MODEL', 'claude-haiku-5-5')
PRICE_IN, PRICE_OUT = 0.10, 0.50   # USD per million tokens, Haiku 5.5, prompts up to 100K tokens

SYSTEM = (
    "You summarise company earnings calls for a business-school investing app. Use ONLY the transcript provided. "
    "Never add facts, figures, names or context that are not in it; if something is unclear, leave it out. "
    "Write plainly for a reader new to finance; no investment advice and no buy or sell views. "
    "Copy every figure exactly as it appears in the transcript, with its unit and what it refers to.")

PROMPT = """Company: {company}
Call date: {date}

Write the summary in Markdown with exactly these parts:

**In one paragraph** (3-4 sentences): what the company reported, what it expects, and the main headwinds.

**By area** as a Markdown table with columns "Area" and "What management said": 4 to 6 rows chosen from profit and capital,
business performance, revenue and demand, expenses, credit risk, investment, AI, capital returns. One or two sentences per row,
with figures where the transcript gives them.

**Wins**: 3 bullet points. **Cautions**: 3 bullet points (risks, pressures, rising costs, anything management hedged).

**What analysts pressed on**: 2 or 3 bullet points on the main themes of the analysts' questions.

Transcript (speaker: text):
{text}
"""


def available():
    try:
        import anthropic  # noqa: F401
    except Exception:
        return False
    return bool(getattr(features, 'AI_SUMMARY', False) and _key())


def _key():
    try:
        return st.secrets.get('ANTHROPIC_API_KEY', '')
    except Exception:
        return ''


@st.cache_resource
def _shared():
    # app-wide: finished summaries by transcript hash, and today's call count
    return {'done': {}, 'day': None, 'count': 0, 'lock': threading.Lock()}


def transcript_text(scored, max_words):
    rows = scored[scored['role'] != 'operator']
    parts, words = [], 0
    for _, r in rows.iterrows():
        t = str(r.get('clean', r['text']))
        w = len(t.split())
        if words + w > max_words:
            t = ' '.join(t.split()[:max(0, max_words - words)])
            w = len(t.split())
        if w:
            who = r.get('speaker') or ('Analyst' if r['role'] == 'analyst' else 'Management')
            parts.append(f"{who} ({'analyst' if r['role'] == 'analyst' else 'management'}): {t}")
            words += w
        if words >= max_words:
            break
    return '\n'.join(parts), words


def summary(company, call_date, scored):
    """Returns (markdown, info dict) or (None, reason)."""
    max_words = int(getattr(features, 'AI_MAX_INPUT_WORDS', 14000))
    text, words = transcript_text(scored, max_words)
    key = hashlib.sha256((MODEL + company + str(call_date) + text).encode('utf-8')).hexdigest()
    sh = _shared()
    if key in sh['done']:
        md, info = sh['done'][key]
        return md, {**info, 'cached': True}
    today = dt.date.today().isoformat()
    session_n = st.session_state.get('_ai_n', 0)
    if session_n >= int(getattr(features, 'AI_SESSION_LIMIT', 5)):
        return None, 'You have reached the limit of AI summaries for this visit.'
    with sh['lock']:
        if sh['day'] != today:
            sh['day'], sh['count'] = today, 0
        if sh['count'] >= int(getattr(features, 'AI_DAILY_LIMIT', 100)):
            return None, 'The app has reached its daily limit of AI summaries. Please try again tomorrow.'
        sh['count'] += 1
    import anthropic
    client = anthropic.Anthropic(api_key=_key())
    try:
        msg = client.messages.create(
            model=MODEL, max_tokens=900, system=SYSTEM,
            messages=[{'role': 'user', 'content': PROMPT.format(company=company, date=call_date or 'not given', text=text)}])
    except Exception as e:
        with sh['lock']:
            sh['count'] -= 1
        return None, f'The AI service did not respond ({type(e).__name__}). Nothing was charged for a failed request.'
    md = ''.join(b.text for b in msg.content if getattr(b, 'type', '') == 'text').strip()
    u = msg.usage
    cost = (u.input_tokens * PRICE_IN + u.output_tokens * PRICE_OUT) / 1e6
    info = {'model': MODEL, 'input_tokens': u.input_tokens, 'output_tokens': u.output_tokens, 'cost': cost,
            'words_sent': words, 'truncated': words >= max_words, 'cached': False}
    sh['done'][key] = (md, info)
    st.session_state['_ai_n'] = session_n + 1
    return md, info


def render(company, call_date, scored, ui):
    """Button, then the summary in a clearly labelled box. Shown inside 'The call in brief'."""
    if not available():
        return
    k = f'ai_sum_{hashlib.sha1((company + str(call_date)).encode()).hexdigest()[:10]}'
    if not st.session_state.get(k):
        if st.button('Write an AI summary of this call', icon=':material/auto_awesome:', key=k + '_btn',
                     help=f'Written by {MODEL} from this transcript only. Costs a fraction of a cent; limited per day.'):
            st.session_state[k] = True
            st.rerun()
        return
    with st.spinner('Reading the call...'):
        md, info = summary(company, call_date, scored)
    if md is None:
        ui.warn(info)
        return
    st.markdown(f'<div style="border:1px solid #E3E7EE;border-left:5px solid {ui.AZURE};border-radius:8px;padding:4px 18px 2px;'
                f'background:#fff;margin:6px 0 4px"><p style="margin:10px 0 0;font-size:.78rem;letter-spacing:.08em;color:{ui.AZURE};'
                'font-weight:800">AI-WRITTEN SUMMARY · CHECK AGAINST THE TRANSCRIPT</p></div>', unsafe_allow_html=True)
    st.markdown(md)
    note = (f"Written by {info['model']} from this transcript only"
            + (' (first part of a long transcript)' if info.get('truncated') else '')
            + (', reused from an earlier request at no cost.' if info.get('cached') else
               f", {info['input_tokens']:,} tokens in and {info['output_tokens']:,} out, about ${info['cost']:.4f}.")
            + ' The figures above it on this page are calculated, not written by AI.')
    st.caption(note)
