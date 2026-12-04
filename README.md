# Can we hear the stock move before it happens?

### Earnings call sentiment analytics · Quanta-Mentals · Group 9 · MMA 823: Analytics for Financial Markets
Smith School of Business, Queen's University

**Team:** Tanushi Khanna · Hannah Kwan · Joanna McFarlane · Shalini Prakash · Rushi Ranade · Jordan Sherwood

> Every quarter, a public company publishes its results and then holds an earnings call: management reads a prepared script, then answers
> analysts' questions live. We measured **how management sounds** on 92 of these calls and tested **whether the stock follows**.
>
> **Short answer:** tone on its own is a coin flip (the stock followed it in 30 of 62 calls). But tone is not just an echo of the numbers:
> when a company sounds **more upbeat than its usual self**, its stock tends to do better over the following month, **even after allowing
> for the earnings surprise** (p = 0.008). Markets are not just numbers; they are people reacting.

This repository holds the complete project: the Streamlit app (an executive, story-first presentation of the analysis), the code that reads
and scores transcripts, the automated data pipeline and the derived data. Licensed transcripts are **not** included (see [Data](#3-data)).

---

## Contents

1. [The question and the story](#1-the-question-and-the-story)
2. [How it works, end to end](#2-how-it-works-end-to-end)
3. [Data](#3-data)
4. [Method](#4-method)
   - 4.1 [Reading and structuring transcripts](#41-reading-and-structuring-transcripts)
   - 4.2 [Measuring sentiment](#42-measuring-sentiment)
   - 4.3 [Investor criticism and management strength](#43-investor-criticism-and-management-strength)
   - 4.4 [Overall score and signal](#44-overall-score-and-signal)
   - 4.5 [Sector language and peer groups](#45-sector-language-and-peer-groups)
   - 4.6 [Tone compared with the company's usual](#46-tone-compared-with-the-companys-usual)
   - 4.7 [Stock price reaction: event study](#47-stock-price-reaction-event-study)
   - 4.8 [First reaction vs. readjustment](#48-first-reaction-vs-readjustment)
   - 4.9 [Correlation and long-short strategy](#49-correlation-and-long-short-strategy)
   - 4.10 [Predictive model](#410-predictive-model)
   - 4.11 [Beyond the Beat: does tone add anything to the earnings surprise?](#411-beyond-the-beat-does-tone-add-anything-to-the-earnings-surprise)
5. [Results](#5-results)
6. [The app](#6-the-app)
7. [Executive decisions](#7-executive-decisions)
8. [Assumptions](#8-assumptions)
9. [Limitations and next steps](#9-limitations-and-next-steps)
10. [Automated data updates](#10-automated-data-updates)
11. [Repository structure and how to run](#11-repository-structure-and-how-to-run)
12. [Validation and reproducibility](#12-validation-and-reproducibility)
13. [Related research](#13-related-research)
14. [References](#14-references)

---

## Next level (branch `next-level`): inside the call

This branch adds three measures on top of the submitted project. `main` is unchanged.

| Measure | What it does | Where |
|---|---|---|
| **Topic-level sentiment** | Every management and analyst sentence is tagged with the topics it touches (revenue and demand, costs, investment and capex, AI, margins, capital returns, economy; for banks also credit quality, rates and net interest income, capital and regulation). Topic keywords live in `data/topics.csv` and can be edited without code. Tone per topic = upbeat minus downbeat finance words per 100 words, management only. | Story mode section "What they talked about"; page **Inside the call** |
| **Looking ahead vs. looking back** | Each sentence is sorted as forward-looking (outlook, "we expect", next year, a later year) or backward-looking (results, "grew", "last quarter", an earlier year) by counting markers of each. Tone and hedging (uncertainty words) are measured separately for the two. | Story mode section "Looking ahead"; Inside the call |
| **Guidance read from the transcript** | Forward-looking sentences that give a figure for a known item (revenue, total and operating expenses, capital expenditures, net interest income, charge-off rate, tax rate, margins...) are read into item, period, low, high and unit. The direction is what the company says itself ("increased from our prior range of $30-37 billion", checked against the numbers) or, otherwise, the change against the same item and period on the company's previous call. Analysts' consensus is not included, so this shows whether guidance changed, not whether it beat expectations. | Story mode "Guidance on this call" (with the sentence quoted from the uploaded file); Inside the call |
| **The call in brief** | At the top of Story mode for an uploaded call: **wins**, **cautions** and **outlook**, three each, plus one line per main area. Every line is management's own sentence, quoted word for word and picked by fixed rules (`insights.brief`): wins are upbeat statements about results (falling costs or losses count as wins), cautions are downbeat or hedged ones (rising costs or losses count as cautions), the outlook is the guidance and other forward-looking statements, at most one sentence per topic. No AI writes the summary. Switch: `SHOW_CALL_BRIEF`. | Story mode section 1 |
| **FinBERT** | ProsusAI/finbert (Araci, 2019), a BERT model trained on financial text, reads each management sentence as a whole: P(positive) - P(negative), averaged per call, per part and for forward vs. backward sentences. It runs in the data update only (too heavy for the app server), with scores cached by sentence hash in the private repository. | Inside the call |

**Code:** `insights.py` (shared by the app and the data update), `pipeline/insights_build.py` (writes `data/call_insights.csv`, `data/topic_tone.csv`, `data/guidance.csv`; numbers only, never transcript text), `inside_view.py`, `views/inside_call.py`. Switch: `SHOW_INSIDE_CALL` in `features.py`.

**First results (92 calls).** Management spends about 16% of its sentences looking ahead and 19% looking back; talk about the future carries nearly twice the hedging (0.96 vs. 0.53 uncertain words per 100). Tech executives sound more upbeat about the future than about the quarter just gone. Guidance was read from 79 of 92 calls; 22 guided items could be compared with earlier guidance (e.g. Meta raised its 2024 capital spending guidance from $30-37 billion to $35-40 billion in April 2024, and the stock fell 10.7% against the market). **FinBERT** agrees closely with the dictionary (rank correlation 0.89 with the overall score), so reading whole sentences ranks calls almost the same way as counting words; it finds management less positive in the live Q&A than in the script on 89 of 92 calls (the dictionary: 58). None of the new measures, FinBERT included, predicts the stock better than tone compared with the company's usual, which remains the strongest signal; guidance becomes the most promising addition once analysts' consensus can be joined to it.

---

## 1. The question and the story

**In plain terms.** The results (the "report card") come out first, as a press release. About an hour later the CEO and CFO hold a call:
a rehearsed speech, then unscripted questions from analysts. Our question: *if management sounds confident on the call, does the stock go up?*

**The story the app tells**, chapter by chapter (every number is computed from `data/` when the page loads):

| Chapter | Finding |
|---|---|
| 1 · What we listened to | 92 calls, 12 companies, 46 tech and 46 bank calls, August 2022 to February 2025 |
| 2 · Script vs. live Q&A | Confidence fades once the script ends: tone dropped in the Q&A in **58 of 92** calls |
| 3 · Banks vs. tech | Banks sound gloomier on paper (66% lower on the finance dictionary) but mostly because of their vocabulary (only 21% lower on a general-language tool) |
| 4 · Did the market listen? | Calls move stocks, but tone called the direction in only **30 of 62** calls (48%). Meta sounded upbeat in Feb 2024 (+19%) and Apr 2024 (−11%) |
| 4 · Part 2 · First reaction vs. readjustment | Most of the move happens overnight; in 53% of calls the next session moved back against the overnight jump |
| 4 · Part 3 · **Beyond the Beat** | 76 of 91 calls beat the analysts' estimate, yet the beat explains only 6% of the two-day move. Tone vs. the company's usual predicts the month after, even holding the surprise fixed |
| 5 · Can you trade it? | Not on tone alone (model 54% right vs. 55% naive). A *change* in tone (more upbeat than usual) beat less-upbeat-than-usual calls by **+3.9%** over days +2 to +21 (p = 0.004) |
| 6 · What it means | Listen to the Q&A; compare like with like; tone is a clue, not a crystal ball; combine it with the numbers, the outlook and the market's reaction |
| 7 · Try it yourself | Upload any transcript and the app tells its story in seconds |

**The takeaway.** Sentiment alone is not enough to make an investment decision. Combined with the earnings surprise, what management says
about the future and how investors react afterwards, it becomes a useful decision-support tool.

---

## 2. How it works, end to end

```mermaid
flowchart LR
    A[Earnings call transcripts<br/>Bloomberg · company IR · Motley Fool<br/>text or scanned PDFs] --> B[1 · Read and structure<br/>OCR for scans, speakers, roles,<br/>script vs. Q&A]
    B --> C[2 · Score sentiment<br/>Loughran-McDonald, VADER, TextBlob]
    C --> D[3 · Call-level measures<br/>tone, Q&A shift, pushback,<br/>hedging, conviction, progression]
    D --> E[4 · Overall score and signal<br/>within-sector, vs. company's usual]
    E --> F[5 · Event study<br/>returns vs. S&P 500 and sector ETF]
    F --> G[6 · Correlation, long-short,<br/>predictive model]
    G --> H[7 · Beyond the Beat<br/>EPS surprise vs. tone]
    H --> I[Streamlit app]
```

The whole flow runs automatically: uploading a transcript to the team's private repository re-scores every call, re-runs the event study,
retrains the model and publishes the derived numbers here (section 10).

---

## 3. Data

### Sample

| Sector | Company (ticker) | Calls |
|---|---|---|
| Tech | Amazon (AMZN) | 8 |
| | Alphabet (GOOGL) | 8 |
| | Meta (META) | 8 |
| | Apple (AAPL) | 8 |
| | Microsoft (MSFT) | 7 |
| | Nvidia (NVDA) | 7 |
| Bank | Bank of America (BAC) | 8 |
| | Citigroup (C) | 8 |
| | JPMorgan Chase (JPM) | 8 |
| | PNC Financial (PNC) | 8 |
| | U.S. Bancorp (USB) | 8 |
| | Wells Fargo (WFC) | 6 |
| **Total** | **12 companies** | **92 (46 tech, 46 bank)** |

Calls run from August 2022 to February 2025 (bank calls from April 2023; Nvidia's fiscal year runs ahead of the calendar). Banks and tech are
kept at the **same number of calls** so neither sector dominates the results (section 10).

### Sources

| Data | Source | Notes |
|---|---|---|
| Earnings call transcripts | Bloomberg (59 calls), company investor-relations sites (27), Motley Fool (6) | Text PDFs, plain text and scanned PDFs (read with OCR). **Licensed: never published in this repository** |
| Loughran-McDonald Master Dictionary | Loughran & McDonald (2011), via `pysentiment2` | Finance-specific positive, negative and uncertainty word lists |
| Daily prices | Yahoo Finance (`yfinance`), adjusted close, open and close | Stocks, SPY (S&P 500), XLK (tech ETF), KBE (bank ETF) |
| EPS estimates and reported EPS | Yahoo Finance (91 of 92 calls); Bloomberg values can override | Consensus estimate vs. reported EPS for the earnings surprise |
| Company information | Yahoo Finance | Business description, sector, valuation ratios |
| Sector map, sector dictionary, peer groups, report timing | Built by the team | `data/sector_map.csv`, `data/sector_lexicon.csv`, `data/peer_groups.csv`, `data/report_timing.csv` |

**Licensing.** Bloomberg transcripts state that reproduction or redistribution is prohibited. Transcripts therefore live only in the team's
**private** repository. This public repository contains only derived numbers (scores, returns, prices) and three clearly labelled
**synthetic** practice transcripts in `samples/` (invented wording, real ticker and date).

---

## 4. Method

### 4.1 Reading and structuring transcripts

Code: `sentiment_core.py` (`read_text`, `get_meta`, `parse`, `clean_lines`); OCR: `ocr.py` and the private repository's `tools/ocr_scans.py`.

1. **Text extraction.** PDF text is extracted with `pypdf` (layout mode when a PDF comes out one word per line). **Scanned PDFs** (pictures of
   pages) are read with OCR (tesseract), and Bloomberg's speaker tags are repaired after OCR. Headers, footers, page numbers and copyright lines are removed.
2. **Metadata.** Ticker, company and call date are read from the transcript header (several header styles are supported). Each call gets a
   `call_id` = ticker + date (e.g. `META_2024-04-24`); duplicate calls are skipped. For transcripts that never state their date, a small
   `call_dates.csv` supplies it.
3. **Speaker parsing.** Seven layouts are recognised: Bloomberg (`{BIO … <GO>}` tags), LSEG, CallStreet, three investor-relations formats
   ("NAME: text", "Name, Title: text", named speaker blocks), Motley Fool, and plain text as a fallback.
4. **Roles and sections.** Each speaking turn is tagged with a **role** (`management`, `analyst` or `operator`) and a **section**
   (`presentation` for the scripted remarks, `qa` for the live questions and answers). This gives three parts of every call:
   **presentation**, **analyst questions**, **management answers**.
5. **Cleaning.** Operator turns are dropped. Safe-harbour sentences (*forward-looking*, *safe harbor*, *differ materially*, *undue reliance*)
   are removed: every call opens with near-identical legal text full of negative words that says nothing about the quarter.

### 4.2 Measuring sentiment

Code: `sentiment_core.py` (`lm_counts`, `score_turns`, `summarise`). Three methods, because no single one is reliable on its own.

**Loughran-McDonald (LM) finance dictionary: the primary measure.** Built from 10-K filings, so it reads finance correctly: general tools
treat *liability*, *tax* or *cost* as negative; LM does not. Two adjustments:
- **Negation rule:** a positive word preceded within three words by a negator (*not, no, never, without, isn't, …*) counts as negative.
- **"Question" excluded:** LM lists *question(s)* as negative ("called into question"). On a call it means "my question is…", and it was the
  most frequent "negative" word, so it is removed.

```
Tone          = (positive words − negative words) / total words × 100
Uncertainty   = uncertainty words / total words × 100
Negative rate = negative words / total words × 100
```

**VADER** (Hutto & Gilbert, 2014): rule-based tool for everyday English that handles negation, intensifiers and punctuation; compound score
per sentence (−1 to +1), averaged. **TextBlob**: polarity of adjectives and phrases (−1 to +1), averaged the same way.

The three methods agree on which calls sound upbeat (Spearman: LM vs. VADER 0.84, LM vs. TextBlob 0.80, VADER vs. TextBlob 0.69).
**FinBERT** was considered and left out to keep the app light (decision 11).

### 4.3 Investor criticism and management strength

Every measure is computed separately for the three parts of the call.

| Measure | Formula | Question it answers |
|---|---|---|
| Presentation tone | LM tone of the scripted remarks | How upbeat is the prepared message? |
| Q&A management tone | LM tone of management's live answers | Does management stay upbeat when questioned? |
| Analyst tone | LM tone of analyst questions | How positive are investors? |
| **Tone change into Q&A** | Q&A management tone − presentation tone | Does the message hold up under questioning? |
| **Conviction gap** | Q&A management tone − analyst tone | Do answers sound more positive than the questions? |
| **Analyst pushback** | Negative words per 100 words in analyst questions | How critical are investors? |
| **Hedging** | Q&A uncertainty − presentation uncertainty | Does management become less certain live? |
| **Management conviction** | ( z(conviction gap) + z(tone change) − z(hedging) − z(pushback) ) / 4 | One summary of management strength under scrutiny |

**Tone through the call.** Each call is split into 10 equal-length segments by word count and LM tone is computed for each; the point where
the Q&A starts is marked (on average 33% of the way into a bank call and 46% into a tech call, by segment). The app also shows each analyst
question and management's reply in order, with the toughest question flagged.

### 4.4 Overall score and signal

A score only means something relative to other calls, so every call is compared with the full set (the **benchmark**):

```
z(x)          = (x − benchmark mean of x) / benchmark standard deviation of x
Overall score = mean( z(LM tone), z(VADER), z(TextBlob) )
Signal        = Positive (top third) · Neutral (middle third) · Negative (bottom third) of the overall score
```

Terciles are used because there is no natural cut-off for "positive" language, and ranking is robust in a small sample. A call uploaded in
the app is scored with the same code against the same benchmark, so its numbers are directly comparable. Summaries (e.g. Bloomberg's
AI-written call summaries) are not transcripts and are excluded: the words are Bloomberg's, not management's.

### 4.5 Sector language and peer groups

A finance dictionary still misreads some routine sector jargon (banks' *stress tests* and *credit losses*; tech's *mission-critical* and
*high conviction*). `data/sector_lexicon.csv` lists these terms with a reason for each, and the **sector-adjusted tone** sets them aside.
Adding a sector needs no code: add its tickers to `sector_map.csv` and its jargon to `sector_lexicon.csv`. Calls are also compared
**within their sector** and peer group (`data/peer_groups.csv`: Big Tech, Large banks, Regional banks).

### 4.6 Tone compared with the company's usual

Some companies almost always sound upbeat (Alphabet 8 of 8 calls Positive, Meta 7 of 8) and some never do (JPMorgan, Citi, Bank of America and PNC: 0 of 8). So each call's overall score is also
compared with the **average of the same company's earlier calls only** (an expanding mean, so no future information is used):

```
Tone vs. usual = overall score − mean(overall score of the company's earlier calls)
```

Calls with no earlier call from the same company are left out of this measure (80 of 92 calls have one). This is the project's strongest signal.

### 4.7 Stock price reaction: event study

Code: `pipeline/run_pipeline.py`, `market.py`.

- **Event window:** day 0 is the call date (or the next trading day); the window runs from −21 to +21 trading days (about a month each side).
- **Abnormal return** (market-adjusted model): `AR(t) = stock return(t) − benchmark return(t)`, `CAR(a, b) = Σ AR(t), t = a … b`.
  Benchmarks: **SPY** (did the stock beat the market?) and the **sector ETF**, XLK or KBE (did it beat its sector?).
- **Is the move unusual?** `t = CAR(0,+1) / (σ × √2)`, with σ the standard deviation of daily abnormal returns over days −120 to −22
  (Brown & Warner, 1985; MacKinlay, 1997). |t| ≥ 1.96 is unusual at the 5% level.

| Window | Days | Meaning |
|---|---|---|
| Before the call | −5 to −1 | Was the news already priced in? |
| Reaction | 0 to +1 | Immediate reaction |
| First week / month | 0 to +5 / 0 to +21 | How the reaction developed |
| Tradable week / month | +2 to +5 / +2 to +21 | What an investor acting after the call could earn |

### 4.8 First reaction vs. readjustment

Code: `pipeline/gap_study.py`, `gap_view.py`, `data/report_timing.csv`. Banks report before the market opens; big tech reports after the
close. Using daily open and close prices, the two-day reaction is split into the **overnight jump** (last close before the results to the
next open: the first reaction, much of it algorithmic) and the **next trading session** (open to close: people digesting the call), each
measured against the market. Limit: with daily data, the overnight jump contains both the press release and the call.

### 4.9 Correlation and long-short strategy

- **Correlation:** Spearman rank correlation between each sentiment measure and each return window, with p-values (robust to outliers).
- **Long-short:** buy the top third of calls on a signal and short-sell the bottom third, entering at the **close of day +1** (only public
  information), holding one week or one month, equal weights, against the S&P 500. Reported: each leg's return, the spread, hit rates and a
  Welch t-test. Signals tested: overall tone, tone change into Q&A, management conviction and **tone vs. the company's usual**.
- **Fade the overnight jump:** a tone-free benchmark strategy that bets against the overnight move during the next session.

### 4.10 Predictive model

A stricter test than correlation: can a model trained on **earlier** calls predict calls it has **never seen**?

| Item | Choice |
|---|---|
| Model | Logistic regression (scikit-learn), features standardised on the training set |
| Features | LM tone, sector-adjusted tone, overall score, tone change into Q&A, conviction, analyst pushback, hedging |
| Targets | Reaction: beats the S&P 500 over days 0 to +1. Drift: beats it over days +2 to +21 |
| Split | **Time-based:** train on 2022–2023 calls, test on 2024 calls; 2025 calls as a second out-of-sample check |
| Metrics | Accuracy vs. a naive baseline (always predict the most common training outcome), AUC, test-year long-short spread |

### 4.11 Beyond the Beat: does tone add anything to the earnings surprise?

Code: `pipeline/eps_surprise.py`, `surprise_view.py`. The obvious challenge to any study of tone: *a CEO sounds happy because the quarter was
good.* So we added the **earnings surprise**:

```
Surprise (%) = (reported EPS − consensus EPS estimate) / |estimate| × 100      (capped at ±50%)
Model 1: move = a + b1·surprise
Model 2: move = a + b1·surprise + b2·tone
```

Ordinary least squares with robust (HC1) standard errors, surprise and tone standardised so effects are per one standard deviation; run for
the two-day reaction and the month after (days +2 to +21), with tone measured as the overall score and as tone vs. the company's usual.
Four regressions are run, so a strict threshold is p < 0.0125.

---

## 5. Results

*From the data update of 24 November 2026 (92 calls). The app recomputes every figure from `data/` whenever the data changes.*

**What we heard**
- **Confidence fades once the script ends:** management sounded less upbeat in the live Q&A than in the prepared remarks in **58 of 92 calls**.
- **Banks vs. tech:** average LM tone 0.53 for banks vs. 1.57 for tech; setting sector jargon aside raises banks to 0.64. On VADER the gap is
  much smaller (21%), so most of the difference is vocabulary. Bank analysts are also more critical (0.82 vs. 0.42 negative words per 100).
- **Each company has an accent:** Alphabet scored Positive on 8 of 8 calls and Meta on 7 of 8, while JPMorgan, Citi, Bank of America and PNC
  scored Positive on none. The *level* of tone mostly reflects a company's style.

**Did the market listen?**
- Calls move stocks: the typical two-day move against the market is 3.6%.
- **Tone alone is a coin flip:** of the 62 calls with a clear upbeat or cautious tone, the stock moved the way the tone suggested in **30 (48%)**.
  Spearman correlation of the overall score with the two-day move: 0.00 (p = 1.00).
- **Meta shows why:** upbeat in February 2024 (+19.1% over two days) and April 2024 (−10.7%, t = −3.26), with the same +8% earnings beat both
  times. The difference was the outlook (higher AI spending plans in April).
- **First reaction vs. readjustment:** the next trading session moved against the overnight jump in 53% of calls. Betting against the
  overnight jump earned +0.51% per call before costs (p = 0.04).

**Can you trade it?**
- **Tone level:** upbeat minus cautious calls, days +2 to +21: +1.8%, not significant.
- **Predictive model:** 54% accuracy on 2024 calls vs. 55% for the naive baseline (drift target), and 54% vs. 60% for the reaction. No better
  than guessing.
- **Tone vs. the company's usual:** calls more upbeat than the company's usual beat less-upbeat-than-usual calls by **+3.9%** over days +2 to +21
  (t-test p = 0.004; rank correlation +0.36, p = 0.001; 80 calls with an earlier call to compare).

**Beyond the Beat**
- 76 of 91 calls beat the consensus EPS estimate (median surprise about +8%).
- Tone and the surprise are nearly unrelated (correlation +0.16): tone is **not** just echoing the numbers.
- The surprise explains only about 6% of the two-day move. Over the following month, **tone vs. the company's usual** predicts the drift
  even holding the surprise fixed (p = 0.008, below the strict 0.0125 threshold). This matches Price et al. (2012).

**Conclusion.** The level of tone does not predict the stock. A **change** in tone does, and it carries information the numbers do not.
Sentiment is one input to a human decision, best combined with the earnings surprise, the outlook and the market's reaction.

---

## 6. The app

A Streamlit multipage app in Queen's colours. Every technical term has a plain-English tooltip, and there is a full glossary.
**No AI or language model writes any number or sentence:** every figure is computed by the code here, and every sentence is a fixed template
filled with computed numbers.

| Page | What it shows |
|---|---|
| **The story** (home) | The seven chapters above, readable in about three minutes |
| **Beyond the Beat** | The earnings surprise vs. the two-day move for every call, and the full test of whether tone adds anything |
| **Analyze a call** | Upload a PDF (or paste text, or try a synthetic sample). **Story mode:** a one-sentence summary, the most upbeat and most cautious management sentences quoted from the file, mood vs. peers and vs. the company's usual, script vs. Q&A, what analysts pushed on, how the stock reacted (with the first reaction vs. readjustment) and three takeaways. **Full analysis** switch for every measure and chart. A QR code lets the audience try it on their phones |
| **Overview** | The brief, the method in four steps and the headline findings |
| **Benchmark explorer** | Sectors and method agreement, ranking, script vs. live, tone through the call, analyst pressure, tone over time, full data |
| **Market reaction** | Average reaction path by signal, correlations, long-short strategies (incl. tone vs. usual and fading the overnight jump), Beyond the Beat, predictive model |
| **Stock reports** | One-page profile of each stock: business, valuation ratios, price vs. the S&P 500 with each call marked, risk statistics, sentiment history |
| **Method & decisions** | Methods, measures, sector dictionaries, decisions, assumptions, limitations, next steps, glossary |

**"Our view" on an uploaded call** combines a significance test (|t| ≥ 1.96) and a direction test (did the move match the tone?) into a plain
verdict, with context: the move before the call, whether it continued or faded, and whether it was company-specific. It is an indication of
**association, not causation**, and states which factors are not analysed (macro, other news, flows).

**Switches** in `features.py` turn optional sections on or off without touching other code: `SHOW_SURPRISE_TEST` (Beyond the Beat),
`SHOW_TONE_SURPRISE` (tone vs. usual), `SHOW_GAP_STUDY` (first reaction vs. readjustment), `SHOW_QR` and `APP_URL` (QR code),
`OCR_UPLOADS` (reading scanned PDFs on upload; off for live demos because OCR takes about a minute), `PRE_WINDOW_DAYS`, `EXPLORER_V2`,
and `SHOW_PROF_MEHMET` (a light-hearted bonus take on each call, written by the team in the spirit of the course; not endorsed by the professor).

This is a student research project, **not financial advice**.

---

## 7. Executive decisions

| # | Decision | Reason |
|---|---|---|
| 1 | Finance dictionary (LM) as the primary measure | General tools misread finance terms; LM is transparent and standard in finance research |
| 2 | Cross-check with VADER and TextBlob, combined as an average of z-scores | No single method is reliable; combining reduces method-specific noise |
| 3 | Remove safe-harbour disclaimers; treat "question" as neutral | Boilerplate and false negatives with no information |
| 4 | Relative signal (terciles), not fixed thresholds | No natural cut-off; robust in small samples |
| 5 | Score the script, analyst questions and management answers separately | The script is rehearsed; the Q&A is where confidence shows |
| 6 | Compare within sectors and with each company's own history | Avoid judging a sector by its vocabulary or a company by its style |
| 7 | Equal numbers of bank and tech calls | Neither sector dominates the results |
| 8 | Market-adjusted returns, also against the sector ETF | Removes market- and sector-wide moves without estimating betas on a small sample |
| 9 | Strategies enter at the close of day +1 | Uses only public information; no look-ahead |
| 10 | Time-based train/test split | Predicts the future from the past |
| 11 | Keep the model light (no GPU, no paid API, no AI-written text) | Runs anywhere in seconds; every number is explainable and auditable |
| 12 | Control for the earnings surprise | Answers "is tone just echoing the numbers?" |
| 13 | Only the team's own transcripts; summaries excluded | Management's words, not a third party's |
| 14 | Transcripts kept private; only derived scores published | Licensing |

---

## 8. Assumptions

- Transcripts (including OCR of scanned PDFs) are accurate and speaker labels are correct; anyone who is not an analyst or the operator is management.
- The Q&A starts at the "Questions and Answers" heading, or at the first analyst question when there is none.
- ±21 trading days ≈ one month; day 0 is the call date or the next trading day.
- Each stock moves one-for-one with its benchmark (market-adjusted model).
- No transaction costs, borrowing costs or position limits in the strategies.
- Tone is measured from text only, not voice.

---

## 9. Limitations and next steps

**Limitations**
- **Small sample:** 92 calls from 12 large companies, clustered in the same weeks, so returns are not fully independent. Results are a first
  look, not proof, and several ideas were tested.
- **Words, not meaning:** dictionaries count words and miss context, sarcasm and negation beyond three words.
- **Daily data:** the press release and the call happen in the same window, so their effects cannot be fully separated.
- **Not modelled:** guidance surprise, interest rates, sector news and the wider economy also move stocks.

**Next steps**
1. **More calls and sectors**, so each sector and company has a calibrated history.
2. **Guidance surprise** (next-quarter outlook vs. expectations): the Meta case suggests it drives the first reaction.
3. **Intraday and after-hours prices** aligned to the call's timestamps, to see the reaction as executives speak.
4. **Context-aware models** (FinBERT, large language models) alongside the dictionary, and **voice** features (pauses, hesitation).
5. **Macro and news** sentiment around each call, combined into a single decision-support view.
6. Risk-adjusted evaluation of strategies (Sharpe ratio, trading costs, Fama-French factors).

---

## 10. Automated data updates

Adding transcripts and retraining needs **no manual steps and no code**.

```mermaid
flowchart LR
    U[Team member uploads PDFs<br/>to transcripts/banks or transcripts/tech] --> P[(Private repository<br/>licensed transcripts)]
    P -->|push triggers| W[GitHub Action: Update app data]
    W --> O[OCR for new scanned PDFs<br/>text saved beside each scan]
    O --> S[run_pipeline.py<br/>score · balance sectors · event study · model]
    S --> E[eps_surprise.py<br/>Beyond the Beat]
    E -->|derived numbers only| R[(This repository<br/>data/ folder)]
    R -->|triggers| G[gap-study.yml<br/>first reaction vs. readjustment]
    R -->|auto redeploy| A[Streamlit app]
```

On each upload the workflow (1) converts any new scanned PDF to text once and saves it in the private repository, (2) runs
`pipeline/run_pipeline.py` on **all** transcripts with `--balance-sectors` (trims the larger sector, first calls outside the other sector's
date range, then the oldest call of the company with the most calls; the run log lists every call left out) and `--call-dates`,
(3) runs `pipeline/eps_surprise.py` (Yahoo Finance EPS, with optional Bloomberg overrides in `eps_manual.csv`), and (4) commits the derived
files to `data/` here. A second workflow in this repository (`.github/workflows/gap-study.yml`) then rebuilds `data/gap_study.csv`.
Streamlit Cloud redeploys automatically. Every run is logged in the private repository's Actions tab.

**Files in `data/`**

| File | Contents |
|---|---|
| `call_sentiment.csv` | One row per call: metadata, every sentiment measure, overall score, signal |
| `segment_tone.csv` | Tone of each of the 10 segments of every call |
| `benchmark_sector_tone.csv` | Sector-adjusted tone per call |
| `prices.csv` | Daily prices used (lets the app work if Yahoo is unavailable) |
| `event_returns.csv` | Cumulative abnormal returns per call, vs. SPY and vs. the sector ETF |
| `event_paths.csv` | Daily abnormal returns from −21 to +21 for every call |
| `gap_study.csv` | Overnight jump and next session per call |
| `eps_surprise.csv`, `surprise_test.json` | EPS estimate, reported EPS and surprise per call; the Beyond the Beat regressions |
| `model_results.json`, `model_predictions.csv` | Predictive model results and test-set predictions |
| `sector_map.csv`, `sector_lexicon.csv`, `peer_groups.csv`, `report_timing.csv` | Team-built reference tables |

**Run the pipeline by hand**

```bash
pip install -r requirements.txt scikit-learn
python pipeline/run_pipeline.py --transcripts path/to/transcripts --out data --balance-sectors
python pipeline/eps_surprise.py --data data
python pipeline/gap_study.py --data data
# options: --no-prices (sentiment only), --call-dates call_dates.csv, --extra-prices extra_prices.csv
```

---

## 11. Repository structure and how to run

```
app.py                     page router (Streamlit multipage, top navigation)
features.py                on/off switches for optional sections
ui.py                      styling, components, glossary, team section, references
data_access.py             cached data loaders (incl. tone vs. the company's usual)
sentiment_core.py          transcript reading, parsing and scoring (shared by the app and the pipeline)
ocr.py                     text recognition for scanned PDFs uploaded in the app
market.py                  prices, event-study maths, stock statistics
call_story.py              Story mode for an uploaded call
gap_view.py                first reaction vs. readjustment
surprise_view.py           Beyond the Beat
qr_card.py                 QR code on the Analyze page
prof_mehmet.py             optional bonus section
views/                     one file per page: story, beyond_beat, analyze, home, explorer, market_reaction, stocks, method
pipeline/run_pipeline.py   scoring, event study, strategies, model
pipeline/eps_surprise.py   earnings surprise and the Beyond the Beat test
pipeline/gap_study.py      overnight jump vs. next session
scripts/make_prices.py     saves a backup price file for offline demos
samples/                   three synthetic practice transcripts
data/                      derived data only (section 10)
.github/workflows/         gap-study.yml
requirements.txt, packages.txt   Python and system dependencies (packages.txt installs tesseract and poppler for OCR)
```

**Run the app locally**

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 12. Validation and reproducibility

- The app and the pipeline share `sentiment_core.py`, so an uploaded transcript is scored exactly as in the benchmark. The pipeline reproduces
  the team's research notebooks exactly (maximum difference 0 for every sentiment measure; 100% agreement on signals).
- Every new transcript layout was tested on real files before being added (company, date, speaker roles and the script/Q&A split checked).
- OCR output was checked against manual conversion on sample scans (same company, date and speaker turns).
- The model code was first tested on simulated data with a planted signal, which it recovered (AUC 0.71). The Beyond the Beat regressions were
  tested the same way before real EPS data was used.
- Every page was loaded in automated tests after each data update; all counts and dates come from the data, none are typed in.

---

## 13. Related research

Our results are consistent with published work on earnings calls:

- **Calls add information beyond the press release, especially the Q&A.** Matsumoto, Pronk & Roelofsen (2011), >10,000 transcripts:
  both parts of the call add information over the press release, and the discussion is more informative than the presentation.
  *Ours: tone drops in the Q&A in 58 of 92 calls.*
- **Tone can matter more than the earnings surprise.** Price, Doran, Peterson & Bliss (2012): call tone predicts abnormal returns and
  dominates earnings surprises over the 60 trading days after the call. *Ours: Beyond the Beat.*
- **A change in tone matters most.** Druz, Wagner & Zeckhauser: a "tone surprise" relative to what the firm's performance would predict moves
  prices, and increases in negativity matter more than decreases. *Ours: tone vs. the company's usual is the strongest signal.*
- **Voice and real-time reactions.** Mayew & Venkatachalam (2012): vocal cues carry information beyond the words. Larcker & Zakolyukina
  (2012): language can flag deception, including extreme positive emotion. *Our next steps.*

---

## 14. References

- Bernard, V. L., & Thomas, J. K. (1989). Post-earnings-announcement drift: Delayed price response or risk premium? *Journal of Accounting Research*, 27, 1–36. https://doi.org/10.2307/2491062
- Brown, S. J., & Warner, J. B. (1985). Using daily stock returns: The case of event studies. *Journal of Financial Economics*, 14(1), 3–31. https://doi.org/10.1016/0304-405X(85)90042-X
- Druz, M., Petzev, I., Wagner, A. F., & Zeckhauser, R. J. (2015). *Reading managerial tone: How analysts and the market respond to conference calls.* NBER Working Paper 20991. https://www.nber.org/papers/w20991
- Frankel, R., Johnson, M., & Skinner, D. J. (1999). An empirical examination of conference calls as a voluntary disclosure medium. *Journal of Accounting Research*, 37(1), 133–150.
- Hutto, C., & Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. *Proceedings of ICWSM*, 8(1), 216–225. https://doi.org/10.1609/icwsm.v8i1.14550
- Larcker, D. F., & Zakolyukina, A. A. (2012). Detecting deceptive discussions in conference calls. *Journal of Accounting Research*, 50(2), 495–540. https://doi.org/10.1111/j.1475-679X.2012.00450.x
- Loughran, T., & McDonald, B. (2011). When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks. *Journal of Finance*, 66(1), 35–65. https://doi.org/10.1111/j.1540-6261.2010.01625.x
- Loughran-McDonald Master Dictionary with Sentiment Word Lists. Notre Dame Software Repository for Accounting and Finance. https://sraf.nd.edu/loughranmcdonald-master-dictionary/
- MacKinlay, A. C. (1997). Event studies in economics and finance. *Journal of Economic Literature*, 35(1), 13–39. https://www.jstor.org/stable/2729691
- Matsumoto, D., Pronk, M., & Roelofsen, E. (2011). What makes conference calls useful? The information content of managers' presentations and analysts' discussion sessions. *The Accounting Review*, 86(4), 1383–1414. https://doi.org/10.2308/accr-10034
- Mayew, W. J., & Venkatachalam, M. (2012). The power of voice: Managerial affective states and future firm performance. *Journal of Finance*, 67(1), 1–43. https://doi.org/10.1111/j.1540-6261.2011.01705.x
- Price, S. M., Doran, J. S., Peterson, D. R., & Bliss, B. A. (2012). Earnings conference calls and stock returns: The incremental informativeness of textual tone. *Journal of Banking & Finance*, 36(4), 992–1011.
- TextBlob documentation. https://textblob.readthedocs.io
- Yahoo Finance data, accessed with yfinance (open-source library, not affiliated with Yahoo). https://github.com/ranaroussi/yfinance

---

*Quanta-Mentals · Group 9 · MMA 823: Analytics for Financial Markets · Smith School of Business, Queen's University.
Student research project, not financial advice. Transcripts are not stored or published here; only derived scores are used.*
