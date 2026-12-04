import streamlit as st

import inside_view
import ui

ui.hero('Inside the call', 'What they talked about, how they framed the future, and what they guided',
        'Tone for a whole call hides a lot. Here every management sentence is tagged by <b>topic</b> (revenue, costs, AI, credit...), '
        'sorted into <b>looking ahead</b> or <b>looking back</b>, and searched for <b>guidance</b>: figures given for the future. '
        'FinBERT, a finance-trained language model, reads the same sentences as a cross-check on the dictionary.')
inside_view.page()
ui.footer()
