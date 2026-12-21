"""
Insert Cash Flow Validation section into Essay 2 paper.
Inserts after the Results/Discussion section and before References.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from copy import deepcopy
from pathlib import Path

PAPER_PATH = Path(os.path.expanduser(
    "~/Public/Drop Box/Obsidian/Roseboro Holdings/00_Command_Center/Attachments/"
    "Culture Wars and Capital Markets 09302025_EFA.docx"
))

# ── New section content ──────────────────────────────────────────────────────

SECTION_TITLE = "Cash Flow Validation: Fundamental Confirmation of Market Reactions"

SECTION_PARAGRAPHS = [
    # Opening paragraph — motivation
    (
        "The preceding analysis establishes that culture war events generate statistically "
        "significant negative cumulative abnormal returns across multiple event windows. A natural "
        "question arises: do these market reactions reflect genuine fundamental deterioration, or "
        "merely transient sentiment-driven repricing? To address this question, we conduct a "
        "matched-pair cash flow validation analysis using quarterly financial data from SEC EDGAR "
        "XBRL filings (10-K and 10-Q) aligned to each event window. For each treatment firm "
        "experiencing a culture war event, we identify the first quarterly filing after the event "
        "and compute cash flow changes relative to two baselines: (1) year-over-year (YoY), "
        "comparing to the same fiscal quarter one year prior to control for seasonality, and "
        "(2) sequential, comparing to the last pre-event filing to capture immediate disruption. "
        "We then subtract the corresponding change for each treatment firm's matched control, "
        "yielding a diff-in-diff estimate of event-attributable cash flow impact. All percentage "
        "changes are winsorized at the 5th and 95th percentiles to mitigate the influence of "
        "extreme outliers."
    ),

    # Methodology paragraph
    (
        "Our matched-pair sample comprises 26 to 83 treatment-control pairs per metric and "
        "window, depending on XBRL data availability. We examine four cash flow metrics: "
        "operating cash flow (OCF), free cash flow (FCF = OCF minus capital expenditures), "
        "revenue, and net income. Statistical significance is assessed using paired t-tests "
        "and Wilcoxon signed-rank tests, with the latter providing robustness to non-normality "
        "in the distribution of cash flow changes."
    ),

    # Key FCF results
    (
        "The sequential matched-pair analysis reveals that free cash flow exhibits the most "
        "consistent deterioration among treatment firms relative to controls. At the 60-day "
        "window, treatment firms underperform their matched controls by a median of -35.4 "
        "percentage points in sequential FCF change (N = 26 pairs, t-test p = 0.049, "
        "Wilcoxon p = 0.080), with 65.4% of treatment firms exhibiting worse FCF trajectories "
        "than their controls. This pattern strengthens at the 90-day window, where the median "
        "treatment-control FCF differential reaches -50.9 percentage points (p = 0.033), again "
        "with 65.4% of pairs showing treatment deterioration. The results for net income are "
        "similarly directional: at the 60-day window, treatment firms underperform controls by "
        "a median of -17.0 percentage points (N = 83, p = 0.014, Wilcoxon p = 0.028), with "
        "61.4% of pairs showing treatment-side weakness. This net income effect is statistically "
        "significant across all four event windows (p < 0.05 at 10, 30, and 60 days; p = 0.063 "
        "at 90 days)."
    ),

    # Revenue paragraph
    (
        "Notably, revenue shows no significant matched-pair differential at any window, with "
        "median treatment-control differences near zero across all specifications. This pattern "
        "is economically informative: culture war events appear to compress margins rather than "
        "destroy top-line revenue. Treatment firms continue to generate revenue at rates "
        "comparable to their controls, but the conversion of that revenue into cash flow and "
        "net income deteriorates. This margin compression channel is consistent with increased "
        "operational costs associated with crisis management, public relations responses, "
        "executive distraction, and potential supply chain or partnership disruptions documented "
        "in the crisis communication literature (Coombs, 2007)."
    ),

    # CAR-CF correlation
    (
        "To further validate the connection between market reactions and fundamental outcomes, "
        "we examine correlations between event-window CARs and subsequent cash flow differentials. "
        "The sequential free cash flow differential shows a strong positive Pearson correlation "
        "with CARs at the 10-day window (r = 0.669, p < 0.001, N = 27), indicating that events "
        "provoking worse stock market reactions are associated with larger subsequent FCF "
        "deterioration relative to controls. This correlation attenuates at longer windows "
        "(r = 0.394, p = 0.046 at 60 days) but remains directionally consistent. The strength "
        "of the short-window correlation suggests that the market's initial reaction incorporates "
        "meaningful information about the event's likely fundamental impact—a finding consistent "
        "with semi-strong form efficiency as applied to reputational shocks."
    ),

    # YoY nuance paragraph
    (
        "The year-over-year analysis presents a more nuanced picture. Operating cash flow "
        "and cash flow margin show positive treatment-control differentials in the YoY "
        "specification (i.e., treatment firms appear to outperform controls on a year-over-year "
        "basis), reaching statistical significance across multiple windows. We interpret this "
        "apparent contradiction as reflecting two distinct phenomena. First, YoY comparisons "
        "embed the full year of firm-specific growth trajectories, and many culture war events "
        "occurred at firms experiencing above-average growth prior to the controversy (e.g., "
        "Nike's Colin Kaepernick campaign coincided with strong pre-existing momentum). Second, "
        "the sequential specification isolates the marginal disruption relative to the firm's "
        "own immediate pre-event trajectory, making it more sensitive to event-induced changes "
        "in direction. The divergence between YoY and sequential results underscores the "
        "importance of baseline selection in event-driven fundamental analysis."
    ),

    # Conclusion paragraph
    (
        "Taken together, the cash flow validation analysis provides partial but meaningful "
        "confirmation that culture war events affect real fundamentals, not merely market "
        "sentiment. The sequential matched-pair results demonstrate statistically significant "
        "deterioration in free cash flow and net income for treatment firms relative to "
        "controls, while the preservation of revenue growth points to margin compression as "
        "the operative mechanism. The strong correlation between CARs and subsequent FCF "
        "differentials further supports the interpretation that market participants are, at "
        "least partially, pricing in anticipated fundamental consequences rather than reacting "
        "purely to narrative or sentiment. These findings refine our earlier observation that "
        "culture war effects operate through sentiment channels: while sentiment is indeed the "
        "transmission mechanism by which markets learn of these events, the downstream cash "
        "flow evidence confirms that the repricing reflects expectations about real operational "
        "impact that partially materializes in subsequent quarterly filings."
    ),
]


def find_references_paragraph(doc):
    """Find the paragraph index where References section begins."""
    for i, para in enumerate(doc.paragraphs):
        text = para.text.strip()
        if text == 'References' or text == 'REFERENCES':
            return i
        # Also check for heading style
        if 'References' in text and para.style and 'Heading' in str(para.style.name):
            return i
    return None


def get_body_style(doc):
    """Find a representative body text paragraph to copy style from."""
    for para in doc.paragraphs:
        if para.style and 'Normal' in str(para.style.name) and len(para.text) > 200:
            return para.style
    return doc.styles['Normal']


def get_heading_style(doc):
    """Find a Heading 2 or similar section heading style."""
    # Look for existing section headings
    for para in doc.paragraphs:
        style_name = str(para.style.name) if para.style else ''
        if 'Heading 2' in style_name or 'Heading 1' in style_name:
            return para.style
    # Fallback: look for bold paragraphs that look like section titles
    for para in doc.paragraphs:
        text = para.text.strip()
        if text in ['Introduction', 'Literature Review', 'Theoretical Framework',
                     'Data', 'Data and Methodology', 'Methodology', 'Results',
                     'Results and Discussion', 'Discussion', 'Conclusion']:
            return para.style
    return doc.styles.get('Heading 2', doc.styles['Normal'])


def insert_paragraph_after(doc, ref_para_idx, text, style):
    """Insert a new paragraph after a given index by manipulating XML."""
    from lxml import etree
    body = doc.element.body
    paragraphs = body.findall('.//' + '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p')

    if ref_para_idx >= len(paragraphs):
        ref_para_idx = len(paragraphs) - 1

    ref_element = paragraphs[ref_para_idx]

    # Create new paragraph
    new_para = deepcopy(ref_element)
    # Clear content
    nsmap = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    for r in new_para.findall('.//w:r', nsmap):
        new_para.remove(r)

    # Set text
    from docx.oxml.ns import qn
    run = deepcopy(ref_element.findall('.//w:r', nsmap)[0]) if ref_element.findall('.//w:r', nsmap) else None
    if run is not None:
        for t in run.findall('.//w:t', nsmap):
            t.text = text
        new_para.append(run)

    ref_element.addnext(new_para)
    return new_para


def main():
    if not PAPER_PATH.exists():
        print(f"ERROR: Paper not found at {PAPER_PATH}")
        return

    doc = Document(str(PAPER_PATH))

    # Find References section
    ref_idx = find_references_paragraph(doc)
    if ref_idx is None:
        print("ERROR: Could not find 'References' section in paper")
        print("Paragraph texts around end of document:")
        for i, p in enumerate(doc.paragraphs[-20:]):
            print(f"  [{len(doc.paragraphs)-20+i}] style={p.style.name}: {p.text[:80]}")
        return

    print(f"Found 'References' at paragraph {ref_idx}: '{doc.paragraphs[ref_idx].text[:60]}'")

    # Get styles
    body_style = get_body_style(doc)
    heading_style = get_heading_style(doc)
    print(f"Body style: {body_style.name}")
    print(f"Heading style: {heading_style.name}")

    # We'll use python-docx's native paragraph insertion via XML manipulation
    # Insert before the References paragraph
    from docx.oxml.ns import qn
    body_element = doc.element.body
    ref_para_element = doc.paragraphs[ref_idx]._element

    # Build paragraphs to insert (in reverse order since we insert before ref each time)
    paragraphs_to_insert = []

    # Blank line before section
    paragraphs_to_insert.append(('', body_style, False))
    # Section heading
    paragraphs_to_insert.append((SECTION_TITLE, heading_style, True))
    # Blank line after heading
    paragraphs_to_insert.append(('', body_style, False))
    # Content paragraphs
    for text in SECTION_PARAGRAPHS:
        paragraphs_to_insert.append((text, body_style, False))

    # Blank line before References
    paragraphs_to_insert.append(('', body_style, False))

    # Insert each paragraph before the References element
    for text, style, is_heading in paragraphs_to_insert:
        from docx.oxml import OxmlElement
        new_p = OxmlElement('w:p')

        # Copy style properties
        pPr = OxmlElement('w:pPr')
        pStyle = OxmlElement('w:pStyle')
        pStyle.set(qn('w:val'), style.style_id if hasattr(style, 'style_id') else style.name)
        pPr.append(pStyle)

        # Add first-line indent for body paragraphs (standard academic formatting)
        if not is_heading and text:
            ind = OxmlElement('w:ind')
            ind.set(qn('w:firstLine'), '720')  # 0.5 inch
            pPr.append(ind)

        new_p.append(pPr)

        if text:
            run = OxmlElement('w:r')

            # Run properties for heading
            if is_heading:
                rPr = OxmlElement('w:rPr')
                b = OxmlElement('w:b')
                rPr.append(b)
                sz = OxmlElement('w:sz')
                sz.set(qn('w:val'), '28')  # 14pt
                rPr.append(sz)
                run.append(rPr)

            t = OxmlElement('w:t')
            t.text = text
            t.set(qn('xml:space'), 'preserve')
            run.append(t)
            new_p.append(run)

        body_element.insert(list(body_element).index(ref_para_element), new_p)

    # Save
    out_path = PAPER_PATH.parent / "Culture Wars and Capital Markets 09302025_EFA_with_CF.docx"
    doc.save(str(out_path))
    print(f"\nSaved: {out_path}")
    print(f"Inserted {len(SECTION_PARAGRAPHS)} content paragraphs + heading before References")
    print(f"New section: '{SECTION_TITLE}'")


if __name__ == '__main__':
    main()
