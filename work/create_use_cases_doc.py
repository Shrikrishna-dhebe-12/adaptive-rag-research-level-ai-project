from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path.cwd()
OUT = ROOT / "AdaptiveRAG_Project_Use_Cases.docx"

doc = Document()
section = doc.sections[0]
section.page_width = Inches(8.5)
section.page_height = Inches(11)
section.top_margin = Inches(0.75)
section.bottom_margin = Inches(0.75)
section.left_margin = Inches(0.85)
section.right_margin = Inches(0.85)

styles = doc.styles
for style_name in ["Normal", "Title", "Subtitle", "Heading 1", "Heading 2"]:
    style = styles[style_name]
    style.font.name = "Times New Roman"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")

normal = styles["Normal"]
normal.font.size = Pt(11)
normal.paragraph_format.line_spacing = 1.1
normal.paragraph_format.space_before = Pt(0)
normal.paragraph_format.space_after = Pt(6)

styles["Title"].font.size = Pt(20)
styles["Title"].font.bold = True
styles["Title"].font.color.rgb = RGBColor(16, 42, 67)
styles["Title"].paragraph_format.space_after = Pt(5)
for border in styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
    border.set(qn("w:val"), "nil")
styles["Subtitle"].font.size = Pt(12)
styles["Subtitle"].font.color.rgb = RGBColor(75, 98, 121)
styles["Subtitle"].paragraph_format.space_after = Pt(14)
styles["Heading 1"].font.size = Pt(15)
styles["Heading 1"].font.bold = True
styles["Heading 1"].font.color.rgb = RGBColor(20, 77, 112)
styles["Heading 1"].paragraph_format.space_before = Pt(14)
styles["Heading 1"].paragraph_format.space_after = Pt(6)
styles["Heading 1"].paragraph_format.keep_with_next = True
styles["Heading 2"].font.size = Pt(12.5)
styles["Heading 2"].font.bold = True
styles["Heading 2"].font.color.rgb = RGBColor(25, 66, 95)
styles["Heading 2"].paragraph_format.space_before = Pt(9)
styles["Heading 2"].paragraph_format.space_after = Pt(4)
styles["Heading 2"].paragraph_format.keep_with_next = True

# Cover title and short description
p = doc.add_paragraph(style="Title")
p.add_run("AdaptiveRAG: Project Use Cases")
p = doc.add_paragraph(style="Subtitle")
p.add_run("An uncertainty-aware retrieval-augmented generation framework")

p = doc.add_paragraph()
r = p.add_run("Document purpose. ")
r.bold = True
p.add_run("This document explains what AdaptiveRAG does, who can use it, and how it should respond in common situations. It is written as a clear project overview for students, reviewers, and demonstration users.")

p = doc.add_paragraph()
r = p.add_run("In one sentence. ")
r.bold = True
p.add_run("AdaptiveRAG decides whether to answer directly or search for evidence, checks answer claims against that evidence, and communicates when the available support is not enough.")

h = doc.add_heading("1. Project at a glance", level=1)
for label, text in [
    ("Problem", "Language models can produce fluent answers that contain unsupported or outdated claims. A standard RAG system searches for documents for every question, even when a search may not be needed."),
    ("Proposed approach", "Analyze the question, choose a direct or retrieval-based response, gather relevant passages when needed, check answer claims, and abstain when reliable support is missing."),
    ("Research goal", "Measure whether adaptive retrieval and evidence checking can maintain answer quality while reducing unnecessary searches and reporting uncertainty more reliably."),
    ("Project format", "A two-person research prototype planned for approximately 30–60 days, using open-source software, public data, and locally run models where available."),
]:
    p = doc.add_paragraph()
    p.paragraph_format.keep_together = True
    run = p.add_run(label + ": ")
    run.bold = True
    p.add_run(text)

h = doc.add_heading("2. How a user request moves through the system", level=1)
steps = [
    ("Understand the question", "Estimate whether it is simple, moderate, or complex, and detect signs that current information may be needed."),
    ("Choose a response path", "Answer directly when external evidence is not needed, or activate retrieval for evidence-heavy questions."),
    ("Gather evidence", "Search the local document index or, for current-information questions, use live web search when enabled."),
    ("Generate and check", "Use the configured language model to draft an answer and compare its claims with the retrieved evidence."),
    ("Respond transparently", "Show the answer, source links or passages, retrieval activity, and any uncertainty or abstention."),
]
for label, text in steps:
    p = doc.add_paragraph(style="List Number")
    p.paragraph_format.keep_together = True
    r = p.add_run(label + ". ")
    r.bold = True
    p.add_run(text)

h = doc.add_heading("3. Main use cases", level=1)
use_cases = [
    {
        "title": "Use Case 1: Answer a simple question without document search",
        "user": "A learner asks a basic question, such as “What is Python?”",
        "system": "The system classifies the question as simple and chooses the direct-answer path. It skips the document retrieval engine when the configured model can answer from its general knowledge or an exact local topic note is available.",
        "result": "The user receives a short answer. The interface indicates that no document search was performed; if a local note was used, it identifies that note.",
    },
    {
        "title": "Use Case 2: Answer a technical question using research evidence",
        "user": "A researcher asks, “Compare two transformer architectures and explain the evidence for their differences.”",
        "system": "The system recognizes that the question needs detailed support, searches the indexed passages, and provides the retrieved evidence to the language model. The answer is checked against those passages when verification is enabled.",
        "result": "The user sees an evidence-grounded explanation, the retrieved sources, and a clear indication of claims that could not be supported.",
    },
    {
        "title": "Use Case 3: Find current information",
        "user": "A user asks for the latest research, recent findings, current guidance, or information from today.",
        "system": "The app can trigger live web search for current-information wording, or the user can enable “Always search the web.” Search results are added as evidence for answer generation.",
        "result": "The user receives a response with links to the web results used. Freshness depends on internet access and the quality and date of the search results.",
    },
    {
        "title": "Use Case 4: Respond when evidence is missing",
        "user": "A user asks a question that the available local documents or web results do not answer.",
        "system": "The system checks whether relevant evidence was found and whether answer claims match it. If support remains insufficient, the verified workflow can abstain instead of presenting an unsupported answer as certain.",
        "result": "The user is told that the evidence is insufficient and can see what sources were searched, if any.",
    },
    {
        "title": "Use Case 5: Test noisy or conflicting evidence",
        "user": "A researcher wants to know how the system behaves when the document collection contains irrelevant, repeated, missing, or contradictory passages.",
        "system": "The researcher runs controlled experiments by changing the evidence collection and records retrieval, verification, and abstention behavior.",
        "result": "The project produces measurable robustness findings and examples of failure, rather than relying only on a successful chatbot demonstration.",
    },
    {
        "title": "Use Case 6: Compare research baselines",
        "user": "A project reviewer or researcher wants to see whether adaptive decisions improve efficiency without reducing answer quality.",
        "system": "The same questions are run through direct generation, traditional fixed-depth RAG, Adaptive RAG, and Adaptive RAG with claim verification.",
        "result": "The comparison reports answer quality, evidence support, retrieval count, abstention behavior, and response time for each approach.",
    },
]
for uc in use_cases:
    doc.add_heading(uc["title"], level=2)
    for label, key in [("User", "user"), ("System behavior", "system"), ("Expected result", "result")]:
        p = doc.add_paragraph()
        p.paragraph_format.keep_together = True
        r = p.add_run(label + ": ")
        r.bold = True
        p.add_run(uc[key])

h = doc.add_heading("4. What the user should see", level=1)
for item in [
    "A direct answer or an evidence-based answer, depending on the selected approach.",
    "The question complexity and whether retrieval was used.",
    "Retrieved passages and source links where applicable.",
    "Claim-check results when the verification workflow is selected.",
    "A clear uncertainty message when support is insufficient.",
]:
    doc.add_paragraph(item, style="List Bullet")

h = doc.add_heading("5. Evaluation measures", level=1)
p = doc.add_paragraph("The research should compare all systems on the same questions and model settings where possible. Useful measures include:")
for item in [
    "Answer quality or accuracy against the benchmark reference.",
    "Unsupported-claim rate and claim-verification precision, recall, and F1.",
    "Retrieval count, retrieval relevance, and response latency.",
    "Abstention quality when the evidence is missing or conflicting.",
    "Performance under irrelevant, repeated, contradictory, or incomplete evidence.",
]:
    doc.add_paragraph(item, style="List Bullet")

h = doc.add_heading("6. Scope and limitations", level=1)
for label, text in [
    ("Prototype status", "The app uses an Ollama-compatible local language model when one is installed and configured. Its current retrieval methods are lightweight BM25 and token-based vector-style search, combined as a hybrid baseline."),
    ("Live information", "The optional web-search path requires an internet connection and the ddgs package. Search snippets and linked pages can be incomplete, so users should inspect sources for important claims."),
    ("Claim verification", "The current verifier uses lexical overlap as a simple baseline. It is not a trained natural-language-inference model and should not be treated as definitive proof that a claim is true."),
    ("Research claims", "Adaptive RAG and claim verification are active research areas. The project should not claim novelty or improvement until it has reviewed prior work and measured results against baselines."),
]:
    p = doc.add_paragraph()
    p.paragraph_format.keep_together = True
    r = p.add_run(label + ": ")
    r.bold = True
    p.add_run(text)

p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(8)
r = p.add_run("Project success means a measured result, not just a working interface. ")
r.bold = True
p.add_run("The team should report whether adaptive decisions improve reliability or reduce unnecessary retrieval on the chosen datasets, including negative results and known failure cases.")

# Header and footer
header = section.header.paragraphs[0]
header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
header_run = header.add_run("ADAPTIVERAG PROJECT DOCUMENTATION")
header_run.font.name = "Times New Roman"
header_run.font.size = Pt(8)
header_run.font.color.rgb = RGBColor(98, 125, 152)
footer = section.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
footer_run = footer.add_run("AdaptiveRAG Project Use Cases")
footer_run.font.name = "Times New Roman"
footer_run.font.size = Pt(8)
footer_run.font.color.rgb = RGBColor(98, 125, 152)

# Ensure heading titles remain attached to the following paragraph.
for paragraph in doc.paragraphs:
    if paragraph.style.name.startswith("Heading"):
        paragraph.paragraph_format.keep_with_next = True

doc.core_properties.title = "AdaptiveRAG Project Use Cases"
doc.core_properties.subject = "Project purpose, user scenarios, workflow, and evaluation scope"
doc.core_properties.author = "AdaptiveRAG Project Team"
doc.save(OUT)
print(OUT)

