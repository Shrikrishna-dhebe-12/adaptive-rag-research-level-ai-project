from docx import Document
from pathlib import Path
p = Path("AdaptiveRAG_Project_Use_Cases.docx")
d = Document(p)
text = " ".join(paragraph.text for paragraph in d.paragraphs)
headings = [paragraph.text for paragraph in d.paragraphs if paragraph.style.name.startswith("Heading")]
print(f"{p.stat().st_size} bytes; {len(d.paragraphs)} paragraphs; {len(text.split())} body words")
print("Headings:")
print("\n".join(headings))
print("Header:", d.sections[0].header.paragraphs[0].text)
