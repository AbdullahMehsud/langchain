from pathlib import Path
from langchain_docling.loader import DoclingLoader

folder = Path(__file__).parent / "docs"
files = [str(f) for f in folder.iterdir() if f.suffix.lower() in {".pdf", ".docx", ".md", ".txt"}]
# print(files) 

loader = DoclingLoader(file_path=files)
loaded_docs = loader.lazy_load()
for loaded_doc in loaded_docs:
    # print(len(loaded_docs))
    print(loaded_doc.metadata)