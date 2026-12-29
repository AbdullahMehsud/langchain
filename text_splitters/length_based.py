from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter
from langchain_docling.loader import DoclingLoader

loader = DoclingLoader("database_systems.pdf")

docs = loader.load()

# text = "This is a sample text that needs to be split into smaller chunks based on length. The LengthBasedTextSplitter will help us achieve this by splitting the text into segments of a specified maximum length."

text_splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=0, separators='')
res = text_splitter.split_documents(docs)

# print(res)
print(res[0].page_content)

