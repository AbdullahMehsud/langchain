from langchain_docling.loader import DoclingLoader

url = "https://www.flipkart.com/"

loader = DoclingLoader(url)
loaded_docs = loader.load()

print(loaded_docs[0].page_content)