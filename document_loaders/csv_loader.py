from langchain_docling.loader import DoclingLoader

path = 'greencart_orders.csv'

loader = DoclingLoader(path)
loaded_docs = loader.load()
print(loaded_docs[0])