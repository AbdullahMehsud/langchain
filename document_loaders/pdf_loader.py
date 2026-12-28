from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("database_systems.pdf")

docs = loader.load()

# print("type of docs: ", type(docs))
# print("length: ", len(docs))
# print("text: ", docs)

print("page content: ", docs[0].page_content)