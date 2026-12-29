from langchain_text_splitters import RecursiveCharacterTextSplitter

text = "This is a sample text that needs to be split into smaller chunks based on length. The LengthBasedTextSplitter will help us achieve this by splitting the text into segments of a specified maximum length."

text_splitter = RecursiveCharacterTextSplitter(chunk_size=10, chunk_overlap=0)
res = text_splitter.split_text(text)

# print(res)
print(res)

