from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-flash-latest")

class Review(TypedDict):
    summary: Annotated[str, "A brief summary of the review"]
    sentiment: Annotated[str, "The sentiment of the review, either positive, negative, or neutral"]

structured_model = model.with_structured_output(Review)

result = structured_model.invoke("the hardware is great but the software is bolated and slow, there are too many pre installed apps that I don't use and they take up a lot of space, the battery life is not as good as I expected, it drains quickly even when I'm not using it, the camera quality is poor, the pictures come out blurry and the colors are washed out, the screen resolution is low and the display is not very sharp, the device heats up quickly when I'm using it for a long time, it becomes uncomfortable to hold and use, the build quality is cheap and flimsy, it feels like it could break easily if I drop it or put too much pressure on it, overall I'm disappointed with this product and I would not recommend it to others.")

print(result)
print(result['summary'])
print(result['sentiment'])