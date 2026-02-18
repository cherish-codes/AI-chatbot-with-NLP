import nltk
import numpy as np
import random
import string

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==============================
# Download required NLTK data
# ==============================
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')

from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()

# ==============================
# Sample Knowledge Base
# ==============================
corpus = [
    "Python is a popular programming language.",
    "Python is used for web development, data science, AI, and machine learning.",
    "Machine learning is a subset of artificial intelligence.",
    "Artificial intelligence allows machines to think like humans.",
    "Data science involves analyzing and interpreting data.",
    "Hello! I am a simple chatbot.",
    "You can ask me questions about Python and AI.",
    "Bye means exit the conversation."
]

# ==============================
# Text Preprocessing Function
# ==============================
def preprocess(text):
    tokens = nltk.word_tokenize(text.lower())
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in string.punctuation]
    return tokens

# ==============================
# Greeting Handler
# ==============================
greeting_inputs = ["hello", "hi", "hey", "hii"]
greeting_responses = ["Hello!", "Hi there!", "Hey 👋", "Hi, how can I help you?"]

def greeting(sentence):
    for word in sentence.split():
        if word.lower() in greeting_inputs:
            return random.choice(greeting_responses)
    return None

# ==============================
# Chatbot Logic
# ==============================
def chatbot_response(user_input):
    greet = greeting(user_input)
    if greet:
        return greet

    corpus.append(user_input)

    tfidf = TfidfVectorizer(tokenizer=preprocess)
    vectors = tfidf.fit_transform(corpus)

    similarity = cosine_similarity(vectors[-1], vectors[:-1])
    index = similarity.argsort()[0][-1]
    score = similarity[0][index]

    corpus.pop()

    if score == 0:
        return "Sorry 😔 I didn't understand that."
    else:
        return corpus[index]

# ==============================
# Main Chat Loop
# ==============================
print("🤖 Chatbot: Hello! Type 'bye' to exit.")

while True:
    user_input = input("You: ").strip()

    if user_input.lower() == "bye":
        print("🤖 Chatbot: Goodbye! 👋")
        break

    print("🤖 Chatbot:", chatbot_response(user_input))
