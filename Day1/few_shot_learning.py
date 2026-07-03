import ollama
few_shot_prompt = """
Example:
Message: My laptop hangs frequently
Category: Laptop
Message: Food quality is poor in my office cafeteria
Category: Food
Now you try:
Message: My office bus driver is always late
Category:
"""
response = ollama.chat(
    model="llama3.2",messages=[{"role": "user", "content": few_shot_prompt}]
)
print(response['message']['content'])


few_shot_prompt = """Example:
Message: Conjuring is a great movie
Sentiment: Positive
Message: The food at the restaurant was terrible
Sentiment: Negative
Now you try:
Message: I love the new design of the website
Sentiment:
"""
response = ollama.chat(
    model="llama3.2",messages=[{"role": "user", "content": few_shot_prompt}]
)
print(response['message']['content'])