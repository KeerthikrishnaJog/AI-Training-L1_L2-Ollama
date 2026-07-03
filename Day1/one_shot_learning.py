import ollama
one_shot_prompt = (
    f"Extract the product name and price from the text and format it as a JSON object.\n"
    f"\n"
    f"Example:\n"
    f"Input: \"I just bought a new laptop for 1200.\"\n"
    f"Output: {{\"product\": \"laptop\", \"price\": 1200}}\n"
    f"\n"
    
    f"Now process this text:\n"
    f"Input: \"My new espresso machine cost 500.\"\n"
    f"Output:\n"
)
response = ollama.chat(
    model="llama3.2",messages=[{"role": "user", "content": one_shot_prompt}]
)
print(response['message']['content'])