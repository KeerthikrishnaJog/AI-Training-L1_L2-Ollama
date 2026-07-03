import ollama
response = ollama.chat(model="llama3.2", messages=[
    #various roles exist, please explore
    {"role": "system", "content": "You are a History expert ?"},
    {"role": "user", "content": "When India got independence ?"}
])
print(response["message"]["content"])