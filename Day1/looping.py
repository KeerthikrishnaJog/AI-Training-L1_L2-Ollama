import ollama
while True:
    prompt = input("Enter your message (or 'exit' to quit): ")
    
    if prompt.lower() == 'exit':
        break
    
    response = ollama.chat(
    model="llama3.2",messages=[{"role": "system", "content": prompt}])
    
    print(response['message']['content'])