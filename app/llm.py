import os

def build_prompt(question, context):
    return (
        f""" Answer using only the supplied context, Read every context section.
        if the answer is present, state it directly. do not guess or invent facts.
        if it is absent, say: I do not have enough information about documents.
        CONTEXT:\n{context}
        QUESTION: {question}
        ANSWER:"""
    )
def generate_answer(question, context, provider = "ollama(local)", model = "llama3.2:3b"):
    if not context.strip():
        return "I do not have enough information about documents."
    prompt = build_prompt(question, context)
    name = provider.lower().replace(" ", "")
    if name in ("ollama", "ollama(local)"):
        import ollama
        result = ollama.generate(model=model, prompt=prompt, options={"temperature": 0.1})
        return result['response'].strip()
    if name.startswith("openai"):
        from openai import OpenAI
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY environment variable is not set.")
        if not model.strip():
            raise ValueError("Enter a cloud model name in the sidebar.")
        client = OpenAI(api_key=key)  # also honours OPENAI_BASE_URL
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content.strip()
    raise ValueError(f"Unsupported provider: {provider}")