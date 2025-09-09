import os
import time
import faiss
import numpy as np
from mistralai import Mistral

# --------------------- CONFIG MISTRAL ---------------------
MISTRAL_API_KEY = "kdIi9BxBgtnomYfm2klWKnyp2wbG9KmA"
client = Mistral(api_key=MISTRAL_API_KEY)
# ---------------------------------------------------------

def ocr_pdf(pdf_path="light-duty-vehicules.pdf"):
    """Fait l'OCR du PDF et sauvegarde le résultat en markdown"""
    uploaded_pdf = client.files.upload(
        file={
            "file_name": os.path.basename(pdf_path),
            "content": open(pdf_path, "rb"),
        },
        purpose="ocr"
    )

    signed_url = client.files.get_signed_url(file_id=uploaded_pdf.id)
    print("Starting OCR request...")

    ocr_response = client.ocr.process(
        model="mistral-ocr-latest",
        document={"type": "document_url", "document_url": signed_url.url},
        include_image_base64=True
    )
    print("OCR request completed")

    with open("ocr_response.md", "w", encoding="utf-8") as f:
        f.write("\n".join([page.markdown for page in ocr_response.pages]))

def get_text_embedding(input_text):
    """Retourne l'embedding vectoriel du texte"""
    response = client.embeddings.create(
        model="mistral-embed",
        inputs=input_text
    )
    return response.data[0].embedding

def run_mistral(user_message, model="mistral-large-latest"):
    """Génère une réponse avec Mistral"""
    messages = [{"role": "user", "content": user_message}]
    chat_response = client.chat.complete(model=model, messages=messages)
    return chat_response.choices[0].message.content

def main():
    # 1️⃣ OCR du PDF
    ocr_pdf()

    # 2️⃣ Lecture du texte OCR
    with open('ocr_response.md', 'r', encoding='utf-8') as f:
        text = f.read()

    # 3️⃣ Découpage en chunks (2048 caractères)
    chunk_size = 2048
    chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    # 4️⃣ Création des embeddings
    text_embeddings = []
    for chunk in chunks:
        embedding = get_text_embedding(chunk)
        text_embeddings.append(embedding)
        time.sleep(2)  # éviter limite rate 1 request/sec
    text_embeddings = np.array(text_embeddings)

    # 5️⃣ Index FAISS
    d = text_embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(text_embeddings)

    # 6️⃣ Question utilisateur
    question = input("Entrez votre question : ")
    question_embedding = np.array([get_text_embedding(question)])

    # 7️⃣ Recherche des chunks similaires
    D, I = index.search(question_embedding, k=2)  # k = 2 chunks les plus proches
    retrieved_chunks = [chunks[i] for i in I.tolist()[0]]

    # 8️⃣ Génération du prompt pour Mistral
    prompt = f"""
Context information is below.
---------------------
{retrieved_chunks}
---------------------
Given the context information and not prior knowledge, answer the query.
Query: {question}
Answer:
"""
    response = run_mistral(prompt)
    print("\n🔹 Réponse Mistral :\n", response)

if __name__ == "__main__":
    main()
