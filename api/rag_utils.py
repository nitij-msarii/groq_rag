import fitz  # PyMuPDF
import requests
import os
from django.conf import settings
from dotenv import load_dotenv
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama3-70b-8192"


# Text chunking and preprocessing
def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def chunk_text(text, chunk_size=800):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

# Summarization function with fallback to free API

def parse_json_response(content):
    import json
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        try:
            start = content.find('{')
            end = content.rfind('}') + 1
            if start != -1 and end != 0:
                json_str = content[start:end]
                return json.loads(json_str)
        except json.JSONDecodeError:
            pass
        return {"raw_content": content}


def generate_summary(text_chunks, metadata, lang='en'):
    book_name = metadata.get('name', 'Unknown')
    author = metadata.get('author', 'Unknown')
    categories = metadata.get('categories', 'Uncategorized')

    if lang.lower() == 'ar':
        prompt = f"""
أنت مساعد ذكي متخصص في تحليل الكتب. بناءً على المحتوى التالي ومعلومات الكتاب، قدم تحليلاً شاملاً لكتاب "{book_name}" من تأليف {author}.

أرجو أن يكون الرد بصيغة JSON بهذا الشكل:

{{
    "description": "وصف تفصيلي (200-300 كلمة) لكتاب '{book_name}' من تأليف {author}. ركز على الموضوعات الرئيسية، القصة، الشخصيات (إذا كان رواية)، أو المفاهيم الأساسية (إذا غير روائي). اجعل الوصف جذابًا ومفيدًا.",
    "what_we_learn": [
        "درس محدد 1 من {book_name}",
        "درس محدد 2 من {book_name}",
        "درس محدد 3 من {book_name}",
        "درس محدد 4 من {book_name}",
        "درس محدد 5 من {book_name}"
    ],
    "why_read": [
        "سبب محدد 1 لقراءة {book_name}",
        "سبب محدد 2 لقراءة {book_name}",
        "سبب محدد 3 لقراءة {book_name}",
        "سبب محدد 4 لقراءة {book_name}"
    ],
    "key_takeaways": [
        "نقطة مهمة 1 من {book_name}",
        "نقطة مهمة 2 من {book_name}",
        "نقطة مهمة 3 من {book_name}"
    ]
}}

الرجاء تضمين محتوى حقيقي من "{book_name}" وتجنب النصائح العامة.
اللغة المطلوبة: العربية

معلومات الكتاب:
الاسم: {book_name}
المؤلف: {author}
الفئة: {categories}

المحتوى:
{text_chunks[0][:3000]}

أرجو إرجاع كائن JSON فقط دون أي نص إضافي أو تنسيق.
        """
        system_message = "يرجى دائمًا الرد باللغة العربية فقط، وبصيغة كائن JSON صالح."
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ]
    else:
        prompt = f"""
You are an expert literary AI assistant. Based on the following book content and metadata, provide a comprehensive analysis of "{book_name}" by {author}.

Return your response as a valid JSON object with the following structure:

{{
    "description": "A detailed 200-300 word description of '{book_name}' by {author}. Focus on the main themes, plot, characters (if fiction), or key concepts (if non-fiction). Make it engaging and informative.",
    "what_we_learn": [
        "Specific lesson 1 from {book_name}",
        "Specific lesson 2 from {book_name}",
        "Specific lesson 3 from {book_name}",
        "Specific lesson 4 from {book_name}",
        "Specific lesson 5 from {book_name}"
    ],
    "why_read": [
        "Specific reason 1 to read {book_name}",
        "Specific reason 2 to read {book_name}",
        "Specific reason 3 to read {book_name}",
        "Specific reason 4 to read {book_name}"
    ],
    "key_takeaways": [
        "Important takeaway 1 from {book_name}",
        "Important takeaway 2 from {book_name}",
        "Important takeaway 3 from {book_name}"
    ]
}}

Make sure all content is specific to "{book_name}" and mention the book title where relevant. Avoid generic advice.
Language: {lang.upper()}

Metadata:
Book Name: {book_name}
Author: {author}
Categories: {categories}

Content:
{text_chunks[0][:3000]}

Return only the JSON object, no additional text or formatting.
        """
        messages = [
            {"role": "user", "content": prompt}
        ]

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        json={
            "model": GROQ_MODEL,
            "messages": messages,
            "temperature": 0.7
        },
        headers=headers
    )

    if response.status_code == 200:
        content = response.json()["choices"][0]["message"]["content"]
        return parse_json_response(content)
    else:
        return f"Groq API Error: {response.text}"
