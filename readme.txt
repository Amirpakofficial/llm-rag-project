پروژه: LLM + RAG

این پروژه یک پیاده‌سازی ساده از بازیابی تقویت‌شده با تولید (RAG) است که با Python، FAISS و مدل‌های OpenAI یا HuggingFace کار می‌کند.

۱. نصب
git clone <your-repo>
cd rag_project
pip install -r requirements.txt

۲. آماده‌سازی مستندات

فایل‌های .pdf یا .txt خود را در مسیر زیر قرار دهید:

data/docs/


سپس اسکریپت زیر را برای ساخت ایندکس برداری اجرا کنید:

python src/ingest.py

۳. اجرای برنامه پرس‌وجو
python src/query_app.py


سوال خود را وارد کنید و برنامه با روش RAG پاسخ می‌دهد.

اگر از OpenAI استفاده می‌کنید، API Key را تنظیم کنید:

Linux / MacOS:

export OPENAI_API_KEY="your_key_here"


Windows PowerShell:

$env:OPENAI_API_KEY="your_key_here"

۴. اجرای سریع با اسکریپت
bash run.sh 

۵. ساختار پروژه
rag_project/
│── README.md
│── requirements.txt
│── run.sh
│── src/
│    ├── ingest.py
│    ├── query_app.py
│    └── utils.py

۶. نکات

• برای استفاده از مدل OpenAI (text-embedding-3-small) فایل utils.py را ویرایش کنید.

• ایندکس در data/faiss.index ذخیره می‌شود.

• متادیتا در data/meta.pkl نگهداری می‌شود.
