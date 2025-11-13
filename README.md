# 🪄 ResumeSage — Smart Resume Analyzer

**ResumeSage** is a Smart Resume Analyzer built with **Streamlit** and **Python** that extracts key details from resumes (PDF/DOCX), compares them against job requirements, and provides matching suggestions and insights.

---

## 🚀 Features

- 📄 Extracts text from **PDF** and **Word (DOCX)** resumes  
- 🤖 Uses **Machine Learning (scikit-learn)** to match resume content with job descriptions  
- 📊 Displays results interactively via **Streamlit Dashboard**  
- 💡 Suggests improvements for better job match scores  
- 🔍 Supports analyzing multiple resumes (if extended)

---

## 🧩 Project Structure

ResumeSage(updated)/
│
├── app.py # Main Streamlit app
├── requirements.txt # All required dependencies
├── README.md # Project documentation
├── resume_standard_dataset.csv # Dataset used for model training/evaluation
├── clf.pkl / model.pkl # Saved ML model
├── style.css # Optional UI styling
├── index.html # Optional template (if used)
└── .venv/ # Virtual environment folder


### Here, you can find the trained saved model and the dataset
https://www.kaggle.com/datasets/noorsaeed/resume-trained-save-model
https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset

## ⚙️ Installation Guide (Windows)

### 1️⃣ Clone or Download
If downloaded as ZIP, extract it anywhere (e.g. Desktop).

### 2️⃣ Open in PowerShell
```powershell
cd "C:\Users\User\Desktop\ResumeSage(updated)"
3️⃣ Create Virtual Environment
powershell
Copy code
python -m venv .venv
4️⃣ Activate Environment
powershell
Copy code
.venv\Scripts\activate
5️⃣ Upgrade pip
powershell
Copy code
python -m pip install --upgrade pip
6️⃣ Install Dependencies
powershell
Copy code
pip install -r requirements.txt
If you don’t have requirements.txt, create one with:

powershell
Copy code
@"
streamlit
PyPDF2
python-docx
pandas
scikit-learn
numpy
joblib
"@ > requirements.txt
▶️ Run the Application
powershell
Copy code
streamlit run app.py
Then open the link shown in the terminal, usually:
👉 http://localhost:8501

🧠 Tech Stack
Component	Technology
Frontend UI	Streamlit
Backend	Python 3.13 (FastAPI optional)
Data Handling	pandas, numpy
Machine Learning	scikit-learn
PDF/DOCX Parsing	PyPDF2, python-docx

📘 Example Usage
Launch the app.

Upload a resume (.pdf or .docx).

Provide the target job description.

The system analyzes and shows:

Match percentage

Key missing skills

Suggestions for improvement

🧾 License
This project is open-source and available for learning and improvement purposes.

👨‍💻 Author
Sahazid Hossen Sani
📍 Bangladesh
