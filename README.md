# 🪄 ResumeSage — Smart Resume Analyzer

ResumeSage is a Streamlit-based machine learning app that analyzes resumes, predicts the candidate's domain, scores resume quality, and gives improvement suggestions based on either:

- a past Job Description (JD), or
- an industry-standard role template from the local dataset.

It supports resume upload in `PDF`, `DOCX`, and `TXT` formats.

## Features

- Predicts resume category using a trained ML model (`clf.pkl` + `tfidf.pkl` + `encoder.pkl`)
- Computes overall resume quality score
- Compares resume content against JD keywords (if JD is provided)
- Suggests missing skills/keywords and actionable improvements
- Shows template-based comparison when JD is not provided
- Lets you download a quick text report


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

## Requirements

- Python `3.10+` recommended
- Windows PowerShell / Command Prompt/terminal

## Setup and Run (Windows PowerShell)

From the project folder:

```powershell
cd "e:\Backup C Drive\Downloads\ResumeSage"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install streamlit scikit-learn pandas numpy scipy joblib PyPDF2 python-docx
streamlit run app.py
```

After startup, Streamlit prints a local URL (usually `http://localhost:8501`).  
Open it in your browser if it does not open automatically.

## One-Time Setup vs Daily Run

### One-time setup

```powershell
cd "e:\Backup C Drive\Downloads\ResumeSage"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install streamlit scikit-learn pandas numpy scipy joblib PyPDF2 python-docx
```

### Run every time

```powershell
cd "e:\Backup C Drive\Downloads\ResumeSage"
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

## How to Use the App

1. (Optional) Paste the full Job Description in the JD box
2. Upload your resume file (`.pdf`, `.docx`, or `.txt`)
3. View:
   - predicted expertise/category
   - resume quality score
   - JD match and missing keywords (if JD provided)
   - suggestions and recommendations
4. Download the quick report

## Troubleshooting

- **PowerShell script execution blocked**
  - Run:
    ```powershell
    Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
    ```
  - Then reactivate:
    ```powershell
    .\.venv\Scripts\Activate.ps1
    ```

- **`streamlit` command not found**
  - Ensure virtual environment is activated, or run:
    ```powershell
    .\.venv\Scripts\python -m streamlit run app.py
    ```

- **Port 8501 already in use**
  - Run on another port:
    ```powershell
    streamlit run app.py --server.port 8502
    ```

## Notes

- The app depends on local model/data files (`.pkl`, `.csv`) in the project root.
- If these files are missing or moved, predictions/scoring will fail.

## License

This project currently has no explicit license file. Add a `LICENSE` file if you plan to distribute it publicly.



🧾 License
This project is open-source and available for learning and improvement purposes.

👨‍💻 Author
Sahazid Hossen Sani
📍 Bangladesh
