# Deployment guide: from this folder to a public Streamlit link

This guide takes you from the project folder to a **working public link**, step by step, on Windows. Commands are for **PowerShell** and can be copied as they are.

## Where things stand (please read)

| Item | Status |
|---|---|
| Application tested locally | ✅ done: 32 automated tests pass, the real server was started and used in a browser, and the app runs from a clean environment that only has `requirements.txt` installed |
| Uploaded to GitHub | ⏳ **you** (needs your GitHub account) |
| Deployed on Streamlit Community Cloud | ⏳ **you** (needs your Streamlit/GitHub login) |
| Public link verified | ⏳ after you deploy: Step 13 shows how to check it |

Nothing in the project claims a deployment that has not happened: the README and the last slides have empty "add your link here" spots for you to fill in after Step 13.

---

## Part A: Get ready

### Step 1: Organise the folder
Unzip the project somewhere simple, for example `C:\Projects\NLP_Multiclass_Classification`. Keep the structure as it is. The files Streamlit needs must stay exactly here:

```text
app.py                          <- the app (must be in the top folder)
requirements.txt                <- tells Streamlit Cloud which packages to install
src\  (with __init__.py)        <- code used by the app
artifacts\model_pipeline.joblib <- the trained model (loaded, never retrained)
.streamlit\config.toml          <- colours of the app
```

### Step 2: Install the tools (once)
1. **Python 3.12**: <https://www.python.org/downloads/>. In the installer tick **"Add python.exe to PATH"**. (Use 3.12: it is the version the project was built and tested with.)
2. **Git for Windows**: <https://git-scm.com/download/win> (accept the default options).
3. **VS Code**: <https://code.visualstudio.com/> and, inside it, the extensions **Python** and **Jupyter**.

Close and reopen PowerShell afterwards, then check:

```powershell
python --version      # should print Python 3.12.x
git --version
```

### Step 3: Open the project in VS Code
```powershell
cd C:\Projects\NLP_Multiclass_Classification
code .
```
(or *File → Open Folder* in VS Code). Open the terminal with **Terminal → New Terminal**; it is PowerShell.

---

## Part B: Run and test it on your computer

### Step 4: Create the virtual environment
A virtual environment keeps this project's packages separate from the rest of your computer.

```powershell
python -m venv .venv
```

### Step 5: Activate it (Windows)
```powershell
.\.venv\Scripts\Activate.ps1
```
You should now see `(.venv)` at the start of the prompt. If PowerShell says *"running scripts is disabled on this system"*, run this once and activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### Step 6: Install the requirements
```powershell
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```
`requirements-dev.txt` includes `requirements.txt` plus what the notebook and the tests need. (Streamlit Cloud only uses `requirements.txt`.) This takes a few minutes.

### Step 7: Run the app locally
```powershell
streamlit run app.py
```
Your browser opens `http://localhost:8501`. If Streamlit asks for an e-mail address the first time, just press **Enter**. Stop the app with **Ctrl + C** in the terminal.

### Step 8: Test the application
Work through this short checklist in the browser:

- [ ] Click an example button (for example *Politics*): the section stamp, a confidence percentage and a top-5 chart appear.
- [ ] Click **Ambiguous**: the confidence is lower (about 32 %) and the runner-up sections are shown.
- [ ] Open **All 33 sections**: the probabilities add up to 100 %.
- [ ] Press **Classify story** with an empty box or only spaces: a friendly warning appears.
- [ ] Type `12345 !!!`: the app says the text has no English words.
- [ ] Type one word, for example `Football`: a warning says very short text is less reliable.
- [ ] Paste your own headline and a sentence of description.

Then run the automated tests (they should end with `32 passed`):

```powershell
pytest -q
```

---

## Part C: Put the project on GitHub

### Step 9: Create a GitHub account and an empty repository
1. Sign up at <https://github.com> (verify your e-mail).
2. Click **+ → New repository**.
3. Name it, for example, `news-section-classifier`. Choose **Public** (simplest for Streamlit Community Cloud).
4. **Do not** tick *Add a README*, *.gitignore* or *licence* (the project already has them). Click **Create repository**.

### Step 10: Upload (push) the project
Run these commands in the project folder (once). Replace the URL with **your** repository URL (GitHub shows it on the new, empty repository page):

```powershell
git config --global user.name "Your Name"
git config --global user.email "you@example.com"

git init -b main
git add .
git status
```
Look at the `git status` list: it must **not** contain `.venv` or `data/raw/News_Category_Dataset_v3.csv` (the `.gitignore` excludes them) and it **should** contain `app.py`, `requirements.txt`, `src/` and `artifacts/model_pipeline.joblib`. Then:

```powershell
git commit -m "News Section Classifier: notebook, model and Streamlit app"
git remote add origin https://github.com/MuhammadAli055/news-section-classifier.git
git push -u origin main
```
A browser window opens the first time so you can sign in to GitHub. The biggest files are about 16 MB, far below GitHub's 100 MB limit, so **Git LFS is not needed**.

*Prefer clicking?* Install **GitHub Desktop**, choose *File → Add local repository*, publish it, and skip the commands above.

Refresh your repository page and confirm that `app.py`, `requirements.txt`, `artifacts/` and `src/` are there.

---

## Part D: Deploy on Streamlit Community Cloud

### Step 11: Connect GitHub to Streamlit
Go to <https://share.streamlit.io>, click **Continue with GitHub** and authorise Streamlit to read your repositories.

### Step 12: Create the app
1. Click **Create app** (top right). If you are asked whether you already have an app, choose the option for an app that is already on GitHub (the wording is similar to *"Yup, I have an app"*). Button names may change slightly over time.
2. **Repository:** pick `your-username/news-section-classifier`.
3. **Branch:** `main`.
4. **Main file path:** `app.py` (the correct application file).
5. Open **Advanced settings → Python version** and choose **3.12** (the version used to build the model; the saved model needs the exact package versions pinned in `requirements.txt`). No secrets are needed.
6. Click **Deploy**.

The first build installs the packages and takes a few minutes. When it finishes, the app opens at an address like `https://your-name-news-section-classifier.streamlit.app`.

### Step 13: Read the logs and verify the public app
* While building, and afterwards via **Manage app** (bottom right) → logs, you can watch the installation. A successful start ends without red errors.
* **Verify it works for everybody:** open the link in a **private/incognito window** and on your phone, and repeat the checklist from Step 8 (examples, ambiguous example, empty input).
* Only when it works there is the deployment "verified". Then paste the link into `README.md` (the *Live app* line), the last slide of `presentation/NLP_Project_Presentation.pptx` and your submission.

### Updating the app later
Any change you push to GitHub is deployed automatically:

```powershell
git add .
git commit -m "Describe what you changed"
git push
```

---

## Common errors and how to fix them

| What you see | Why | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'src'` | `app.py` is not in the repository's top folder, `src/__init__.py` is missing, or the wrong main file was selected | Check the repository on GitHub; the *Main file path* must be `app.py` |
| *"The saved model could not be loaded"* or an unpickling / version error | scikit-learn on the server differs from the one used for training | Select **Python 3.12** in *Advanced settings*; do not change the pins in `requirements.txt`; then **Manage app → Reboot app** |
| *"Model file not found"* | `artifacts/model_pipeline.joblib` was not pushed | `git status` / `git add artifacts`; commit and push again |
| Build fails with *"No matching distribution found for numpy==..."* | Python version on Streamlit Cloud is too old | *Advanced settings → Python version → 3.12* (you may have to delete and re-create the app to change it) |
| App shows *"Your app is in the oven"* for minutes | Normal for the first build | Wait; watch the logs |
| *"This app has gone to sleep"* | Free apps sleep after inactivity | Click **Yes, get this app back up!** (it wakes up after a short wait) |
| `streamlit : The term 'streamlit' is not recognized` | The virtual environment is not active | Run `.\.venv\Scripts\Activate.ps1`, then `pip install -r requirements.txt` |
| `running scripts is disabled on this system` | PowerShell policy | `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` |
| `git push` is rejected (*fetch first / non-fast-forward*) | The GitHub repository was created with a README | `git pull origin main --allow-unrelated-histories`, then `git push` |
| `Port 8501 is already in use` | Another Streamlit is running | `streamlit run app.py --server.port 8502` |
| Works locally but not on the server because of a file name | Linux is case-sensitive | Keep the file names exactly as they are in the project |

**Memory:** when I tested the app, the server used about 290 MB after its first prediction, which is small for a free deployment. If you ever see an out-of-memory message, check the current resource limits in Streamlit's documentation.

---

## Final submission checklist

- [ ] Dataset with source link: `data/processed_sample.csv` + the Kaggle link (README, `data/README.md`)
- [ ] Complete Python source code: `src/`, `app.py`, the notebook
- [ ] Trained model and vectorizer: `artifacts/model_pipeline.joblib`, `tfidf_vectorizer.joblib`, `classifier.joblib`
- [ ] Evaluation results and confusion matrix: `evaluation/`, notebook sections 17-21
- [ ] Deployed application link: **add after Step 13**
- [ ] GitHub repository link: **add after Step 10**
- [ ] Final presentation slides: `presentation/NLP_Project_Presentation.pptx` (add both links on the last slide)
- [ ] Instructor has **approved the dataset and project topic** (the course requires this)
