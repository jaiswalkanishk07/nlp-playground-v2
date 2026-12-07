# Disclaimer: 
Parts of this learning content were drafted or edited with the help of a GPT LLM. All final content was reviewed and verified by a human. Use code with caution!

# NLP Playground - learning project

Five independent experiments based on Samsung Innovation Campus GenAI course's Chapter 7. The design is inspired by TensorFlow Playground's input / intermediate computation / output layout, not copied from its source. All calculations happen in Python. The browser only collects input, sends JSON and draws the response. This is a classical NLP teaching implementation, not an LLM or full Keras course recreation.

## 1. Environment (Windows PowerShell)
Install Python 3.12, Git and VS Code (Python extension). 
In VS Code, open the extracted `nlp-playground` folder (download the folder from this github repository).
Open Terminal > New Terminal.

```powershell
py -3.12 --version
git --version
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements.txt
python -m nltk.downloader stopwords wordnet averaged_perceptron_tagger_eng
python -m unittest discover -s tests -v
python -m uvicorn main:app --app-dir backend --reload
```
(If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process Bypass` first, or call `.\.venv\Scripts\python.exe` instead of `python` in every command; activation is optional. VS Code: Ctrl+Shift+P > Python: Select Interpreter > `.venv`. On macOS/Linux use `python3 -m venv .venv` and `source .venv/bin/activate`.)

Open http://127.0.0.1:8000 for the site, http://127.0.0.1:8000/docs for the interactive API, and http://127.0.0.1:8000/api/health for a health check. Stop the server with Ctrl+C. No separate frontend server is required.

## 2. I would recommend to learn by building, not just running.
1. Read `backend/algorithms.py`: start with `words()` and `mining()`. In `/docs` expand POST `/api/{experiment}`, click Try it out, set experiment to `mining`, and send `{"text":"red red blue"}` as the JSON request body. Verify red=2, blue=1. Modify the token regex and rerun the tests.
2. Read `preprocessing()`: toggle each stage and compare tokens. Try POS tagging, lemmatization and removing stop words. Notice the difference between `running` → `run` and a dictionary lemma.
3. Read `representation()`: enter two lines `apple pear` and `apple banana`. Apple has IDF 0. Compare the BoW and TF-IDF cosine matrix. Change padding length.
4. Read `language()`: train on `i like tea` twice and `i like coffee` once. Given `like`, bigram P(tea|like)=2/3. Try an unseen context.
5. Read `classification()`: edit training examples, smoothing and held-out tests. Examine class priors, conditional likelihoods, log scores and the confusion matrix. Avoid putting test examples in training.
6. Read `backend/main.py`: follow a POST request through validation, dispatch and JSON response. Read `frontend/app.js` to see `fetch()`, debounce, stale request cancellation and DOM rendering. Make one CSS edit. Extend a simulation and add a test before committing.

Each tab includes an expandable view of its Python function. Shared helpers live at the top of `algorithms.py`. With Live update off, click Run to compare deliberate changes.

## 3. Deploy Python on Render
Create an empty GitHub repository (do not initialize README), then from project root:

```powershell
git init
git add .
git commit -m "Build NLP playground"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```
If Git asks for identity, set `git config --global user.name "Your Name"` and `git config --global user.email "your-email"`. Authenticate in your browser when prompted.

Render dashboard > New > Web Service > connect repository. Use Python runtime, root directory `backend`, build command `pip install -r requirements.txt && python -m nltk.downloader stopwords wordnet averaged_perceptron_tagger_eng`, start command `uvicorn main:app --host 0.0.0.0 --port $PORT`. Set health check path `/api/health`. Pick an instance plan available to you; free instances may cold-start. Open `https://YOUR-SERVICE.onrender.com/api/health` and `/docs` to verify. Render guide: https://render.com/docs/deploy-fastapi

## 4. Deploy frontend on Netlify 
### (optional: python backend uses uvicorn, self sufficient to render the application. I just did Netlify for learning experience and to validate HTTP requests)
Edit `frontend/config.js` to `window.API_BASE = "https://YOUR-SERVICE.onrender.com";` (your actual URL, without `/api`). Commit and push. On Netlify, import your GitHub repository, leave build command empty, and set publish directory to `frontend` (also declared in netlify.toml). Or upload only the `frontend` folder at https://app.netlify.com/drop. Open the resulting HTTPS site and run all five experiments. Add the environment variable `ALLOWED_ORIGINS` to Render with the exact Netlify origin (no trailing slash); optionally include local origins separated by commas. The default is open CORS for initial testing; CORS is not authentication. This public demo has no login, storage, or rate limiting; do not submit sensitive text. Netlify guide: https://docs.netlify.com/deploy/create-deploys/

When developing locally after setting a production URL, restore `window.API_BASE = "";` locally (or use a separate branch). Do not upload `.venv`.

## 5. Troubleshooting
- `ModuleNotFoundError`: select the virtual environment and install requirements.
- Missing NLTK data: run the downloader above; the API reports missing resources instead of fabricating tags.
- Failed to fetch / CORS: confirm backend `/api/health`, the HTTPS URL in `config.js` and the origin setting. A sleeping instance may take time to wake.
- 404 on Netlify API: `config.js` is still empty, or the wrong folder was published. Create config.js in `frontend/config.js`, then add `window.API_BASE = "<your_render_link_here>";`
- Empty/zero TF-IDF vectors: mathematically valid when all terms occur in every document; cosine is undefined, marked —.
- This starter deliberately excludes arbitrary URL fetching, Twitter credentials, LSA/LDA, Word2Vec and neural LSTM/CNN training. The PDF points to external exercise notebooks which were not provided. The algorithms here are independently written and aligned with the lecture material, not claimed to be those notebooks.
