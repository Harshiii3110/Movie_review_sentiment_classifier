# RevTix — Movie Review Sentiment Analyser

RevTix is a local Flask web application for the IMDb movie-review sentiment project. It uses the project's saved Logistic Regression and Multinomial Naive Bayes models plus the saved TF-IDF vectorizer. It does not call an external AI service, use a paid API, or require Streamlit.

## Features
- Interface inspired by the supplied MovieMind reference, renamed RevTix.
- Light/dark theme toggle (preference is saved in the browser).
- Analyse with either saved model; switch models and explicitly run the selected one.
- Compare both models with one shared preprocessing and TF-IDF transform.
- Optional, collapsed model-feature explanation: one TF-IDF word/phrase per line, marked positive or negative using that classifier’s actual feature contribution. Compare mode shows separate signals for each model; it does not run a second analysis.
- Input validation, character/word counts, four rotating review examples per sample chip (a repeated click changes the review), film-clapperboard brand icon, clear button, and Ctrl+Enter shortcut.
- Methodology and training-set performance metrics section.

## Run locally (Windows PowerShell)
Open this extracted folder in VS Code. In Terminal > New Terminal, run:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m flask --app app run --host 0.0.0.0 --port 5000
```

Open http://127.0.0.1:5000 on the computer running the app. The server listens on your local network too: on another device connected to the same Wi-Fi, open http://YOUR-COMPUTER-LAN-IP:5000 (replace the placeholder with the computer's IPv4 address from `ipconfig`). Allow Python through Windows Firewall for Private networks only if prompted. This is local-network access, not public internet hosting. To stop the server, press Ctrl+C in the terminal.

If PowerShell blocks activation, run this only in the current terminal and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Model files
The three original trained files are in `saved_models/`. They are loaded once when the server starts. The app never retrains or refits the vectorizer.

## How the feature explanation works
- For Logistic Regression, each displayed feature is scored using its TF-IDF value multiplied by the model coefficient.
- For Multinomial Naive Bayes, each feature is scored using its TF-IDF value multiplied by the positive-vs-negative log-likelihood ratio.
- Positive/negative labels indicate the direction that a feature contributes to the selected model. They are not a human explanation of the whole sentence, do not prove causation, and may show overlapping unigrams/bigrams. Negation and context can still be difficult for the trained bag-of-words models.

## Important accuracy and preprocessing notes
- The reported held-out metrics are Logistic Regression accuracy 89.64%, precision 89.47%, recall 89.94%, F1 89.70%; Naive Bayes accuracy 86.87%, precision 88.30%, recall 85.10%, F1 86.67%.
- These are dataset evaluation results, not a 100% guarantee for unseen reviews. Model probability is not necessarily calibrated confidence.
- The preprocessing routine follows the exact sequence and contraction substitutions in the project notebook. The notebook uses the NLTK English stop-word corpus with a custom negation-preservation list. The app bundles a local stop-word list so it never downloads data during inference; because the original NLTK corpus file was not included with the model artifacts, compare cleaned outputs against the notebook before claiming byte-for-byte parity.
- The original notebook's model can misread nuanced negation (for example, a phrase like “not bad”). The app reports the trained classifier's result honestly; it does not silently flip predictions using hand-written rules.
- Pickled scikit-learn models should be loaded with the scikit-learn version used to train them (the project artifacts were saved under scikit-learn 1.6.1). The requirements pin this version and compatible numerical dependencies.

## Open on another device
Run `ipconfig` on the computer hosting RevTix and find its IPv4 address under the active Wi-Fi adapter. On a phone/tablet connected to the same Wi-Fi, open `http://IP-ADDRESS:5000`. Do not expose this development server directly to the public internet. For public access, deploy behind a production WSGI server with HTTPS and appropriate hosting configuration.

## Troubleshooting
- `ModuleNotFoundError`: ensure `.venv` is activated and install requirements again.
- Model load/version error: check `python -m pip show scikit-learn numpy scipy joblib`; use the pinned requirements in a clean virtual environment.
- Port already in use: run `python -m flask --app app run --host 127.0.0.1 --port 5001` and open port 5001.
- `/health` returns model load status at http://127.0.0.1:5000/health.

## Privacy
Reviews are processed locally by the Flask server and are not saved to a database or sent to a third-party API.
