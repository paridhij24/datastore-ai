---
title: DataStore AI
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# DataStore AI — Streamlit Edition

Natural-language → SQL → results, powered by GitHub Copilot. No rate limits.

## Deploy free on Streamlit Community Cloud

1. **Push to GitHub**
   ```bash
   cd streamlit_app
   git init
   git add app.py requirements.txt demo.db
   git commit -m "DataStore AI Streamlit app"
   # create a repo on github.com, then:
   git remote add origin https://github.com/YOUR_USER/datastore-ai.git
   git push -u origin main
   ```

2. **Deploy**
   - Go to [share.streamlit.io](https://share.streamlit.io)
   - Click **New app** → pick your repo
   - Set **Main file path** → `app.py`
   - Click **Advanced settings → Secrets** and paste:
     ```
     GITHUB_TOKEN = "gho_your_token_here"
     ```
   - Click **Deploy**

Done — your app is live at `https://your-app.streamlit.app`.

## Run locally

```bash
cd streamlit_app
pip install -r requirements.txt
# edit .streamlit/secrets.toml with your real GITHUB_TOKEN
streamlit run app.py
```
