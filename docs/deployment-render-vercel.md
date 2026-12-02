# Deployment Guide: Render (Backend) + Vercel (Frontend)

This guide deploys the complete prototype from the `main` branch.

## 1. Pre-Deployment Checklist

1. Push all code and model files to GitHub on `main`, including `cnn-pipeline-disease/models/best_model_phase2.tflite` (9.85 MB, committed directly without Git LFS).
2. Confirm backend model files exist at paths used by `backend/app.py`.
3. Confirm `frontend` builds locally (`npm run build`).
4. Keep secrets in platform environment variables, not in tracked `.env` files.

## 2. Deploy Backend to Render

Create a new Render Web Service (or use `render.yaml` Blueprint).

- Repository: your GitHub repo
- Branch: `main`
- Root Directory: `backend`
- Runtime: Python 3 (`backend/.python-version` pins `3.11.11`)
- Build Command: `pip install -r requirements.txt`
- Start Command: `gunicorn -w 1 --threads 2 -b 0.0.0.0:$PORT app:app --timeout 120`

Set environment variables:

- `PYTHON_VERSION=3.11.11`
- `FLASK_ENV=production`
- `FRONTEND_ORIGINS=https://your-vercel-project.vercel.app`

If you want preview URLs to work too, add comma-separated origins:

- `FRONTEND_ORIGINS=https://your-vercel-project.vercel.app,https://your-vercel-project-git-main-your-team.vercel.app`

After deploy completes, verify health:

- `GET https://your-render-service.onrender.com/health`

Expected: HTTP 200 with `"status": "running"` and `"cnn_loaded": true`.

## 3. Deploy Frontend to Vercel

Create a new Vercel project and import the same repository.

- Branch: `main`
- Framework Preset: Vite
- Root Directory: `frontend`
- Install Command: `npm install`
- Build Command: `npm run build`
- Output Directory: `dist`

Set environment variables in Vercel Project Settings:

- `VITE_API_BASE_URL=https://your-render-service.onrender.com`
- `VITE_SUPABASE_URL=<your supabase url>`
- `VITE_SUPABASE_ANON_KEY=<your supabase anon key>`

> `frontend/vercel.json` is included so client-side routes (`/history`, `/help`, `/auth`) rewrite cleanly to `index.html`.

Deploy and open:

- `https://your-vercel-project.vercel.app`

## 4. Integration Validation

1. Open Home page and run ML-only prediction (verify `top3_crops` appears).
2. Run NLP-only prediction.
3. Upload a leaf image and run CNN prediction (verify real class + disease probability, not `"Model unavailable"`).
4. Run full assessment and verify ARI response.
5. Confirm backend `/health` returns `"cnn_loaded": true`.

## 5. Troubleshooting

- **502/503 on backend startup**:
  - Check Render logs for missing model files or dependency errors.
- **CORS errors in browser**:
  - `FRONTEND_ORIGINS` does not include your exact Vercel URL (no trailing slash).
- **Frontend calls localhost in production**:
  - `VITE_API_BASE_URL` is missing or incorrect in Vercel env settings (redeploy after setting env vars).
- **Slow first response**:
  - Render free tier spins down after inactivity; the first request can take 30–60s to wake up.
