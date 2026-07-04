# Florodye Cell Detection - Streamlit Cloud Guide

This folder is the recommended deployment folder for Streamlit Community Cloud.

## Folder Structure

Keep these files together:

```text
streamlit_cloud_cell_detection/
  app.py
  best.pt
  requirements.txt
  packages.txt
  runtime.txt
  .streamlit/
    config.toml
```

`best.pt` is already copied into this folder. If you retrain the model later, replace this file with the new `best.pt`.

## GitHub Setup

1. Commit and push this folder to your GitHub repository.
2. Confirm GitHub shows:
   - `streamlit_cloud_cell_detection/app.py`
   - `streamlit_cloud_cell_detection/best.pt`
   - `streamlit_cloud_cell_detection/requirements.txt`
   - `streamlit_cloud_cell_detection/packages.txt`

## Deploy On Streamlit Community Cloud

1. Go to https://share.streamlit.io/.
2. Click **Create app**.
3. Choose **Yup, I have an app**.
4. Select your GitHub repository and branch.
5. Set the main file path to:

```text
streamlit_cloud_cell_detection/app.py
```

6. Open **Advanced settings**.
7. Select **Python 3.11**.
8. Click **Deploy**.

## Important Notes

- Streamlit Cloud installs Python packages from the `requirements.txt` file next to the selected `app.py`.
- This is why the app, `requirements.txt`, `packages.txt`, and `best.pt` are all in one folder.
- If deployment says `Ultralytics could not be imported`, open the Streamlit Cloud logs and check whether `ultralytics`, `torch`, or `opencv-python-headless` failed during installation.
- If the app still uses old dependencies, click **Reboot app** from the Streamlit Cloud app menu.
- If a future `best.pt` file is larger than GitHub's normal file limit, use Git LFS.

## Local Test Command

From this folder, run:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```
