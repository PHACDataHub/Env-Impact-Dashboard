# Env Impact Dashboard

Streamlit app for estimating environmental impact through EcoLogits.

## Attribution

Environmental impact is estimated using [EcoLogits](https://ecologits.ai/).

## Local development

### Create and activate a virtual environment

Create a virtual environment named `.venv` with Python:

```bash
python -m venv .venv
```

On Windows PowerShell, activate it with:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Windows Command Prompt, activate it with:

```cmd
.venv\Scripts\activate.bat
```

On Linux, activate it with:

```bash
source .venv/bin/activate
```

When the virtual environment is active, install the dependencies as described below. To leave the virtual environment, run:

```bash
deactivate
```

Install runtime dependencies:

```bash
pip install -r requirements.txt
```

Install development and test dependencies:

```bash
pip install -r requirements-dev.txt
```

Run the Streamlit app:

```bash
streamlit run app.py
```

Run tests:

```bash
python -m pytest
```
