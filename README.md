# AI-Powered Product Assistant

A complete e-commerce product management web application built with **Python Django**, **SQLite**, **Bootstrap 5**, and **Ollama (Local LLM)**. No paid API keys or external AI services are required.

## Features
- Automatically generates attractive, professional product descriptions when left blank.
- Suggests selling prices in **INR (₹)** from locally maintained, source-documented comparable prices when left blank.
- Lets shop owners review/edit the suggested price and select a competitive, balanced, or premium strategy before saving.
- Preserves any manually entered description or price.
- Clearly badges **AI-Generated** vs **Manual Entry** fields on lists and detail pages.
- Responsive Bootstrap 5 Dashboard, Add Product form, Product List (Table & Card views with search and category filtering), and Product Detail page (with delete confirmation).
- Graceful error handling when Ollama is offline, the model is missing, or the AI returns invalid data.

## Quick Setup

### 1. Install Python dependencies
```bash
cd ai_product_assistant
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Install Ollama & Download a Local Model
Download Ollama from [https://ollama.com/download](https://ollama.com/download), then pull a model:
```bash
ollama pull llama3.2:3b
ollama serve
```
*(Optional smaller model: `ollama pull llama3.2:1b`)*

### 3. Configure Environment Variables (optional)
| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_API_URL` | `http://localhost:11434/api/generate` | Ollama generate endpoint |
| `OLLAMA_MODEL` | `llama3.2:3b` | Local Ollama model name |
| `OLLAMA_TIMEOUT` | `120` | Request timeout in seconds |

### 4. Run Database Migrations & Start Server
```bash
python manage.py migrate
python manage.py runserver
```
Open `http://127.0.0.1:8000/` in your browser.

### 5. Maintain market price references
Price suggestions are only available when matching references exist; the app does
not invent a price when its local reference database has no reliable match.
Add observations in Django Admin under **Market Price References**, or import a
CSV using **Import CSV** from that admin page. Every imported row must include
`source_note` identifying its source and the date verified. Distinct source
observations for the same product variant are retained and used to calculate
the comparable-price median.

The CSV columns are `product_name`, `category`, `price`, and `source_note`;
`brand`, `model_name`, `specifications`, and `condition` are also supported.
Check source listings and dates before importing; importing a CSV does not
independently verify its claims.

Alternatively, run:
```bash
python manage.py import_reference_prices path\to\verified_market_prices.csv
```

### 6. Run Tests
```bash
python manage.py test
```

