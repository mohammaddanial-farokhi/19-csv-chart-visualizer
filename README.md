# AI Data Visualization Agent (LLM + Self-Reflection)

![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![Pandas](https://img.shields.io/badge/Data%20Analysis-Pandas-150458.svg)
![NumPy](https://img.shields.io/badge/Numerical%20Computing-NumPy-013243.svg)
![Matplotlib](https://img.shields.io/badge/Visualization-Matplotlib-orange.svg)
![OpenAI API](https://img.shields.io/badge/API-OpenAI%20Compatible-412991.svg)
![Architecture](https://img.shields.io/badge/Architecture-Self--Reflection-purple.svg)
![Task](https://img.shields.io/badge/Task-Automated%20Data%20Visualization-success.svg)

---

## 🧠 About The Project

An end-to-end **LLM-powered data visualization pipeline** designed to automatically analyze CSV datasets, select appropriate chart types, generate executable Python visualization code, and refine the resulting charts through a **Self-Reflection** workflow.

This project combines **Pandas**, **NumPy**, and **Matplotlib** with an **OpenAI-compatible API** to transform structured tabular data into PNG visualizations. Instead of relying on predefined plotting functions for every dataset, the pipeline uses prompt engineering to generate a custom visualization script based on column analysis.

The initial visualizations are subsequently reviewed using the generated chart images, original Python code, dataset schema, and data-driven axis hints. The reflection stage requests an improved visualization script with more informative labels, appropriate tick intervals, improved styling, and chart type adjustments where necessary.

**Result:** The pipeline produces two versions of visualization scripts and charts, enabling a direct comparison between initial LLM-generated outputs (V1) and reflection-refined outputs (V2), when both stages complete successfully.

---

## 🎯 Key Features

1. **Automated Dataset Analysis:** Analyzes CSV columns and identifies candidates for visualization using a dedicated column analysis utility.
2. **Dynamic Chart Selection:** Allows the LLM to choose suitable chart types, including bar charts, histograms, pie charts, line charts, scatter plots, and box plots.
3. **LLM-Based Code Generation:** Generates Python visualization scripts using structured prompts and extracts executable code from `<execute_python>` tags.
4. **Multimodal Self-Reflection:** Sends chart images, the original code, dataset schema, and axis hints to the model for review and refinement.
5. **Data-Driven Axis Optimization:** Computes numerical ranges, major and minor tick intervals, histogram bin suggestions, and temporal aggregation granularity directly from the dataset.
6. **Automated Script Execution:** Executes generated Python scripts through subprocesses and captures their standard output and errors.
7. **Versioned Outputs & Caching:** Stores initial and refined visualizations separately and reuses existing scripts and charts when cache checks pass, reducing redundant API calls.
8. **Retry & Text-Only Fallback:** Retries selected transient API errors during reflection and falls back to text-only refinement if the multimodal request fails, except for authentication errors.

---

## 📂 Project Structure

```text
.
├── data/
│   └── coffee_sales.csv                # Default input dataset
│
├── utils/
│   └── column_viz_analyzer.py           # Column analysis & model payload preparation
│
├── output_version/
│   ├── v1/
│   │   ├── charts_v1.py                 # Initial LLM-generated visualization script
│   │   └── <column_name>.png            # Initial chart images
│   │
│   └── v2/
│       ├── charts_v2.py                 # Reflection-refined visualization script
│       └── <column_name>.png            # Refined chart images
│
├── main.py                              # Main generation & reflection pipeline
├── .env                                 # Local API configuration (not committed)
├── .gitignore                           # Git exclusion rules
├── requirements.txt                     # Python dependencies
└── README.md
```

*The output directories and their contents are generated during execution. The tree describes the expected project layout; `requirements.txt` should contain the dependencies needed by the main script, the utility module, and generated plotting scripts.*

---

## 📊 Dataset

**Format:** Structured tabular data in a CSV file (`data/coffee_sales.csv`).

* The default input is a coffee sales dataset loaded using Pandas.
* The pipeline uses a column analysis utility to prepare visualization candidates and a structured model payload.
* Column names, data types, and sample values are extracted to construct the schema used during reflection.
* Numerical, categorical, boolean, datetime, and time-of-day columns are considered by the axis-hint logic.
* The generated plotting code is instructed to drop missing values before plotting, display the top 15 categories for high-cardinality categorical data, and preserve the original CSV file.

To use a different CSV dataset, update `DATASET_PATH` in `main.py`.

---

## 🔄 Visualization Pipeline

### 1. Dataset Analysis

The CSV dataset is loaded and analyzed using `analyze_columns_for_viz()` and `build_model_payload()`. The resulting payload identifies columns that should definitely be plotted (`plot`) and columns that may be plotted if a meaningful visualization exists (`maybe`).

### 2. Initial Visualization (V1)

The LLM receives the column analysis and CSV path and generates a complete Python visualization script. The extracted code is saved as `charts_v1.py` and executed to produce PNG chart images.

### 3. Self-Reflection

The pipeline collects the available V1 images, original plotting code, dataset schema, and automatically computed axis hints. The chart images are Base64-encoded and included in a multimodal API request. The model is asked to return structured feedback and a refined Python script.

If the image-based request fails, the reflection stage can fall back to text-only analysis using the original code, schema, and axis hints.

### 4. Refined Visualization (V2)

The refined script is saved as `charts_v2.py` and executed to generate the second version of the charts. Both versions are stored separately for comparison.

```text
CSV Dataset
    │
    ▼
Column Analysis & Prompt Engineering
    │
    ▼
LLM Code Generation
    │
    ▼
V1 Python Script & Chart Images
    │
    ▼
Self-Reflection (Images + Code + Schema + Axis Hints)
    │
    ▼
V2 Python Script & Refined Chart Images
```

---

## ⚙️ Model Configuration

| Parameter | Value | Note |
| :--- | :--- | :--- |
| **API Provider** | OpenAI-compatible endpoint | Configurable via `OPENAI_BASE_URL` |
| **Model ID** | `arad/model-d2b260a8dd035d4735facc72219f20f8` | Configured in `main.py` |
| **Temperature** | 0 | Reduces sampling variability |
| **Max Tokens** | 16,000 | Allows complete visualization scripts |
| **Request Timeout** | 300 seconds | Applied to model requests |
| **Reasoning Effort** | `low` | Provider-specific request parameter |
| **Image Detail** | `low` | Used for multimodal reflection |
| **Reflection Attempts** | Up to 2 | Retry for selected transient errors before fallback |
| **Chart Backend** | Matplotlib `Agg` | Headless chart rendering requested in prompts |

---

## 📈 Visualization Refinement

The reflection stage is designed to improve readability and presentation quality using data-driven hints and structured visualization rules.

| Aspect | V1 — Initial Visualization | V2 — Refined Visualization (Target) |
| :--- | :--- | :--- |
| **Chart Selection** | LLM-selected chart types | Re-evaluation of unsuitable chart types |
| **Axis Scaling** | Initial model-generated settings | Data-derived ranges and axis limits |
| **Tick Intervals** | Initial plotting configuration | Computed major and minor intervals |
| **Grid Lines** | Model-selected styling | Solid major and dashed minor grid lines |
| **Temporal Data** | Initial chart configuration | Suggested day, week, month, or year aggregation |
| **Color Palette** | Model-selected colors | `tab10`, `Set2`, or `viridis` |
| **Typography** | Initial model-generated formatting | Consistent titles, axis labels, and tick sizes |

These are refinement targets defined in the prompts, not measured performance results. Actual chart quality depends on the model response and input data.

---

## 🚀 Usage

### 1. Install Dependencies

Ensure you have Python 3 and the required project files. From the project root, install the dependencies:

```bash
pip install -r requirements.txt
```

The main pipeline and generated plotting scripts require `openai`, `python-dotenv`, `pandas`, `numpy`, and `matplotlib`. The column analysis utility may require additional dependencies.

### 2. Configure Environment Variables

Create a `.env` file in the project root and add your API credentials:

```env
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://your-provider.example/v1
```

Replace the example URL with your actual OpenAI-compatible provider endpoint. Ensure the configured `MODEL_ID` in `main.py` is available through that provider and supports the required request parameters. Image input support is needed for multimodal reflection.

The script checks `.gitignore` and adds `.env` if necessary. Never commit your API credentials to GitHub.

### 3. Run the Visualization Pipeline

Place the CSV dataset at `data/coffee_sales.csv`, ensure `utils/column_viz_analyzer.py` is available, and run from the project root:

```bash
python main.py
```

The pipeline generates and saves the initial and refined scripts and PNG charts in `output_version/v1/` and `output_version/v2/`, respectively, if the corresponding stages succeed.

### 4. Force Regeneration

By default, the pipeline reuses existing outputs if the corresponding script and expected PNG files are available.

| Command | Description |
| :--- | :--- |
| `python main.py` | Run the pipeline, reusing cached outputs when available. |
| `python main.py --force-v1` | Regenerate the initial visualization script and charts. |
| `python main.py --force-v2` | Regenerate the reflection-refined visualization script and charts. |
| `python main.py --force-v1 --force-v2` | Regenerate both visualization stages. |

When changing the dataset or model, clear or archive the previous outputs and regenerate both stages to avoid reusing stale artifacts.

---

## ⚠️ Known Limitations

* **Model Dependency:** The quality and correctness of generated code and visualizations depend on the selected LLM and API provider. Prompt instructions do not guarantee valid code or successful chart generation.
* **Multimodal Support:** Visual reflection requires a model and endpoint that accept image inputs. The text-only fallback cannot directly inspect rendered chart images.
* **Chart Type Detection:** The current heuristic inspects the full V1 script rather than detecting chart types independently for each column, which may lead to inaccurate axis hints for mixed chart types.
* **Cache Invalidation:** Existing outputs are checked by file existence rather than dataset or model changes. Regenerating V1 does not automatically invalidate cached V2 outputs.
* **Execution Security:** Generated Python code is executed as a subprocess without sandboxing. Review generated code or run the pipeline in an isolated, restricted environment without access to sensitive files or credentials.
* **Data Privacy:** Column analysis, sample values, generated code, and chart images may be sent to the configured API provider. Avoid using sensitive datasets unless the provider and data-handling arrangements are appropriate.
