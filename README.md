# AI Studio Challenge Project Title

> 💡 **Note for the team:** This is just a template. Update the above title with your AI Studio Challenge Project name. Remove all guidance notes and example text in this template and populate this README with your own content. You can work on this README throughout AI Studio, and get feedback from your AI Studio Coach and Challenge Advisor before finalizing it.  

---

### 👥 **Team Members**

**Example:**

| Name             | GitHub Handle | Contribution                                                             |
|------------------|---------------|--------------------------------------------------------------------------|
| Brando Budhan    | @Bran7astic  | WIP            |
| Arushi Agarwal   | @arushi-a1    | WIP  |
| Michelle Hong     | @seashello  | WIP                 |

---

## 🎯 **Project Highlights**

**Example:**

- Developed a machine learning model using `[model type/technique]` to address `[challenge project task]`.
- Achieved `[key metric or result]`, demonstrating `[value or impact]` for `[host company]`.
- Generated actionable insights to inform business decisions at `[host company or stakeholders]`.
- Implemented `[specific methodology]` to address industry constraints or expectations.

---

## 👩🏽‍💻 **Setup and Installation**

<!-- **Provide step-by-step instructions so someone else can run your code and reproduce your results. Depending on your setup, include:**

* How to clone the repository
* How to install dependencies
* How to set up the environment
* How to access the dataset(s)
* How to run the notebook or scripts -->

Before installing, ensure you have the following tools installed: 
* **Conda:** https://www.anaconda.com/download/success?reg=auth

---
1. Clone the repository to your machine by running

    ```
    git clone https://github.com/Break-Through-Tech/KPMG-1L-ai-research-intelligence-agent-for-business-insight-translation.git
    ```
    ```
    cd KPMG-1L-ai-research-intelligence-agent-for-business-insight-translation
    ```

2. In the `backend/` directory, create and activate Conda environment from environment.yml by running 
    ```
    conda env create -f environment.yml
    ```
    ```
    conda activate KPMG_1L
    ```

3. To install new packages:

    ```
    conda install <package name>
    conda env export --from-history > environment.yml
    ```
4. Everytime you pull new code to the backend, update your conda environment by running
    ```
    conda activate KPMG_1L

    conda env update --file environment.yml --prune
    ```

5. To use modules from the conda environment in a `.ipynb` jupyter notebook file:
    1. Open your `.ipynb` file in VS Code.
    2. Look at the top-right corner of the notebook window and click on Select Kernel (or click the existing kernel name if one is already selected).
    3. In the dropdown palette that opens, choose Python Environments...
    4. Select your specific Conda environment from the list. It should look something like: 
    `KPMG_1L (Python 3.14.7)`

6. Add a Gemini API key. Create a file named `.env` in the project root (it's gitignored, never commit it):
    ```
    API_KEY=your-key-here
    ```
    Free keys: https://aistudio.google.com/apikey

### Running the evaluator

`evaluate.py` scores the pipeline end to end on the 75 labeled questions in `evaluation/threshold_queries.json` (50 answerable, 25 that should be refused).

```
python evaluate.py --no-judge --limit 10    # quick check (~1 min)
python evaluate.py --no-judge               # all 75, retrieval + refusal + format checks (~5 min)
python evaluate.py                          # adds the LLM judge: faithfulness, relevance, business usefulness (~10-15 min)
python evaluate.py --mode live               # real arXiv flow (last 180 days) instead of the fixed data/ papers
```

- **Corpus mode (default)** uses the 5 PDFs in `data/`, so results are repeatable. Use it to compare changes.
- **Live mode** searches arXiv, so results change over time. Treat it as a smoke test.
- Per-question results go to `eval_results.json`. The terminal shows which checks fail most often, which is where to look first.
- The free Gemini tier allows ~15 requests/minute; the code waits and retries automatically.

### Asking questions (live) and grading real usage

```
python live_research.py             # ask questions in a loop; blank line to quit
python live_research.py --no-grade  # skip the auto-check (faster, one fewer Gemini call)
python evaluate.py --report-log     # summarize every question asked so far
```

Real questions have no known correct paper, so the question bank can't score them. Instead, each answer gets an **auto-check** right after it's shown: is every claim backed by the papers (faithful), does it answer the question, how useful is it for a business reader (1-5), and are all citations real. Every question, answer, set of papers and check result is saved to `logs/live_questions.jsonl` (gitignored, one file per person).

`--report-log` prints overall rates, lists answers the judge flagged for a human look, and lists refusals with the reason, so you can check they were right to refuse. It also grades any questions that were asked with `--no-grade`.

---
## 💻 Running the Backend

While in the `backend/` directory, to start the server, run: 

```
uvicorn main:app --reload
```

As a sample query, you can run in a separate terminal:
```
curl -N -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the Pandora's Box Problem?"}'
```

## 🖼️ Running the Frontend

While in the `frontend/` directory, run

```
npm install
npm run dev
```

## 🏗️ **Project Overview**

**Describe:**

- How this project is connected to the Break Through Tech AI Program
- Your AI Studio host company and the project objective and scope
- The real-world significance of the problem and the potential impact of your work

---

## 📊 **Data Exploration**

**You might consider describing the following (as applicable):**

* The dataset(s) used: origin, format, size, type of data
* Data exploration and preprocessing approaches
* Insights from your Exploratory Data Analysis (EDA)
* Challenges and assumptions when working with the dataset(s)

**Potential visualizations to include:**

* Plots, charts, heatmaps, feature visualizations, sample dataset images

---

## 🧠 **Model Development**

**You might consider describing the following (as applicable):**

* Model(s) used (e.g., CNN with transfer learning, regression models)
* Feature selection and Hyperparameter tuning strategies
* Training setup (e.g., % of data for training/validation, evaluation metric, baseline performance)


---

## 📈 **Results & Key Findings**

**You might consider describing the following (as applicable):**

* Performance metrics (e.g., Accuracy, F1 score, RMSE)
* How your model performed
* Insights from evaluating model fairness

**Potential visualizations to include:**

* Confusion matrix, precision-recall curve, feature importance plot, prediction distribution, outputs from fairness or explainability tools

---

## 🚀 **Next Steps**

**You might consider addressing the following (as applicable):**

* What are some of the limitations of your model?
* What would you do differently with more time/resources?
* What additional datasets or techniques would you explore?

---

## 📝 **License**

Specify how your project can be used by others. Choose an appropriate license and link it here (e.g., MIT, Apache 2.0). Make sure your Challenge Advisor approves of the selected license type. 

**Example:**
This project is licensed under the MIT License.

---

## 📄 **References** (Optional but encouraged)

Cite relevant papers, articles, or resources that supported your project.

---

## 🙏 **Acknowledgements** (Optional but encouraged)

Thank your Challenge Advisor, host company representatives, TA, and others who supported your project.
