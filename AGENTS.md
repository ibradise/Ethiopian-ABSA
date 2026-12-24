# ETHIOPIAN ABSA — PROJECT CONTEXT
## Aspect-Based Sentiment Analysis (ABSA) for Ethiopian E-Commerce & Banking

## 1. Project Overview

This is a Natural Language Processing practical project for the 2026 academic year.

**Project title:** Aspect-Based Sentiment Analysis (ABSA) for Ethiopian E-Commerce & Banking.

**Target languages:**
- Amharic
- Afaan Oromoo

**Target domains:**
- Ethiopian mobile banking applications.
- Ethiopian e-commerce platforms.

**Primary applications of interest:**
- Telebirr
- Commercial Bank of Ethiopia (CBE)
- Other relevant Ethiopian e-commerce platforms.

### 2. Problem We Are Solving

Traditional sentiment analysis determines whether an entire review expresses positive, negative, or neutral sentiment.

However, customer reviews often discuss multiple aspects of a product or service, and each aspect may have a different sentiment.

For example:

"ቴሌብር አፑ ጥሩ ነው ግን ግብይት በጣም ይዘገያል"

This review might express:
- UI: Positive
- Transaction speed: Negative

Our objective is to develop an NLP system that identifies specific aspects mentioned in customer reviews and determines the sentiment associated with each aspect.

The system should eventually support both Amharic and Afaan Oromoo.

### 3. Main Project Objectives

1. Collect authentic Amharic and Afaan Oromoo customer reviews.
2. Build a high-quality language-specific text dataset.
3. Normalize and clean the collected text.
4. Develop a custom subword tokenizer using BPE or WordPiece.
5. Adapt a suitable pretrained language model, particularly AfriBERTa.
6. Develop custom classification heads for aspect and sentiment prediction.
7. Evaluate the model quantitatively and qualitatively.
8. Build an interactive web application using Gradio.

### 4. Instructor's Mandatory Technical Requirements

Our instructor requires an end-to-end NLP pipeline covering the following stages.

| Stage | Required techniques and tools |
|---|---|
| 1. Data Collection | Play Store Scraper, BeautifulSoup, Scrapy, Telethon, EthioNLP, Hugging Face |
| 2. Normalization & Cleaning | Amharic Fidel normalization, Afaan Oromoo Qubee normalization, noise removal, code-switching handling |
| 3. Tokenization | Custom BPE or WordPiece using Hugging Face Tokenizers |
| 4. Fine-tuning & Adaptation | AfriBERTa, XLM-RoBERTa, MLM adaptation or PEFT, Hugging Face Trainer, PyTorch |
| 5. Evaluation | F1-score, precision, recall, confusion matrix, and qualitative error analysis |
| 6. System Deployment | Gradio or Streamlit, optionally FastAPI |

The instructor's assignment specifically mentions:
- Play Store Scraper.
- AfriBERTa.
- Custom Classification Heads.
- Confusion Matrix evaluation.
- Gradio.

These are important project requirements and should guide our technical decisions.

### 5. Understanding the ABSA Task

Our system should eventually identify two main things:

**A. Aspect identification**

Examples of possible aspects:
- User interface (UI)
- Transaction speed
- Transaction reliability
- Customer service
- Security
- Payment experience
- Application performance
- Delivery experience (e-commerce)
- Product quality (e-commerce)

**B. Sentiment classification**

For each identified aspect:
- Positive
- Negative
- Neutral

A review may contain multiple aspects and different sentiment polarities.

Do not assume that these aspects are final. We will define and refine the aspect taxonomy during dataset development.

### 6. Dataset Requirements

Our dataset is one of the most important components of this project.

We need authentic customer reviews written in:
- Amharic.
- Afaan Oromoo.

We should prioritize:
1. Google Play Store reviews of Telebirr.
2. Google Play Store reviews of CBE mobile banking applications.
3. Relevant Ethiopian e-commerce applications and platforms.
4. Other legitimate sources containing relevant customer feedback.

We should investigate existing datasets from:
- EthioNLP.
- Hugging Face Datasets.
- Other relevant academic repositories.

Existing datasets should be evaluated for relevance before being included.

**Important:** Do not assume that every source contains Amharic or Afaan Oromoo reviews. Verify the actual language distribution.

### 7. Dataset Structure

For the initial raw dataset, use a structured format such as CSV or JSONL.

Suggested fields:

| Field | Description |
|---|---|
| review_id | Unique identifier |
| review_text | Original review text |
| language | Amharic, Afaan Oromoo, English, or unknown |
| platform | Google Play Store or other source |
| application | Telebirr, CBE, or other application |
| rating | Original rating, if available |
| review_date | Original review date, if available |
| source_url | Source or application URL |
| collected_at | Collection timestamp |

Additional metadata can be introduced when necessary.

Preserve original review text exactly as collected.

Do not overwrite raw data during subsequent processing.

### 8. Development Scope and Current Status

As of 2026-12-27, the project has completed the full course pipeline (TASK 001–TASK 013 and TASK 015): data collection, cleaning/language ID, draft ABSA annotation, tokenizer extension, frozen split, embedding resize, MLM adaptation, custom ABSA heads, single-student label audit, frozen-test evaluation, and a local Gradio demo. TASK 014 was cancelled due to token budget and produced no artifacts.

Phase 1 data preparation covered:

#### Stage 1: Data Collection (completed)
- Researched review sources and collected authentic customer reviews.
- Prioritized Amharic and Afaan Oromoo.

#### Stage 2: Normalization and Cleaning (completed)
- Applied Fidel and Qubee normalization, noise removal, deduplication, and code-switching preservation.

#### Stage 3: Subword Tokenization (completed)
- Audited AfriBERTa's tokenizer and extended its vocabulary with domain lexemes using Hugging Face Tokenizers.
- Inspected token splits on complex Amharic and Afaan Oromoo words.

**Current focus:** final documentation, presentation, and backup/archival. Check `TASK.md` and `PROGRESS.md` for the active task; do not start new modeling or data work without user approval.

### 9. Important Data Collection Rules

- Prefer authentic customer reviews over generated or artificially constructed text.
- Do not fabricate reviews or review metadata.
- Do not silently translate reviews into another language.
- Do not modify original review text.
- Do not assume that a review's star rating is its actual sentiment label.
- Preserve the original source and available metadata.
- Avoid collecting unnecessary personal information.
- Respect website terms, platform policies, rate limits, and applicable privacy requirements.
- Clearly distinguish original collected data from external datasets.
- Record collection limitations and missing information.

### 10. Development Environment and Tools

Our development environment:

- Operating system: Ubuntu through WSL.
- Development agent: OpenCode.
- Main programming language: Python for NLP and data collection.
- Data formats: CSV and JSONL.
- NLP ecosystem: Hugging Face (`transformers`, `tokenizers`, `safetensors`) and PyTorch (CPU).
- Collection tools: `google-play-scraper`, BeautifulSoup/requests where documented.
- Demonstration/UI: Gradio 6.34.0 (local).
- Version control: Git.

Use Python virtual environments and keep project dependencies organized.

Do not install unnecessary libraries before establishing the actual implementation requirements.

### 11. Final Project Demonstration

All five instructor-expected artifacts are implemented locally:

1. **Data Pipeline Demo:** raw versus normalized/cleaned text in the pipeline reports and demo.
2. **Subword Tokenizer:** token splits on complex Amharic/Afaan Oromoo words in the TASK 009 report and Gradio demo.
3. **Training Logs:** TensorBoard events from TASK 011 MLM adaptation and TASK 012 ABSA fine-tuning.
4. **Evaluation:** quantitative metrics and confusion matrices in TASK 012/015 outputs.
5. **Live Application:** local Gradio 6.34.0 interface (`scripts/t015_gradio_app.py`).

Optional online deployment, native-speaker gold labels, and further model improvements remain future work.

### 12. Instructions for the AI Coding Agent

You are assisting us as a technical research and development agent.

Your responsibility is to help us implement the project correctly, not simply generate code.

Follow these rules:

1. Understand the project context before proposing implementation decisions.
2. Work incrementally, one stage at a time.
3. Research data sources before writing scraping scripts.
4. Verify that sources actually contain relevant Ethiopian customer reviews.
5. Prefer reliable and reproducible collection methods.
6. Explain important technical decisions briefly.
7. Do not invent datasets, sources, or collection results.
8. Do not claim a script works without actually testing it.
9. Keep raw data immutable.
10. Organize code, datasets, documentation, and dependencies clearly.
11. Avoid unnecessary complexity and unnecessary dependencies.
12. Ask for approval before performing major changes or starting a new project stage.
13. Keep implementation aligned with our instructor's requirements.
14. Document what was collected, how it was collected, and any limitations.

### 13. Current Working Focus

The initial research, collection, and implementation stages are complete. The current focus is final documentation, presentation preparation, and backup/archival.

Use `TASK.md` and `PROGRESS.md` as the source of truth for the active task. Historical requirements and source research remain in `docs/final_report.md` and `docs/research/` for reference. Do not restart completed stages or begin new modeling/data work without user approval.


### 14. Task Management and Development Workflow

We use a task-driven development workflow.

**TASK.md**
- Contains only the current task.
- Every task must have a clear objective, scope, and expected deliverables.
- Work only on the current task.
- Do not independently move to the next task.
- If the task is ambiguous, ask for clarification.

**PROGRESS.md**
- Maintain a record of completed tasks.
- Record important technical decisions.
- Record files created or modified.
- Record test results and known limitations.
- Identify the next recommended task.

**Execution Rules**
1. Read AGENTS.md, TASK.md, and relevant project documentation before starting.
2. Understand the task before making changes.
3. Implement only what the current task requires.
4. Test the implementation where applicable.
5. Update relevant documentation.
6. Update PROGRESS.md after completing the task.
7. Mark TASK.md as completed only when its acceptance criteria are satisfied.
8. Never fabricate test results or claim unverified work is complete.
9. Do not start another task without user approval.

The user is responsible for reviewing and approving completed tasks and defining the next task.



## Git Commit Workflow

- Work in small, meaningful, independently reviewable tasks.
- Whenever a meaningful task is completed, stop and report what was accomplished.
- Summarize the files created/modified and tests or validation performed.
- Ask the user for explicit confirmation before creating a Git commit.
- **Never commit automatically.**
- If the user approves, create a commit with a clear, descriptive message.
- If the user requests changes, make those changes before asking for commit approval again.
- Keep commits focused: one meaningful completed task per commit.
- Do not combine multiple unrelated tasks into one commit.

The goal is to maintain a clear Git history showing the project's progress over time for instructor review.