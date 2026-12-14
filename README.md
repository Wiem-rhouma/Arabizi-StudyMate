# 🎙️ Arabizi StudyMate

A study assistant for students who write (or speak) **Tunisian Arabizi**. It detects what the student needs and how they feel, retrieves relevant advice from a knowledge base, and answers with a **fully local** model. No external API is used.

> University prototype. Answers can contain errors, so double-check important advice.

## How it works

```
Audio ─► Whisper ─► Arabizi text ─┐
                                  ▼
Text ─────────────────────► Preprocessing
                                  ▼
                       NLU: intent + emotion
                                  ▼
                 RAG: ChromaDB (cosine distance)
                      │                     │
          study question            explicit Quran / dou3a request
                      ▼                     ▼
        mT5-small writes the advice    exact Arabic text read from the KB
                      ▼                     (no generation)
     opener (emotion × intent) + advice + closing action
```

| Stage | What it does |
|---|---|
| **Speech** | Whisper transcribes the voice, then the text is transliterated to Arabizi |
| **Intent** | `study_tips`, `study_planning`, `motivation`, `exam_stress`. TF-IDF (words + characters) with logistic regression |
| **Emotion** | `neutral`, `happy`, `sad`, `stressed` (classifier trained by a teammate) |
| **RAG** | 132 knowledge base documents (117 academic, 15 Quranic) embedded and searched in ChromaDB with cosine distance |
| **Generation** | Fine-tuned `google/mt5-small` generates the **advice only**. Code adds the opener and the closing action |
| **Quran mode** | Triggered only by an explicit request (`aya`, `dou3a`, `dhikr`…). The Arabic text is shown exactly as stored |

### Design choices worth knowing

- **The model writes the advice, code controls the tone.** In earlier versions mT5 also generated the opener. With only 471 training examples it ignored the `emotion` field and repeated the same opener. The opener and closing action now come from an emotion × intent table (`wrap_response`).
- **Quranic text is never generated.** A generative model must not rewrite a verse, so this mode bypasses mT5.
- **The generator is semi-extractive.** It rephrases and recombines text from the knowledge base, which fits a RAG design.

## Results

**Intent classifier** (grouped 5-fold cross-validation on 299 messages, split by `group_id`):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Baseline (word TF-IDF + logistic regression) | 0.853 | 0.851 |
| **v2 (word + character n-grams, balanced)** | **0.923** | **0.924** |

**Seq2Seq (advice-only mT5-small):** test loss `TODO`, word F1 `TODO` on 56 test examples.
Run `python -m src.generation.evaluate_seq2seq` and fill these in.

**Dataset:** 584 examples (train 471 / validation 57 / test 56), split by `group_id`, no leakage. There are only 105 unique targets, and 49 of the 56 test targets also appear in train, so loss and F1 are optimistic. The real test is new messages in the demo.

## Project structure

```
src/
  preprocessing/   text normalization for Arabizi
  embeddings/      TF-IDF vectorizer
  models/          intent and emotion training scripts
  rag/             vector store, retriever, Quran records lookup
  generation/      dataset builder, target builder, training, evaluation, generator
  application/     conversational pipeline (NLU → RAG → generation)
  speech/          Whisper + Streamlit demo (demo_app.py)
data/
  raw/             master_dataset.jsonl (299 labelled messages)
  knowledge_base/  academic and Quranic documents (.jsonl)
  seq2seq/         generated dataset and splits
models/            trained classifiers and the mT5 checkpoint
.streamlit/        UI theme
```

## Installation

Requirements: Python 3.13, a CUDA GPU recommended (training was done on an RTX 3050 6 GB).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install kernels==0.19.1
```

`kernels==0.19.1` is required by the installed `transformers` version. Without it, the model does not load.

## Setup and run

The repository does not contain the vector store or the mT5 checkpoint (too large). Rebuild or download them first.

```powershell
# 1. Build the vector store (ChromaDB)
python build_knowledge_base.py

# 2. Run the demo
streamlit run src/speech/demo_app.py
```

The mT5 checkpoint must be in `models/seq2seq/mt5-small`. Get it from the shared drive, or retrain it (see below).

## Reproduce the training

```powershell
# Intent classifier v2
python -m src.models.train_intent_model_v2

# Seq2Seq dataset (top 2 documents per message) and split by group_id
python -m src.generation.build_seq2seq_dataset --top-k 2
python -m src.generation.split_seq2seq_dataset

# Fine-tune mT5-small (about 10 minutes on an RTX 3050)
python -m src.generation.train_seq2seq --epochs 8 --max-input-length 320 --max-target-length 128

# Evaluate on the test split
python -m src.generation.evaluate_seq2seq
```

Training setup: `google/mt5-small`, bf16, Adafactor, gradient checkpointing, batch size 2 with gradient accumulation, best checkpoint kept by validation loss. Peak VRAM is about 3.2 GB.

Run the dataset build and the split **in this order and separately**. Training on a stale split gives a model trained on old targets.

## Try it

| Message | Expected behaviour |
|---|---|
| `nheb tips lel 9raya` | `study_tips`, advice from a study technique document |
| `ghdwa 3andi examen w khayfa` | `exam_stress`, a calming technique |
| `kifech nratteb awlawiyet el matieres mte3i?` | `study_planning`, neutral opener (`Chouf, …`) |
| `3tini aya tahdi2 9albi` | Quran mode: Arabic text shown exactly, with its reference when available |

## Limitations

- Small and synthetic training data (targets are template-built and marked `validated: false`). Openers and closing actions should be reviewed by a native Tunisian speaker.
- The embedding model handles Arabizi imperfectly, so the closest document is not always the most relevant one.

## Future work

More real, human-validated data, re-ranking or better Arabizi embeddings, and an evaluation with human raters.

## Authors

- Wiem Rhouma
- Loujein Mbarek
- Eya Sghaier
- Mohamed Yassine Rekik

*Prototype universitaire · Tunisian Arabizi NLP*
