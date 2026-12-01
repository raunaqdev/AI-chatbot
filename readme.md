# Supermexx Battery Assistant: A Bilingual Sales Chatbot

A Flask chatbot for **Supermexx**, a lithium-ion battery company. It answers product, safety, shipping and warranty questions, recommends a battery chemistry, runs a shopping cart and checkout, and works in **English or French** with **voice input and spoken replies**.

![Training phrases per intent group](assets/intent_groups.svg)

## At a glance

- **37 intents** trained on **279 example phrases** (`intents.py`), from greetings and order tracking to compliance and warranty claims.
- **Intent classification** uses TF-IDF features and a multinomial naive Bayes classifier (scikit-learn).
- **Guided recommendation:** four questions (application, budget, size limits, lifecycle) are matched against a battery knowledge base (`battery_data.py`) covering lithium-ion, lithium polymer, NiMH and lead-acid.
- **Commerce flow:** a catalog, add and remove items, a session-based cart and an eight-step checkout (name, email, phone and address).
- **Bilingual:** French messages are translated to English for classification, and replies are translated back (deep-translator).
- **Voice:** browser speech recognition for input (`speech.js`) and gTTS audio for every reply.

## How a message is handled

```
User message (EN or FR, typed or spoken)
   │
   ├─ FR? → translate to English
   ▼
TF-IDF vectorizer → naive Bayes → intent (e.g. add_to_cart, shipping_inquiry)
   │
   ├─ intent has a handler → cart / checkout / catalog / product info
   └─ otherwise           → one of the intent's stored responses
   ▼
Translate back to FR if needed → gTTS audio → JSON response to the chat UI
```

The recommendation flow is started from the chat UI (`recommendation.js`). It asks its four questions in turn before calling `get_battery_recommendation()`.

## Intent coverage

| Group | Intents | Training phrases | Examples |
|---|---:|---:|---|
| Shopping and cart | 10 | 78 | `add_to_cart`, `view_cart`, `checkout` |
| Business and after-sales | 9 | 66 | `warranty_claims`, `compliance_info`, `partner_inquiry` |
| Products and technical help | 8 | 55 | `battery_selection`, `troubleshooting`, `safety_protocols` |
| Small talk and moderation | 5 | 41 | `greeting`, `thanks`, `abuse` |
| Orders, pricing and shipping | 6 | 39 | `order_tracking`, `quote_request`, `bulk_orders` |

## How the project evolved

| Notebook | What it tried |
|---|---|
| `AI-chatbot.ipynb` | First intent classifier: Keras embedding model on a small intents file |
| `bot.ipynb` | LSTM intent model, with Microsoft DialoGPT generating replies when no intent matched |
| `Chatbot_Intents_Visualization.ipynb` | Intent data as a table, plus an experiment fine-tuning GPT-2 on 92 pattern–response pairs |
| `langchainbot.ipynb` | A first test of LangChain with an OpenAI chat model |

The final app (`app.py`) uses the lighter TF-IDF and naive Bayes classifier with scripted, domain-specific answers. They are fast, predictable and easy to translate. A GPT-2 model is loaded at start-up, but the current replies come from the intent responses.

## Project files

```
├── app.py                 # Flask app: BatteryChatbot class, routes /, /get_response, /clear_cart
├── intents.py             # 37 intents: patterns and responses
├── battery_data.py        # battery chemistries, products, prices and recommendation logic
├── index.html             # chat UI (Flask template)
├── chat.js, speech.js, recommendation.js   # front-end logic, voice input, recommendation flow
├── *.ipynb                # experiments (see table above)
├── chat_model.keras, tokenizer.pickle, label_encoder.pickle   # saved notebook models
├── requirements.txt
└── assets/                # chart used in this README
```

## How to run

```bash
git clone https://github.com/raunaqdev/AI-chatbot.git
cd AI-chatbot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt deep-translator
```

`app.py` uses Flask's standard layout, so arrange the front-end files first:

```bash
mkdir -p templates static/js static/audio
cp index.html templates/
cp chat.js speech.js recommendation.js static/js/
cp img.png static/
python app.py
```

Open http://127.0.0.1:5000. Voice input needs a Chromium-based browser. Translation and text-to-speech need an internet connection.

## Tools

Python, Flask, scikit-learn (TF-IDF, naive Bayes), NLTK, Hugging Face Transformers, TensorFlow/Keras, deep-translator, gTTS, JavaScript (Web Speech API)

## Contact

**Raunaq (Ronny) Singh Dev**: [LinkedIn](https://www.linkedin.com/in/ronnysinghdev) · [GitHub](https://github.com/raunaqdev) · [Portfolio](https://raunaqdev.github.io) · raunaq.dev19@gmail.com
