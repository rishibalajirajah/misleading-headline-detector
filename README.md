# Misleading Headline Detector

Rishigaanesh Balajirajah (rb45) and Amartya Iyer (ani5)

## What it does

This Python app compares a headline with its article and predicts whether the headline is:

- **Supported:** the article backs up the headline.
- **Partially supported:** some of the headline is supported, but it adds or exaggerates something.
- **Potentially misleading:** the headline conflicts with the article or has little evidence to support it.

It also gives a short explanation and shows the article sentences it used from the text you provide.

## How it works

1. Split the article into sentences.
2. Find sentences with words similar to the headline using TF-IDF and cosine similarity. These help identify the closest matches.
3. Check for differences, such as changed numbers, opposite meanings, or stronger wording.
4. Use the saved model in `model.json` to predict a label, then show an explanation and matching sentences.

For example, if the article says a feature could cut costs but the headline says that it will, our detector will flag it because the headline is making a stronger claim than the article itself.

## How to run

Keep these files in the same folder:

- `main.py`
- `detector.py`
- `model.json`
- `index.html`
- `style.css`

Open a terminal in that folder and run:

```sh
python3 main.py --web
```

Open **http://127.0.0.1:8000** in your browser. Paste a headline and its article, then click **Analyze headline**.

## Terminal option

To use the app without a browser, run:

```sh
python3 main.py
```

Enter a headline, paste the article, and enter a blank line to get the result. Type `exit` at the headline prompt to quit.


## AI Usage
We used AI to help with the front-end interface and integration.
