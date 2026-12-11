import json
import math
import re
from collections import Counter
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
LABELS = ["supported", "partially supported", "potentially misleading"]
FEATURES = [
    "similarity", "coverage", "no_match", "number_gap", "negation_gap",
    "opposite", "certainty", "scope", "hype", "added_claim"
]
STOP_WORDS = set(
    "a an the is are was were be been being by of in on at during to from with for "
    "as and or its their it has have had does do did will would could might may not no".split()
)
DIGITS = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(),
    map(str, range(21))
))
ALIASES = {
    "increased": "increase", "increases": "increase", "raised": "raise",
    "reduced": "reduce", "decreases": "decrease", "decreased": "decrease",
    "lowered": "lower", "shortened": "shorten", "approved": "approve",
    "rejected": "reject", "canceled": "cancel", "cancelled": "cancel",
    "opened": "open", "reopened": "reopen", "extended": "extend", "sold": "sell",
    "added": "add", "reached": "reach", "confirms": "confirm", "confirmed": "confirm",
    "defeated": "defeat", "identified": "identify", "tested": "test", "awarded": "award"
}
HEDGE = re.compile(r"\b(could|may|might|possibly|suggests?|preliminary|projected|estimated|whether)\b", re.I)
BROAD = re.compile(r"\b(all|every|everyone|everywhere|always|entire|guaranteed)\b", re.I)
INFLATED = re.compile(r"\b(breakthrough|revolutionary|historic|miracle|shocking|unprecedented)\b", re.I)
NARROW = re.compile(r"\b(some|several|only|pilot|limited|one test|select(?:ed)?)\b", re.I)
NEGATION = re.compile(r"\b(not|no|never|failed to|denied|denies|without)\b", re.I)
OPPOSITES = [
    ({"increase", "raise", "rise", "grow"}, {"reduce", "lower", "decrease", "cut", "fall"}),
    ({"approve", "accept"}, {"reject", "refuse"})
]
QUANTITY = re.compile(
    r"(?:[$€£]\s*)?\b\d+(?:\.\d+)?"
    r"(?:\s*%|\s+(?:million|billion|thousand|hours?|days?|minutes?|years?|kilometers?|miles?))?"
)
QUANTITY_STOP_WORDS = set(
    "cost price sale sell get off down back now available buy purchase offer pay "
    "only just this that your our they you we at".split()
)


def load_model(path=None):
    with open(path or BASE_DIR / "model.json", encoding="utf-8") as f:
        model = json.load(f)
    if model["labels"] != LABELS or model["features"] != FEATURES:
        raise ValueError("Model features do not match the detector. Run python3 train.py.")
    if len(model["weights"]) != len(LABELS) or any(
        len(row) != len(FEATURES) + 1 for row in model["weights"]
    ):
        raise ValueError("Invalid model weights. Run python3 train.py.")
    return model


def normalize(text):
    text = text.lower().replace("’", "'")
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"\b(?:per cent|percent)\b", "%", text)
    text = re.sub(r"\b[a-z]+\b", lambda m: DIGITS.get(m[0], m[0]), text)

    def trim_decimal(match):
        fraction = match[2].rstrip("0")
        return match[1] + ("." + fraction if fraction else "")

    return re.sub(r"\b(\d+)\.(\d+)\b", trim_decimal, text)


def terms(text):
    words = re.findall(r"[^\W\d_]+|\d+(?:\.\d+)?|%", normalize(text))
    tokens = []
    for word in words:
        if word in STOP_WORDS:
            continue
        if word in ALIASES:
            word = ALIASES[word]
        elif len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        tokens.append(word)
    return tokens


def sentences(article):
    result = []
    for line in article.splitlines():
        start = 0
        for match in re.finditer(r'''[.!?]+["'”’\)\]]*(?=\s|$)''', line):
            prefix = line[start:match.start()]
            last_word = re.search(r"[\w.]+$", prefix)
            abbreviation = last_word[0].lower() if last_word else ""
            if match[0] == "." and match.end() < len(line):
                if abbreviation in {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "e.g", "i.e"}:
                    continue
                if re.fullmatch(r"(?:[A-Za-z]\.)*[A-Za-z]", abbreviation):
                    continue
            sentence = line[start:match.end()].strip()
            if sentence:
                result.append(sentence)
            start = match.end()
        remaining = line[start:].strip()
        if remaining:
            result.append(remaining)
    return result


def rank_sentences(headline, article):
    lines = sentences(article)
    query = Counter(terms(headline))
    docs = [Counter(terms(line)) for line in lines]
    frequency = Counter()
    for doc in docs:
        frequency.update(doc.keys())

    def vector(doc):
        weights = {}
        for word, count in doc.items():
            idf = 1 + math.log((1 + len(lines)) / (1 + frequency[word]))
            weights[word] = (1 + math.log(count)) * idf
        return weights

    def norm(weights):
        return math.sqrt(sum(value * value for value in weights.values()))

    query_vector = vector(query)
    query_norm = norm(query_vector)
    results = []
    for i, doc in enumerate(docs):
        weights = vector(doc)
        dot = sum(weight * query_vector.get(word, 0) for word, weight in weights.items())
        similarity = dot / (query_norm * norm(weights) or 1)
        results.append({"sentence": i + 1, "text": lines[i], "similarity": similarity})
    return sorted(results, key=lambda row: (-row["similarity"], row["sentence"]))


def retrieve(headline, article):
    return rank_sentences(headline, article)[:3]


def quantity_contexts(text):
    contexts = []
    for clause in re.split(r"\n|;|\b(?:and|but|while|whereas)\b", normalize(text)):
        matches = list(QUANTITY.finditer(clause))
        for i, match in enumerate(matches):
            previous = [m for m in matches[:i] if re.search(r"[$€£%a-z]", m[0])]
            following = [m for m in matches[i + 1:] if re.search(r"[$€£%a-z]", m[0])]
            before = clause[previous[-1].end() if previous else 0:match.start()]
            after = clause[match.end():following[0].start() if following else len(clause)]
            context = [word for word in terms(before + " " + after) if word not in QUANTITY_STOP_WORDS]
            discount = bool(re.match(r"[$€£]", match[0]) and (
                re.search(r"\b(?:save|saving|savings of|discount of|discount by|reduced by)\s*$", before)
                or re.match(r"\s*(?:off|discount)\b", after)
            ))
            contexts.append({
                "value": re.sub(r"\s+", "", match[0]).removesuffix("s"),
                "discount": discount,
                "words": {word for word in context if any(char.isalpha() for char in word)},
                "identifiers": [word for word in context if word[0].isdigit()]
            })
    return contexts


def supports_quantity(query, candidate):
    if query["value"] != candidate["value"] or query["discount"] != candidate["discount"]:
        return False
    shared = len(query["words"] & candidate["words"])
    return (
        shared >= min(2, len(query["words"])) and len(query["words"]) > 0
        and all(value in candidate["identifiers"] for value in query["identifiers"])
    )


def coverage(words, vocabulary):
    distinct = set(words)
    return len(distinct & vocabulary) / (len(distinct) or 1)


def has_opposite_terms(headline_words, sentence_words):
    for first, second in OPPOSITES:
        forward = first.intersection(headline_words) and second.intersection(sentence_words)
        reverse = second.intersection(headline_words) and first.intersection(sentence_words)
        if forward or reverse:
            return True
    return False


def inspect(headline, article):
    if not headline or not headline.strip() or not article or not article.strip():
        raise ValueError("Enter both a headline and an article.")
    headline_words = terms(headline)
    if not headline_words:
        raise ValueError("Enter a headline with at least one content word or number.")
    ranked = rank_sentences(headline, article)
    evidence = ranked[:3]
    best = evidence[0]
    anchor = best["text"]
    close = [row for row in evidence if row["similarity"] > 0 and row["similarity"] >= best["similarity"] * 0.55]
    vocabulary = {word for row in close for word in terms(row["text"])}
    quantity_rows = [(row, quantity_contexts(row["text"])) for row in ranked]
    missing = []
    for query in quantity_contexts(headline):
        support = None
        for row, contexts in quantity_rows:
            if row["similarity"] > 0 and any(supports_quantity(query, candidate) for candidate in contexts):
                support = row
                break
        if support is None:
            missing.append(query["value"])
        elif support not in evidence:
            evidence.append(support)

    second_claim = " ".join(re.split(r"\band\b", headline, flags=re.I)[1:])
    result = {
        "similarity": best["similarity"],
        "coverage": coverage(headline_words, vocabulary),
        "no_match": best["similarity"] < 0.14,
        "number_gap": bool(missing),
        "negation_gap": bool(NEGATION.search(normalize(headline))) != bool(NEGATION.search(normalize(anchor))),
        "opposite": has_opposite_terms(headline_words, terms(anchor)),
        "certainty": bool(HEDGE.search(anchor) and not HEDGE.search(headline)),
        "scope": bool(BROAD.search(headline) and NARROW.search(anchor) and not BROAD.search(anchor)),
        "hype": bool(INFLATED.search(headline) and not INFLATED.search(anchor)),
        "added_claim": bool(second_claim and coverage(terms(second_claim), vocabulary) < 0.5)
    }
    return {"evidence": evidence, "result": result, "missing": missing}


def classify(headline, article, model=None):
    if model is None:
        model = load_model()
    inspection = inspect(headline, article)
    evidence = inspection["evidence"]
    result = inspection["result"]
    scores = []
    for weights in model["weights"]:
        score = weights[len(FEATURES)]
        for i, name in enumerate(FEATURES):
            score += weights[i] * result[name]
        scores.append(score)
    winner = scores.index(max(scores))

    reasons = []
    if result["no_match"]:
        reasons.append("Even the closest sentence shares little wording with the headline.")
    else:
        if result["number_gap"]:
            missing = ", ".join(inspection["missing"])
            reasons.append(f"Could not match the headline’s quantity ({missing}) to the same context in the article. This may be missing support rather than a contradiction.")
        if result["negation_gap"]:
            reasons.append("The headline and closest sentence differ on whether something happened. Check the wording around the negation.")
        if result["opposite"]:
            reasons.append("The headline and closest sentence use terms pointing in opposite directions.")
        if result["certainty"]:
            qualifier = HEDGE.search(evidence[0]["text"])[0]
            reasons.append(f"The article uses “{qualifier}.” The headline drops that qualification.")
        if result["scope"]:
            reasons.append("The headline extends the claim beyond the group or setting described in the article.")
        if result["hype"]:
            reasons.append("The headline adds stronger descriptive language than the closest sentence uses.")
        if result["added_claim"]:
            reasons.append("The phrase after “and” adds a claim with little matching evidence.")
    if not reasons:
        if winner == 0:
            reasons.append("The retrieved wording matches the main terms in the headline, and the model found no clear conflicting detail.")
        else:
            reasons.append("Only some of the headline’s wording appears in the retrieved evidence. Check the quoted sentences for the rest of the claim.")
    matches = [row for row in evidence if row["similarity"] > 0]
    return {"label": LABELS[winner], "explanation": " ".join(reasons), "evidence": matches or evidence[:1]}
