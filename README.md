# Explainable Hybrid Phishing Detection System for Students

A Streamlit frontend application for your Final Year Project:
**An Explainable Hybrid Phishing Detection System Using Email Content and URL Features for Students**.

The app is designed for non-technical student users and combines:

- an **LSTM email phishing model** (primary model),
- a **Random Forest URL model** trained on PhiUSIIL engineered features,
- and **hybrid decision-level fusion** for final phishing risk prediction.

---

## 1) What this application does

The app allows a user to enter:

- Email **subject**
- Email **body**
- Optional **URL**

When the user clicks **Analyse Message**, the app:

1. Predicts phishing probability from email content using the saved LSTM model.
2. If URL is provided, extracts lightweight lexical URL features and predicts phishing probability using the saved Random Forest model.
3. Combines both probabilities using weighted hybrid fusion.
4. Displays:
   - final prediction (`Phishing` or `Legitimate`)
   - hybrid score
   - individual model probabilities
   - risk level (`Low`, `Medium`, `High`)
5. Generates student-friendly explanations in plain English.

---

## 2) Core project files used

The frontend uses these saved artifacts directly from the project root:

- `phishing_lstm_model.keras` (primary email model)
- `tokenizer.pkl` (for LSTM preprocessing)
- `url_random_forest_model.pkl` (URL model)
- `url_feature_columns.pkl` (required input column order for URL model)
- `tfidf_logistic_regression_model.pkl` (optional support panel only)
- `tfidf_vectorizer.pkl` (optional support panel only)

Main frontend code:

- `app.py`

Dependencies:

- `requirements.txt`

---

## 3) How the system works

### 3.1 Email pipeline (LSTM - primary)

The app follows the same preprocessing logic used in your notebook:

1. Lowercase text
2. Replace URLs with `url`
3. Replace numbers with `number`
4. Remove special characters
5. Tokenize using `tokenizer.pkl`
6. Pad to `max_len = 200`

Input to model is the combined text:

`subject + " " + body`

Output:

- `email_prob`: phishing probability from LSTM (`0 to 1`)

---

### 3.2 URL pipeline (Random Forest)

Important: your URL model was trained on PhiUSIIL engineered features (50 columns), not raw URL strings.

So the app uses a **lightweight lexical feature extraction layer** from raw URL text and fills unavailable webpage-derived features with neutral defaults (`0`), which is suitable for demo/deployment approximation.

Examples of lexical features extracted in app:

- `URLLength`
- `DomainLength`
- `IsDomainIP`
- `NoOfSubDomain`
- `HasObfuscation`
- `NoOfObfuscatedChar`
- `ObfuscationRatio`
- `NoOfLettersInURL`
- `LetterRatioInURL`
- `NoOfDegitsInURL`
- `DegitRatioInURL`
- `NoOfEqualsInURL`
- `NoOfQMarkInURL`
- `NoOfAmpersandInURL`
- `NoOfOtherSpecialCharsInURL`
- `SpacialCharRatioInURL`
- `IsHTTPS`
- `TLDLength`

Then features are reordered to exactly match `url_feature_columns.pkl`.

### URL label mapping handling

Your URL model was trained as:

- `0 = phishing`
- `1 = legitimate`

Therefore the app computes:

- `url_prob = P(class = 0)` (phishing probability)

---

### 3.3 Hybrid decision-level fusion

If URL is available:

`hybrid_score = (email_weight * email_prob) + (url_weight * url_prob)`

Default sliders:

- `email_weight = 0.7`
- `url_weight = 0.3`
- `threshold = 0.5`

Decision:

- if `hybrid_score >= threshold` -> **Phishing**
- else -> **Legitimate**

If no valid URL is provided:

- URL analysis is skipped
- final score falls back to email probability only
- UI clearly indicates URL analysis was skipped

---

## 4) Explainability design

The app includes a rule-based explanation engine for student-friendly output.

### Email explanation cues

- urgency language
- account suspension wording
- login/verification wording
- password/credential request wording
- payment/financial wording
- scholarship/internship scam-style wording

### URL explanation cues

- very long URL
- many subdomains
- many special symbols
- digit-heavy URL
- IP-based domain
- missing HTTPS
- suspicious words (`login`, `verify`, `secure`, `update`, `account`, `payment`, `confirm`, `bank`, `reset`)

### Hybrid explanation

The app explains whether:

- both email and URL signals agree
- URL increased or reduced risk
- only email analysis was available

---

## 5) User interface sections

The Streamlit frontend contains:

1. **Header**
   - Title and subtitle
2. **Sidebar**
   - Project summary
   - model info
   - weight/threshold controls
   - advanced details toggle
   - demo case controls
3. **Main input area**
   - subject, body, optional URL
4. **Prediction button**
   - `Analyse Message`
5. **Output area**
   - final decision, hybrid score, model probabilities, risk badge
6. **Explainability section**
   - plain English reasons
7. **Advanced section (optional)**
   - raw probabilities, formula, reasons, lexical indicators
8. **Footer**
   - academic demo note and decision-support warning

---

## 6) Built-in demo cases

The app includes 3 ready demo cases:

- suspicious university account suspension message
- scholarship scam style message
- legitimate timetable reminder

Use sidebar -> **Run sample demo cases** -> choose case -> **Load selected demo into inputs**.

---

## 7) Installation and run

From project root:

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 8) How to test quickly

1. Run app and confirm it loads with no missing file errors.
2. Try empty input and verify validation message appears.
3. Test with email only (no URL) and confirm URL skip message.
4. Test with suspicious URL and check risk increases.
5. Toggle advanced details and verify:
   - raw probabilities
   - weighted formula
   - lexical indicators
6. Load all 3 demo cases and verify output behavior is reasonable.

---

## 9) Notes and limitations

- URL features are lexical approximations from URL string only.
- Features requiring webpage crawling/HTML content are set to neutral defaults.
- This is intentional for lightweight deployment and demonstration.
- The system is **decision-support**, not a replacement for institutional cybersecurity controls.

---

## 10) Requirements

See `requirements.txt`:

- streamlit
- tensorflow
- numpy
- pandas
- scikit-learn
- joblib

