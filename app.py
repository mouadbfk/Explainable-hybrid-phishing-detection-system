import ipaddress
import pickle
import re
from pathlib import Path
from urllib.parse import unquote, urlparse

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# -----------------------------
# Project constants
# -----------------------------
MAX_LEN = 200
APP_TITLE = "Explainable Hybrid Phishing Detection System for Students"
APP_SUBTITLE = "Analyse suspicious emails and URLs using AI-based phishing detection"

MODEL_PATHS = {
    "lstm_model": Path("phishing_lstm_model.keras"),
    "tokenizer": Path("tokenizer.pkl"),
    "url_model": Path("url_random_forest_model.pkl"),
    "url_feature_columns": Path("url_feature_columns.pkl"),
    "tfidf_model": Path("tfidf_logistic_regression_model.pkl"),
    "tfidf_vectorizer": Path("tfidf_vectorizer.pkl"),
}

DEMO_CASES = {
    "Suspicious account suspension": {
        "subject": "Urgent: Your University Account Will Be Suspended Today",
        "body": (
            "Dear Student,\n\n"
            "Your university account has been flagged for unusual activity. "
            "You must verify your login immediately or your account will be suspended in 2 hours. "
            "Click the secure verification link below and confirm your username and password.\n\n"
            "IT Security Team"
        ),
        "url": "http://uni-security-check-login.com/verify/account?session=983721",
    },
    "Scholarship scam": {
        "subject": "Congratulations! Claim Your International Scholarship Grant",
        "body": (
            "Hello,\n\n"
            "You have been selected for a scholarship payout of $3,500. "
            "To release payment, submit your bank card details and student credentials now. "
            "Limited time offer, respond urgently.\n\n"
            "Scholarship Board"
        ),
        "url": "https://fast-award-payment.net/student/confirm?bank=required",
    },
    "Legitimate timetable reminder": {
        "subject": "Teaching timetable updated for COMP1730",
        "body": (
            "Hi Student,\n\n"
            "This is a routine reminder that your timetable for next week has been updated "
            "on the official university portal. Please review your lecture room details.\n\n"
            "Department Office"
        ),
        "url": "https://campus-example.ac.uk/students/timetable",
    },
}


def clean_text(text: str) -> str:
    """Training-aligned email text cleaning pipeline."""
    text = (text or "").lower()
    text = re.sub(r"http\S+", " url ", text)
    text = re.sub(r"\d+", " number ", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text.strip()


@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load trained models and preprocessing objects with error checking."""
    required = [
        MODEL_PATHS["lstm_model"],
        MODEL_PATHS["tokenizer"],
        MODEL_PATHS["url_model"],
        MODEL_PATHS["url_feature_columns"],
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required model files:\n- " + "\n- ".join(missing)
        )

    lstm_model = load_model(MODEL_PATHS["lstm_model"])
    with open(MODEL_PATHS["tokenizer"], "rb") as f:
        tokenizer = pickle.load(f)
    url_model = joblib.load(MODEL_PATHS["url_model"])
    url_feature_columns = joblib.load(MODEL_PATHS["url_feature_columns"])

    tfidf_model = None
    tfidf_vectorizer = None
    if MODEL_PATHS["tfidf_model"].exists() and MODEL_PATHS["tfidf_vectorizer"].exists():
        tfidf_model = joblib.load(MODEL_PATHS["tfidf_model"])
        tfidf_vectorizer = joblib.load(MODEL_PATHS["tfidf_vectorizer"])

    return {
        "lstm_model": lstm_model,
        "tokenizer": tokenizer,
        "url_model": url_model,
        "url_feature_columns": url_feature_columns,
        "tfidf_model": tfidf_model,
        "tfidf_vectorizer": tfidf_vectorizer,
    }


def preprocess_email_text(subject: str, body: str, tokenizer) -> np.ndarray:
    combined_text = f"{subject or ''} {body or ''}".strip()
    cleaned_text = clean_text(combined_text)
    sequence = tokenizer.texts_to_sequences([cleaned_text])
    padded = pad_sequences(sequence, maxlen=MAX_LEN)
    return padded


def predict_email_phishing_probability(subject: str, body: str, artifacts) -> float:
    email_input = preprocess_email_text(subject, body, artifacts["tokenizer"])
    prob = artifacts["lstm_model"].predict(email_input, verbose=0)[0][0]
    return float(prob)


def _safe_domain(parsed) -> str:
    return parsed.netloc.split("@")[-1].split(":")[0].strip().lower()


def _count_subdomains(domain: str) -> int:
    if not domain:
        return 0
    parts = [p for p in domain.split(".") if p]
    return max(len(parts) - 2, 0)


def _is_domain_ip(domain: str) -> int:
    try:
        ipaddress.ip_address(domain)
        return 1
    except ValueError:
        return 0


def extract_url_features(raw_url: str, feature_columns: list[str]) -> tuple[dict, dict]:
    """
    Build a full PhiUSIIL-style feature dictionary using URL lexical approximations.
    Features requiring webpage/HTML crawling are set to neutral defaults (0).
    """
    if not raw_url or not raw_url.strip():
        raise ValueError("URL input is empty.")

    url = raw_url.strip()
    parsed = urlparse(url if "://" in url else f"http://{url}")
    domain = _safe_domain(parsed)
    if not domain:
        raise ValueError("Invalid URL format. Please enter a valid URL.")

    decoded_url = unquote(url)
    url_length = len(url)
    domain_length = len(domain)
    is_https = int(parsed.scheme.lower() == "https")
    is_ip = _is_domain_ip(domain)
    subdomains = _count_subdomains(domain)

    letters = sum(ch.isalpha() for ch in url)
    digits = sum(ch.isdigit() for ch in url)
    equals = url.count("=")
    qmarks = url.count("?")
    ampersands = url.count("&")
    dots = url.count(".")
    obfuscated_chars = sum(ch in "%@" for ch in decoded_url) + url.count("%")
    has_obfuscation = int(obfuscated_chars > 0 or "//" in parsed.path or ".." in url)
    special_chars = sum(not ch.isalnum() for ch in url)

    safe_length = max(url_length, 1)
    tld = domain.split(".")[-1] if "." in domain else ""
    tld_length = len(tld)

    # Neutral defaults for features that require page content or external metadata.
    features = {col: 0.0 for col in feature_columns}
    lexical_updates = {
        "URLLength": float(url_length),
        "DomainLength": float(domain_length),
        "IsDomainIP": float(is_ip),
        "TLDLength": float(tld_length),
        "NoOfSubDomain": float(subdomains),
        "HasObfuscation": float(has_obfuscation),
        "NoOfObfuscatedChar": float(obfuscated_chars),
        "ObfuscationRatio": float(obfuscated_chars / safe_length),
        "NoOfLettersInURL": float(letters),
        "LetterRatioInURL": float(letters / safe_length),
        "NoOfDegitsInURL": float(digits),
        "DegitRatioInURL": float(digits / safe_length),
        "NoOfEqualsInURL": float(equals),
        "NoOfQMarkInURL": float(qmarks),
        "NoOfAmpersandInURL": float(ampersands),
        "NoOfOtherSpecialCharsInURL": float(max(special_chars - dots - qmarks - ampersands - equals, 0)),
        "SpacialCharRatioInURL": float(special_chars / safe_length),
        "IsHTTPS": float(is_https),
    }
    for k, v in lexical_updates.items():
        if k in features:
            features[k] = v

    # Lightweight keyword indicators aligned to existing feature names.
    keyword_map = {
        "Bank": ("bank", "banking"),
        "Pay": ("pay", "payment", "invoice", "billing"),
        "Crypto": ("crypto", "bitcoin", "wallet"),
        "HasPasswordField": ("password", "passcode"),
        "HasSubmitButton": ("submit",),
    }
    lowered_url = decoded_url.lower()
    for feature_name, keywords in keyword_map.items():
        if feature_name in features:
            features[feature_name] = float(any(keyword in lowered_url for keyword in keywords))

    # Extra diagnostics used for explainability (not passed to model directly).
    lexical_info = {
        "parsed_url": parsed.geturl(),
        "domain": domain,
        "tld": tld,
        "dots": dots,
        "url_length": url_length,
        "digits": digits,
        "digit_ratio": digits / safe_length,
        "subdomains": subdomains,
        "is_https": bool(is_https),
        "is_ip": bool(is_ip),
        "special_ratio": special_chars / safe_length,
    }
    return features, lexical_info


def predict_url_phishing_probability(url_text: str, artifacts):
    features, lexical_info = extract_url_features(url_text, artifacts["url_feature_columns"])
    feature_df = pd.DataFrame([features], columns=artifacts["url_feature_columns"]).fillna(0)

    probs = artifacts["url_model"].predict_proba(feature_df)[0]
    classes = list(artifacts["url_model"].classes_)
    phishing_index = classes.index(0) if 0 in classes else 0
    phishing_prob = float(probs[phishing_index])  # URL model: class 0 = phishing
    return phishing_prob, features, lexical_info


def assign_risk_level(score: float) -> str:
    if score < 0.35:
        return "Low"
    if score < 0.70:
        return "Medium"
    return "High"


def generate_email_cues(text: str) -> list[str]:
    cues = []
    cue_patterns = {
        "Urgency language detected (e.g., immediate action or deadline pressure).": r"\b(urgent|immediately|within\s+\d+\s*hours?|act now|final warning|deadline)\b",
        "Possible account suspension/threat wording found.": r"\b(suspend|disabled|locked|deactivate|terminate)\b",
        "Login or verification request detected.": r"\b(login|verify|verification|confirm account|validate)\b",
        "Password reset or credential request language found.": r"\b(password|credentials|passcode|pin)\b",
        "Payment or financial request language found.": r"\b(payment|bank|transfer|invoice|card details|fees)\b",
        "Scholarship/internship reward-style wording found.": r"\b(scholarship|internship|grant|selected|winner|congratulations)\b",
    }
    lowered = text.lower()
    for message, pattern in cue_patterns.items():
        if re.search(pattern, lowered):
            cues.append(message)
    return cues


def generate_url_cues(url: str, lexical_info: dict) -> list[str]:
    cues = []
    suspicious_keywords = [
        "login", "verify", "secure", "update", "account",
        "payment", "confirm", "bank", "reset",
    ]
    lower_url = (url or "").lower()

    if lexical_info["url_length"] > 75:
        cues.append("The URL is unusually long, which can hide suspicious parts.")
    if lexical_info["subdomains"] >= 2:
        cues.append("The URL has many subdomains, which can be used to imitate trusted sites.")
    if lexical_info["special_ratio"] > 0.25:
        cues.append("The URL contains many special symbols, which can indicate manipulation.")
    if lexical_info["digit_ratio"] > 0.20:
        cues.append("The URL is digit-heavy, a common pattern in suspicious links.")
    if lexical_info["is_ip"]:
        cues.append("The domain is an IP address instead of a normal website name.")
    if not lexical_info["is_https"]:
        cues.append("The URL does not use HTTPS, so connection security may be weaker.")
    if any(keyword in lower_url for keyword in suspicious_keywords):
        cues.append("The URL contains high-risk words such as login/verify/payment/account.")

    return cues


def hybrid_predict(
    email_prob: float,
    url_prob: float | None,
    email_weight: float,
    url_weight: float,
    threshold: float,
) -> dict:
    if url_prob is None:
        score = email_prob
        formula = "No URL provided -> hybrid score = email probability"
    else:
        score = (email_weight * email_prob) + (url_weight * url_prob)
        formula = (
            f"hybrid_score = ({email_weight:.2f} x {email_prob:.4f}) + "
            f"({url_weight:.2f} x {url_prob:.4f}) = {score:.4f}"
        )

    prediction = "Phishing" if score >= threshold else "Legitimate"
    return {
        "hybrid_score": float(score),
        "final_prediction": prediction,
        "formula": formula,
    }


def render_header():
    st.title(APP_TITLE)
    st.subheader(APP_SUBTITLE)


def render_sidebar(artifacts):
    st.sidebar.header("Project Controls")
    st.sidebar.info(
        "This student-facing interface combines an LSTM email detector and a "
        "Random Forest URL detector using decision-level fusion."
    )

    st.sidebar.markdown("### Model Information")
    st.sidebar.write("- **Primary email model:** LSTM (`phishing_lstm_model.keras`)")
    st.sidebar.write("- **URL model:** Random Forest (`url_random_forest_model.pkl`)")
    if artifacts["tfidf_model"] is not None:
        st.sidebar.write("- **Optional support model:** TF-IDF + Logistic Regression")
    else:
        st.sidebar.write("- **Optional support model:** Not available in this folder")

    st.sidebar.markdown("### Hybrid Weighting")
    email_weight = st.sidebar.slider("email_weight", 0.0, 1.0, 0.7, 0.05)
    url_weight = st.sidebar.slider("url_weight", 0.0, 1.0, 0.3, 0.05)
    threshold = st.sidebar.slider("Decision threshold", 0.1, 0.9, 0.5, 0.05)

    show_advanced = st.sidebar.checkbox("Show advanced details", value=False)
    run_demo = st.sidebar.checkbox("Run sample demo cases", value=False)

    selected_demo = None
    if run_demo:
        selected_demo = st.sidebar.selectbox("Choose a demo case", list(DEMO_CASES.keys()))
        if st.sidebar.button("Load selected demo into inputs"):
            st.session_state["email_subject"] = DEMO_CASES[selected_demo]["subject"]
            st.session_state["email_body"] = DEMO_CASES[selected_demo]["body"]
            st.session_state["url_text"] = DEMO_CASES[selected_demo]["url"]
            st.sidebar.success("Demo case loaded.")

    return email_weight, url_weight, threshold, show_advanced, run_demo, selected_demo


def render_footer():
    st.markdown("---")
    st.caption("Project: Explainable Hybrid Phishing Detection System for Students")
    st.caption("Developed for academic demonstration purposes.")
    st.warning(
        "This tool provides decision-support only. It is not a substitute for "
        "institutional cybersecurity controls and professional incident response."
    )


def main():
    st.set_page_config(
        page_title="Hybrid Phishing Detector",
        page_icon="🛡️",
        layout="wide",
    )
    render_header()

    try:
        artifacts = load_artifacts()
    except Exception as exc:
        st.error(f"Unable to load model artifacts: {exc}")
        st.stop()

    email_weight, url_weight, threshold, show_advanced, run_demo, selected_demo = render_sidebar(artifacts)

    # Session state defaults for a smoother user experience.
    st.session_state.setdefault("email_subject", "")
    st.session_state.setdefault("email_body", "")
    st.session_state.setdefault("url_text", "")

    st.markdown("### Enter Message Details")
    col1, col2 = st.columns([2, 1])
    with col1:
        subject = st.text_area(
            "Email Subject",
            key="email_subject",
            placeholder="Example: Urgent notice about your student account",
            height=80,
        )
        body = st.text_area(
            "Email Body",
            key="email_body",
            placeholder="Paste the email body content here...",
            height=220,
        )
    with col2:
        url_text = st.text_input(
            "URL (optional)",
            key="url_text",
            placeholder="https://example.com/login",
        )
        st.info(
            "If no URL is provided, the final decision falls back to the email model only."
        )

    analyse_clicked = st.button("Analyse Message", type="primary", use_container_width=True)

    if analyse_clicked:
        if not (subject or "").strip() and not (body or "").strip():
            st.error("Please enter at least an email subject or body before analysis.")
            st.stop()

        combined_email_text = f"{subject} {body}".strip()
        email_prob = predict_email_phishing_probability(subject, body, artifacts)

        url_prob = None
        url_features = None
        lexical_info = {}
        url_cues = []
        if (url_text or "").strip():
            try:
                url_prob, url_features, lexical_info = predict_url_phishing_probability(url_text, artifacts)
                url_cues = generate_url_cues(url_text, lexical_info)
            except Exception as exc:
                st.warning(
                    f"URL analysis was skipped due to invalid or unsupported URL format: {exc}"
                )
                url_prob = None
        else:
            st.info("URL analysis skipped: no URL provided.")

        result = hybrid_predict(email_prob, url_prob, email_weight, url_weight, threshold)
        risk_level = assign_risk_level(result["hybrid_score"])
        email_cues = generate_email_cues(combined_email_text)

        # -----------------------------
        # Main output block
        # -----------------------------
        st.markdown("## Detection Result")
        if result["final_prediction"] == "Phishing":
            st.error(f"Final Prediction: {result['final_prediction']}")
        else:
            st.success(f"Final Prediction: {result['final_prediction']}")

        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        with kpi1:
            st.metric("Hybrid Score", f"{result['hybrid_score']:.4f}")
        with kpi2:
            st.metric("Email Phishing Probability", f"{email_prob:.4f}")
        with kpi3:
            st.metric(
                "URL Phishing Probability",
                f"{url_prob:.4f}" if url_prob is not None else "Skipped",
            )
        with kpi4:
            st.metric("Risk Level", risk_level)

        st.progress(min(max(result["hybrid_score"], 0.0), 1.0))
        if risk_level == "High":
            st.warning("Risk badge: HIGH")
        elif risk_level == "Medium":
            st.info("Risk badge: MEDIUM")
        else:
            st.success("Risk badge: LOW")

        # -----------------------------
        # Student-friendly explanation
        # -----------------------------
        st.markdown("## Explainability (Student-Friendly)")
        explanation_points = []
        if email_prob >= 0.5:
            explanation_points.append("The email text looks suspicious to the AI model.")
        else:
            explanation_points.append("The email text appears mostly normal to the AI model.")

        if email_cues:
            explanation_points.append("Suspicious language cues were detected in the message.")

        if url_prob is None:
            explanation_points.append("No valid URL analysis was included, so the final score used email content only.")
        else:
            if url_prob >= 0.5:
                explanation_points.append("The URL structure also looked suspicious and increased overall risk.")
            else:
                explanation_points.append("The URL looked relatively safer, which lowered overall risk.")

        if url_prob is not None:
            both_agree = (email_prob >= 0.5 and url_prob >= 0.5) or (email_prob < 0.5 and url_prob < 0.5)
            if both_agree:
                explanation_points.append("Both the email and URL components gave a similar signal.")
            else:
                explanation_points.append("The email and URL components disagreed, so the hybrid score balanced both views.")

        for point in explanation_points:
            st.write(f"- {point}")

        if email_cues:
            st.warning("Email cues: " + " | ".join(email_cues))
        else:
            st.success("No strong suspicious wording cues were detected in the email text.")

        if url_cues:
            st.warning("URL cues: " + " | ".join(url_cues))

        # -----------------------------
        # Advanced section
        # -----------------------------
        if show_advanced:
            st.markdown("## Advanced Analysis")
            st.info("Note: URL feature extraction here is lexical-only approximation for demo deployment. Features requiring webpage crawling are set to neutral defaults.")
            st.code(result["formula"])

            adv1, adv2 = st.columns(2)
            with adv1:
                st.write(f"- Raw email probability: `{email_prob:.6f}`")
                st.write(f"- Raw URL probability: `{url_prob:.6f}`" if url_prob is not None else "- Raw URL probability: `N/A (skipped)`")
                st.write(f"- Threshold used: `{threshold:.2f}`")
            with adv2:
                top_reasons = []
                if email_prob >= 0.5:
                    top_reasons.append("Email model pushed score toward phishing.")
                if url_prob is not None and url_prob >= 0.5:
                    top_reasons.append("URL model pushed score toward phishing.")
                if not top_reasons:
                    top_reasons.append("Both model signals stayed below phishing threshold.")
                for reason in top_reasons:
                    st.write(f"- {reason}")

            with st.expander("URL lexical indicators detected", expanded=False):
                if lexical_info:
                    st.write(
                        {
                            "domain": lexical_info.get("domain"),
                            "tld": lexical_info.get("tld"),
                            "url_length": lexical_info.get("url_length"),
                            "subdomains": lexical_info.get("subdomains"),
                            "digit_ratio": round(float(lexical_info.get("digit_ratio", 0.0)), 4),
                            "special_ratio": round(float(lexical_info.get("special_ratio", 0.0)), 4),
                            "is_https": lexical_info.get("is_https"),
                            "is_domain_ip": lexical_info.get("is_ip"),
                        }
                    )
                else:
                    st.write("No URL indicators available.")

            with st.expander("Extracted URL feature vector preview", expanded=False):
                if url_features is not None:
                    preview_df = pd.DataFrame([url_features])[artifacts["url_feature_columns"]]
                    st.dataframe(preview_df, use_container_width=True)
                else:
                    st.write("No URL feature vector (URL analysis skipped).")

            if artifacts["tfidf_model"] is not None:
                with st.expander("Optional TF-IDF comparison (supporting info)", expanded=False):
                    tfidf_text = clean_text(combined_email_text)
                    tfidf_x = artifacts["tfidf_vectorizer"].transform([tfidf_text])
                    tfidf_prob = float(artifacts["tfidf_model"].predict_proba(tfidf_x)[0][1])
                    st.write(f"TF-IDF phishing probability (support only): `{tfidf_prob:.4f}`")

    if run_demo and selected_demo:
        with st.expander("Demo case details", expanded=False):
            st.write(DEMO_CASES[selected_demo])

    render_footer()


if __name__ == "__main__":
    main()
