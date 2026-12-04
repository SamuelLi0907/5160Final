import streamlit as st

from triage import (
    MAX_EMAIL_CHARS,
    MAX_SUBJECT_CHARS,
    MAX_URL_CHARS,
    Assessment,
    Candidate,
    as_url,
    assess,
    candidates,
    defang,
    extract_urls,
    load_classifier,
    overall,
    positive_scores,
)


@st.cache_resource
def classifier(candidate: Candidate):
    return load_classifier(candidate, device=-1)


def check(candidate: Candidate, texts: list[str]) -> list[Assessment]:
    if not texts:
        return []
    try:
        return [assess(score) for score in positive_scores(classifier(candidate), candidate, texts)]
    except Exception:
        # Keep the other branch available and avoid exposing user input in errors.
        return [Assessment("Unknown") for _ in texts]


def main() -> None:
    st.set_page_config(page_title="Email and URL Triage")
    st.title("Email and URL Phishing Triage")
    st.caption("English email prototype. Enter synthetic or redacted content. Model scores require human review.")
    with st.form("triage"):
        subject = st.text_input("Email subject", max_chars=MAX_SUBJECT_CHARS)
        body = st.text_area("Email body", max_chars=MAX_EMAIL_CHARS)
        standalone = st.text_input("URL to check separately", max_chars=MAX_URL_CHARS)
        submitted = st.form_submit_button("Analyze", type="primary")
    if not submitted:
        return
    text = "\n\n".join(part.strip() for part in (subject, body) if part.strip())
    if not (text or standalone.strip()):
        st.warning("Enter an email or a URL.")
        return

    email_candidate = next(c for c in candidates("email") if c.repo == "Perth0603/phishing-email-mobilebert")
    url_candidate = next(c for c in candidates("url") if c.repo == "kmack/malicious-url-detection")
    urls, clipped = extract_urls(text)
    if standalone.strip():
        urls = list(dict.fromkeys([standalone.strip(), *urls]))
    valid, invalid = [], []
    for url in urls:
        try:
            valid.append(as_url(url))
        except ValueError:
            invalid.append(url)

    with st.spinner("Checking email text and URL strings…"):
        email = check(email_candidate, [text] if text else [])
        url_results = check(url_candidate, valid)

    risk = overall(email + url_results, incomplete=clipped or bool(invalid))
    st.subheader(f"Overall risk: {risk}")
    advice = {
        "High": "Report the message to your security team before interacting with it.",
        "Review": "Verify the sender and destination through a known contact channel.",
        "Low": "No high-risk signal was found. Verify unexpected requests independently.",
    }
    st.write(advice[risk])
    st.write(f"Email: {email[0].state if email else 'Not applicable'}")
    if email and email[0].score is not None:
        st.caption(f"Email risk score: {email[0].score:.3f}. Longer text may be truncated by the model.")
    if urls:
        rows = [
            {"URL": defang(url), "Risk": result.state, "Score": result.score}
            for url, result in zip(valid, url_results, strict=True)
        ]
        rows.extend({"URL": defang(url), "Risk": "Unknown", "Score": None} for url in invalid)
        st.dataframe(rows, hide_index=True, column_config={"URL": st.column_config.TextColumn()})
    else:
        st.write("URL check: Not applicable")
    if clipped:
        st.warning("Only the first 20 extracted links were checked.")
    if any(result.state == "Unknown" for result in email + url_results):
        st.warning("At least one model could not complete its check.")
    st.caption(f"Email model: {email_candidate.repo} · URL model: {url_candidate.repo}")


if __name__ == "__main__":
    main()
